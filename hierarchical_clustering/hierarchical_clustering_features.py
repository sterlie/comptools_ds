"""Download CIFAKE and encode its images with a frozen ImageNet ResNet-18."""

import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "birdy654/cifake-real-and-ai-generated-synthetic-images"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
COUNTS = {
    (split, label): count
    for split, count in [("train", 50_000), ("test", 10_000)]
    for label in ("FAKE", "REAL")
}
ENCODER = "resnet18_IMAGENET1K_V1"


def download(root, archive=None):
    """Install the official splits, optionally from a manually downloaded ZIP."""
    marker = root / ".installing"
    if root.exists() and not marker.exists():
        counts = {group: len(image_paths(root.joinpath(*group))) for group in COUNTS}
        if counts == COUNTS:
            print(f"CIFAKE already available at {root} (120,000 images).")
            return
        raise ValueError(f"{root} already exists. Choose a new destination or move it first.")

    root.parent.mkdir(parents=True, exist_ok=True)
    # Stage the download in a temporary file. Mark interrupted installs so a
    # later run can resume, and extraction cannot silently use a partial dataset.
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".cifake-") as temporary:
        staging = Path(temporary)
        if archive is None:
            archive = staging / "cifake.zip"
            print("Downloading CIFAKE from Kaggle...", flush=True)
            request = Request(DATASET_URL, headers={"User-Agent": "Kaggle/1.6"})
            with urlopen(request, timeout=60) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)

        with ZipFile(archive) as source:
            root.mkdir(exist_ok=True)
            marker.touch()
            for group in COUNTS:
                root.joinpath(*group).mkdir(parents=True, exist_ok=True)
            # Ignore archive wrappers and extra files. Construct safe output paths
            # from the two recognized directories and the image filename.
            seen = set()
            print(f"Extracting images to {root}...", flush=True)
            for entry in source.infolist():
                path = PurePosixPath(entry.filename)
                group = path.parts[-3:-1]
                if group not in COUNTS or path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                if any(char in path.name for char in ('\\', ':')):
                    raise ValueError(f"Unexpected image filename: {path.name}")
                target = root.joinpath(*group, path.name)
                key = target if os.name != "nt" else str(target).casefold()
                if key in seen:
                    raise ValueError(f"Duplicate image in archive: {target}")
                seen.add(key)
                with source.open(entry) as image, target.open("wb") as output:
                    shutil.copyfileobj(image, output)

        counts = {group: len(image_paths(root.joinpath(*group))) for group in COUNTS}
        if counts != COUNTS:
            raise ValueError(f"Expected the official CIFAKE split sizes. Found {counts}.")
        marker.unlink()
    print(f"Installed 120,000 CIFAKE images at {root}.")


def image_paths(folder):
    if not folder.is_dir():
        return []
    with os.scandir(folder) as entries:
        return sorted(folder / entry.name for entry in entries
                      if entry.is_file() and Path(entry.name).suffix.lower() in IMAGE_SUFFIXES)


def image_records(root, split, limit, seed):
    """Sample independently within each label while keeping paths relative to CIFAKE."""
    if (root / ".installing").exists():
        raise ValueError(f"The CIFAKE installation at {root} is incomplete. Run download again.")
    rng = np.random.default_rng(seed)
    records = []
    for label in ("FAKE", "REAL"):
        paths = image_paths(root / split / label)
        if not paths:
            raise ValueError(f"No images found in {root / split / label}")
        if limit is not None and limit < len(paths):
            chosen = sorted(rng.choice(len(paths), limit, replace=False))
            paths = [paths[index] for index in chosen]
        records.extend(path.relative_to(root).as_posix() for path in paths)
    return np.asarray(records)


def encode(paths, image_size, batch_size, device, threads):
    """Return unit-length 512-D embeddings in the same order as the input paths."""
    import torch
    from PIL import Image
    from torch.nn import functional as F
    from torchvision.models import ResNet18_Weights, resnet18
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.")
    if device == "cpu":
        torch.set_num_threads(threads)

    weights = ResNet18_Weights.IMAGENET1K_V1
    # Redirect the default Torch cache into the project. An explicit TORCH_HOME wins.
    if "TORCH_HOME" not in os.environ:
        torch.hub.set_dir(str(Path(__file__).resolve().parents[1] / ".cache/torch/hub"))

    preprocessing = weights.transforms()
    # CIFAKE images are square and just 32 pixels wide. Resize the whole frame
    # and use ImageNet normalization with the chosen inference resolution.
    transform = Compose([
        Resize((image_size, image_size), antialias=True),
        ToTensor(),
        Normalize(preprocessing.mean, preprocessing.std),
    ])
    model = resnet18(weights=weights)
    # Keep the global-average-pooled features and remove ImageNet classification.
    model.fc = torch.nn.Identity()
    model = model.to(device, memory_format=torch.channels_last).eval()
    result = np.empty((len(paths), 512), dtype=np.float32)
    print(f"Encoding {len(paths):,} images at {image_size}px on {device}.", flush=True)
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            batch = torch.stack(images).to(device, memory_format=torch.channels_last)
            result[start:start + len(images)] = F.normalize(model(batch), dim=1).cpu().numpy()
            if (start // batch_size + 1) % 25 == 0:
                print(f"  {start + len(images):,}/{len(paths):,} encoded", flush=True)
    return result


def extract(args):
    splits = ("train", "test") if args.split == "both" else (args.split,)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        paths = image_records(args.data, split, args.limit_per_class, args.seed)
        result = encode([args.data / path for path in paths], args.image_size,
                        args.batch_size, args.device, args.threads)
        destination = args.out / f"{split}.npz"
        # Atomic replacement keeps an earlier complete archive usable if saving fails.
        with tempfile.NamedTemporaryFile(dir=args.out, suffix=".npz", delete=False) as output:
            temporary = Path(output.name)
        try:
            labels = np.asarray([path.split("/")[1] for path in paths])
            np.savez(temporary, embeddings=result, paths=paths, labels=labels, split=split,
                     image_size=args.image_size, encoder=ENCODER)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Saved {result.shape} to {destination}.")


def load_features(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)

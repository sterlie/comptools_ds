"""Run the CIFAKE hierarchical-clustering experiment."""

import argparse
from pathlib import Path
from urllib.error import URLError
from zipfile import BadZipFile

from hierarchical_clustering_analysis import run_clustering
from hierarchical_clustering_features import download, extract

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data/cifake"
FEATURES = PROJECT_ROOT / "outputs/features"


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    acquire = commands.add_parser("download", help="install the official Kaggle CIFAKE dataset")
    acquire.add_argument("--data", type=Path, default=DATA)
    acquire.add_argument("--zip", type=Path, help="install from an existing Kaggle archive")
    acquire.set_defaults(run=lambda args: download(args.data, args.zip))

    features = commands.add_parser("extract", help="save normalized ResNet-18 embeddings")
    features.add_argument("--data", type=Path, default=DATA)
    features.add_argument("--out", type=Path, default=FEATURES)
    features.add_argument("--split", choices=("train", "test", "both"), default="both")
    features.add_argument("--limit-per-class", type=positive_integer)
    features.add_argument("--seed", type=int, default=42)
    features.add_argument("--image-size", type=positive_integer, default=96)
    features.add_argument("--batch-size", type=positive_integer, default=64)
    features.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    features.add_argument("--threads", type=positive_integer, default=4, help="CPU threads")
    features.set_defaults(run=extract)

    for name, help_text in (
        ("cluster", "fit and evaluate one hierarchical cluster detector"),
        ("tune", "select a configuration with training-only cross-validation and test it"),
    ):
        hierarchy = commands.add_parser(name, help=help_text)
        hierarchy.add_argument("--features", type=Path, default=FEATURES / "train.npz")
        hierarchy.add_argument("--test", type=Path, help="defaults to test.npz beside train features")
        default_out = "outputs/clusters" if name == "cluster" else "outputs/tune"
        hierarchy.add_argument("--out", type=Path, default=PROJECT_ROOT / default_out)
        hierarchy.add_argument("--limit-per-class", type=positive_integer, default=500)
        hierarchy.add_argument("--seed", type=int, default=42)
        hierarchy.set_defaults(run=run_clustering)
        if name == "cluster":
            hierarchy.add_argument("--linkage", choices=("average", "complete", "ward"), default="average")
            hierarchy.add_argument("--clusters", type=positive_integer, default=8)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError, BadZipFile, RuntimeError) as error:
        if args.command == "download" and isinstance(error, (URLError, BadZipFile)):
            parser.exit(1, f"{error}\nDownload CIFAKE from Kaggle and retry with --zip.\n")
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

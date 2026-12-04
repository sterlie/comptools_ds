"""Jaccard similarity between binarized image features (CIFAKE).

Each image is converted to a binary feature vector (grayscale pixels
thresholded at the image's own median), then compared with
J(A, B) = |A & B| / |A | B|.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def binary_features(path, size=32):
    img = Image.open(path).convert("L").resize((size, size))
    arr = np.asarray(img, dtype=np.float32).ravel()
    return arr > np.median(arr)


def jaccard(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else np.logical_and(a, b).sum() / union


def jaccard_matrix(feats):
    f = np.asarray(feats, dtype=np.float32)
    inter = f @ f.T
    counts = f.sum(axis=1)
    union = counts[:, None] + counts[None, :] - inter
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/CIFAKE/test/REAL")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    paths = sorted(folder.glob("*.jpg"))[:n]
    sim = jaccard_matrix([binary_features(p) for p in paths])
    np.set_printoptions(precision=2, linewidth=200)
    print([p.name for p in paths])
    print(sim)

"""MinHash / LSH similarity of CIFAKE images: do REAL and FAKE separate per class?

Pipeline (Week 4 exercises, Mining of Massive Datasets ch. 3):
    image -> set of q x q quantized grayscale patches ("shingles")
          -> MinHash signature of k entries
          -> estimated Jaccard = fraction of equal signature entries
          -> LSH banding (b bands x r rows) for candidate pairs

The class is encoded in the file name: no suffix = class 1, "(n)" = class n,
in CIFAR-10 order.

This module holds the reusable functions; the analysis is in lsh.ipynb.
"""
import re
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
PRIME = 2**31 - 1                            # modulus of the MinHash hash functions
FNV_OFFSET = np.uint64(0xCBF29CE484222325)   # 64-bit FNV-1a constants (patch hashing)
FNV_PRIME = np.uint64(0x100000001B3)


# ---------------------------------------------------------------- data

def class_of(path):
    """Class index 0..9 encoded in a CIFAKE file name."""
    m = re.search(r"\((\d+)\)", path.name)
    return (int(m.group(1)) if m else 1) - 1


def files_by_class(folder):
    """{class index: sorted list of .jpg paths} for one CIFAKE folder (e.g. test/REAL)."""
    per_class = {c: [] for c in range(len(CLASSES))}
    for f in sorted(Path(folder).glob("*.jpg")):
        per_class[class_of(f)].append(f)
    return per_class


# ---------------------------------------------------------------- shingles

def fits_exact(q, levels):
    """True if every q x q patch can be coded exactly in int64 (levels**(q*q) < 2**63)."""
    return levels ** (q * q) < 2**63


def shingles(path, q, levels):
    """Set of distinct q x q patches of the quantized grayscale image, as integer ids.

    If levels**(q*q) fits in int64, each patch gets the exact id
    sum(value * levels**position), i.e. the patch read as a base-`levels` number.
    Otherwise (large patches / many levels) the patch is hashed to a 64-bit id
    with FNV-1a; collisions are negligible (~n^2 / 2^65 for n distinct patches).
    """
    img = np.asarray(Image.open(path).convert("L"), dtype=np.int64)
    img = img * levels // 256                 # quantize to 0 .. levels-1
    h, w = img.shape
    num_patches = (h - q + 1, w - q + 1)

    if fits_exact(q, levels):
        ids = np.zeros(num_patches, dtype=np.int64)
        for dy in range(q):
            for dx in range(q):
                ids += img[dy:dy + h - q + 1, dx:dx + w - q + 1] * levels ** (dy * q + dx)
    else:
        # uint64 arithmetic wraps mod 2**64, which is what FNV-1a expects
        ids = np.full(num_patches, FNV_OFFSET, dtype=np.uint64)
        for dy in range(q):
            for dx in range(q):
                ids ^= img[dy:dy + h - q + 1, dx:dx + w - q + 1].astype(np.uint64)
                ids *= FNV_PRIME
    return np.unique(ids)


# ---------------------------------------------------------------- MinHash

def hash_params(rng, k):
    """Random (a, b) for k hash functions h_i(s) = (a_i * s + b_i) mod PRIME."""
    a = rng.integers(1, PRIME, size=k, dtype=np.int64)
    b = rng.integers(0, PRIME, size=k, dtype=np.int64)
    return a, b


def make_signatures(shingle_sets, a, b):
    """N x k MinHash signature matrix of N shingle sets.

    Follows Algorithm 1 (MakeSignatures, Week 4 solutions): each distinct shingle
    is hashed once and the running minimum is updated for every set containing it.
    """
    k = len(a)
    sig = np.full((k, len(shingle_sets)), np.inf)

    # shingle id -> indices of the sets containing it
    docs_with = {}
    for d, shingle_set in enumerate(shingle_sets):
        for s in shingle_set.tolist():
            docs_with.setdefault(s, []).append(d)

    for s, docs in docs_with.items():
        # reduce s mod PRIME first so that a * s stays below 2**62 (no int64 overflow)
        h = (a * (s % PRIME) + b) % PRIME
        sig[:, docs] = np.minimum(sig[:, docs], h[:, None])
    return sig.T


def jaccard(A, B):
    """Estimated Jaccard similarity between all rows of signature matrices A and B
    (fraction of equal MinHash entries); returns a len(A) x len(B) matrix."""
    eq = np.zeros((len(A), len(B)), dtype=np.int16)
    for i in range(A.shape[1]):
        eq += A[:, i][:, None] == B[:, i][None, :]
    return eq / A.shape[1]


def exact_jaccard(A, B):
    """Exact Jaccard similarity of two shingle sets (sorted unique arrays)."""
    inter = len(np.intersect1d(A, B, assume_unique=True))
    return inter / (len(A) + len(B) - inter)


def pair_similarities(S, n_r):
    """Split a similarity matrix over [REAL images, FAKE images] (the first n_r
    rows are REAL) into the REAL-REAL, FAKE-FAKE and REAL-FAKE pair similarities."""
    rr = S[:n_r, :n_r][np.triu_indices(n_r, k=1)]
    ff = S[n_r:, n_r:][np.triu_indices(len(S) - n_r, k=1)]
    rf = S[:n_r, n_r:].ravel()
    return rr, ff, rf


# ---------------------------------------------------------------- LSH

def lsh_candidates(sigs, b, r):
    """Candidate pairs (i, j), i < j: rows of `sigs` identical in at least one of
    b bands of r rows."""
    assert b * r <= sigs.shape[1], "b * r must not exceed the signature length"
    pairs = set()
    for band in range(b):
        buckets = {}
        band_rows = sigs[:, band * r:(band + 1) * r].astype(np.int64)
        for idx, key in enumerate(map(bytes, band_rows)):
            buckets.setdefault(key, []).append(idx)
        for members in buckets.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add((members[i], members[j]))
    return pairs


def pick_bands(k, threshold):
    """(b, r, achieved threshold) with S-curve threshold (1/b)**(1/r) closest to `threshold`.

    For each r we use b = k // r bands, i.e. (almost) all k MinHashes, so the S-curve
    is as steep as possible. Choosing b freely can give degenerate settings such as
    b=2, r=1 (2 of k hashes used) that hit the target exactly but have a blurry cutoff.
    """
    best = None
    for r in range(1, k + 1):
        b = k // r
        t_est = (1 / b) ** (1 / r)
        err = abs(t_est - threshold)
        if best is None or err < best[0]:
            best = (err, b, r, t_est)
    _, b, r, t_est = best
    return b, r, t_est


def similar_pairs(pairs, sigs, threshold, chunk=50_000):
    """Check LSH candidate pairs on their full signatures (Week 4, Ex. 7).

    Only the candidate pairs are compared, never all pairs. Returns index arrays
    (I, J) of the candidates with estimated Jaccard >= threshold.
    """
    if not pairs:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    I, J = np.array(list(pairs)).T
    sim = np.concatenate([(sigs[I[s:s + chunk]] == sigs[J[s:s + chunk]]).mean(axis=1)
                          for s in range(0, len(I), chunk)])
    keep = sim >= threshold
    return I[keep], J[keep]


def neighbour_vote(I, J, labels):
    """Predict each image's label (0/1) by majority vote of its similar images.

    (I, J) are the similar pairs; every image votes for the label of each of its
    neighbours. Returns -1 for images with no neighbours or a tied vote.
    """
    n = len(labels)
    n_nb = np.bincount(I, minlength=n) + np.bincount(J, minlength=n)
    ones = (np.bincount(I, weights=labels[J], minlength=n)
            + np.bincount(J, weights=labels[I], minlength=n))
    pred = np.where(2 * ones > n_nb, 1, 0)
    pred[(n_nb == 0) | (2 * ones == n_nb)] = -1
    return pred


# ---------------------------------------------------------------- evaluation

def _level_histograms(pos, neg, k):
    """Normalized histograms of pos/neg over the k+1 similarity levels 0, 1/k, ..., 1."""
    hp = np.bincount(np.rint(pos * k).astype(int), minlength=k + 1) / len(pos)
    hn = np.bincount(np.rint(neg * k).astype(int), minlength=k + 1) / len(neg)
    return hp, hn


def auc_from_values(pos, neg, k):
    """AUC = P(pos > neg) + 0.5 P(pos == neg) for similarities on k+1 discrete levels."""
    hp, hn = _level_histograms(pos, neg, k)
    below = np.cumsum(hn) - hn                # P(neg < level)
    return float((hp * below).sum() + 0.5 * (hp * hn).sum())


def roc_curve_from_values(pos, neg, k):
    """ROC curve (fpr, tpr) over all cutoffs "similarity >= s/k", s = k+1 .. 0.

    pos = similarities of same-label pairs, neg = similarities of REAL-FAKE pairs.
    """
    hp, hn = _level_histograms(pos, neg, k)
    tpr = np.concatenate([[0.0], np.cumsum(hp[::-1])])
    fpr = np.concatenate([[0.0], np.cumsum(hn[::-1])])
    return fpr, tpr

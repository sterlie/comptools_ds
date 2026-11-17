"""Train -> test evaluation of MinHash/LSH neighbour voting on CIFAKE.

Builds on lsh_similarity.py (shingles, make_signatures):
    1. signatures for a subsample of the TRAIN images (= the LSH index)
    2. each query image (validation or TEST) looks up its LSH candidates in the
       index, keeps those with estimated Jaccard >= t, and is labelled by the
       fraction of FAKE among them (majority vote)
    3. efficiency check: LSH vs. brute-force comparison against the whole index
"""
import time

import numpy as np

from lsh_similarity import files_by_class, shingles, make_signatures


def load_split(root, labels, n_per_group=None, rng=None):
    """Paths, labels (0 = labels[0] = REAL, 1 = FAKE) and CIFAR class of the images
    in root/REAL and root/FAKE. n_per_group: random subsample per (label, class)."""
    paths, y, cls = [], [], []
    for lab, label in enumerate(labels):
        for c, fs in files_by_class(root / label).items():
            if n_per_group is not None and len(fs) > n_per_group:
                keep = sorted(rng.choice(len(fs), size=n_per_group, replace=False))
                fs = [fs[i] for i in keep]
            paths += fs
            y += [lab] * len(fs)
            cls += [c] * len(fs)
    return paths, np.array(y), np.array(cls)


def signatures_for(paths, q, levels, a, b, chunk=2000):
    """N x k MinHash signatures (int32), computed in chunks to keep memory low.
    Hash values are < 2**31 - 1, so they fit in int32 (4x smaller than float64,
    and faster to compare)."""
    out = []
    for s in range(0, len(paths), chunk):
        sets = [shingles(p, q, levels) for p in paths[s:s + chunk]]
        out.append(make_signatures(sets, a, b).astype(np.int32))
    return np.concatenate(out)


class BandIndex:
    """LSH index: b hash tables, one per band of r signature rows.
    Same banding as lsh_candidates(), but stored so new images can be queried."""

    def __init__(self, sigs, b, r):
        assert b * r <= sigs.shape[1], "b * r must not exceed the signature length"
        self.sigs, self.b, self.r = sigs, b, r
        self.tables = []
        for band in range(b):
            rows = np.ascontiguousarray(sigs[:, band * r:(band + 1) * r])
            table = {}
            for i, row in enumerate(rows):
                table.setdefault(row.tobytes(), []).append(i)
            self.tables.append({key: np.array(ids) for key, ids in table.items()})

    def candidates(self, sig):
        """Index rows identical to `sig` in at least one band."""
        hits = []
        for band in range(self.b):
            key = np.ascontiguousarray(sig[band * self.r:(band + 1) * self.r]).tobytes()
            ids = self.tables[band].get(key)
            if ids is not None:
                hits.append(ids)
        return np.unique(np.concatenate(hits)) if hits else np.empty(0, dtype=int)


def lsh_vote(index, y_index, query_sigs, t, cls_index=None, cls_query=None):
    """Label each query by its similar index images (LSH candidate AND est. Jaccard >= t).

    Returns
        score  : fraction of FAKE neighbours (0.5 if there are none) -> use for ROC-AUC
        n_cand : number of LSH candidates checked per query
        n_nb   : number of similar neighbours per query
    If cls_index / cls_query are given, only neighbours of the same CIFAR class count.
    """
    n = len(query_sigs)
    score, n_cand, n_nb = np.full(n, 0.5), np.zeros(n, int), np.zeros(n, int)
    for i, s in enumerate(query_sigs):
        cand = index.candidates(s)
        if cls_index is not None:
            cand = cand[cls_index[cand] == cls_query[i]]
        n_cand[i] = len(cand)
        if len(cand) == 0:
            continue
        sim = (index.sigs[cand] == s).mean(axis=1)
        nb = cand[sim >= t]
        n_nb[i] = len(nb)
        if len(nb):
            score[i] = y_index[nb].mean()
    return score, n_cand, n_nb


def efficiency_check(index, query_sigs, t, n_queries=200, rng=None):
    """LSH vs. brute force on a few queries: time per query, fraction of the index
    compared, and LSH recall = share of the truly similar index images
    (est. Jaccard >= t against ALL index images) that LSH finds."""
    rng = rng or np.random.default_rng(0)
    sel = rng.choice(len(query_sigs), size=min(n_queries, len(query_sigs)), replace=False)
    t_lsh = t_brute = 0.0
    found = total = 0
    scanned = []
    for i in sel:
        s = query_sigs[i]
        t0 = time.perf_counter()
        cand = index.candidates(s)
        lsh_nb = cand[(index.sigs[cand] == s).mean(axis=1) >= t] if len(cand) else cand
        t1 = time.perf_counter()
        true_nb = np.flatnonzero((index.sigs == s).mean(axis=1) >= t)
        t2 = time.perf_counter()
        t_lsh += t1 - t0
        t_brute += t2 - t1
        scanned.append(len(cand) / len(index.sigs))
        found += len(np.intersect1d(lsh_nb, true_nb))
        total += len(true_nb)
    return dict(ms_per_query_lsh=1000 * t_lsh / len(sel),
                ms_per_query_brute=1000 * t_brute / len(sel),
                fraction_of_index_compared=float(np.mean(scanned)),
                lsh_recall=found / total if total else float("nan"))

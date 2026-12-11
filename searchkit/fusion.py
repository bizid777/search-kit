"""Merge candidate lists from several retrievers.

    fused = rrf([bm25_top, dense_top], weights=[1.0, 0.7], k=60, top=500)
    s = weighted_sum([bm25_scores, dense_scores], [0.5, 0.5], norm="minmax")

RRF uses ranks only (scale-free, robust, nothing to tune but k).
weighted_sum uses scores (needs normalization; tune weights on dev).
"""
import numpy as np


def rrf(ranked_lists, weights=None, k=60, top=None):
    weights = weights or [1.0] * len(ranked_lists)
    scores = {}
    for lst, w in zip(ranked_lists, weights):
        for rank, idx in enumerate(lst, start=1):
            idx = int(idx)
            scores[idx] = scores.get(idx, 0.0) + w / (k + rank)
    order = sorted(scores, key=lambda i: -scores[i])
    return np.array(order[:top] if top else order, dtype=int)


def minmax(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def weighted_sum(score_arrays, weights, norm="minmax"):
    f = {"minmax": minmax, "zscore": zscore, None: lambda v: np.asarray(v, dtype=np.float64)}[norm]
    out = None
    for s, w in zip(score_arrays, weights):
        v = w * f(s)
        out = v if out is None else out + v
    return out

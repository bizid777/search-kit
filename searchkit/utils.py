import hashlib
import time
from contextlib import contextmanager

import numpy as np


def topk(scores, k):
    """Indices of the k largest scores, best first. Works for k >= len(scores)."""
    scores = np.asarray(scores)
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


def stable_hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


@contextmanager
def timer(label="", out=None):
    t0 = time.time()
    yield
    dt = time.time() - t0
    if out is not None:
        out[label] = dt
    print(f"[{label}] {dt:.1f}s")


def dedupe(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

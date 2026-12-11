"""BM25, single- and multi-field. Precomputes the doc-side weight matrix so a query is one sparse mat-vec.

    bm = MultiFieldBM25({"name": names, "cat": cats}, weights={"name": 1.0, "cat": 0.5})
    scores = bm.scores("velvet accent chair")      # np.array, one score per doc
    idx = bm.topk("velvet accent chair", 500)
"""
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from .utils import topk as _topk

STOP = set("a an and are as at be by for from in into is it of on or that the this to with your you i my "
           "me we our".split())
_TOK = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")


def light_stem(t):
    """Cheap plural stripping: chairs->chair, benches->bench, shelves stays, cushions->cushion."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith(("ches", "shes", "xes", "sses", "zes")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def make_analyzer(stem=True, stopwords=True, bigrams=False):
    def analyze(text):
        toks = _TOK.findall(str(text).lower().replace("-", " "))
        if stopwords:
            toks = [t for t in toks if t not in STOP]
        if stem:
            toks = [light_stem(t) for t in toks]
        if bigrams:
            toks = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        return toks
    return analyze


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75, stem=True, stopwords=True, bigrams=False):
        self.analyzer = make_analyzer(stem, stopwords, bigrams)
        self.vec = CountVectorizer(analyzer=self.analyzer)
        docs = ["" if d is None or (isinstance(d, float) and np.isnan(d)) else str(d) for d in docs]
        tf = self.vec.fit_transform(docs).tocsc().astype(np.float32)
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = max(dl.mean(), 1e-9)
        df = np.diff(tf.indptr)                       # docs containing each term (CSC column nnz)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avgdl)
        w = tf.data * (k1 + 1) / denom
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).tocsc()
        self.n = n_docs

    def scores(self, query):
        q = self.vec.transform([query])
        idx = q.indices
        if len(idx) == 0:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.W[:, idx] @ self.idf[idx]).ravel()

    def topk(self, query, k):
        return _topk(self.scores(query), k)


class MultiFieldBM25:
    """Independent BM25 per field (own IDF + length norm), combined with weights (a BM25F-lite)."""

    def __init__(self, fields: dict, weights: dict = None, **bm25_kw):
        self.weights = weights or {f: 1.0 for f in fields}
        self.idx = {f: BM25(docs, **bm25_kw) for f, docs in fields.items() if self.weights.get(f, 0) != 0}

    def scores(self, query, weights=None):
        w = weights or self.weights
        out = None
        for f, bm in self.idx.items():
            if w.get(f, 0) == 0:
                continue
            s = w[f] * bm.scores(query)
            out = s if out is None else out + s
        return out

    def field_scores(self, query):
        return {f: bm.scores(query) for f, bm in self.idx.items()}

    def topk(self, query, k, weights=None):
        return _topk(self.scores(query, weights), k)

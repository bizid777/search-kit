"""Dense (embedding) retrieval with an on-disk cache.

    dn = DenseIndex(texts)                         # sentence-transformers if installed, else offline LSA
    s = dn.scores("cozy reading chair")            # cosine similarity for every doc
    idx = dn.topk("cozy reading chair", 500)

Backends
  "st"   sentence-transformers model (EMBED_MODEL, default all-MiniLM-L6-v2). Embeddings cached to .npy,
         keyed on model + texts, so the second run loads in ~1s.
  "lsa"  TF-IDF + truncated SVD. No download, no GPU; weaker but useful as an offline fallback.

Model notes
  * bge models want a query prefix: query_prefix="Represent this sentence for searching relevant passages: "
  * e5 models want "query: " / "passage: " prefixes.
  * Embed SHORT structured text (title | type | category), not long marketing descriptions.
"""
import os
import time

import numpy as np

from . import config
from .utils import stable_hash
from .utils import topk as _topk


def _st_available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


class DenseIndex:
    def __init__(self, texts, model=None, backend="auto", cache=True, batch_size=256,
                 query_prefix="", doc_prefix="", device=None, lsa_dims=256, verbose=True):
        self.texts = [str(t) if t is not None else "" for t in texts]
        self.model_name = model or config.EMBED_MODEL
        self.backend = ("st" if _st_available() else "lsa") if backend == "auto" else backend
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.batch_size, self.device, self.verbose = batch_size, device, verbose
        t0 = time.time()
        if self.backend == "st":
            self._init_st(cache)
        elif self.backend == "lsa":
            self._init_lsa(lsa_dims)
        else:
            raise ValueError(self.backend)
        if verbose:
            print(f"[dense] backend={self.backend} model={self.model_name if self.backend == 'st' else 'tfidf+svd'} "
                  f"docs={len(self.texts)} dim={self.E.shape[1]} ready in {time.time() - t0:.1f}s")

    # ---------------------------------------------------------------- sentence-transformers
    def _init_st(self, cache):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name, device=self.device)
        key = stable_hash(self.model_name, self.doc_prefix, len(self.texts), *self.texts[:50], *self.texts[-50:],
                          stable_hash(*self.texts))
        path = os.path.join(config.CACHE_DIR, f"emb_{key}.npy")
        if cache and os.path.exists(path):
            self.E = np.load(path)
            return
        docs = [self.doc_prefix + t for t in self.texts]
        self.E = self.model.encode(docs, batch_size=self.batch_size, normalize_embeddings=True,
                                   show_progress_bar=self.verbose, convert_to_numpy=True).astype(np.float32)
        if cache:
            np.save(path, self.E)

    # ---------------------------------------------------------------- LSA fallback
    def _init_lsa(self, dims):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        self.tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
        X = self.tfidf.fit_transform(self.texts)
        self.svd = TruncatedSVD(n_components=min(dims, X.shape[1] - 1), random_state=0)
        self.E = normalize(self.svd.fit_transform(X)).astype(np.float32)

    # ---------------------------------------------------------------- query side
    def encode_queries(self, queries):
        if self.backend == "st":
            return self.model.encode([self.query_prefix + q for q in queries], normalize_embeddings=True,
                                     batch_size=self.batch_size, convert_to_numpy=True).astype(np.float32)
        from sklearn.preprocessing import normalize
        return normalize(self.svd.transform(self.tfidf.transform(queries))).astype(np.float32)

    def scores(self, query):
        return self.E @ self.encode_queries([query])[0]

    def scores_batch(self, queries):
        """(n_queries x n_docs) similarity matrix. Batch-encode all queries at once: much faster."""
        return self.encode_queries(list(queries)) @ self.E.T

    def topk(self, query, k):
        return _topk(self.scores(query), k)

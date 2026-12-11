"""Stage-2 re-rankers over a short candidate list.

    ce = CrossEncoderReranker()                                   # RERANK_MODEL, default ms-marco-MiniLM-L-6-v2
    order = ce.rerank(query_text, cand_idx[:50], doc_texts)        # -> reordered cand_idx

    lr = LLMReranker(llm, card_fn=lambda i: f"{name[i]} | {cls[i]} | color: {color[i]}")
    order = lr.rerank(raw_query, cand_idx[:30])                    # grades 0-3, ties keep original order
    orders = lr.rerank_many(raw_queries, cand_lists)               # parallel + cached

Both keep the tail (candidates beyond `top`) in original order after the reranked head.
"""
import json

import numpy as np

from . import config


class CrossEncoderReranker:
    def __init__(self, model=None, batch_size=64, device=None, max_length=256):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model or config.RERANK_MODEL, device=device, max_length=max_length)
        self.batch_size = batch_size

    def scores(self, query, texts):
        if not texts:
            return np.array([])
        return np.asarray(self.model.predict([(query, t) for t in texts], batch_size=self.batch_size,
                                             show_progress_bar=False))

    def rerank(self, query, cand_idx, doc_texts, top=50, prior_weight=0.0):
        """doc_texts: indexable by doc idx. prior_weight blends in the incoming rank (1/(rank+10))."""
        cand_idx = np.asarray(cand_idx)
        head, tail = cand_idx[:top], cand_idx[top:]
        s = self.scores(query, [doc_texts[int(i)] for i in head])
        if prior_weight:
            s = s + prior_weight * (1.0 / (np.arange(len(head)) + 10))
        return np.concatenate([head[np.argsort(-s, kind="stable")], tail])


_RR_SYSTEM = "You are a meticulous search relevance judge."


class LLMReranker:
    """Grades each candidate 0-3 against the raw query (criteria included) in one call per query.

    3 = exact match incl. every stated criterion, 2 = right item minor mismatch,
    1 = related / partial, 0 = wrong item or breaks a stated criterion.
    """

    def __init__(self, llm, card_fn, top=30, max_card_chars=300, guidance=""):
        self.llm, self.card_fn, self.top = llm, card_fn, top
        self.max_card_chars, self.guidance = max_card_chars, guidance

    def prompt(self, query, head):
        cards = "\n".join(f"[{j}] {str(self.card_fn(int(i)))[:self.max_card_chars]}" for j, i in enumerate(head))
        return f"""Query: {query}

Grade every candidate for how well it satisfies the query, INCLUDING any stated criteria
(attributes, exclusions, numeric limits). Scale:
3 = exactly what was asked, satisfies every stated criterion
2 = right kind of item, minor mismatch
1 = related but not what was asked
0 = wrong item, or violates a stated criterion
{self.guidance}
Candidates:
{cards}

Return JSON: {{"grades": {{"0": <0-3>, "1": <0-3>, ...}}}} with one entry per candidate."""

    def grades(self, query, head):
        out = self.llm.json(self.prompt(query, head), system=_RR_SYSTEM, max_tokens=60 + 12 * len(head))
        if not isinstance(out, dict):
            return None
        g = out.get("grades", out)
        res = np.full(len(head), -1.0)
        for k, v in (g.items() if isinstance(g, dict) else []):
            try:
                j = int(k)
                if 0 <= j < len(head):
                    res[j] = float(v)
            except (TypeError, ValueError):
                continue
        return res

    def rerank(self, query, cand_idx, top=None):
        cand_idx = np.asarray(cand_idx)
        top = top or self.top
        head, tail = cand_idx[:top], cand_idx[top:]
        g = self.grades(query, head) if self.llm.available else None
        if g is None:
            return cand_idx                                    # fallback: unchanged
        g = np.where(g < 0, 1.0, g)                            # ungraded -> neutral
        order = np.lexsort((np.arange(len(head)), -g))         # grade desc, then incoming rank
        return np.concatenate([head[order], tail])

    def rerank_many(self, queries, cand_lists, top=None):
        pairs = list(zip(queries, cand_lists))
        return self.llm.map(lambda p: self.rerank(p[0], p[1], top), pairs)

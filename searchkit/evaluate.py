"""Offline evaluation, run comparison and run validation.

Runs are dicts {query_id: [doc_id, ...]} (JSON). Qrels are {query_id: {doc_id: grade}}.

    python -m searchkit.evaluate runs/dev.json --qrels data/qrels_dev.csv
    python -m searchkit.evaluate runs/new.json --qrels data/qrels_dev.csv --compare runs/best.json \
        --queries data/queries_dev.csv --groups runs/groups_dev.json

Gains: "exp" (2^rel - 1, the usual graded nDCG) or "linear" (rel). Unlabeled docs count as 0.
"""
import argparse
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------- loading
def load_qrels(path, qcol=None, dcol=None, rcol=None):
    from .data import load_table
    df = load_table(path)
    cols = list(df.columns)
    qcol = qcol or next(c for c in cols if "query" in c.lower() or c.lower() in ("qid", "q"))
    dcol = dcol or next(c for c in cols if c != qcol and ("doc" in c.lower() or "product" in c.lower()
                                                          or c.lower().endswith("id")))
    rcol = rcol or next(c for c in cols if c not in (qcol, dcol))
    out = defaultdict(dict)
    for q, d, r in zip(df[qcol], df[dcol], df[rcol]):
        out[str(q)][_key(d)] = float(r)
    return dict(out)


def _key(d):
    try:
        return int(d)
    except (TypeError, ValueError):
        return str(d)


def load_run(path):
    run = json.load(open(path))
    return {str(q): [_key(d) for d in docs] for q, docs in run.items()}


# ---------------------------------------------------------------------------- metrics
def _gain(r, gain):
    return (2 ** r - 1) if gain == "exp" else r


def ndcg_at_k(ranked, rels, k=10, gain="exp"):
    seen, dcg = set(), 0.0
    for i, d in enumerate(ranked[:k]):
        g = 0 if d in seen else rels.get(d, 0)
        seen.add(d)
        dcg += _gain(g, gain) / math.log2(i + 2)
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(_gain(g, gain) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked, rels, k=100, min_rel=1):
    relevant = {d for d, g in rels.items() if g >= min_rel}
    if not relevant:
        return float("nan")
    return len(relevant & set(ranked[:k])) / len(relevant)


def precision_at_k(ranked, rels, k=10, min_rel=1):
    return sum(1 for d in ranked[:k] if rels.get(d, 0) >= min_rel) / k


class Report:
    def __init__(self, per_query, groups=None, k=10, extra=None):
        self.per_query, self.k = per_query, k
        self.mean = float(np.mean(list(per_query.values()))) if per_query else 0.0
        self.by_group = {}
        if groups:
            g = defaultdict(list)
            for q, s in per_query.items():
                g[groups.get(q, "?")].append(s)
            self.by_group = {k_: (float(np.mean(v)), len(v)) for k_, v in sorted(g.items())}
        self.extra = extra or {}

    def summary(self):
        d = {f"ndcg@{self.k}": round(self.mean, 4)}
        d.update({f"{g}": round(m, 4) for g, (m, n) in self.by_group.items()})
        d.update({k: round(v, 4) for k, v in self.extra.items()})
        return d

    def __str__(self):
        s = f"nDCG@{self.k} = {self.mean:.4f}  (n={len(self.per_query)})"
        for g, (m, n) in self.by_group.items():
            s += f"\n  {g:<18} {m:.4f}  (n={n})"
        for k, v in self.extra.items():
            s += f"\n  {k:<18} {v:.4f}"
        return s


def evaluate(run, qrels, k=10, groups=None, gain="exp", recall_k=None):
    """Scores every query in qrels (missing from run -> 0). groups: {qid: label} for a breakdown."""
    per_q = {q: ndcg_at_k(run.get(q, []), rels, k, gain) for q, rels in qrels.items()}
    extra = {}
    if recall_k:
        rec = [recall_at_k(run.get(q, []), rels, recall_k) for q, rels in qrels.items()]
        extra[f"recall@{recall_k}"] = float(np.nanmean(rec))
    return Report(per_q, groups, k, extra)


def candidate_recall(cands, qrels, ks=(10, 50, 100, 200, 500, 1000), min_rel=1):
    """Recall of the CANDIDATE lists before re-ranking: the ceiling for any re-ranker."""
    out = {}
    for k in ks:
        r = [recall_at_k(list(cands.get(q, [])), rels, k, min_rel) for q, rels in qrels.items()]
        out[f"recall@{k}"] = round(float(np.nanmean(r)), 4)
    return out


# ---------------------------------------------------------------------------- comparison
def paired_bootstrap(a, b, n=5000, seed=0):
    """a, b: per-query scores aligned. Returns (mean diff b-a, 95% CI low, high, P(b<=a))."""
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means <= 0).mean())


def compare(run_a, run_b, qrels, k=10, queries=None, top=8, groups=None):
    """Per-query diff between two runs: what improved, what broke, and is it beyond noise?"""
    ra, rb = evaluate(run_a, qrels, k, groups), evaluate(run_b, qrels, k, groups)
    qs = list(qrels)
    a = [ra.per_query[q] for q in qs]
    b = [rb.per_query[q] for q in qs]
    mean, lo, hi, p = paired_bootstrap(a, b)
    diffs = sorted(((rb.per_query[q] - ra.per_query[q], q) for q in qs))
    lines = [f"A={ra.mean:.4f}  B={rb.mean:.4f}  diff={mean:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(B<=A)={p:.3f}",
             f"wins={sum(d > 1e-9 for d, _ in diffs)}  losses={sum(d < -1e-9 for d, _ in diffs)}  "
             f"ties={sum(abs(d) <= 1e-9 for d, _ in diffs)}"]
    if groups:
        for g in sorted(set(groups.values())):
            ga = [ra.per_query[q] for q in qs if groups.get(q) == g]
            gb = [rb.per_query[q] for q in qs if groups.get(q) == g]
            if ga:
                lines.append(f"  {g:<18} A={np.mean(ga):.4f} B={np.mean(gb):.4f} ({np.mean(gb) - np.mean(ga):+.4f}, n={len(ga)})")
    qtext = queries or {}
    lines.append("worst regressions:")
    for d, q in diffs[:top]:
        if d < 0:
            lines.append(f"  {d:+.3f} {q}  {qtext.get(q, '')}")
    lines.append("best improvements:")
    for d, q in diffs[::-1][:top]:
        if d > 0:
            lines.append(f"  {d:+.3f} {q}  {qtext.get(q, '')}")
    return "\n".join(lines)


def worst_queries(run, qrels, n=10, k=10, queries=None, docs_fn=None):
    """Lowest-scoring queries with what you returned vs what was relevant (docs_fn(id) -> short text)."""
    rep = evaluate(run, qrels, k)
    out = []
    for q, s in sorted(rep.per_query.items(), key=lambda x: x[1])[:n]:
        rels = qrels[q]
        block = [f"### {q}  ndcg={s:.3f}  {(queries or {}).get(q, '')}"]
        block.append("  returned:")
        for d in run.get(q, [])[:k]:
            block.append(f"    [{rels.get(d, '-')}] {d} {docs_fn(d) if docs_fn else ''}")
        block.append("  best labeled:")
        for d, g in sorted(rels.items(), key=lambda x: -x[1])[:5]:
            block.append(f"    [{g}] {d} {docs_fn(d) if docs_fn else ''}")
        out.append("\n".join(block))
    return "\n".join(out)


# ---------------------------------------------------------------------------- validation
def validate_run(run, query_ids, k=10):
    """Problems that silently cost points: missing queries, < k results, duplicates, bad ids."""
    issues = []
    qset = set(map(str, query_ids))
    missing = qset - set(run)
    if missing:
        issues.append(f"{len(missing)} queries missing, e.g. {sorted(missing)[:5]}")
    extra = set(run) - qset
    if extra:
        issues.append(f"{len(extra)} unknown query ids, e.g. {sorted(extra)[:5]}")
    short = [q for q, d in run.items() if len(d) < k]
    if short:
        issues.append(f"{len(short)} queries with < {k} results, e.g. {short[:5]}")
    dup = [q for q, d in run.items() if len(set(d[:k])) < len(d[:k])]
    if dup:
        issues.append(f"{len(dup)} queries with duplicate ids in top {k}, e.g. {dup[:5]}")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--compare", default=None, help="baseline run to diff against (A); `run` is B")
    ap.add_argument("--queries", default=None, help="csv with query_id,query for readable diffs")
    ap.add_argument("--groups", default=None, help="json {qid: group} for per-type breakdown")
    ap.add_argument("--gain", default="exp", choices=["exp", "linear"])
    a = ap.parse_args()
    qrels = load_qrels(a.qrels)
    run = load_run(a.run)
    groups = json.load(open(a.groups)) if a.groups else None
    queries = None
    if a.queries:
        df = pd.read_csv(a.queries)
        queries = dict(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1]))
    for issue in validate_run(run, qrels.keys(), a.k):
        print("WARNING:", issue)
    if a.compare:
        print(compare(load_run(a.compare), run, qrels, a.k, queries, groups=groups))
    else:
        print(evaluate(run, qrels, a.k, groups, a.gain, recall_k=None))


if __name__ == "__main__":
    main()

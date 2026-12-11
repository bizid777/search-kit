"""Load and profile an unfamiliar dataset fast.

    python -m searchkit.data data/products.csv.gz --queries data/queries_dev.csv
"""
import argparse
import json
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def load_table(path, **kw):
    """CSV / TSV / JSON / JSONL / parquet, gzipped or not. TSV is sniffed from the header line."""
    p = path.lower()
    base = p[:-3] if p.endswith(".gz") else p
    if base.endswith(".parquet"):
        return pd.read_parquet(path, **kw)
    if base.endswith(".jsonl") or base.endswith(".ndjson"):
        return pd.read_json(path, lines=True, **kw)
    if base.endswith(".json"):
        try:
            return pd.read_json(path, **kw)
        except ValueError:
            return pd.read_json(path, lines=True, **kw)
    if "sep" not in kw:
        import gzip
        opener = gzip.open if p.endswith(".gz") else open
        with opener(path, "rt", errors="ignore") as f:
            head = f.readline()
        kw["sep"] = "\t" if head.count("\t") > head.count(",") else ","
    return pd.read_csv(path, **kw)


def parse_kv(s, item_sep="|", kv_sep=":"):
    """'color : red|width:20|color: blue' -> {'color': ['red', 'blue'], 'width': ['20']}"""
    d = defaultdict(list)
    if isinstance(s, str):
        for item in s.split(item_sep):
            if kv_sep in item:
                k, v = item.split(kv_sep, 1)
                k, v = k.strip().lower(), v.strip().lower()
                if k and v:
                    d[k].append(v)
    return dict(d)


def kv_summary(series, item_sep="|", kv_sep=":", top=40):
    """Which keys exist in a key-value column, how often, and their common values."""
    keys, vals = Counter(), defaultdict(Counter)
    n = 0
    for s in series:
        n += 1
        d = parse_kv(s, item_sep, kv_sep)
        for k, vs in d.items():
            keys[k] += 1
            for v in set(vs):
                vals[k][v] += 1
    rows = []
    for k, c in keys.most_common(top):
        rows.append({"key": k, "fill": round(c / max(n, 1), 3),
                     "n_values": len(vals[k]), "top_values": [v for v, _ in vals[k].most_common(6)]})
    return pd.DataFrame(rows)


def first_number(s):
    if not isinstance(s, str):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def _looks_kv(series):
    s = series.dropna().astype(str).head(200)
    if s.empty:
        return False
    return (s.str.count(r"\|") >= 2).mean() > 0.5 and (s.str.count(":") >= 2).mean() > 0.5


def profile(df, name="table", max_cols=60):
    """Human-readable summary: types, missing %, cardinality, text length, examples."""
    lines = [f"## {name}: {len(df):,} rows x {df.shape[1]} cols"]
    for col in list(df.columns)[:max_cols]:
        s = df[col]
        miss = s.isna().mean()
        nun = s.nunique(dropna=True)
        if pd.api.types.is_numeric_dtype(s):
            d = s.describe()
            lines.append(f"- {col} [num] missing={miss:.0%} unique={nun} "
                         f"min={d['min']:.3g} p50={d['50%']:.3g} max={d['max']:.3g} mean={d['mean']:.3g}")
            continue
        st = s.dropna().astype(str)
        avg_len = st.str.len().mean() if len(st) else 0
        kind = "kv" if _looks_kv(s) else ("text" if avg_len > 40 else "cat")
        ex = "; ".join(x[:60] for x in st.sample(min(3, len(st)), random_state=0)) if len(st) else ""
        extra = ""
        if kind == "cat":
            extra = " top=" + json.dumps([v for v, _ in Counter(st).most_common(5)])
        lines.append(f"- {col} [{kind}] missing={miss:.0%} unique={nun} avg_len={avg_len:.0f}{extra}\n    e.g. {ex}")
        if kind == "kv":
            ks = kv_summary(s.head(5000), top=15)
            for r in ks.itertuples():
                lines.append(f"    · {r.key}: fill={r.fill:.0%} values={r.n_values} {r.top_values[:4]}")
    return "\n".join(lines)


NEG = r"\b(not|no|without|except|avoid|nothing|non|isn't|aren't|exclude|excluding|but)\b"
CMP = r"\b(under|over|below|above|at least|at most|more than|less than|or more|or higher|or less|max|min|minimum|maximum|up to|between|\d+\+)"


def describe_queries(queries, n_examples=15):
    """What kinds of criteria appear in the queries? Quick pattern counts + samples."""
    q = pd.Series(list(queries)).astype(str)
    lens = q.str.split().str.len()
    pats = {
        "has_number": q.str.contains(r"\d"),
        "negation_word": q.str.contains(NEG, case=False),
        "comparator": q.str.contains(CMP, case=False),
        "parenthesis/punct": q.str.contains(r"[(),;\-]{1}", regex=True),
    }
    lines = [f"## queries: {len(q)}  tokens: mean={lens.mean():.1f} max={lens.max()}"]
    for k, m in pats.items():
        lines.append(f"- {k}: {m.mean():.0%}")
    toks = Counter(t for s in q.str.lower() for t in re.findall(r"[a-z']+", s))
    lines.append("- frequent tokens: " + ", ".join(f"{t}({c})" for t, c in toks.most_common(40)))
    lines.append("- examples:")
    for s in q.sample(min(n_examples, len(q)), random_state=1):
        lines.append(f"    {s}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--queries", default=None)
    ap.add_argument("--query-col", default="query")
    a = ap.parse_args()
    df = load_table(a.table)
    print(profile(df, a.table))
    if a.queries:
        qdf = load_table(a.queries)
        print()
        print(describe_queries(qdf[a.query_col]))


if __name__ == "__main__":
    main()

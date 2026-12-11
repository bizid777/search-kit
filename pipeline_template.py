"""Day-of pipeline template. Copy into the task repo, fill the ADAPT blocks, run with flags.
A fully filled-in version for the product-search mock lives in examples/wands_mock.py.

    python pipeline_template.py --split dev --name bm25                       # first: reproduce a baseline
    python pipeline_template.py --split dev --criteria regex --name +criteria
    python pipeline_template.py --split dev --criteria llm --dense --name +llm+dense
    python pipeline_template.py --split test --criteria llm --dense --submit --name final

Every dev run is evaluated (per query type), logged to results.csv / NOTES.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from searchkit import criteria as C  # noqa: E402
from searchkit.data import load_table, parse_kv, first_number  # noqa: E402,F401
from searchkit.evaluate import candidate_recall, evaluate, load_qrels, validate_run  # noqa: E402
from searchkit.fusion import rrf  # noqa: E402
from searchkit.lexical import MultiFieldBM25  # noqa: E402
from searchkit.llm import LLM  # noqa: E402
from searchkit.log import log_experiment  # noqa: E402
from searchkit.utils import topk  # noqa: E402

# ============================================================ ADAPT 1: files & columns
DATA = "data"
DOCS = os.path.join(DATA, "products.csv.gz")          # the corpus
QUERIES = os.path.join(DATA, "queries_{split}.csv")    # query_id, query
QRELS_DEV = os.path.join(DATA, "qrels_dev.csv")        # query_id, doc_id, relevance (if dev labels exist)
ID_COL, QID_COL, QTEXT_COL = "product_id", "query_id", "query"
K_RETURN = 10

# ============================================================ ADAPT 2: text fields + weights for BM25
def text_fields(d):
    return {
        "name": d["product_name"].fillna(""),
        # "type": d["product_class"].fillna(""),
        # "cat": d["category_hierarchy"].fillna("").str.replace("/", " "),
        # "desc": d["product_description"].fillna("").str.slice(0, 600),
    }


DEFAULT_FIELDS = "name=1"   # e.g. "name=1,type=0.6,cat=0.3,desc=0.1"


def dense_text(f):
    """Short structured text to embed (title | type | category), not long descriptions."""
    return f["name"]


# ============================================================ ADAPT 3: filterable attributes
ATTRS = [
    # C.Attr("color", "cat", "Main color.", values=[...], synonyms={"grey": "gray"}),
    # C.Attr("rating", "num", "Average rating 1-5.", keywords=["star", "stars", "rated"], default_dir="min"),
    # C.Attr("years", "num", "Years of experience.", keywords=["years", "yrs", "yoe"], default_dir="min"),
    # C.Attr("remote", "flag", "Open to remote.", phrases=[r"\bremote\b"]),
]


def build_matcher(d):
    """Per-doc values for each attr in ATTRS. Lists of values per doc for variants; None = missing."""
    return C.Matcher(len(d), cat={}, num={}, flag={})


def card(d, i):
    """One-line description of doc i for the LLM reranker (name + the attributes criteria talk about)."""
    return str(d.iloc[i][list(text_fields(d))[0]])


# ============================================================ pipeline (usually no edits below)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--name", default="run")
    ap.add_argument("--note", default="")
    ap.add_argument("--fields", default=DEFAULT_FIELDS)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--dense-weight", type=float, default=1.0)
    ap.add_argument("--criteria", default="none", choices=["none", "regex", "llm"])
    ap.add_argument("--include-mode", default="cued", choices=["cued", "any"])
    ap.add_argument("--rerank", default="none", choices=["none", "ce", "llm"])
    ap.add_argument("--rerank-top", type=int, default=30)
    ap.add_argument("--k-retrieve", type=int, default=500)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    d = load_table(DOCS)
    q = load_table(QUERIES.format(split=a.split))
    qids, qtexts = q[QID_COL].astype(str).tolist(), q[QTEXT_COL].astype(str).tolist()
    ids = d[ID_COL].to_numpy()
    f = text_fields(d)
    weights = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.fields.split(",")}
    bm = MultiFieldBM25({k: f[k].tolist() for k in weights}, weights)

    llm = LLM() if "llm" in (a.criteria, a.rerank) else None
    if llm is not None and not llm.available:
        print("!! LLM not configured -> regex criteria / no LLM rerank")
    if a.criteria == "none" or not ATTRS:
        crits = [C.Criteria(raw=t, text=t) for t in qtexts]
    else:
        crits = C.Parser(ATTRS, llm=llm if a.criteria == "llm" else None,
                         include_mode=a.include_mode).parse_many(qtexts)
    os.makedirs("runs", exist_ok=True)
    C.save_parsed(f"runs/parsed_{a.split}.json", qids, crits)
    groups = {qid: c.shape() for qid, c in zip(qids, crits)}
    json.dump(groups, open(f"runs/groups_{a.split}.json", "w"))
    matcher = build_matcher(d) if a.criteria != "none" and ATTRS else None

    dense_scores = None
    if a.dense:
        from searchkit.dense import DenseIndex
        dense_scores = DenseIndex(dense_text(f).tolist()).scores_batch([c.text for c in crits])

    cands, heads = {}, []
    for j, (qid, c) in enumerate(zip(qids, crits)):
        lists = [bm.topk(c.text, a.k_retrieve)]
        if dense_scores is not None:
            lists.append(topk(dense_scores[j], a.k_retrieve))
        fused = rrf(lists, [1.0, a.dense_weight][:len(lists)], top=a.k_retrieve) if len(lists) > 1 else lists[0]
        cands[qid] = [ids[i].item() if hasattr(ids[i], "item") else ids[i] for i in fused]
        if matcher is not None:
            fused, _ = C.filter_with_fallback(fused, c, matcher, k=K_RETURN)
        heads.append(fused)

    if a.rerank == "ce":
        from searchkit.rerank import CrossEncoderReranker
        ce = CrossEncoderReranker()
        txt = dense_text(f).tolist()
        heads = [ce.rerank(c.raw, h, txt, top=a.rerank_top) for c, h in zip(crits, heads)]
        if matcher is not None:
            heads = [C.filter_with_fallback(h, c, matcher)[0] for h, c in zip(heads, crits)]
    elif a.rerank == "llm" and llm is not None and llm.available:
        from searchkit.rerank import LLMReranker
        heads = LLMReranker(llm, lambda i: card(d, i), top=a.rerank_top).rerank_many([c.raw for c in crits], heads)
        if matcher is not None:
            heads = [C.filter_with_fallback(h, c, matcher)[0] for h, c in zip(heads, crits)]

    to_id = lambda i: ids[i].item() if hasattr(ids[i], "item") else ids[i]  # noqa: E731
    run = {qid: [to_id(i) for i in h[:K_RETURN]] for qid, h in zip(qids, heads)}
    json.dump(run, open(f"runs/{a.split}.json", "w"))
    for issue in validate_run(run, qids, K_RETURN):
        print("WARNING:", issue)
    print(f"wrote runs/{a.split}.json in {time.time() - t0:.0f}s" + (f"  llm={llm.stats()}" if llm else ""))

    if a.split == "dev" and os.path.exists(QRELS_DEV):
        qrels = load_qrels(QRELS_DEV)
        rep = evaluate(run, qrels, K_RETURN, groups)
        rec = candidate_recall(cands, qrels, ks=(100, a.k_retrieve))
        print(rep, "\ncandidate recall:", rec)
        log_experiment(a.name, {**rep.summary(), **rec}, vars(a), note=a.note, split="dev")
    if a.submit:
        from searchkit.submit import submit
        res = submit(run, os.environ.get("SCORE_URL", "http://localhost:8765/score"), a.name, a.split,
                     K_RETURN, qids)
        print(json.dumps(res, indent=1))
        if isinstance(res, dict) and "ndcg@10" in res:
            log_experiment(a.name, {"ndcg@10": res["ndcg@10"]}, vars(a), note=a.note, split=a.split)


if __name__ == "__main__":
    main()

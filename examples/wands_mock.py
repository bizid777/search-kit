"""Complete pipeline on the WANDS search mock, built from searchkit. Use it as the worked example /
template: on the day, copy pipeline_template.py and fill the ADAPT blocks the same way.

    python examples/wands_mock.py --data ../search-mock/data --split dev --name bm25-multi
    python examples/wands_mock.py --data ../search-mock/data --split dev --dense --criteria regex --name hybrid+regex
    python examples/wands_mock.py --data ../search-mock/data --split dev --dense --criteria llm --rerank llm --name full
    python examples/wands_mock.py --data ../search-mock/data --split test --dense --criteria regex --submit
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from searchkit import criteria as C  # noqa: E402
from searchkit.data import parse_kv, first_number, load_table  # noqa: E402
from searchkit.dense import DenseIndex  # noqa: E402
from searchkit.evaluate import candidate_recall, evaluate, load_qrels, validate_run  # noqa: E402
from searchkit.fusion import rrf  # noqa: E402
from searchkit.lexical import MultiFieldBM25  # noqa: E402
from searchkit.llm import LLM  # noqa: E402
from searchkit.log import log_experiment  # noqa: E402

# ============================================================================ ADAPT: attributes
COLORS = ["white", "black", "gray", "brown", "blue", "beige", "green", "red", "pink", "yellow", "gold",
          "silver", "navy", "orange", "purple", "teal", "ivory", "cream", "multi"]
STYLE_CANON = {"country / farmhouse": "farmhouse", "bohemian / global": "boho"}
STYLES = ["modern", "traditional", "glam", "farmhouse", "industrial", "coastal", "rustic", "boho",
          "mid-century modern", "scandinavian", "contemporary"]
ATTRS = [
    C.Attr("color", "cat", "Main product color.", values=COLORS, synonyms={"grey": "gray"}),
    C.Attr("style", "cat", "Design style.", values=STYLES, synonyms={"mid century": "mid-century modern",
                                                                      "country": "farmhouse", "bohemian": "boho"}),
    C.Attr("rating", "num", "Average customer rating, 1-5 stars.", keywords=["star", "stars", "rated", "rating", "★"],
           default_dir="min"),
    C.Attr("reviews", "num", "Number of customer reviews.", keywords=["reviews", "review", "reviewed"], default_dir="min"),
    C.Attr("width", "num", "Overall width in inches.", keywords=["wide", "wider", "width"],
           units=["inches", "inch", "in", '"'], default_dir="max"),
    C.Attr("made_in_usa", "flag", "Manufactured in the United States.",
           phrases=[r"made in (the )?(usa|us|united states)", r"american[- ]made", r"manufactured in the (usa|united states)"]),
    C.Attr("no_assembly", "flag", "Arrives fully assembled, no assembly needed.",
           phrases=[r"(comes )?fully assembled", r"no assembly( required| needed)?", r"(don't|do not) have to (put|assemble)( it)?( together)?"]),
]


def build_matcher(p):
    feats = [parse_kv(s) for s in p["product_features"]]
    color = [f.get("color") for f in feats]
    style = []
    for f in feats:
        v = f.get("dsprimaryproductstyle", []) + f.get("dssecondaryproductstyle", [])
        style.append([STYLE_CANON.get(x, x) for x in v] or None)
    width = []
    for f in feats:
        ws = [first_number(x) for x in f.get("overallwidth-sidetoside", [])]
        width.append([w for w in ws if w is not None] or None)
    usa = []
    for f in feats:
        co = f.get("countryoforigin", []) + f.get("countryoforigin-additionaldetails", [])
        usa.append(None if not co else any("united states" in x or "usa" in x for x in co))
    noasm = []
    for f in feats:
        a, lv = f.get("adultassemblyrequired", []), f.get("levelofassembly", [])
        noasm.append(True if ("no" in a or "none" in lv) else (False if (a or lv) else None))
    return C.Matcher(len(p), cat={"color": color, "style": style},
                     num={"rating": p["average_rating"].tolist(), "reviews": p["review_count"].tolist(), "width": width},
                     flag={"made_in_usa": usa, "no_assembly": noasm})


def card(p, i, feats_cache={}):
    r = p.iloc[i]
    f = feats_cache.get(i) or parse_kv(r["product_features"])
    feats_cache[i] = f
    bits = [r["product_name"], r["product_class"] if isinstance(r["product_class"], str) else ""]
    for k in ("color", "dsprimaryproductstyle", "overallwidth-sidetoside"):
        if f.get(k):
            bits.append(f"{k.replace('dsprimaryproduct', '')}: {', '.join(f[k][:3])}")
    if r["average_rating"] == r["average_rating"]:
        bits.append(f"rating {r['average_rating']:.1f} ({int(r['review_count'] or 0)} reviews)")
    return " | ".join(str(b) for b in bits if b)


# ============================================================================ pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../search-mock/data")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--fields", default="name=1,class=0.6,cat=0.3,desc=0.1")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--dense-weight", type=float, default=1.0)
    ap.add_argument("--criteria", default="regex", choices=["none", "regex", "llm"])
    ap.add_argument("--include-mode", default="cued", choices=["cued", "any"])
    ap.add_argument("--rerank", default="none", choices=["none", "ce", "llm"])
    ap.add_argument("--rerank-top", type=int, default=30)
    ap.add_argument("--k-retrieve", type=int, default=500)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    t_start = time.time()

    p = load_table(os.path.join(a.data, "products.csv.gz"))
    q = load_table(os.path.join(a.data, f"queries_{a.split}.csv"))
    qids, qtexts = q["query_id"].astype(str).tolist(), q["query"].tolist()
    ids = p["product_id"].to_numpy()

    # ---- stage 1a: lexical
    fields = {"name": p["product_name"].fillna(""), "class": p["product_class"].fillna(""),
              "cat": p["category_hierarchy"].fillna("").str.replace("/", " "),
              "desc": p["product_description"].fillna("").str.slice(0, 600)}
    weights = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.fields.split(",")}
    bm = MultiFieldBM25({f: fields[f].tolist() for f in weights}, weights)

    # ---- criteria
    llm = LLM() if (a.criteria == "llm" or a.rerank == "llm") else None
    if llm is not None and not llm.available:
        print("!! LLM not configured (LLM_PROVIDER / key); falling back to regex / no rerank")
    parser = C.Parser(ATTRS, llm=llm if a.criteria == "llm" else None, include_mode=a.include_mode)
    if a.criteria == "none":
        crits = [C.Criteria(raw=t, text=t) for t in qtexts]
    else:
        crits = parser.parse_many(qtexts)
    os.makedirs("runs", exist_ok=True)
    C.save_parsed(f"runs/parsed_{a.split}.json", qids, crits)
    groups = {qid: c.shape() for qid, c in zip(qids, crits)}
    json.dump(groups, open(f"runs/groups_{a.split}.json", "w"))
    matcher = build_matcher(p) if a.criteria != "none" else None

    # ---- stage 1b: dense (batch-encode all queries)
    dense_scores = None
    if a.dense:
        texts = (fields["name"] + " | " + fields["class"] + " | " + fields["cat"]).tolist()
        dn = DenseIndex(texts)
        dense_scores = dn.scores_batch([c.text for c in crits])

    # ---- per query: retrieve -> fuse -> filter -> (rerank later)
    cands, heads = {}, []
    for j, (qid, c) in enumerate(zip(qids, crits)):
        lists = [bm.topk(c.text, a.k_retrieve)]
        if dense_scores is not None:
            from searchkit.utils import topk
            lists.append(topk(dense_scores[j], a.k_retrieve))
        fused = rrf(lists, weights=[1.0] + [a.dense_weight] * (len(lists) - 1), top=a.k_retrieve) \
            if len(lists) > 1 else lists[0]
        cands[qid] = [int(ids[i]) for i in fused]
        if matcher is not None:
            fused, _ = C.filter_with_fallback(fused, c, matcher, k=10)
        heads.append(fused)

    # ---- stage 2: rerank
    if a.rerank == "ce":
        from searchkit.rerank import CrossEncoderReranker
        ce = CrossEncoderReranker()
        doc_txt = (fields["name"] + " | " + fields["class"]).tolist()
        heads = [ce.rerank(c.raw, h, doc_txt, top=a.rerank_top) for c, h in zip(crits, heads)]
    elif a.rerank == "llm" and llm is not None and llm.available:
        from searchkit.rerank import LLMReranker
        lr = LLMReranker(llm, card_fn=lambda i: card(p, i), top=a.rerank_top)
        heads = lr.rerank_many([c.raw for c in crits], heads)
        if matcher is not None:  # keep criteria-satisfying items first after the LLM's reorder
            heads = [C.filter_with_fallback(h, c, matcher)[0] for h, c in zip(heads, crits)]

    run = {qid: [int(ids[i]) for i in h[:10]] for qid, h in zip(qids, heads)}
    out = f"runs/{a.split}.json"
    json.dump(run, open(out, "w"))
    issues = validate_run(run, qids)
    for i in issues:
        print("WARNING:", i)
    print(f"wrote {out}  ({time.time() - t_start:.0f}s)" + (f"  llm={llm.stats()}" if llm else ""))
    shapes = pd.Series(groups).value_counts().to_dict()
    print("parsed query shapes:", shapes)

    cfg = vars(a).copy()
    if a.split == "dev":
        qrels = load_qrels(os.path.join(a.data, "qrels_dev.csv"))
        rep = evaluate(run, qrels, 10, groups)
        print(rep)
        rec = candidate_recall(cands, qrels, ks=(100, 500))
        print("candidate recall (before filter/rerank):", rec)
        log_experiment(a.name or "run", {**rep.summary(), **rec}, cfg, note=a.note, split="dev")
    if a.submit:
        from searchkit.submit import submit
        res = submit(run, os.environ.get("SCORE_URL", "http://localhost:8765/score"), a.name or "run",
                     a.split, query_ids=qids)
        print(json.dumps(res, indent=1))
        if "ndcg@10" in res:
            flat = {"ndcg@10": res["ndcg@10"], **{k: v["ndcg@10"] for k, v in res.get("by_query_type", {}).items()}}
            log_experiment(a.name or "run", flat, cfg, note=a.note, split=a.split)


if __name__ == "__main__":
    main()

"""Run: python -m pytest -q tests/"""
import json
import os
import sys
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["SEARCHKIT_CACHE"] = os.path.join(_tmp, "cache")
os.environ["LLM_PROVIDER"] = "none"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from searchkit import criteria as C  # noqa: E402
from searchkit.evaluate import compare, evaluate, ndcg_at_k, paired_bootstrap, validate_run  # noqa: E402
from searchkit.fusion import rrf, weighted_sum  # noqa: E402
from searchkit.lexical import BM25, MultiFieldBM25, light_stem  # noqa: E402
from searchkit.llm import LLM, extract_json  # noqa: E402
from searchkit.rerank import LLMReranker  # noqa: E402
from searchkit.utils import topk  # noqa: E402

ATTRS = [
    C.Attr("color", "cat", values=["white", "black", "brown", "navy", "gray"], synonyms={"grey": "gray"}),
    C.Attr("style", "cat", values=["modern", "farmhouse", "coastal", "traditional", "mid-century modern"]),
    C.Attr("rating", "num", keywords=["star", "stars", "rated", "★"]),
    C.Attr("reviews", "num", keywords=["reviews", "reviewed"]),
    C.Attr("width", "num", keywords=["wide", "wider", "width"], units=["inches", "in", '"'], default_dir="max"),
    C.Attr("usa", "flag", phrases=[r"made in the usa", r"american[- ]made"]),
]


# ------------------------------------------------------------------ metrics
def test_ndcg_basic():
    rels = {1: 2, 2: 2, 3: 1}
    assert ndcg_at_k([1, 2, 3], rels) == pytest.approx(1.0)
    assert ndcg_at_k([9, 8, 7], rels) == 0.0
    # the worked example from the prep chat (k=3): exact, irrelevant, partial vs 3 exacts
    rels2 = {"e1": 2, "e2": 2, "e3": 2, "p": 1}
    assert ndcg_at_k(["e1", "x", "p"], rels2, k=3) == pytest.approx(3.5 / (3 + 3 / np.log2(3) + 1.5), abs=1e-6)


def test_ndcg_duplicates_no_double_credit():
    assert ndcg_at_k([1, 1], {1: 2, 2: 2}, k=2) < ndcg_at_k([1, 2], {1: 2, 2: 2}, k=2)


def test_evaluate_groups_and_missing():
    qrels = {"a": {1: 2}, "b": {2: 2}}
    rep = evaluate({"a": [1]}, qrels, groups={"a": "plain", "b": "numeric"})
    assert rep.mean == pytest.approx(0.5)
    assert rep.by_group["numeric"][0] == 0.0


def test_bootstrap_and_compare():
    a, b = np.zeros(50), np.ones(50) * 0.1
    m, lo, hi, p = paired_bootstrap(a, b)
    assert m == pytest.approx(0.1) and lo > 0 and p == 0.0
    qrels = {"a": {1: 2}, "b": {2: 2}}
    txt = compare({"a": [9], "b": [2]}, {"a": [1], "b": [2]}, qrels)
    assert "wins=1" in txt


def test_validate_run():
    issues = validate_run({"a": [1, 1, 2]}, ["a", "b"], k=10)
    assert any("missing" in i for i in issues) and any("< 10" in i for i in issues) and any("duplicate" in i for i in issues)


# ------------------------------------------------------------------ retrieval
def test_topk_and_stem():
    assert list(topk([0.1, 5, 3], 2)) == [1, 2]
    assert light_stem("chairs") == "chair" and light_stem("benches") == "bench" and light_stem("glass") == "glass"


def test_bm25_ranks_match_first():
    docs = ["red velvet chair", "blue sofa", "chair chair chair wooden", "lamp"]
    bm = BM25(docs)
    top = bm.topk("velvet chair", 2)
    assert top[0] == 0
    mf = MultiFieldBM25({"n": docs, "c": ["chair", "sofa", "chair", "lamp"]}, {"n": 1, "c": 0.5})
    assert mf.topk("sofa", 1)[0] == 1


def test_rrf_agreement_wins():
    A, B, Cc, D, E, F = range(6)
    fused = rrf([[A, B, Cc, D], [Cc, E, A, F]])
    assert set(fused[:2]) == {A, Cc}
    s = weighted_sum([np.array([0, 10.0]), np.array([1.0, 0])], [0.5, 0.5])
    assert s[0] == pytest.approx(0.5) and s[1] == pytest.approx(0.5)


# ------------------------------------------------------------------ criteria
@pytest.mark.parametrize("q,text,check", [
    ("2 seater sofa with 50+ reviews", "2 seater sofa", lambda c: c.min == {"reviews": 50}),
    ("papasan chair, 4.7★ and up that isn't coastal style", "papasan chair",
     lambda c: c.min == {"rating": 4.7} and c.exclude == {"style": ["coastal"]}),
    ("owl that isn't farmhouse style (avoid brown)", "owl",
     lambda c: c.exclude == {"style": ["farmhouse"], "color": ["brown"]}),
    ('cushions no wider than 21" made in the usa', "cushions", lambda c: c.max == {"width": 21} and c.flags == ["usa"]),
    ("narrow bookcase (max 30 in wide)", "narrow bookcase", lambda c: c.max == {"width": 30}),
    ("accent chair in navy", "accent chair", lambda c: c.include == {"color": ["navy"]}),
    ("rug in any color except grey", "rug", lambda c: c.exclude == {"color": ["gray"]}),
    ("bench no more than 40 inches wide", "bench", lambda c: c.max == {"width": 40}),
    ("rug no less than 4.5 stars", "rug", lambda c: c.min == {"rating": 4.5}),
    ("7 draw white dresser", "7 draw white dresser", lambda c: c.is_empty()),
    ("sofa with no arms", "sofa with no arms", lambda c: c.is_empty()),
])
def test_regex_parser(q, text, check):
    c = C.RegexParser(ATTRS).parse(q)
    assert c.text == text, c
    assert check(c), c


def test_matcher_policies_and_fallback():
    m = C.Matcher(4, cat={"color": [["navy blue"], ["black"], None, ["white"]]},
                  num={"rating": [4.8, None, 4.9, 3.0], "width": [[20, 40], [50], None, [10]]},
                  flag={"usa": [True, None, False, True]})
    inc = C.Criteria(raw="", text="", include={"color": ["blue"]})
    exc = C.Criteria(raw="", text="", exclude={"color": ["black"]})
    assert list(m.mask(range(4), inc)) == [True, False, False, False]        # substring, missing fails
    assert list(m.mask(range(4), exc)) == [True, False, True, True]          # missing passes
    assert list(m.mask(range(4), C.Criteria(raw="", text="", max={"width": 30}))) == [True, False, False, True]
    assert list(m.mask(range(4), C.Criteria(raw="", text="", flags=["usa"]))) == [True, False, False, True]
    ordered, n_ok = C.filter_with_fallback(np.arange(4), inc, m)
    assert n_ok == 1 and list(ordered) == [0, 1, 2, 3]
    m2 = C.Matcher(4, cat={"color": [["navy"], ["black"], None, ["white"]]}, missing={"exclude": False})
    assert list(m2.mask(range(4), exc)) == [True, False, False, True]


# ------------------------------------------------------------------ llm (mock provider)
def test_extract_json():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    assert extract_json("nope") is None


def test_llm_cache_and_map():
    calls = []

    def fake(system, prompt):
        calls.append(prompt)
        return json.dumps({"echo": prompt[-5:]})

    llm = LLM(provider="mock", mock_fn=fake)
    assert llm.json("hello") == {"echo": "hello"}
    assert llm.json("hello") == {"echo": "hello"}
    assert len(calls) == 1 and llm.stats()["cache_hits"] == 1
    out = llm.map(lambda s: llm.json(s), ["aaaaa", "bbbbb", "ccccc"], progress=False)
    assert [o["echo"] for o in out] == ["aaaaa", "bbbbb", "ccccc"]


def test_llm_parser_validates_and_falls_back():
    def fake(system, prompt):
        if "broken" in prompt:
            return "not json"
        return json.dumps({"text": "accent chair", "include": {"color": ["Grey"], "bogus": ["x"]},
                           "exclude": {"style": ["mid century"]}, "min": {"rating": "4.5"}, "max": {},
                           "flags": ["usa", "nope"]})

    llm = LLM(provider="mock", mock_fn=fake, cache=False)
    p = C.Parser(ATTRS, llm=llm)
    c = p.parse("grey accent chair, not mid century, 4.5 stars, made in the usa")
    assert c.source == "llm" and c.include == {"color": ["gray"]} and c.min == {"rating": 4.5}
    assert c.exclude == {"style": ["mid-century modern"]} and c.flags == ["usa"]
    c2 = p.parse("broken query in navy")
    assert c2.source == "regex" and c2.include == {"color": ["navy"]}


def test_parser_without_llm_uses_regex():
    p = C.Parser(ATTRS, llm=LLM(provider="none"))
    assert p.parse_many(["chair in navy"])[0].source == "regex"


def test_llm_reranker_mock():
    def fake(system, prompt):
        return json.dumps({"grades": {"0": 0, "1": 3, "2": 2}})

    lr = LLMReranker(LLM(provider="mock", mock_fn=fake, cache=False), card_fn=lambda i: f"doc {i}", top=3)
    out = lr.rerank("q", np.array([10, 11, 12, 13]))
    assert list(out) == [11, 12, 10, 13]


def test_real_provider_unreachable_returns_none():
    os.environ["ANTHROPIC_API_KEY"] = "sk-test-not-real"
    llm = LLM(provider="anthropic", model="claude-haiku-5-5", max_retries=0, timeout=5, cache=False)
    assert llm.available
    assert llm.complete("hi") is None          # network/auth failure -> None, no exception
    del os.environ["ANTHROPIC_API_KEY"]

"""Pull structured criteria out of free-text queries, then enforce them on candidates.

1. Describe the filterable attributes once:

    ATTRS = [
        Attr("color", "cat", values=["white", "black", "gray", ...], synonyms={"grey": "gray"}),
        Attr("rating", "num", keywords=["star", "stars", "rated", "rating", "★"], default_dir="min"),
        Attr("width", "num", keywords=["wide", "width"], units=["inches", "inch", "in", '"'], default_dir="max"),
        Attr("made_in_usa", "flag", phrases=[r"made in (the )?usa", r"american[- ]made"]),
    ]

2. Parse (LLM if configured, regex fallback per query):

    parser = Parser(ATTRS, llm=LLM())
    crits = parser.parse_many(queries)            # list[Criteria]
    crits[0].text, crits[0].exclude, crits[0].shape()

3. Enforce with a Matcher built from per-doc attribute values:

    m = Matcher(n_docs, cat={"color": [["white"], ["black","gray"], None, ...]},
                num={"rating": [4.5, None, ...]}, flag={"made_in_usa": [True, None, ...]})
    ordered, n_ok = filter_with_fallback(cand_idx, crit, m, k=10)

Missing-value policy (configurable, check it against dev labels!):
    include -> fail, exclude -> pass, numeric -> fail, flag -> fail
"""
import json
import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np


# =============================================================================== schema
@dataclass
class Attr:
    name: str
    kind: str                                  # "cat" | "num" | "flag"
    description: str = ""
    values: list = field(default_factory=list)  # cat: canonical vocabulary (lowercase)
    synonyms: dict = field(default_factory=dict)  # cat: surface form -> canonical
    keywords: list = field(default_factory=list)  # num: words that identify this attribute near a number
    units: list = field(default_factory=list)     # num: unit words stripped with the number
    default_dir: str = "min"                    # num: direction when no comparator is found
    phrases: list = field(default_factory=list)   # flag: regexes that switch it on


@dataclass
class Criteria:
    raw: str
    text: str
    include: dict = field(default_factory=dict)   # attr -> [values]  (any matches)
    exclude: dict = field(default_factory=dict)   # attr -> [values]  (none may match)
    min: dict = field(default_factory=dict)       # attr -> number
    max: dict = field(default_factory=dict)       # attr -> number
    flags: list = field(default_factory=list)     # flag attrs that must be true
    source: str = "none"

    def n_constraints(self):
        return (sum(len(v) > 0 for v in self.include.values()) + len(self.flags)
                + sum(len(v) > 0 for v in self.exclude.values()) + len(self.min) + len(self.max))

    def is_empty(self):
        return self.n_constraints() == 0

    def shape(self):
        """plain | attribute | negation | numeric | multi  (handy for per-type eval)."""
        n = self.n_constraints()
        if n == 0:
            return "plain"
        if n > 1:
            return "multi"
        if self.exclude:
            return "negation"
        if self.min or self.max:
            return "numeric"
        return "attribute"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


# =============================================================================== regex parser
_MIN = r"(no less than|no fewer than|not less than|at least|or more|or higher|and up|and above|\+|minimum|min\.?|over|above|more than|from)"
_MAX = r"(under|below|less than|at most|no more than|no (?:wider|taller|longer|deeper|bigger) than|maximum|max\.?|" \
       r"or less|up to|fits in|fit in|within|narrow|smaller than|tops)"
_NEG = r"(anything but|but not|not|no|without|except|avoid|nothing|isn'?t|aren'?t|exclude|excluding|non-)"
_FILLER_AFTER = r"(?:\s+(?:ones?|style|styled|color|colou?red|look|finish|please|\)))*"
_INCLUDE_CUES = [
    r"\bin {v}\b",
    r"\b{v} only\b",
    r"\bmust be {v}\b",
    r"\bwith an? {v} (?:look|style|finish|vibe|feel)\b",
    r"\b{v} style\b",
    r"\b{v}[- ]colou?red\b",
    r"\bonly {v}\b",
]
_STRIP = [r"\bhighly rated\b", r"\bwell[- ]reviewed\b", r"\bpopular\b", r"\bthat lots of people( have)?( reviewed)?\b", r"\blots of people\b",
          r"\bin any colou?r\b", r"\bthat\b(?=\s*$)", r"\bwith\b(?=\s*$)", r"\bstars?\b", r"\baverage\b",
          r"\bof width\b", r"\bstyle\b(?=\s*$)"]


def _clean(s):
    s = re.sub(r"[()\[\]★]", " ", s)
    s = re.sub(r"\s*(--|—|–| - )\s*", " ", s)
    s = re.sub(r"\s*[,;]\s*", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;-.")
    return s


class RegexParser:
    """Rule-based parser. Fast, free, deterministic; misses phrasings it hasn't seen.

    include_mode: "cued" -> include a value only with a cue ("in black", "black only", "with a modern look")
                  "any"  -> any known value anywhere in the query becomes an include (riskier; test on dev)
    extra_strip:  more regexes to delete from the cleaned text
    """

    def __init__(self, attrs, include_mode="cued", extra_strip=(), include_cues=(), neg_words=()):
        """include_cues: extra patterns with {v} for the value, e.g. r"\\bfrom {v}\\b", r"\\b{v}-speaking\\b"
        neg_words: extra negation words/phrases, e.g. ["outside", "other than"]"""
        self.attrs = attrs
        self.include_mode = include_mode
        self.strip = list(_STRIP) + list(extra_strip)
        self.include_cues = list(include_cues) + list(_INCLUDE_CUES)  # specific cues win
        self.neg = _NEG if not neg_words else "(" + "|".join(re.escape(w) for w in neg_words) + "|" + _NEG[1:]
        self.surface = {}  # surface -> (attr, canonical)
        for a in attrs:
            if a.kind != "cat":
                continue
            for v in a.values:
                self.surface.setdefault(v.lower(), (a.name, v.lower()))
            for s, c in a.synonyms.items():
                self.surface.setdefault(s.lower(), (a.name, c.lower()))
        alts = sorted(self.surface, key=len, reverse=True)
        self.val_re = "(" + "|".join(re.escape(x) for x in alts) + ")" if alts else None

    def parse(self, query):
        raw = str(query)
        s = " " + raw.lower() + " "
        c = Criteria(raw=raw, text="", source="regex")
        kill = []  # spans to delete

        # flags
        for a in self.attrs:
            if a.kind == "flag":
                for ph in a.phrases:
                    m = re.search(ph, s)
                    if m:
                        c.flags.append(a.name)
                        kill.append(m.span())
                        break

        # numeric: pair each number with the closest keyword of a numeric attr (gap in chars, no comma between);
        # greedy by distance so every number and every attribute is used at most once.
        nums = list(re.finditer(r"(\d+(?:\.\d+)?)\s*(\+)?", s))
        pairs = []
        for a in self.attrs:
            if a.kind != "num":
                continue
            for kw in a.keywords:
                for km in re.finditer(r"(?<![a-z])" + re.escape(kw.lower()) + r"(?![a-z])", s):
                    for nm in nums:
                        lo_, hi_ = min(nm.end(), km.end()), max(nm.start(), km.start())
                        gap = max(0, hi_ - lo_)
                        if gap <= 30 and not re.search(r"[,;]", s[min(nm.start(), km.start()):max(nm.end(), km.end())]):
                            pairs.append((gap, a, km, nm))
        used_n, used_a = set(), set()
        for gap, a, km, nm in sorted(pairs, key=lambda p: p[0]):
            if nm.start() in used_n or a.name in used_a:
                continue
            used_n.add(nm.start()); used_a.add(a.name)
            val = float(nm.group(1))
            lo, hi = min(nm.start(), km.start()), max(nm.end(), km.end())
            pre_s = max(0, lo - 25)
            pre = s[pre_s:lo]
            cut = max(pre.rfind(","), pre.rfind(";"), pre.rfind("("))
            if cut >= 0:
                pre_s, pre = pre_s + cut + 1, pre[cut + 1:]
            post = s[hi:hi + 15]
            cut = min([i for i in (post.find(","), post.find(";"), post.find(")")) if i >= 0], default=len(post))
            post = post[:cut]
            pre_mn, pre_mx = list(re.finditer(_MIN, pre)), list(re.finditer(_MAX, pre))
            post_mn, post_mx = list(re.finditer(_MIN, post)), list(re.finditer(_MAX, post))
            # "no more than" contains "more than": drop comparator matches nested inside a longer one
            inside = lambda m, others: any(o.start() <= m.start() and m.end() <= o.end() and o.span() != m.span()  # noqa: E731
                                           for o in others)
            pre_mn = [m for m in pre_mn if not inside(m, pre_mx)]
            pre_mx = [m for m in pre_mx if not inside(m, pre_mn)]
            post_mn = [m for m in post_mn if not inside(m, post_mx)]
            post_mx = [m for m in post_mx if not inside(m, post_mn)]
            if nm.group(2) or (post_mn and not post_mx):
                direction = "min"
            elif post_mx and not post_mn:
                direction = "max"
            elif pre_mn or pre_mx:
                last = max(pre_mn + pre_mx, key=lambda m: m.start())
                direction = "min" if last in pre_mn else "max"
            else:
                direction = a.default_dir
            (c.min if direction == "min" else c.max)[a.name] = val
            start, end = lo, hi
            if pre_mn or pre_mx:
                start = pre_s + min(m.start() for m in pre_mn + pre_mx)
            if post_mn or post_mx:
                end = hi + max(m.end() for m in post_mn + post_mx)
            for u in a.units:
                um = re.match(r"\s*" + re.escape(u.lower()) + r"(?![a-z])", s[end:])
                if um:
                    end += um.end()
            # swallow other keywords of the same attribute right next to the span ("rated 4.5 stars")
            for kw in a.keywords:
                for km2 in re.finditer(r"(?<![a-z])" + re.escape(kw.lower()) + r"(?![a-z])", s):
                    if 0 <= start - km2.end() <= 12 and not re.search(r"[,;(]", s[km2.end():start]):
                        start = km2.start()
                    if 0 <= km2.start() - end <= 12 and not re.search(r"[,;)]", s[end:km2.start()]):
                        end = km2.end()
            kill.append((start, end))

        # negations
        if self.val_re:
            for m in re.finditer(r"(?<![a-z])" + self.neg + r"(?:\s+|(?<=-))((?:[a-z'-]+\s+){0,3}?)" + self.val_re + r"\b" + _FILLER_AFTER, s):
                surf = m.group(3)
                attr, canon = self.surface[surf]
                c.exclude.setdefault(attr, [])
                if canon not in c.exclude[attr]:
                    c.exclude[attr].append(canon)
                kill.append(m.span())

        # includes
        excluded = {v for vs in c.exclude.values() for v in vs}
        if self.val_re:
            masked = list(s)
            for a_, b_ in kill:
                masked[a_:b_] = " " * (b_ - a_)
            ms = "".join(masked)
            for surf, (attr, canon) in self.surface.items():
                if canon in excluded:
                    continue
                pats = [p.format(v=re.escape(surf)) for p in self.include_cues]
                hit = None
                for p in pats:
                    hit = re.search(p, ms)
                    if hit:
                        break
                if hit is None and self.include_mode == "any":
                    hit = re.search(r"\b" + re.escape(surf) + r"\b", ms)
                if hit:
                    c.include.setdefault(attr, [])
                    if canon not in c.include[attr]:
                        c.include[attr].append(canon)
                    # remove cue words but keep the value word in the text only for "any" mode
                    if self.include_mode == "cued":
                        kill.append(hit.span())

        # build cleaned text
        chars = list(s)
        for a_, b_ in kill:
            chars[a_:b_] = "\x00" * (b_ - a_)
        t = re.sub(r"\x00+", "\x00", "".join(chars))
        t = re.sub(r"[()\[\]]", " ", t)
        for _ in range(3):  # drop function words left dangling next to removed criteria
            t = re.sub(r"\b(?:that|which|with|no|and|or|but|a|an|is|are|of|for|in)\s*(?=\x00)", "", t)
            t = re.sub(r"(?<=\x00)\s*(?:that|which|with|and|or|but|a|an|of)\b", "", t)
        t = t.replace("\x00", " ")
        for p in self.strip:
            t = re.sub(p, " ", t)
        t = _clean(t)
        for _ in range(2):
            t = _clean(re.sub(r"\b(?:that|which|with|and|or|but|no|a|an|of)\s*$", "", t))
        c.text = t or _clean(raw.lower())
        return c


# =============================================================================== LLM parser
_SYSTEM = ("You convert e-commerce / search queries into structured filters. Extract ONLY criteria the user "
           "explicitly states. Never invent constraints.")


def _schema_text(attrs, max_values=60):
    lines = []
    for a in attrs:
        if a.kind == "cat":
            vals = ", ".join(a.values[:max_values])
            lines.append(f'- "{a.name}" (categorical) {a.description} Allowed values: [{vals}]')
        elif a.kind == "num":
            lines.append(f'- "{a.name}" (numeric) {a.description}')
        else:
            lines.append(f'- "{a.name}" (boolean flag) {a.description}')
    return "\n".join(lines)


class LLMParser:
    def __init__(self, attrs, llm, examples=None, extra_instructions=""):
        self.attrs, self.llm = attrs, llm
        self.by_name = {a.name: a for a in attrs}
        self.examples = examples or []
        self.extra = extra_instructions

    def prompt(self, query):
        ex = ""
        if self.examples:
            ex = "\nExamples:\n" + "\n".join(f"query: {q}\njson: {json.dumps(j)}" for q, j in self.examples)
        return f"""Attributes you can filter on:
{_schema_text(self.attrs)}

Return JSON with exactly these keys:
{{"text": "<the query with the criteria phrases removed; keep the product/item description>",
  "include": {{"<categorical attr>": ["<value>", ...]}},   // item must match one of these
  "exclude": {{"<categorical attr>": ["<value>", ...]}},   // item must match none of these
  "min": {{"<numeric attr>": <number>}},
  "max": {{"<numeric attr>": <number>}},
  "flags": ["<boolean attr that must be true>"]}}
Use only attribute names listed above and, for categorical attributes, values from their list (closest one).
Words that describe the item but are not a stated constraint stay in "text". Use {{}} / [] when absent.
{self.extra}{ex}

query: {query}
json:"""

    def parse(self, query):
        out = self.llm.json(self.prompt(query), system=_SYSTEM, max_tokens=400)
        return self._validate(query, out) if isinstance(out, dict) else None

    def _norm_val(self, a, v):
        v = str(v).lower().strip()
        if v in a.values:
            return v
        if v in a.synonyms:
            return a.synonyms[v].lower()
        norm = lambda x: re.sub(r"[\s\-_/]+", " ", x.lower()).strip()  # noqa: E731
        nv = norm(v)
        for cand in a.values:
            if norm(cand) == nv:
                return cand
        for cand in sorted(a.values, key=len, reverse=True):
            if nv and (nv in norm(cand) or norm(cand) in nv):
                return cand
        return v

    def _validate(self, query, d):
        c = Criteria(raw=query, text=str(d.get("text") or query).strip().lower(), source="llm")
        for key in ("include", "exclude"):
            for k, vs in (d.get(key) or {}).items():
                a = self.by_name.get(k)
                if a is None or a.kind != "cat":
                    continue
                vs = vs if isinstance(vs, list) else [vs]
                vals = [self._norm_val(a, v) for v in vs if v not in (None, "")]
                if vals:
                    getattr(c, key)[k] = vals
        for key in ("min", "max"):
            for k, v in (d.get(key) or {}).items():
                a = self.by_name.get(k)
                try:
                    if a is not None and a.kind == "num" and v is not None:
                        getattr(c, key)[k] = float(v)
                except (TypeError, ValueError):
                    pass
        flags = d.get("flags") or []
        c.flags = [f for f in (flags if isinstance(flags, list) else [flags])
                   if f in self.by_name and self.by_name[f].kind == "flag"]
        if not c.text:
            c.text = query.lower()
        return c


# =============================================================================== front door
class Parser:
    """LLM parser when available, regex fallback per query (on failure or when no LLM)."""

    def __init__(self, attrs, llm=None, include_mode="cued", examples=None, extra_strip=(), extra_instructions="",
                 include_cues=(), neg_words=()):
        self.regex = RegexParser(attrs, include_mode=include_mode, extra_strip=extra_strip,
                                 include_cues=include_cues, neg_words=neg_words)
        self.llm_parser = LLMParser(attrs, llm, examples, extra_instructions) if (llm is not None and llm.available) else None

    def parse(self, query, use_llm=True):
        if use_llm and self.llm_parser is not None:
            c = self.llm_parser.parse(query)
            if c is not None:
                return c
        return self.regex.parse(query)

    def parse_many(self, queries, use_llm=True):
        queries = list(queries)
        if use_llm and self.llm_parser is not None:
            return self.llm_parser.llm.map(lambda q: self.parse(q, True), queries)
        return [self.regex.parse(q) for q in queries]


def save_parsed(path, qids, crits):
    json.dump({q: c.to_dict() for q, c in zip(qids, crits)}, open(path, "w"), indent=1)


def load_parsed(path):
    return {q: Criteria.from_dict(d) for q, d in json.load(open(path)).items()}


# =============================================================================== enforcement
def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


class Matcher:
    """Per-doc attribute values -> does doc i satisfy Criteria c?

    cat:  {attr: list (len n_docs) of list[str] | str | None}   (variants: any value may match)
    num:  {attr: list of float | list[float] | None}             (variants: min/max over variants)
    flag: {attr: list of bool | None}
    match: "substring" ("navy blue" matches "blue") or "exact"
    """

    DEFAULT_MISSING = {"include": False, "exclude": True, "num": False, "flag": False}

    def __init__(self, n_docs, cat=None, num=None, flag=None, match="substring", missing=None):
        self.n = n_docs
        self.cat = {k: [self._as_list(v) for v in vals] for k, vals in (cat or {}).items()}
        self.num = {k: list(vals) for k, vals in (num or {}).items()}
        self.flag = {k: list(vals) for k, vals in (flag or {}).items()}
        self.match = match
        self.missing = dict(self.DEFAULT_MISSING, **(missing or {}))

    @staticmethod
    def _as_list(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        if isinstance(v, str):
            return [v.lower()]
        return [str(x).lower() for x in v] or None

    def _has(self, dv, wanted):
        if self.match == "exact":
            return any(w == x for w in wanted for x in dv)
        return any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", x) for w in wanted for x in dv)

    def satisfies(self, i, c):
        for attr, vals in c.include.items():
            if attr not in self.cat:
                continue
            dv = self.cat[attr][i]
            if not (self.missing["include"] if dv is None else self._has(dv, vals)):
                return False
        for attr, vals in c.exclude.items():
            if attr not in self.cat:
                continue
            dv = self.cat[attr][i]
            if not (self.missing["exclude"] if dv is None else not self._has(dv, vals)):
                return False
        for attr, v in c.min.items():
            if attr not in self.num:
                continue
            x = self.num[attr][i]
            x = max([y for y in x if not _isnan(y)], default=None) if isinstance(x, (list, tuple)) else x
            if not (self.missing["num"] if _isnan(x) else x >= v):
                return False
        for attr, v in c.max.items():
            if attr not in self.num:
                continue
            x = self.num[attr][i]
            x = min([y for y in x if not _isnan(y)], default=None) if isinstance(x, (list, tuple)) else x
            if not (self.missing["num"] if _isnan(x) else x <= v):
                return False
        for attr in c.flags:
            if attr not in self.flag:
                continue
            x = self.flag[attr][i]
            if not (self.missing["flag"] if x is None or _isnan(x) else bool(x)):
                return False
        return True

    def mask(self, idx, c):
        if c is None or c.is_empty():
            return np.ones(len(idx), dtype=bool)
        return np.array([self.satisfies(int(i), c) for i in idx], dtype=bool)


def filter_with_fallback(cand_idx, crit, matcher, k=10):
    """Candidates that satisfy the criteria first (order kept), then the rest, so you always have >= k.
    Returns (ordered_idx, n_satisfying)."""
    cand_idx = np.asarray(cand_idx)
    m = matcher.mask(cand_idx, crit)
    ordered = np.concatenate([cand_idx[m], cand_idx[~m]])
    return ordered, int(m.sum())


def violation_rate(run_idx, crits, matcher, k=10):
    """Share of returned top-k docs that break the PARSED criteria (sanity check, not the grader)."""
    tot = bad = 0
    for idx, c in zip(run_idx, crits):
        if c is None or c.is_empty():
            continue
        m = matcher.mask(list(idx)[:k], c)
        tot += len(m)
        bad += int((~m).sum())
    return bad / tot if tot else 0.0

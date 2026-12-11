"""searchkit: a small, tested toolkit for retrieval + re-ranking take-homes.

Typical flow:
    data.load_table / data.profile          understand the data
    lexical.MultiFieldBM25                  stage 1a: keyword retrieval
    dense.DenseIndex                        stage 1b: semantic retrieval (cached)
    fusion.rrf                              merge candidate lists
    criteria.parse / criteria.Matcher       pull criteria out of the query, enforce them
    rerank.CrossEncoderReranker / LLMReranker   stage 2
    evaluate.evaluate / evaluate.compare    offline eval on dev
    log.log_experiment                      results.csv + NOTES.md
    submit.submit                           live endpoint
"""
from . import config  # noqa: F401  (loads .env)

__all__ = ["config", "data", "lexical", "dense", "fusion", "llm", "criteria", "rerank",
           "evaluate", "log", "submit", "utils"]

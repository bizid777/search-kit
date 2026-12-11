# Search take-home: working rules

Timed exercise (75 min build, then a 15-min live review). Goal: improve a retrieval + re-ranking
pipeline, measured by a live scoring endpoint. The human must be able to explain every change.

## Toolkit
`searchkit/` is pre-tested (`python -m pytest -q tests/`). Use it instead of writing from scratch:
- `searchkit.data` profile data/queries · `lexical.MultiFieldBM25` · `dense.DenseIndex` (cached)
- `fusion.rrf` · `criteria` (Attr / Parser / Matcher / filter_with_fallback) · `rerank` (cross-encoder, LLM)
- `evaluate` (per-type nDCG, candidate_recall, compare + bootstrap, worst_queries, validate_run)
- `log.log_experiment` (results.csv + NOTES.md) · `submit.submit`
`pipeline_template.py` is the skeleton (fill ADAPT blocks). `examples/wands_mock.py` is a filled example.

## Rules
1. Reproduce the provided baseline score first, then submit it once, before changing anything.
2. One change per experiment. Every dev run goes through `log_experiment` with a short `--note`.
3. Iterate on dev labels; the endpoint is for validation. Never submit without a dev result to compare.
4. Never read, decode or reverse-engineer hidden/test labels or the scorer.
5. Keep the baseline runnable: new behaviour goes behind a CLI flag.
6. Always return exactly k unique ids per query. Run `validate_run` before every submission.
7. After any criteria/parser change, print the parsed output for 10 random queries and eyeball it.
8. Report gains with the per-type breakdown and `compare` (CI). Treat |diff| < ~0.02 on ~100 queries as noise.
9. Cache anything slow (embeddings, LLM calls). Start long jobs (embedding the corpus) in the background early.
10. LLM calls: cached, parallel (`llm.map`), with fallback when unavailable. Note calls/latency in NOTES.md.
11. Keep the human in the loop: after each experiment, summarize in 2 lines what changed and the delta.

## Priority order (value per minute)
look at data + failures → more text fields → strip criteria from the query → parse criteria + filter
(with fallback) → hybrid BM25+dense via RRF → rerank top 30-50 (cross-encoder or LLM) → tune on dev.

## Ending
At T-10 min: stop building. Final test submission of the best dev config, then fill NOTES.md:
score (baseline → final, per type), what worked / didn't, 2-3 failure examples, next steps + cost/latency.

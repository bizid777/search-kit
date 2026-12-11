# searchkit: search take-home kit

Tested toolkit + Claude Code setup for a timed "improve this retrieval + re-ranking pipeline" exercise.
On the product-search mock, the kit with regex criteria scores dev 0.650 / test 0.625 (baseline 0.317),
before embeddings, cross-encoders or LLMs.

## Tonight (on the laptop you'll bring)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # torch is big: do it on good wifi
cp .env.example .env                          # put YOUR key in for the test; swap in theirs tomorrow
python scripts/smoke_test.py                  # unit tests, downloads + checks models, LLM round-trip
```
Then rehearse once on the people-search mock (separate zip) with only this kit, timed.

## On the day

| min | do | how |
|---|---|---|
| 0-3 | setup | clone/copy this kit next to their repo; `.env` with their key; `python scripts/smoke_test.py --no-llm` |
| 0-8 | understand | Claude Code: "use the data-scout agent" or `/explore`; run + submit their baseline |
| 8-12 | adapt | copy `pipeline_template.py`, fill ADAPT 1-3 (files, fields, ATTRS + build_matcher) |
| 12-25 | criteria | `--criteria regex` then `--criteria llm`; eyeball `runs/parsed_dev.json` |
| 25-40 | retrieval | more fields (`--fields`), `--dense` (start embedding early), RRF weights |
| 40-60 | rerank | `--rerank ce` / `--rerank llm --rerank-top 30`; `/failures` to choose the next fix |
| 60-65 | final | `/submit` best dev config on test |
| 65-75 | notes | NOTES.md: baseline → final per type, what worked/didn't, failures, next steps, cost/latency |

## Modules

| module | use |
|---|---|
| `data` | `load_table`, `profile`, `describe_queries`, `parse_kv`, `kv_summary` · CLI `python -m searchkit.data` |
| `lexical` | `BM25`, `MultiFieldBM25(fields, weights)` with light stemming / stopwords |
| `dense` | `DenseIndex(texts)`: sentence-transformers, cached to `.cache/`; offline LSA fallback; `scores_batch` |
| `fusion` | `rrf(lists, weights, k=60)`, `weighted_sum(scores, weights, norm)` |
| `llm` | `LLM()` provider-agnostic (anthropic/openai/compatible), sqlite cache, retries, `llm.map` parallel |
| `criteria` | `Attr`, `Parser` (LLM → regex fallback), `Matcher` (missing-value policy), `filter_with_fallback`, `violation_rate` |
| `rerank` | `CrossEncoderReranker`, `LLMReranker` (grades 0-3, cached, parallel) |
| `evaluate` | `evaluate` (per-type), `candidate_recall`, `compare` (+bootstrap CI), `worst_queries`, `validate_run` · CLI |
| `log` | `log_experiment` → results.csv + NOTES.md, `leaderboard()` |
| `submit` | validate, POST, wait on 429, log · CLI `python -m searchkit.submit` |

## Claude Code

- `CLAUDE.md`: ground rules (one change per experiment, dev before endpoint, never touch hidden labels,
  always k results, log everything, stop building at T-10).
- Skills: `/explore`, `/experiment`, `/failures`, `/submit`.
- Agents: `data-scout` (start), `evaluator` (read-only comparisons), `integrity-checker` (before submitting).

Copy `.claude/`, `CLAUDE.md`, `searchkit/`, `pipeline_template.py` into the task folder (or open Claude Code in
a folder containing both). Read every diff before accepting: you'll have to explain it in the review.

## Things to say in the review (they're true of this kit)
- Criteria are parsed into a schema and enforced as a hard filter with a fallback, so we always return k.
- Missing-value policy was checked against dev labels (include → fail, exclude → pass by default).
- Gains are reported per query type with a paired-bootstrap CI; ~100 queries means ±0.02 is noise.
- LLM calls are cached and parallel; the pipeline still works with no LLM.
- Being upfront: "I prepared a small toolkit of standard pieces (BM25, RRF, eval) so I could spend the
  time on this dataset's specifics."

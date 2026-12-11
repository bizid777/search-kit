---
name: experiment
description: Run one controlled experiment on the search pipeline - one change, dev eval with per-type breakdown, comparison against the current best, logged. Use for every change to retrieval, criteria parsing, fusion or reranking.
---

# One experiment

1. State the hypothesis in one line ("adding category field helps plain queries").
2. Make ONE change, behind a CLI flag or a config value. Do not touch unrelated code.
3. Run on dev with a descriptive name and note:
   `python pipeline_template.py --split dev <flags> --name <short-name> --note "<hypothesis>"`
   Save the previous best run first: `cp runs/dev.json runs/best_dev.json` (if it is the best).
4. Compare against the best so far:
   `python -m searchkit.evaluate runs/dev.json --qrels <qrels> --compare runs/best_dev.json --queries <queries csv> --groups runs/groups_dev.json`
5. Read the output: overall diff + 95% CI, per-type deltas, top regressions. If a regression looks
   systematic (same pattern in several queries), say so.
6. Decide: keep (becomes new best) or revert. Report to the human in two lines:
   `<name>: dev 0.512 -> 0.547 (+0.035, CI [+0.01,+0.06]); helped numeric (+0.09), hurt plain (-0.01). Keep.`
7. If parsed criteria changed, show 10 random parsed queries (runs/parsed_dev.json).

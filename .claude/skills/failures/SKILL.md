---
name: failures
description: Error analysis for a search run - pull the worst dev queries, show returned vs relevant docs, and group failures into causes with a suggested fix for each. Use after a plateau or before choosing the next experiment.
---

# Failure analysis

1. Get the 10-15 worst dev queries with returned vs best-labeled docs:
   ```python
   from searchkit.evaluate import load_qrels, load_run, worst_queries
   print(worst_queries(load_run("runs/dev.json"), load_qrels(QRELS), n=12, queries=qtext_by_id,
                       docs_fn=lambda d: short_text_by_id[d]))
   ```
   Also look at `runs/parsed_dev.json` for those queries.
2. Classify each failure into one cause:
   - PARSE: criteria missed or wrong (check parsed json)
   - FILTER: criteria right but filter removed good docs (missing attribute values, too strict match)
   - RECALL: relevant docs not in candidates at all (check candidate_recall; deeper K, more fields, dense)
   - RANK: relevant docs in candidates but ranked low (reranker / field weights)
   - LABEL: returned docs look relevant but unlabeled (count as 0, can't fix; mention in review)
3. Output a table: cause | count | example query | proposed fix | expected gain (rough) | minutes.
4. Recommend the single next experiment with the best gain/minute.

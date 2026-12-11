---
name: submit
description: Validate and submit a run to the live scoring endpoint, then log the result. Use when the human wants a test-set score.
---

# Submit

1. Make sure the config being submitted has a logged dev result (results.csv). If not, run dev first.
2. Generate the test run with the SAME flags: `python pipeline_template.py --split test <flags> --name <name>`
3. Validate: every test query present, exactly k unique ids each (`validate_run` warnings must be empty).
4. Optionally run the integrity-checker agent.
5. Submit: `python -m searchkit.submit runs/test.json --name <name> --queries <test queries csv>`
   (or `--submit` on the pipeline). It waits on HTTP 429. Adapt `--template` if the payload differs.
6. Log the response with `log_experiment(name, metrics, split="test")` and report: test score, per-type,
   and the dev→test gap. A big gap (> 0.05) suggests overfitting to dev or a dev/test distribution shift.

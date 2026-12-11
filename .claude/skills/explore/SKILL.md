---
name: explore
description: First 5-10 minutes of a search take-home. Profile the corpus, queries and labels, identify query types and filterable attributes, reproduce the baseline. Use at the start or when given a new dataset.
---

# Explore the task

1. Read the task README. Note: metric, k, submission format, rate limit, what's labeled.
2. Profile the data (fast, no code to write):
   `python -m searchkit.data <corpus file> --queries <dev queries file> --query-col <col>`
3. From the profile, write a 10-line summary in NOTES.md under "## Data":
   - corpus size, the useful text fields (title/type/category/description), the structured attributes
     (key-value columns, numeric columns) and their fill rates
   - query patterns: % with numbers, negations, comparators; 5 representative queries per pattern
   - labels: grades used, labels per query, unlabeled = 0?
4. Propose the `ATTRS` list for `pipeline_template.py` (ADAPT 3): which attributes queries mention,
   kind (cat/num/flag), vocabulary, keywords/units, and how each maps to a corpus column.
   Check the missing-value rate of each: it decides how much a filter can hurt.
5. Run the provided baseline unchanged, record its dev score with `log_experiment`, submit it once.
6. Report back to the human: summary + proposed plan (ordered by value per minute, see CLAUDE.md).

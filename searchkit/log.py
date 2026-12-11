"""Experiment log: one line per run in results.csv, a readable trail in NOTES.md.

    log_experiment("bm25-multifield", {"ndcg@10": 0.48, "plain": 0.6}, {"fields": "name,class"},
                   note="adding class+category fields")
    print(leaderboard())

Prints the delta vs the first logged run (baseline) and vs the best so far.
"""
import json
import os
import time

import pandas as pd

RESULTS = "results.csv"
NOTES = "NOTES.md"
METRIC = "ndcg@10"


def log_experiment(name, metrics, config=None, note="", split="dev", path=RESULTS, notes_path=NOTES):
    row = {"time": time.strftime("%H:%M:%S"), "name": name, "split": split}
    row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
    row["config"] = json.dumps(config or {}, sort_keys=True)
    row["note"] = note
    prev = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    df = pd.concat([prev, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)

    msg = f"{name} [{split}] {METRIC}={metrics.get(METRIC, float('nan')):.4f}"
    same = prev[prev["split"] == split] if not prev.empty else prev
    if not same.empty and METRIC in same:
        base, best = same.iloc[0], same.loc[same[METRIC].idxmax()]
        msg += f"   vs baseline {metrics[METRIC] - base[METRIC]:+.4f}   vs best ({best['name']}) {metrics[METRIC] - best[METRIC]:+.4f}"
    print(msg)

    new = not os.path.exists(notes_path)
    with open(notes_path, "a") as f:
        if new:
            f.write("# Notes\n\n| time | run | split | metrics | change |\n|---|---|---|---|---|\n")
        m = ", ".join(f"{k}={v}" for k, v in row.items() if k not in ("time", "name", "split", "config", "note"))
        f.write(f"| {row['time']} | {name} | {split} | {m} | {note} |\n")
    return row


def leaderboard(path=RESULTS, split="dev", n=15):
    if not os.path.exists(path):
        return "(no results yet)"
    df = pd.read_csv(path)
    df = df[df["split"] == split] if "split" in df else df
    cols = [c for c in df.columns if c not in ("config",)]
    return df.sort_values(METRIC, ascending=False)[cols].head(n).to_string(index=False)


if __name__ == "__main__":
    print(leaderboard())

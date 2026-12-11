"""Submit a run to a scoring endpoint: validate first, respect rate limits, log the response.

    python -m searchkit.submit runs/test.json --url http://localhost:8765/score --name hybrid-v2 \
        --queries data/queries_test.csv

The payload shape varies by endpoint. Default: {"name", "split", "results": {qid: [ids]}}.
Use --template to change it, e.g. --template '{"run_id": "{name}", "rankings": RESULTS}'.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd

from .evaluate import load_run, validate_run


def submit(run, url, name="run", split="test", k=10, query_ids=None, template=None, headers=None,
           max_wait=90, log_path="submissions.jsonl"):
    if query_ids is not None:
        for issue in validate_run(run, query_ids, k):
            print("WARNING:", issue)
    trimmed = {q: [int(d) if isinstance(d, (int,)) or str(d).isdigit() else d for d in docs[:k]] for q, docs in run.items()}
    if template:
        payload = json.loads(template.replace("{name}", name).replace("{split}", split).replace("RESULTS", "null"))
        for key, v in list(payload.items()):
            if v is None:
                payload[key] = trimmed
    else:
        payload = {"name": name, "split": split, "results": trimmed}
    body = json.dumps(payload).encode()
    hdr = {"Content-Type": "application/json", **(headers or {})}
    if os.environ.get("SCORE_TOKEN"):
        hdr["Authorization"] = f"Bearer {os.environ['SCORE_TOKEN']}"
    t0 = time.time()
    while True:
        try:
            resp = urllib.request.urlopen(urllib.request.Request(url, data=body, headers=hdr), timeout=120)
            out = json.loads(resp.read().decode() or "{}")
            break
        except urllib.error.HTTPError as e:
            txt = e.read().decode()
            if e.code == 429 and time.time() - t0 < max_wait:
                wait = 5
                try:
                    wait = float(e.headers.get("Retry-After") or 5)
                except (TypeError, ValueError):
                    pass
                print(f"rate limited, waiting {wait:.0f}s ... ({txt[:120]})")
                time.sleep(wait)
                continue
            out = {"error": e.code, "body": txt}
            break
    with open(log_path, "a") as f:
        f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "name": name, "split": split, "response": out}) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--url", default=os.environ.get("SCORE_URL", "http://localhost:8765/score"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--queries", default=None, help="csv whose first column is query_id, for validation")
    ap.add_argument("--template", default=None)
    a = ap.parse_args()
    qids = pd.read_csv(a.queries).iloc[:, 0].astype(str).tolist() if a.queries else None
    out = submit(load_run(a.run), a.url, a.name or os.path.basename(a.run), a.split, a.k, qids, a.template)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

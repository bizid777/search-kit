"""Run TONIGHT on the laptop you'll bring. Downloads + caches models, checks the LLM key, runs unit tests.

    python scripts/smoke_test.py            # everything
    python scripts/smoke_test.py --no-llm   # skip the API check
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--no-llm", action="store_true")
ap.add_argument("--models", default="sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5")
ap.add_argument("--cross", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
a = ap.parse_args()
ok = True


def step(name, fn):
    global ok
    t0 = time.time()
    try:
        msg = fn()
        print(f"[ OK ] {name} ({time.time() - t0:.1f}s) {msg or ''}")
    except Exception as e:  # noqa
        ok = False
        print(f"[FAIL] {name}: {e!r}")


def unit_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-800:])
    return r.stdout.strip().splitlines()[-1]


def embed(model):
    def f():
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model)
        e = m.encode(["velvet accent chair", "navy blue armchair", "stainless steel colander"],
                     normalize_embeddings=True)
        sim = float(e[0] @ e[1]), float(e[0] @ e[2])
        assert sim[0] > sim[1], sim
        return f"dim={e.shape[1]} sim(chair,armchair)={sim[0]:.2f} > sim(chair,colander)={sim[1]:.2f}"
    return f


def cross():
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(a.cross)
    s = ce.predict([("accent chair", "velvet accent chair"), ("accent chair", "stainless colander")])
    assert s[0] > s[1], s
    return f"scores={s.round(2).tolist()}"


def dense_speed():
    from searchkit.dense import DenseIndex
    texts = [f"product number {i} chair table rug lamp" for i in range(5000)]
    t0 = time.time()
    DenseIndex(texts, cache=False, verbose=False)
    dt = time.time() - t0
    return f"5k short docs in {dt:.1f}s -> ~{dt * 9:.0f}s for 45k (plan to start it in the background)"


def llm_check():
    from searchkit.llm import LLM
    llm = LLM(cache=False)
    if not llm.available:
        return "SKIPPED: LLM_PROVIDER / key not set (fill .env when they give you the key)"
    t0 = time.time()
    out = llm.json('Return {"ok": true, "n": 3}')
    assert isinstance(out, dict) and out.get("ok") is True, out
    return f"{llm.provider}/{llm.model} round-trip {time.time() - t0:.1f}s"


step("unit tests", unit_tests)
for m in a.models.split(","):
    step(f"embedding model {m}", embed(m))
step(f"cross-encoder {a.cross}", cross)
step("dense indexing speed", dense_speed)
if not a.no_llm:
    step("LLM round-trip", llm_check)
print("\nALL GOOD" if ok else "\nSOMETHING FAILED - fix tonight, not tomorrow")

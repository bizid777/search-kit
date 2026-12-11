"""Settings come from environment variables, optionally from a .env file in the working directory.

LLM_PROVIDER     anthropic | openai | none          (default: none -> every LLM feature falls back)
LLM_MODEL        model name for that provider
ANTHROPIC_API_KEY / OPENAI_API_KEY
ANTHROPIC_BASE_URL / OPENAI_BASE_URL   optional, for a gateway or OpenAI-compatible endpoint
LLM_WORKERS      parallel LLM calls (default 6)
SEARCHKIT_CACHE  cache directory (default .cache)
EMBED_MODEL      default embedding model (default sentence-transformers/all-MiniLM-L6-v2)
RERANK_MODEL     default cross-encoder (default cross-encoder/ms-marco-MiniLM-L-6-v2)
"""
import os
import re


def _load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = re.split(r"\s+#", v, 1)[0]          # allow inline comments: KEY=value   # note
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


_load_dotenv()


def get(name, default=None):
    return os.environ.get(name, default)


CACHE_DIR = get("SEARCHKIT_CACHE", ".cache")
EMBED_MODEL = get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
os.makedirs(CACHE_DIR, exist_ok=True)

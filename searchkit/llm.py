"""Provider-agnostic LLM calls with a disk cache, retries and parallel map.

    from searchkit.llm import LLM
    llm = LLM()                                   # reads LLM_PROVIDER / LLM_MODEL / keys from env or .env
    if llm.available:
        out = llm.json("Return {\"ok\": true}")   # dict | list | None
        outs = llm.map(lambda q: llm.json(prompt_for(q)), queries)
    print(llm.stats())

Every call is cached on (provider, model, system, prompt, max_tokens, temperature): re-running an
experiment costs nothing. Failures return None after retries; callers must fall back.
"""
import json
import os
import random
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import config
from .utils import stable_hash


class _Cache:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.db.commit()

    def get(self, k):
        with self.lock:
            r = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return r[0] if r else None

    def put(self, k, v):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
            self.db.commit()


def extract_json(text):
    """First JSON object/array in a model response (handles ```json fences and chatter)."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = t.find(open_c)
        while start != -1:
            depth = 0
            for i in range(start, len(t)):
                if t[i] == open_c:
                    depth += 1
                elif t[i] == close_c:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(t[start:i + 1])
                        except Exception:
                            break
            start = t.find(open_c, start + 1)
    return None


class LLM:
    def __init__(self, provider=None, model=None, temperature=0.0, max_retries=4, timeout=60,
                 workers=None, cache=True, mock_fn=None):
        self.provider = (provider or config.get("LLM_PROVIDER", "none")).lower()
        self.model = model or config.get("LLM_MODEL") or {"anthropic": "claude-haiku-5-5"}.get(self.provider)
        self.temperature, self.max_retries, self.timeout = temperature, max_retries, timeout
        self.workers = int(workers or config.get("LLM_WORKERS", 6))
        self.cache = _Cache(os.path.join(config.CACHE_DIR, "llm.sqlite")) if cache else None
        self.mock_fn = mock_fn
        self._client = None
        self._lock = threading.Lock()
        self._stats = {"calls": 0, "cache_hits": 0, "errors": 0, "seconds": 0.0}
        if self.provider == "mock" and mock_fn is None:
            raise ValueError("provider='mock' needs mock_fn(system, prompt) -> str")
        if self.provider in ("anthropic", "openai") and not self.model:
            raise ValueError(f"Set LLM_MODEL for provider {self.provider}")

    # ------------------------------------------------------------------ public
    @property
    def available(self):
        if self.provider == "mock":
            return True
        if self.provider == "anthropic":
            return bool(config.get("ANTHROPIC_API_KEY") or config.get("ANTHROPIC_AUTH_TOKEN"))
        if self.provider == "openai":
            return bool(config.get("OPENAI_API_KEY"))
        return False

    def complete(self, prompt, system=None, max_tokens=1024):
        if not self.available:
            return None
        key = stable_hash(self.provider, self.model, system, prompt, max_tokens, self.temperature)
        if self.cache:
            hit = self.cache.get(key)
            if hit is not None:
                self._bump("cache_hits")
                return hit
        out = self._call_with_retries(prompt, system, max_tokens)
        if out is not None and self.cache:
            self.cache.put(key, out)
        return out

    def json(self, prompt, system=None, max_tokens=1024):
        sys_ = (system or "") + "\nRespond with valid JSON only. No prose, no code fences."
        return extract_json(self.complete(prompt, sys_.strip(), max_tokens))

    def map(self, fn, items, workers=None, progress=True):
        """Run fn over items in parallel threads, order preserved; exceptions -> None."""
        items = list(items)
        out = [None] * len(items)
        t0 = time.time()

        def run(i):
            try:
                out[i] = fn(items[i])
            except Exception as e:  # noqa
                self._bump("errors")
                print(f"[llm.map] item {i} failed: {e!r}"[:300])

        with ThreadPoolExecutor(max_workers=workers or self.workers) as ex:
            for n, _ in enumerate(ex.map(run, range(len(items))), 1):
                if progress and (n % 25 == 0 or n == len(items)):
                    print(f"[llm.map] {n}/{len(items)}  {time.time() - t0:.0f}s  {self.stats()}")
        return out

    def stats(self):
        return dict(self._stats, provider=self.provider, model=self.model)

    # ------------------------------------------------------------------ internals
    def _bump(self, k, v=1):
        with self._lock:
            self._stats[k] += v

    def _call_with_retries(self, prompt, system, max_tokens):
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                out = self._call(prompt, system, max_tokens)
                self._bump("calls")
                self._bump("seconds", time.time() - t0)
                return out
            except Exception as e:  # noqa
                self._bump("errors")
                if attempt == self.max_retries:
                    print(f"[llm] giving up: {e!r}"[:300])
                    return None
                wait = min(30, (2 ** attempt) + random.random())
                msg = str(e).lower()
                if "rate" in msg or "429" in msg or "overloaded" in msg or "529" in msg:
                    wait = min(60, wait * 2)
                time.sleep(wait)

    def _client_get(self):
        with self._lock:
            if self._client is None:
                if self.provider == "anthropic":
                    import anthropic
                    kw = {"timeout": self.timeout, "max_retries": 0}
                    if config.get("ANTHROPIC_BASE_URL"):
                        kw["base_url"] = config.get("ANTHROPIC_BASE_URL")
                    self._client = anthropic.Anthropic(**kw)
                elif self.provider == "openai":
                    import openai
                    kw = {"timeout": self.timeout, "max_retries": 0}
                    if config.get("OPENAI_BASE_URL"):
                        kw["base_url"] = config.get("OPENAI_BASE_URL")
                    self._client = openai.OpenAI(**kw)
        return self._client

    def _call(self, prompt, system, max_tokens):
        if self.provider == "mock":
            return self.mock_fn(system, prompt)
        c = self._client_get()
        if self.provider == "anthropic":
            kw = dict(model=self.model, max_tokens=max_tokens,
                      messages=[{"role": "user", "content": prompt}], temperature=self.temperature)
            if system:
                kw["system"] = system
            r = c.messages.create(**kw)
            return "".join(getattr(b, "text", "") for b in r.content)
        if self.provider == "openai":
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            try:
                r = c.chat.completions.create(model=self.model, messages=msgs, max_tokens=max_tokens,
                                              temperature=self.temperature)
            except Exception as e:  # newer/reasoning models: max_completion_tokens, no temperature
                if "max_tokens" in str(e) or "temperature" in str(e) or "unsupported" in str(e).lower():
                    r = c.chat.completions.create(model=self.model, messages=msgs,
                                                  max_completion_tokens=max(max_tokens, 2048))
                else:
                    raise
            return r.choices[0].message.content
        raise ValueError(f"unknown provider {self.provider}")

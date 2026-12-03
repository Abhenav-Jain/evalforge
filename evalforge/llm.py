"""Minimal LLM client used by the `llm` target and the LLM-judge check.
Providers: gemini (google-genai) | openai (any OpenAI-compatible server, incl. Ollama/vLLM/Groq).

Judge calls go through `chat_cached`: results are cached on disk
(EVALFORGE_CACHE, default ~/.evalforge/judge-cache.sqlite) so re-running a suite
does not re-pay for identical prompts, and `judge: {max_calls: N}` caps spend per
run. Transient failures are retried with backoff.
"""
import hashlib
import json
import os
import sqlite3
import threading
import time
import urllib.request

_clients = {}
_lock = threading.Lock()
_db = None
_db_failed = False


class BudgetExceeded(Exception):
    """Raised when `judge.max_calls` is reached: the check is skipped, not failed."""


class Budget:
    """Per-run counter for paid judge calls."""

    def __init__(self, max_calls=None):
        self.max_calls = None if max_calls is None else int(max_calls)
        self.calls = 0
        self.cache_hits = 0

    def charge(self):
        with _lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"judge budget of {self.max_calls} calls exhausted")
            self.calls += 1

    def hit(self):
        with _lock:
            self.cache_hits += 1

    def stats(self):
        return {"judge_calls": self.calls, "judge_cache_hits": self.cache_hits}


def judge_available(cfg) -> bool:
    if not cfg:
        return False
    if cfg.get("provider", "gemini") == "gemini":
        return bool(os.environ.get(cfg.get("api_key_env", "GEMINI_API_KEY")))
    return bool(os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"))) or "base_url" in cfg


def chat(cfg: dict, prompt: str, system: str = None, timeout: int = 60) -> str:
    """One chat completion, retried on transient errors with exponential backoff."""
    retries = int(cfg.get("retries", 2) or 0)
    for attempt in range(retries + 1):
        try:
            return _chat_once(cfg, prompt, system, timeout)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(min(2 ** attempt, 8))


def _chat_once(cfg: dict, prompt: str, system: str = None, timeout: int = 60) -> str:
    provider = cfg.get("provider", "gemini")
    if provider == "gemini":
        from google import genai
        from google.genai import types
        env = cfg.get("api_key_env", "GEMINI_API_KEY")
        if env not in _clients:
            _clients[env] = genai.Client(api_key=os.environ[env])
        r = _clients[env].models.generate_content(
            model=cfg["model"], contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=cfg.get("temperature", 0)))
        return r.text or ""
    if provider == "openai":
        base = cfg.get("base_url", "https://api.openai.com/v1").rstrip("/")
        key = os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"), "")
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = json.dumps({"model": cfg["model"], "messages": msgs, "temperature": cfg.get("temperature", 0)}).encode()
        req = urllib.request.Request(base + "/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    raise ValueError(f"unknown llm provider: {provider}")


# ---------- judge cache ----------

def _cache_con():
    """Best-effort SQLite cache; a read-only HOME must never fail an evaluation."""
    global _db, _db_failed
    with _lock:
        if _db is not None or _db_failed:
            return _db
        try:
            path = os.environ.get("EVALFORGE_CACHE") or os.path.join(os.path.expanduser("~"), ".evalforge", "judge-cache.sqlite")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            _db = sqlite3.connect(path, check_same_thread=False)
            _db.execute("create table if not exists judge (key text primary key, value text not null, created_at real not null)")
        except Exception:
            _db, _db_failed = None, True
        return _db


def _cache_key(cfg, prompt, system):
    raw = json.dumps([cfg.get("provider", "gemini"), cfg.get("model"), cfg.get("temperature", 0), system, prompt],
                     sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def chat_cached(cfg, prompt, system=None, timeout=60, budget=None):
    """`chat` with a disk cache and an optional per-run budget."""
    con = _cache_con()
    key = _cache_key(cfg, prompt, system)
    if con is not None:
        try:
            row = con.execute("select value from judge where key = ?", (key,)).fetchone()
        except sqlite3.Error:
            row = None
        if row:
            if budget:
                budget.hit()
            return row[0]
    if budget:
        budget.charge()                     # raises BudgetExceeded; caller turns it into a skip
    out = chat(cfg, prompt, system, timeout)
    if con is not None:
        try:
            with _lock:
                con.execute("insert or replace into judge (key, value, created_at) values (?, ?, ?)",
                            (key, out, time.time()))
                con.commit()
        except sqlite3.Error:
            pass
    return out

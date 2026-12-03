"""Targets = anything you want to evaluate. Every target returns an Output.
type: python | http | cli | llm"""
import json
import random
import shlex
import subprocess
import time

from .core import Output, expand_env, get_path, normalize
from .loader import load_symbol
from . import llm as llm_mod

try:                        # optional: only the http target needs it
    import httpx
except ImportError:         # pragma: no cover - httpx is a core dependency
    httpx = None

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


def _fill(obj, inp):
    if isinstance(obj, str):
        if obj.strip() == "{{input}}":
            return inp
        return obj.replace("{{input}}", inp if isinstance(inp, str) else json.dumps(inp))
    if isinstance(obj, dict):
        return {k: _fill(v, inp) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, inp) for v in obj]
    return obj


class Target:
    """Subclass this to add a target type: return anything `normalize()` understands."""

    def call(self, inp):  # returns raw value / dict / Output
        raise NotImplementedError

    def close(self):
        """Release connections/handles after a run (optional)."""

    def __call__(self, inp) -> Output:
        t0 = time.perf_counter()
        try:
            out = normalize(self.call(inp))
        except Exception as e:  # a crashing target is a test result, not a framework crash
            out = Output(error=f"{type(e).__name__}: {e}")
        out.latency_s = time.perf_counter() - t0
        return out


class PythonTarget(Target):
    """callable: 'package.module:function'. Works for sklearn / torch / tf / any python code.
    factory: true -> the callable builds and returns the predict function (load weights once).
    Each file is imported in its own module namespace, so two suites may both use `app:answer`."""

    def __init__(self, cfg, base_dir):
        self.fn = load_symbol(cfg["callable"], base_dir)
        self.kwargs = cfg.get("kwargs", {})
        if cfg.get("factory"):
            self.fn, self.kwargs = self.fn(**self.kwargs), {}

    def call(self, inp):
        return self.fn(inp, **self.kwargs)


class HTTPTarget(Target):
    """url / method / headers / body / response / timeout / retries / max_connections.

    Keeps one pooled client (no TLS handshake per case) and retries only transient
    failures: timeouts, connection errors and 408/425/429/5xx, with backoff, jitter
    and Retry-After support. A 4xx is the system's answer, so it is never retried."""

    def __init__(self, cfg):
        if httpx is None:
            raise RuntimeError("the http target needs httpx: pip install httpx")
        self.url = expand_env(cfg["url"])
        self.method = cfg.get("method", "POST").upper()
        self.headers = {k: expand_env(str(v)) for k, v in cfg.get("headers", {}).items()}
        self.body = cfg.get("body", "{{input}}")
        self.response = cfg.get("response", {})
        self.retries = int(cfg.get("retries", 0) or 0)
        self.client = httpx.Client(
            timeout=float(cfg.get("timeout", 30)),
            follow_redirects=bool(cfg.get("follow_redirects", False)),
            limits=httpx.Limits(max_connections=int(cfg.get("max_connections", 32)),
                                max_keepalive_connections=16),
        )

    def close(self):
        self.client.close()

    def call(self, inp):
        data = _fill(self.body, inp)
        last = "no attempt made"
        for attempt in range(self.retries + 1):
            wait = None
            try:
                r = self.client.request(self.method, self.url,
                                        headers={"Content-Type": "application/json", **self.headers},
                                        json=None if self.method in ("GET", "HEAD") else data)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                if r.status_code < 400:
                    return self._parse(r)
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in RETRY_STATUS:
                    raise RuntimeError(last)      # a real answer (400/404/422), not a transient failure
                wait = r.headers.get("Retry-After")
            if attempt == self.retries:
                raise RuntimeError(last)
            try:
                delay = float(wait) if wait else min(2 ** attempt, 8)
            except (TypeError, ValueError):
                delay = min(2 ** attempt, 8)
            time.sleep(delay + random.uniform(0, 0.25))

    def _parse(self, r):
        try:
            js = r.json()
        except ValueError:
            return {"text": r.text}
        if not self.response:
            return js
        return {k: get_path(js, p) for k, p in self.response.items()}


class CLITarget(Target):
    """command: 'python predict.py --text {input}'  (or stdin: true to pipe the input)."""

    def __init__(self, cfg):
        self.cmd, self.stdin, self.timeout = cfg["command"], cfg.get("stdin", False), cfg.get("timeout", 60)

    def call(self, inp):
        s = inp if isinstance(inp, str) else json.dumps(inp)
        argv = [a.replace("{input}", s) for a in shlex.split(self.cmd)]
        p = subprocess.run(argv, input=s if self.stdin else None, capture_output=True, text=True,
                           timeout=self.timeout)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip()[-300:] or f"exit {p.returncode}")
        txt = p.stdout.strip()
        try:
            return json.loads(txt)
        except ValueError:
            return txt


class LLMTarget(Target):
    """Prompt-level evaluation of a raw LLM: template with {{input}}, optional system prompt."""

    def __init__(self, cfg):
        self.cfg, self.template, self.system = cfg, cfg.get("template", "{{input}}"), cfg.get("system")

    def call(self, inp):
        s = inp if isinstance(inp, str) else json.dumps(inp)
        return llm_mod.chat(self.cfg, self.template.replace("{{input}}", s), self.system)


def build_target(cfg, base_dir=".") -> Target:
    t = cfg["type"]
    if t == "python":
        return PythonTarget(cfg, base_dir)
    if t == "http":
        return HTTPTarget(cfg)
    if t == "cli":
        return CLITarget(cfg)
    if t == "llm":
        return LLMTarget(cfg)
    raise ValueError(f"unknown target type: {t} (use python, http, cli or llm)")

"""evalforge dashboard: run suites + inspect results + try single inputs.

Start: uvicorn server:app --reload
SECURITY: only allowlisted suites under examples/ can run (python/cli targets execute code).
Never add an upload-a-suite endpoint publicly.
"""
import glob
import json
import os
import threading
import time
import uuid
from collections import defaultdict

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from evalforge import config
from evalforge.checks import run_checks
from evalforge.core import Case
from evalforge.runner import load_cases, run_suite
from evalforge.targets import build_target

ROOT = os.path.dirname(os.path.abspath(__file__))
SUITES = {os.path.basename(os.path.dirname(p)): p
          for p in sorted(glob.glob(os.path.join(ROOT, "examples", "*", "suite.yaml")))
          if "liveprep_ws" not in p}          # live-server suite excluded from the public allowlist
NEEDS_EXPECTED = {"equals_expected", "contains_expected", "retrieval_hit"}
MAX_ACTIVE_RUNS = 2

app = FastAPI(title="evalforge dashboard")

_CACHE = {}                                   # suite path -> (mtime, suite, cases)
_CACHE_LOCK = threading.Lock()
_RUNS = {}                                    # run_id -> summary/progress
_ORDER = []
_RUN_LOCKS = defaultdict(threading.Lock)
_ACTIVE = [0]                                 # mutable counter behind _CACHE_LOCK
_TARGETS = {}                                 # suite -> (mtime, target)


def _load(name):
    """Parse a suite once per file version; every API hit reuses it."""
    path = SUITES.get(name)
    if not path:
        raise HTTPException(404, f"unknown suite {name!r}")
    mtime = os.stat(path).st_mtime
    with _CACHE_LOCK:
        hit = _CACHE.get(path)
        if hit and hit[0] == mtime:
            return hit[1], hit[2]
    suite = config.load(path)
    cases = load_cases(suite["dataset"], os.path.dirname(path))
    with _CACHE_LOCK:
        _CACHE[path] = (mtime, suite, cases)
    return suite, cases


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "suites": len(SUITES), "runs": len(_RUNS)}


@app.get("/api/suites")
def suites():
    out = []
    for name in SUITES:
        suite, cases = _load(name)
        out.append({"id": name, "name": suite.get("name", name), "target": suite["target"]["type"],
                    "n_cases": len(cases), "categories": sorted({c.category for c in cases}),
                    "gates": suite.get("gates", {})})
    return out


def _snapshot(entry):
    return {k: entry.get(k) for k in ("id", "suite", "state", "done", "total", "ok", "error",
                                      "duration_s", "ts", "metrics", "gates", "warnings")}


def _execute(run_id, name):
    entry = _RUNS[run_id]
    path = SUITES[name]
    with _RUN_LOCKS[name]:                     # serialise runs of the same suite (they execute user code)
        entry["state"] = "running"
        entry["started_at"] = time.time()

        def progress(done, total):
            entry["done"], entry["total"] = done, total

        try:
            out_dir = os.path.join(ROOT, "results", run_id)
            rep = run_suite(path, out_dir=out_dir, progress=progress, run_id=run_id)
            entry.update(state="done", ok=rep["ok"], duration_s=rep["duration_s"],
                         metrics=rep["metrics"], gates=rep["gates"], warnings=rep["warnings"],
                         report_path=os.path.join(out_dir, rep["name"], "report.json"))
        except Exception as e:                  # a broken suite must not kill the server
            entry.update(state="error", error=f"{type(e).__name__}: {e}")
        finally:
            with _CACHE_LOCK:
                _ACTIVE[0] = max(0, _ACTIVE[0] - 1)


@app.post("/api/run/{name}", status_code=202)
def run(name):
    _load(name)                                 # 404 for unknown suites
    with _CACHE_LOCK:
        if _ACTIVE[0] >= MAX_ACTIVE_RUNS:
            raise HTTPException(429, "too many runs in flight; try again in a moment")
        _ACTIVE[0] += 1
    run_id = uuid.uuid4().hex[:8]
    _RUNS[run_id] = {"id": run_id, "suite": name, "state": "queued", "done": 0, "total": 0, "ts": time.time()}
    with _CACHE_LOCK:
        _ORDER.append(run_id)
        for old in _ORDER[:-100]:
            _RUNS.pop(old, None)
        del _ORDER[:-100]
    threading.Thread(target=_execute, args=(run_id, name), daemon=True).start()
    return {"run_id": run_id, "state": "queued"}


@app.get("/api/history/{name}")
def history(name):
    return [_snapshot(r) for rid, r in reversed(list(_RUNS.items())) if r["suite"] == name][:25]


@app.get("/api/run/{run_id}")
def status(run_id: str):
    entry = _RUNS.get(run_id)
    if not entry:
        raise HTTPException(404, "unknown run")
    return _snapshot(entry)


def _report(run_id):
    entry = _RUNS.get(run_id)
    if not entry:
        raise HTTPException(404, "unknown run")
    if entry["state"] != "done":
        raise HTTPException(409, f"run is {entry['state']}")
    with open(entry["report_path"], encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/report/{run_id}")
def report(run_id: str):
    rep = _report(run_id)
    cases = rep.get("cases") or []
    rep["cases_total"] = len(cases)
    rep["cases"] = cases[:100]                  # first page; ask /cases for the rest
    rep["cases_truncated"] = len(cases) > 100
    return rep


@app.get("/api/report/{run_id}/cases")
def cases(run_id: str, offset: int = 0, limit: int = 200, status: str = ""):
    rows = _report(run_id).get("cases") or []
    if status:
        rows = [c for c in rows if c["status"] == status]
    return {"total": len(rows), "offset": offset, "cases": rows[offset:offset + min(max(limit, 1), 500)]}


class Probe(BaseModel):
    input: str
    category: str = "default"


@app.post("/api/playground/{name}")
def playground(name: str, p: Probe):
    path = SUITES.get(name)
    if not path:
        raise HTTPException(404, "unknown suite")
    suite, _ = _load(name)
    if len(p.input) > 2000:
        raise HTTPException(400, "input too long")
    try:
        inp = json.loads(p.input)
    except ValueError:
        inp = p.input
    mtime = os.stat(path).st_mtime
    with _CACHE_LOCK:
        hit = _TARGETS.get(name)
    if not hit or hit[0] != mtime:
        target = build_target(suite["target"], os.path.dirname(path))
        with _CACHE_LOCK:
            _TARGETS[name] = (mtime, target)
    else:
        target = hit[1]
    with _RUN_LOCKS[name]:
        out = target(inp)
    case = Case(id="playground", input=inp, category=p.category)
    checks = run_checks(case, out, [s for s in suite.get("checks", []) if s["type"] not in NEEDS_EXPECTED], {})
    return {"text": out.text, "prediction": out.prediction, "tool_calls": out.tool_calls, "contexts": out.contexts,
            "latency_ms": round(out.latency_s * 1000, 2), "error": out.error,
            "checks": [{"type": c.type, "passed": c.passed, "detail": c.detail, "skipped": c.skipped} for c in checks]}

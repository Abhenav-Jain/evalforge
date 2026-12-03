import csv
import hashlib
import json
import operator
import os
import platform
import re
import subprocess
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import replace
from datetime import datetime, timezone

from . import config, metrics as M, perturb
from .checks import run_checks
from .core import Case, CaseResult, Output, as_str
from .llm import Budget
from .targets import build_target

QUALITY = {"pass_rate", "accuracy", "f1_macro", "precision_macro", "recall_macro", "r2",
           "pass@trials", "pass^trials"}
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq, "!=": operator.ne}
WORST = {"failed": 4, "xpass": 3, "xfail": 2, "passed": 1, "unchecked": 0}


class Progress:
    """Per-case completion callback used by the dashboard (and CI progress logs)."""

    def __init__(self, total, callback=None):
        self.total, self.done, self.callback = total, 0, callback

    def tick(self):
        self.done += 1
        if self.callback:
            self.callback(self.done, self.total)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def _match(case, where):
    for key, want in (where or {}).items():
        got = case.category if key == "category" else case.meta.get(key.replace("meta.", ""))
        if str(got) != str(want):
            return False
    return True


def _parse_filter(text):
    """'category=failed' or 'region=eu' -> {'category': 'failed'}."""
    if not text:
        return {}
    out = {}
    for part in str(text).split(","):
        key, _, value = part.partition("=")
        if not key.strip() or not value:
            raise ValueError(f"--filter expects key=value (got {text!r})")
        out[key.strip()] = value.strip()
    return out


def load_cases(ds, base_dir):
    cfg = {"path": ds} if isinstance(ds, str) else dict(ds)
    path = cfg["path"] if os.path.isabs(cfg["path"]) else os.path.join(base_dir, cfg["path"])
    fmt = cfg.get("format") or os.path.splitext(path)[1].lstrip(".").lower()
    cases = []
    if fmt in ("jsonl", "json"):
        with open(path, encoding="utf-8") as f:
            txt = f.read()
        rows = json.loads(txt) if fmt == "json" else [json.loads(l) for l in txt.splitlines() if l.strip()]
        for i, r in enumerate(rows):
            cases.append(Case(id=str(r.get("id", f"case-{i + 1}")), input=r["input"], expected=r.get("expected"),
                              category=r.get("category", "default"), meta=r.get("meta", {}),
                              checks=r.get("checks", []), xfail=r.get("xfail")))
    elif fmt == "csv":
        icols, ecol = cfg.get("input_columns"), cfg.get("expected_column", "expected")
        mcols = cfg.get("meta_columns", [])
        with open(path, encoding="utf-8", newline="") as f:
            for i, r in enumerate(csv.DictReader(f)):
                if icols:
                    vals = {c: _num(r[c]) for c in icols}
                    inp = list(vals.values()) if cfg.get("input_as") == "list" else vals
                else:
                    inp = r[cfg.get("input_column", "input")]
                cases.append(Case(id=str(r.get(cfg.get("id_column", "id")) or f"case-{i + 1}"), input=inp,
                                  expected=r.get(ecol), category=r.get(cfg.get("category_column", "category")) or "default",
                                  meta={c: r[c] for c in mcols}))
    else:
        raise ValueError(f"unsupported dataset format: {fmt}")
    return cases


def _submit_all(ex, target, jobs, timeout, suite, variant, progress=None, fail_fast=False):
    """Run every job through one bounded pool; a timeout/hiccup becomes a failed case."""
    specs = suite.get("checks", [])
    ctx = {"judge": suite.get("judge"), "budget": suite.get("_budget")}
    futures = [ex.submit(target, case.input) for case, _ in jobs]
    results = []
    try:
        for (case, tag), fut in zip(jobs, futures):
            try:
                out = fut.result(timeout=timeout)
            except FuturesTimeout:
                out = Output(error=f"target timed out after {timeout:g}s")
            except Exception as e:  # defensive: targets normally catch their own errors
                out = Output(error=f"{type(e).__name__}: {e}")
            label = tag if isinstance(tag, str) else variant
            results.append(CaseResult(case, out, run_checks(case, out, specs, ctx), label))
            if progress:
                progress.tick()
            if fail_fast and results[-1].status in ("failed", "xpass"):
                break
    finally:
        for fut in futures:
            fut.cancel()
        ex.shutdown(wait=not fail_fast, cancel_futures=True)
    return results


def _run(target, cases, suite, variant="base", progress=None, fail_fast=False):
    conc = max(1, int(suite.get("concurrency", 1) or 1))
    trials = max(1, int(suite.get("trials", 1) or 1))
    timeout = float(suite.get("target", {}).get("timeout", 120) or 120)
    jobs = [(c, t) for c in cases for t in range(trials)]
    if not jobs:
        return []
    ex = ThreadPoolExecutor(max_workers=conc)
    return _submit_all(ex, target, jobs, timeout, suite, variant, progress, fail_fast)


def _variant_jobs(cases, suite):
    jobs = []
    for p in suite.get("perturbations", []) or []:
        for c in cases:
            changed = perturb.apply(p, c.input)
            if changed is not None:
                jobs.append((replace(c, input=changed), p))
    return jobs


def compute(results, mcfgs):
    m, details = M.pass_stats(results), {}
    for cfg in mcfgs:
        args = {k: v for k, v in cfg.items() if k != "type"}
        vals = M.REGISTRY[cfg["type"]](results, args)
        m.update(vals)
        details[cfg["type"]] = vals
    return m, details


def eval_gate(metric, expr, metrics):
    mt = re.match(r"^\s*(>=|<=|>|<|==|!=)\s*(-?[\d.]+)\s*$", str(expr))
    if not mt:
        return {"metric": metric, "expr": expr, "value": None, "passed": False,
                "note": "bad gate expression: use '>=0.90' or '<=0.05'"}
    v = metrics.get(metric)
    if v is None:
        return {"metric": metric, "expr": expr, "value": None, "passed": False,
                "note": f"metric not computed: valid metrics here are {', '.join(sorted(k for k in metrics if isinstance(metrics[k], (int, float))))}"}
    return {"metric": metric, "expr": expr, "value": v, "passed": OPS[mt.group(1)](v, float(mt.group(2)))}


def baseline_compare(cur, base, cfg):
    tol = cfg.get("max_drop", 0.03)
    keys = cfg.get("metrics") or [k for k in base if (k in QUALITY or k in ("mae", "rmse", "mrr") or k.startswith("hit@"))]
    out = []
    for k in keys:
        if k not in cur or k not in base:
            continue
        if k in M.LOWER_BETTER:
            change = (cur[k] - base[k]) / max(abs(base[k]), 1e-9)
            bad = change > tol
        else:
            change = base[k] - cur[k]
            bad = change > tol
        out.append({"metric": f"baseline:{k}", "expr": f"regression <= {tol}", "value": round(change, 4),
                    "passed": not bad, "note": f"baseline={base[k]:.4f} current={cur[k]:.4f}"})
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _git_sha():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except Exception:
        return None


def _manifest(path, suite, base_dir, seed, run_id=None):
    ds = suite["dataset"]
    ds_path = ds["path"] if os.path.isabs(ds["path"]) else os.path.join(base_dir, ds["path"])
    target = {k: v for k, v in suite["target"].items() if k not in ("headers",)}
    return {
        "run_id": run_id or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "suite": os.path.relpath(path),
        "suite_sha256": _sha256(path),
        "dataset_sha256": _sha256(ds_path),
        "target": target,
        "python": platform.python_version(),
        "git_sha": _git_sha(),
        "seed": seed,
        "packages": {"pyyaml": getattr(__import__("yaml"), "__version__", "?")},
    }


def _canonical(results):
    """One row per case: the worst trial, so a flaky case shows up as flaky."""
    picked = {}
    for r in results:
        cur = picked.get(r.case.id)
        if cur is None or WORST.get(r.status, 0) > WORST.get(cur.status, 0):
            picked[r.case.id] = r
    return list(picked.values())


def run_suite(path, baseline_path=None, update_baseline=False, out_dir="results", **opts):
    """Run one suite. Returns the report dict; also writes report.json/report.md (+ JUnit)."""
    t_start = time.perf_counter()
    suite = config.load(path)
    base_dir = os.path.dirname(os.path.abspath(path))
    name = suite["name"]
    progress_cb = opts.get("progress")
    fail_fast = bool(opts.get("fail_fast"))
    strict_gates = bool(opts.get("strict_gates"))
    seed = opts.get("seed")
    junit_path = opts.get("junit_path")
    if opts.get("trials"):
        suite["trials"] = int(opts["trials"])

    target = build_target(suite["target"], base_dir)
    try:
        cases = load_cases(suite["dataset"], base_dir)
        filter_by = _parse_filter(opts.get("filter_by"))
        filtered = False
        if filter_by:
            cases = [c for c in cases if _match(c, filter_by)]
            filtered = True
        if opts.get("max_cases"):
            cases = cases[: int(opts["max_cases"])]
            filtered = True
        if not cases:
            raise ValueError(f"no cases matched {opts.get('filter_by') or opts.get('max_cases')}")
        judge_cfg = suite.get("judge") or {}
        suite["_budget"] = Budget(judge_cfg.get("max_calls")) if judge_cfg else None
        trials = max(1, int(suite.get("trials", 1) or 1))
        mcfgs = list(suite.get("metrics") or [{"type": "latency"}])
        if trials > 1 and not any(m["type"] == "trials" for m in mcfgs):
            mcfgs.append({"type": "trials"})
        vjobs = _variant_jobs(cases, suite)
        progress = Progress(len(cases) * trials + len(vjobs),
                            lambda done, total: progress_cb and progress_cb(done, total)) if progress_cb else None

        base_res = _run(target, cases, suite, "base" if not filtered else "filtered", progress, fail_fast)
        metrics, details = compute(base_res, mcfgs)

        variants = defaultdict(list)
        if vjobs and not fail_fast:
            conc = max(1, int(suite.get("concurrency", 1) or 1))
            timeout = float(suite.get("target", {}).get("timeout", 120) or 120)
            ex = ThreadPoolExecutor(max_workers=conc)
            vres = _submit_all(ex, target, vjobs, timeout, suite, "variant", progress)
            for (_, p), r in zip(vjobs, vres):
                variants[p].append(r)
        for p, vres in variants.items():
            vm, _ = compute(vres, mcfgs)
            for k, v in vm.items():
                metrics[f"{k}@{p}"] = v
                if k in QUALITY and k in metrics:
                    metrics[f"{k}_drop@{p}"] = metrics[k] - v
                if k in ("mae", "rmse") and k in metrics:
                    metrics[f"{k}_increase@{p}"] = (v - metrics[k]) / max(abs(metrics[k]), 1e-9)
        budget = suite.get("_budget")
        if budget:
            metrics.update(budget.stats())
    finally:
        target.close()

    gates = [eval_gate(k, e, metrics) for k, e in (suite.get("gates") or {}).items()]
    warnings = []
    bcfg = dict(suite.get("baseline") or {})
    bpath = baseline_path or bcfg.get("path")
    if bpath and not os.path.isabs(bpath) and not baseline_path:
        bpath = os.path.join(base_dir, bpath)
    if bpath and update_baseline:
        os.makedirs(os.path.dirname(bpath) or ".", exist_ok=True)
        stable = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and "@" not in k
                  and not k.startswith(("n_", "latency"))}
        with open(bpath, "w", encoding="utf-8") as f:
            json.dump(stable, f, indent=2)
    elif bpath and filtered:
        warnings.append(f"cases were filtered: metrics are not comparable (baseline {os.path.relpath(bpath)} skipped)")
    elif bpath:
        if os.path.exists(bpath):
            with open(bpath, encoding="utf-8") as f:
                gates += baseline_compare(metrics, json.load(f), bcfg)
        else:
            gates.append({"metric": "baseline", "expr": "exists", "value": None,
                          "passed": bcfg.get("on_missing") == "warn",
                          "note": f"baseline missing: {os.path.relpath(bpath)} (create it with --update-baseline)"})
    if not suite.get("gates") and not bpath:
        warnings.append("no gates configured: this run reports checks, not a quality threshold")

    rows = _canonical(base_res)
    if gates:
        ok = all(g["passed"] for g in gates)
    else:                       # no thresholds configured: report the checks honestly instead of a green light
        ok = not any(r.status in ("failed", "xpass") for r in rows)
    if strict_gates and warnings:
        ok = False
    report = {
        "name": name, "target": suite["target"].get("type"), "n_cases": len(cases),
        "n_results": len(base_res), "trials": trials, "filtered": filtered,
        "metrics": metrics, "details": details, "categories": M.by_category(rows),
        "gates": gates, "ok": ok, "warnings": warnings,
        "manifest": _manifest(os.path.abspath(path), suite, base_dir, seed, opts.get("run_id")),
        "duration_s": round(time.perf_counter() - t_start, 3),
        "cases": [{"id": r.case.id, "category": r.case.category, "status": r.status,
                   "input": as_str(r.case.input)[:160],
                   "output": (r.output.error or as_str(r.output.prediction if r.output.text == "" else r.output.text))[:160],
                   "tool_calls": [c.get("name") for c in r.output.tool_calls], "xfail": r.case.xfail,
                   "latency_ms": round(r.output.latency_s * 1000, 1),
                   "failed_checks": [f"{c.type}: {c.detail}" for c in r.failed_checks]}
                  for r in rows if r.status != "unchecked" or r.output.error],
        "skipped_checks": sorted({c.type for r in base_res for c in r.checks if c.skipped}),
    }
    from .report import write_report
    write_report(report, os.path.join(out_dir, name), junit_path)
    return report

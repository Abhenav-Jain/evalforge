"""Developer commands: `doctor` validates everything before a run; `diff` compares two runs."""
import json
import os

from . import config, llm
from .checks import REGISTRY as CHECK_REGISTRY
from .metrics import REGISTRY as METRIC_REGISTRY
from .runner import load_cases
from .targets import build_target

OK, BAD, WARN = "✔", "✘", "!"


def _metric_known(name):
    if name.startswith(("hit@", "pass@", "pass^", "f1_", "precision_", "recall_", "accuracy[", "slice_")):
        return True
    base = name.split("@")[0]
    if base in METRIC_REGISTRY or base in ("pass_rate", "accuracy", "error_rate", "mrr", "r2",
                                           "mae", "rmse", "mape", "slice_min", "slice_gap",
                                           "f1_macro", "precision_macro", "recall_macro",
                                           "latency_mean_s", "latency_p50_s", "latency_p95_s",
                                           "n_cases", "n_results", "n_trials", "judge_calls",
                                           "judge_cache_hits"):
        return True
    if base.endswith(("_drop", "_increase")):
        return True
    return False


def doctor(suites):
    """Returns (lines, ok). Never calls the target with data; only builds it."""
    lines, ok = [], True
    for path in suites:
        lines.append(f"{path}")
        try:
            suite = config.load(path)
        except config.ConfigError as e:
            lines.append(f"  {BAD} config: {e}")
            ok = False
            continue
        base_dir = os.path.dirname(os.path.abspath(path))
        try:
            cases = load_cases(suite["dataset"], base_dir)
            lines.append(f"  {OK} dataset: {len(cases)} cases, categories={sorted({c.category for c in cases})}")
        except Exception as e:
            lines.append(f"  {BAD} dataset: {type(e).__name__}: {e}")
            ok = False
            cases = []
        try:
            target = build_target(suite["target"], base_dir)
            target.close()
            lines.append(f"  {OK} target: {suite['target']['type']} built")
        except Exception as e:
            lines.append(f"  {BAD} target: {type(e).__name__}: {e}")
            ok = False
        if suite["target"]["type"] == "llm":
            t = suite["target"]
            env = t.get("api_key_env", "GEMINI_API_KEY" if t.get("provider", "gemini") == "gemini" else "OPENAI_API_KEY")
            if not os.environ.get(env) and not t.get("base_url"):
                lines.append(f"  {WARN} llm target: {env} is not set — this target will fail at run time")
        judge = suite.get("judge")
        if judge:
            if llm.judge_available(judge):
                lines.append(f"  {OK} judge: {judge.get('provider')}/{judge.get('model')} key present")
            else:
                lines.append(f"  {WARN} judge: {judge.get('provider')}/{judge.get('model')} key missing "
                             f"({judge.get('api_key_env', 'GEMINI_API_KEY')}) — llm_judge checks will be skipped")
        for metric in (suite.get("gates") or {}):
            if not _metric_known(metric):
                lines.append(f"  {WARN} gate {metric!r}: not a known metric name; it will fail the run unless a metric emits it")
        for spec in suite.get("checks") or []:
            if spec["type"] not in CHECK_REGISTRY:
                lines.append(f"  {BAD} check {spec['type']!r} unknown")
                ok = False
        lines.append(f"  · {suite['target']['type']} target, {len(cases)} cases, "
                     f"{len(suite.get('checks') or [])} checks, {len(suite.get('gates') or {})} gates, "
                     f"trials={suite.get('trials', 1)}, concurrency={suite.get('concurrency', 1)}")
    return lines, ok


def _report(path):
    """Accept a report.json, a run directory, or a --out root holding one suite folder."""
    file = os.path.join(path, "report.json") if os.path.isdir(path) else path
    if os.path.isdir(path) and not os.path.exists(file):
        import glob
        found = sorted(glob.glob(os.path.join(path, "*", "report.json")))
        if len(found) != 1:
            raise ValueError(f"no unique report.json under {path} (found {len(found)}); pass the report.json path")
        file = found[0]
    with open(file, encoding="utf-8") as f:
        return json.load(f)


def diff(a, b):
    """Compare two runs: metric deltas, new/fixed failures, gate verdicts."""
    ra, rb = _report(a), _report(b)
    lines = [f"{ra['name']}: {a} -> {b}"]
    noisy = ("latency", "n_")
    for key in sorted(set(ra["metrics"]) | set(rb["metrics"])):
        if key.startswith(noisy):
            continue
        va, vb = ra["metrics"].get(key), rb["metrics"].get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and abs(vb - va) > 1e-9:
            arrow = "▲" if vb > va else "▼"
            lines.append(f"  {key:30s} {va:.4f} -> {vb:.4f}  {arrow}{abs(vb - va):.4f}")
    fa = {c["id"] for c in ra["cases"] if c["status"] in ("failed", "xpass")}
    fb = {c["id"] for c in rb["cases"] if c["status"] in ("failed", "xpass")}
    for cid in sorted(fb - fa):
        lines.append(f"  + new failure: {cid}")
    for cid in sorted(fa - fb):
        lines.append(f"  - fixed: {cid}")
    lines.append(f"  gates: {'PASS' if ra['ok'] else 'FAIL'} -> {'PASS' if rb['ok'] else 'FAIL'}")
    return lines, rb["ok"]

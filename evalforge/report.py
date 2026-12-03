import json
import os
from xml.sax.saxutils import escape, quoteattr


def _f(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def write_report(rep, out, junit_path=None):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=str)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(_markdown(rep))
    if junit_path:
        os.makedirs(os.path.dirname(os.path.abspath(junit_path)), exist_ok=True)
        with open(junit_path, "w", encoding="utf-8") as f:
            f.write(_junit(rep))


def _markdown(rep):
    m = rep["metrics"]
    L = [f"# Eval report: {rep['name']}", "",
         f"**Result: {'PASS' if rep['ok'] else 'FAIL'}** | target: `{rep['target']}` | cases: {rep['n_cases']}"
         f" | duration: {rep.get('duration_s', 0)}s | run: `{rep.get('manifest', {}).get('run_id', '-')}`", ""]
    if rep.get("warnings"):
        L += ["> " + w for w in rep["warnings"]] + [""]
    if rep["gates"]:
        L += ["## Quality gates", "", "| Metric | Gate | Value | |", "|---|---|---|---|"]
        for g in rep["gates"]:
            L.append(f"| {g['metric']} | {g['expr']} | {_f(g['value'])} | {'✅' if g['passed'] else '❌'} {g.get('note', '')} |")
        L.append("")
    L += (["## Metrics", "", "| Metric | Value |", "|---|---|"]
          + [f"| {k} | {_f(v)} |" for k, v in sorted(m.items()) if isinstance(v, (int, float)) and "@" not in k])
    pv = {k: v for k, v in m.items() if "@" in k and ("_drop@" in k or "_increase@" in k)}
    if pv:
        L += ["", "## Robustness (vs. unperturbed)", "", "| Metric | Value |", "|---|---|"] + [f"| {k} | {_f(v)} |" for k, v in sorted(pv.items())]
    if len(rep["categories"]) > 1 or "default" not in rep["categories"]:
        L += ["", "## By category", "", "| Category | passed | failed | xfail | xpass |", "|---|---|---|---|---|"]
        for c, s in sorted(rep["categories"].items()):
            L.append(f"| {c} | {s.get('passed', 0)} | {s.get('failed', 0)} | {s.get('xfail', 0)} | {s.get('xpass', 0)} |")
    bad = [c for c in rep["cases"] if c["status"] in ("failed", "xpass")]
    if bad:
        L += ["", f"## Failures ({len(bad)})", ""]
        for c in bad[:25]:
            L.append(f"- **{c['id']}** [{c['category']}] `{c['status']}` input=`{c['input'][:80]}` -> {'; '.join(c['failed_checks']) or 'output: ' + c['output']}")
    kn = [c for c in rep["cases"] if c["status"] == "xfail"]
    if kn:
        L += ["", f"## Known issues tracked ({len(kn)})", ""] + [f"- {c['id']}: {c['xfail']}" for c in kn]
    if rep["skipped_checks"]:
        L += ["", f"_Skipped checks (not configured): {', '.join(rep['skipped_checks'])}_"]
    man = rep.get("manifest") or {}
    if man:
        L += ["", "## Run manifest", "", "| Field | Value |", "|---|---|"]
        for k in ("run_id", "started_at", "suite", "suite_sha256", "dataset_sha256", "git_sha", "python", "seed"):
            L.append(f"| {k} | `{man.get(k)}` |")
    return "\n".join(L) + "\n"


def _junit(rep):
    """JUnit XML so GitHub Actions annotates failing cases on the PR."""
    cases = rep["cases"]
    failures = sum(1 for c in cases if c["status"] == "failed")
    skipped = sum(1 for c in cases if c["status"] in ("xfail", "unchecked"))
    L = ['<?xml version="1.0" encoding="utf-8"?>', "<testsuites>",
         f'  <testsuite name={quoteattr(rep["name"])} tests="{len(cases)}" failures="{failures}" '
         f'skipped="{skipped}" time="{rep.get("duration_s", 0)}">',
         f'    <properties><property name="run_id" value={quoteattr(str(rep.get("manifest", {}).get("run_id", "")))}/>'
         f'<property name="pass_rate" value={quoteattr(str(rep["metrics"].get("pass_rate", "")))}/></properties>']
    for c in cases:
        name = quoteattr(f"{c['id']}")
        cls = quoteattr(str(c["category"]))
        L.append(f'    <testcase classname={cls} name={name} time="{c.get("latency_ms", 0) / 1000:.3f}">')
        if c["status"] == "failed":
            msg = "; ".join(c["failed_checks"])[:400] or c["output"][:400]
            L.append(f'      <failure message={quoteattr(msg)}>{escape(msg)}</failure>')
        elif c["status"] in ("xfail", "unchecked"):
            L.append(f'      <skipped message={quoteattr(c["xfail"] or c["status"])}/>')
        L.append("    </testcase>")
    L += ["  </testsuite>", "</testsuites>", ""]
    return "\n".join(L)

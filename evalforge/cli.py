import argparse
import json
import os
import sys

from . import __version__, config, tools
from .runner import load_cases, run_suite


def _print_human(rep):
    print(f"\n=== {rep['name']}: {'PASS' if rep['ok'] else 'FAIL'} ({rep['n_cases']} cases, "
          f"{rep.get('duration_s', 0)}s) ===")
    for w in rep.get("warnings") or []:
        print(f"  WARN {w}")
    for g in rep["gates"]:
        v = g["value"]
        print(f"  {'ok  ' if g['passed'] else 'FAIL'} {g['metric']} {g['expr']}  "
              f"(value={v if v is None else round(v, 4)}) {g.get('note', '')}")


def _junit_for(base, suite_path, multiple):
    """One XML file for a single suite; per-suite files when several suites run."""
    if not base:
        return None
    if not multiple:
        return base
    root, ext = os.path.splitext(base)
    return f"{root}-{os.path.basename(os.path.dirname(os.path.abspath(suite_path)))}{ext or '.xml'}"


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):        # Windows consoles default to cp1252 and choke on ✔/✘
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="evalforge", description="Universal evaluation harness for AI/ML systems")
    ap.add_argument("--version", action="version", version=f"evalforge {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one or more suite files")
    r.add_argument("suites", nargs="+")
    r.add_argument("--out", default="results")
    r.add_argument("--baseline", help="baseline json to compare against (overrides suite config)")
    r.add_argument("--update-baseline", action="store_true", help="write current metrics as the new baseline")
    r.add_argument("--filter", dest="filter_by", help="only cases matching key=value, e.g. category=failed")
    r.add_argument("--max-cases", type=int, help="limit the number of cases (smoke runs)")
    r.add_argument("--fail-fast", action="store_true", help="stop at the first failing case")
    r.add_argument("--trials", type=int, help="run each case N times (LLM sampling) -> pass@trials/pass^trials")
    r.add_argument("--seed", type=int, help="recorded in the run manifest for reproducibility")
    r.add_argument("--strict-gates", action="store_true", help="treat warnings (missing gates/baseline) as failures")
    r.add_argument("--json", action="store_true", help="print machine-readable JSON instead of text")
    r.add_argument("--junit", help="write JUnit XML for CI annotations (e.g. results/junit.xml)")
    r.add_argument("--dry-run", action="store_true", help="validate suites and datasets, run nothing")

    d = sub.add_parser("doctor", help="validate suites, datasets, targets, checks and keys")
    d.add_argument("suites", nargs="+")

    df = sub.add_parser("diff", help="compare two runs (result directories or report.json files)")
    df.add_argument("a")
    df.add_argument("b")

    a = ap.parse_args(argv)

    if a.cmd == "doctor":
        lines, ok = tools.doctor(a.suites)
        print("\n".join(lines))
        return 0 if ok else 1

    if a.cmd == "diff":
        try:
            lines, ok = tools.diff(a.a, a.b)
        except (OSError, ValueError, KeyError) as e:
            print(f"diff failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print("\n".join(lines))
        return 0 if ok else 1

    if a.dry_run:
        code = 0
        for path in a.suites:
            try:
                suite = config.load(path)
                cases = load_cases(suite["dataset"], os.path.dirname(os.path.abspath(path)))
            except Exception as e:
                print(f"[{path}] {type(e).__name__}: {e}", file=sys.stderr)
                code = 2
                continue
            print(f"{path}\n  target={suite['target']['type']} cases={len(cases)} "
                  f"checks={len(suite.get('checks') or [])} gates={sorted(suite.get('gates') or {})} "
                  f"trials={suite.get('trials', 1)}")
        return code

    code, reports = 0, []
    for path in a.suites:
        try:
            rep = run_suite(path, a.baseline, a.update_baseline, a.out,
                            filter_by=a.filter_by, max_cases=a.max_cases, fail_fast=a.fail_fast,
                            trials=a.trials, seed=a.seed, strict_gates=a.strict_gates,
                            junit_path=_junit_for(a.junit, path, len(a.suites) > 1))
        except config.ConfigError as e:
            print(f"[{path}] CONFIG ERROR: {e}", file=sys.stderr)
            code = max(code, 2)
            continue
        except Exception as e:
            print(f"[{path}] RUNTIME ERROR: {type(e).__name__}: {e}", file=sys.stderr)
            code = max(code, 2)
            continue
        reports.append(rep)
        if not a.json:
            _print_human(rep)
        if not rep["ok"]:
            code = max(code, 1)
    if a.json:
        print(json.dumps(reports if len(reports) != 1 else reports[0], indent=2, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())

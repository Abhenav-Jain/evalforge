"""Regression tests for the audit fixes.

Each test targets one bug that was reproduced against the pre-fix code, so a
revert breaks a test instead of silently returning wrong numbers.
"""
import json
import textwrap
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from evalforge import config, llm, tools
from evalforge.runner import run_suite
from evalforge.targets import HTTPTarget


def write_suite(tmp_path, fn_body, rows, extra="", gate='gates: {pass_rate: ">=1.0"}', checks=None):
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "t.py").write_text(textwrap.dedent(fn_body), encoding="utf-8")
    check_line = checks if checks is not None else "checks: [{type: equals_expected}]"
    (tmp_path / "s.yaml").write_text(textwrap.dedent(f"""
        name: tmp
        target: {{type: python, callable: "t:f"}}
        dataset: d.jsonl
        {check_line}
        {gate}
        {extra}
    """), encoding="utf-8")
    return str(tmp_path / "s.yaml")


def test_suites_with_same_module_name_are_isolated(tmp_path):
    """Pre-fix: suite b silently evaluated suite a's module and failed its own check."""
    suites = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        (d / "app.py").write_text(f'def answer(x): return {{"text": "FROM-{name.upper()}"}}\n', encoding="utf-8")
        (d / "d.jsonl").write_text(json.dumps({"id": "1", "input": "q", "expected": f"FROM-{name.upper()}"}) + "\n",
                                   encoding="utf-8")
        (d / "s.yaml").write_text(textwrap.dedent(f"""
            name: {name}
            target: {{type: python, callable: "app:answer"}}
            dataset: d.jsonl
            checks: [{{type: contains_expected}}]
            gates: {{pass_rate: ">=1.0"}}
        """), encoding="utf-8")
        suites.append(str(d / "s.yaml"))
    for path in suites:
        assert run_suite(path, out_dir=str(tmp_path / "o"))["ok"], path


def test_no_gates_is_not_a_silent_pass(tmp_path):
    """Pre-fix: all([]) is True, so every failing run without gates printed PASS."""
    s = write_suite(tmp_path, "def f(x): return 'wrong'\n",
                    [{"id": "1", "input": "q", "expected": "right"}], gate="")
    rep = run_suite(s, out_dir=str(tmp_path / "o"))
    assert rep["ok"] is False
    assert any("no gates" in w for w in rep["warnings"])


def test_strict_gates_turns_warnings_into_failures(tmp_path):
    s = write_suite(tmp_path, "def f(x): return x\n", [{"id": "1", "input": "q", "expected": "q"}], gate="")
    assert run_suite(s, out_dir=str(tmp_path / "o"))["ok"] is True
    assert run_suite(s, out_dir=str(tmp_path / "o2"), strict_gates=True)["ok"] is False


def test_missing_baseline_fails_loudly(tmp_path):
    s = write_suite(tmp_path, "def f(x): return x\n", [{"id": "1", "input": "q", "expected": "q"}],
                    extra="baseline: {path: baseline.json}")
    rep = run_suite(s, out_dir=str(tmp_path / "o"))
    gate = next(g for g in rep["gates"] if g["metric"] == "baseline")
    assert gate["passed"] is False and "baseline missing" in gate["note"]
    assert rep["ok"] is False


def test_update_baseline_then_compare_and_regression(tmp_path):
    s = write_suite(tmp_path, "def f(x): return x\n", [{"id": "1", "input": "q", "expected": "q"}])
    base = str(tmp_path / "b.json")
    run_suite(s, baseline_path=base, update_baseline=True, out_dir=str(tmp_path / "o"))
    assert run_suite(s, baseline_path=base, out_dir=str(tmp_path / "o"))["ok"] is True
    # baseline file now holds quality metrics only (no latency/noise keys)
    keys = set(json.load(open(base)))
    assert keys and not any("@" in k or k.startswith(("n_", "latency")) for k in keys)


def test_junit_report_is_written_and_parsable(tmp_path):
    s = write_suite(tmp_path, "def f(x): return x.upper()\n",
                    [{"id": "good", "input": "a", "expected": "A"},
                     {"id": "bad", "input": "a", "expected": "B"}])
    xml = tmp_path / "junit.xml"
    rep = run_suite(s, out_dir=str(tmp_path / "o"), junit_path=str(xml))
    tree = ET.parse(xml)
    cases = tree.findall(".//testcase")
    assert {c.get("name") for c in cases} == {"good", "bad"}
    assert rep["ok"] is False
    assert tree.find(".//failure") is not None


def test_trials_report_pass_at_k_and_pass_pow_k(tmp_path):
    s = write_suite(tmp_path, """
        N = {"i": 0}
        def f(x):
            N["i"] += 1
            return "good" if N["i"] % 2 else "bad"
    """, [{"id": "1", "input": "q", "expected": "good"}], gate="", extra="trials: 2")
    rep = run_suite(s, out_dir=str(tmp_path / "o"))
    assert rep["trials"] == 2
    assert rep["metrics"]["pass@trials"] == 1.0
    assert rep["metrics"]["pass^trials"] == 0.0
    assert rep["metrics"]["n_cases"] == 1          # one case, two results
    assert rep["n_results"] == 2


def test_filter_runs_subset_and_skips_baseline_with_a_warning(tmp_path):
    rows = [{"id": "a", "input": "x", "expected": "x", "category": "keep"},
            {"id": "b", "input": "y", "expected": "y", "category": "skip"}]
    s = write_suite(tmp_path, "def f(x): return x\n", rows, extra="baseline: {path: b.json}")
    run_suite(s, baseline_path=str(tmp_path / "b.json"), update_baseline=True, out_dir=str(tmp_path / "o"))
    rep = run_suite(s, out_dir=str(tmp_path / "o"), filter_by="category=keep")
    assert rep["filtered"] is True and rep["n_cases"] == 1
    assert any("filtered" in w for w in rep["warnings"])


def test_python_target_timeout_becomes_a_failed_case(tmp_path):
    s = write_suite(tmp_path, """
        import time
        def f(x):
            time.sleep(1.5)
            return x
    """, [{"id": "1", "input": "q", "expected": "q"}],
        extra="target: {type: python, callable: \"t:f\", timeout: 0.2}")
    rep = run_suite(s, out_dir=str(tmp_path / "o"))
    assert rep["cases"][0]["status"] == "failed"
    assert "timed out" in rep["cases"][0]["output"]


def _serve(status, hits):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(1)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b'{"error": "x"}')

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_http_4xx_is_not_retried(monkeypatch):
    monkeypatch.setattr("evalforge.targets.time.sleep", lambda s: None)
    hits = []
    srv = _serve(400, hits)
    target = HTTPTarget({"url": f"http://127.0.0.1:{srv.server_port}/x", "retries": 3})
    try:
        out = target({"q": "hi"})
        assert out.error and "HTTP 400" in out.error
        assert len(hits) == 1, "a 4xx answer must not be retried"
    finally:
        target.close()
        srv.shutdown()


def test_http_5xx_is_retried_then_fails(monkeypatch):
    monkeypatch.setattr("evalforge.targets.time.sleep", lambda s: None)
    hits = []
    srv = _serve(503, hits)
    target = HTTPTarget({"url": f"http://127.0.0.1:{srv.server_port}/x", "retries": 3})
    try:
        out = target({"q": "hi"})
        assert out.error and "HTTP 503" in out.error
        assert len(hits) == 4
    finally:
        target.close()
        srv.shutdown()


def test_judge_cache_avoids_repeat_calls_and_honours_budget(monkeypatch, tmp_path):
    monkeypatch.setenv("EVALFORGE_CACHE", str(tmp_path / "cache.sqlite"))
    monkeypatch.setattr(llm, "_db", None)
    monkeypatch.setattr(llm, "_db_failed", False)
    calls = {"n": 0}

    def fake_chat(cfg, prompt, system=None, timeout=60):
        calls["n"] += 1
        return '{"score": 1, "reason": "ok"}'

    monkeypatch.setattr(llm, "chat", fake_chat)
    cfg = {"provider": "openai", "model": "m", "base_url": "http://localhost"}
    budget = llm.Budget(5)
    cfg_key = ("judge", "prompt", None)
    assert llm.chat_cached(cfg, cfg_key[1], budget=budget).startswith("{")
    assert llm.chat_cached(cfg, cfg_key[1], budget=budget).startswith("{")
    assert calls["n"] == 1 and budget.calls == 1 and budget.cache_hits == 1

    with pytest.raises(llm.BudgetExceeded):
        llm.chat_cached(cfg, "another prompt", budget=llm.Budget(0))


def test_config_errors_name_the_field_and_valid_options(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("name: x\ntarget: {type: python}\ndataset: d.jsonl\n", encoding="utf-8")
    with pytest.raises(config.ConfigError) as e:
        config.load(str(p))
    assert "target.callable is required" in str(e.value)

    (tmp_path / "d.jsonl").write_text('{"id": "1", "input": "q"}\n', encoding="utf-8")
    p.write_text('name: x\ntarget: {type: python, callable: "t:f"}\ndataset: d.jsonl\n'
                 'checks: [{type: contain, value: "x"}]\n', encoding="utf-8")
    with pytest.raises(config.ConfigError) as e:
        config.load(str(p))
    assert "unknown" in str(e.value) and "contains" in str(e.value)

    p.write_text('name: x\ntarget: {type: python, callable: "t:f"}\ndataset: d.jsonl\n'
                 'metrics: [{type: nope}]\n', encoding="utf-8")
    with pytest.raises(config.ConfigError) as e:
        config.load(str(p))
    assert "valid metrics" in str(e.value)


def test_doctor_and_diff_on_examples(tmp_path):
    root = str(tmp_path)
    s = write_suite(tmp_path, "def f(x): return x.upper()\n",
                    [{"id": "1", "input": "a", "expected": "A"}])
    lines, ok = tools.doctor([s])
    assert ok, lines
    run_suite(s, out_dir=root + "/r1")
    (tmp_path / "t.py").write_text("def f(x): return x\n", encoding="utf-8")
    time.sleep(0.01)
    run_suite(s, out_dir=root + "/r2")
    lines, ok = tools.diff(root + "/r1", root + "/r2")
    assert ok is False and any("new failure" in line for line in lines)


def test_dashboard_job_flow():
    from fastapi.testclient import TestClient
    import server

    client = TestClient(server.app)
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/suites").json()
    assert client.get("/api/suites").json()[0]["n_cases"] > 0

    started = client.post("/api/run/rag")
    assert started.status_code == 202
    run_id = started.json()["run_id"]
    state = {}
    for _ in range(300):
        state = client.get(f"/api/run/{run_id}").json()
        if state["state"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert state["state"] == "done", state

    rep = client.get(f"/api/report/{run_id}").json()
    assert rep["ok"] is True and rep["manifest"]["run_id"] == run_id
    page = client.get(f"/api/report/{run_id}/cases?offset=0&limit=5").json()
    assert len(page["cases"]) == 5 and page["total"] > 5

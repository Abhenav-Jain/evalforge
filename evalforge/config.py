"""Suite loading + validation.

Every error names the file, the field and the fix, so a mistyped suite fails in
one line instead of a KeyError traceback from deep inside the runner.
"""
import os
import re

import yaml

from . import checks as _checks
from . import metrics as _metrics

TARGET_TYPES = {"python": ("callable",), "http": ("url",), "cli": ("command",), "llm": ("model",)}
DATASET_FORMATS = {"jsonl", "json", "csv"}
PERTURBATIONS = {"typos", "upper", "whitespace", "noise"}
GATE_RE = re.compile(r"^\s*(>=|<=|>|<|==|!=)\s*-?\d+(?:\.\d+)?\s*$")


class ConfigError(ValueError):
    """Invalid suite config; the message says exactly what to change."""


def _fail(path, msg):
    raise ConfigError(f"{os.path.basename(path)}: {msg}")


def _known(names):
    return ", ".join(sorted(names))


def _check_target(path, cfg):
    t = cfg.get("target")
    if not isinstance(t, dict) or not t.get("type"):
        _fail(path, "target: add {type: python|http|cli|llm, ...}")
    kind = t["type"]
    if kind not in TARGET_TYPES:
        _fail(path, f"target.type {kind!r} is unknown; use {_known(TARGET_TYPES)}")
    for key in TARGET_TYPES[kind]:
        if not t.get(key):
            _fail(path, f"target.{key} is required when target.type is {kind!r}")
    if kind == "llm" and (t.get("provider") or "gemini") not in ("gemini", "openai"):
        _fail(path, f"target.provider {t['provider']!r} is unknown; use gemini or openai")
    if t.get("timeout") is not None and float(t["timeout"]) <= 0:
        _fail(path, "target.timeout must be a positive number of seconds")


def _check_dataset(path, cfg, base_dir):
    ds = cfg.get("dataset")
    if isinstance(ds, str):
        ds = {"path": ds}
    if not isinstance(ds, dict) or not ds.get("path"):
        _fail(path, "dataset: use a path string or {path: data.jsonl, input_column: ...}")
    fmt = str(ds.get("format") or os.path.splitext(ds["path"])[1].lstrip(".")).lower()
    if fmt not in DATASET_FORMATS:
        _fail(path, f"dataset.format {fmt!r} is unknown; use {_known(DATASET_FORMATS)}")
    ds["format"] = fmt
    if fmt == "csv" and not (ds.get("input_columns") or ds.get("input_column")):
        _fail(path, "dataset.input_column (or input_columns) is required for csv datasets")
    file = ds["path"] if os.path.isabs(ds["path"]) else os.path.join(base_dir, ds["path"])
    if not os.path.isfile(file):
        _fail(path, f"dataset file not found: {ds['path']}")
    cfg["dataset"] = ds


def _check_checks(path, cfg):
    specs = cfg.get("checks") or []
    if not isinstance(specs, list):
        _fail(path, "checks: use a list of {type: ..., ...}")
    for i, spec in enumerate(specs):
        if not isinstance(spec, dict) or not spec.get("type"):
            _fail(path, f"checks[{i}]: add type: ...")
        if spec["type"] not in _checks.REGISTRY:
            _fail(path, f"checks[{i}].type {spec['type']!r} is unknown; valid checks: {_known(_checks.REGISTRY)}")
        if spec["type"] == "llm_judge" and not spec.get("rubric"):
            _fail(path, f"checks[{i}].rubric is required for llm_judge")
    cfg["checks"] = specs


def _check_metrics(path, cfg):
    specs = cfg.get("metrics") or []
    if not isinstance(specs, list):
        _fail(path, "metrics: use a list of {type: ...}")
    for i, spec in enumerate(specs):
        if isinstance(spec, str):
            spec = {"type": spec}
            specs[i] = spec
        if not isinstance(spec, dict) or not spec.get("type"):
            _fail(path, f"metrics[{i}]: add type: ...")
        if spec["type"] not in _metrics.REGISTRY:
            _fail(path, f"metrics[{i}].type {spec['type']!r} is unknown; valid metrics: {_known(_metrics.REGISTRY)}")
    cfg["metrics"] = specs


def _check_gates(path, cfg):
    gates = cfg.get("gates") or {}
    if not isinstance(gates, dict):
        _fail(path, "gates: use a mapping {metric: '>=0.90'}")
    for metric, expr in gates.items():
        if not GATE_RE.match(str(expr)):
            _fail(path, f"gates.{metric}: {expr!r} is not a comparison such as '>=0.90' or '<=0.05'")


def _check_perturbations(path, cfg):
    names = cfg.get("perturbations") or []
    if not isinstance(names, list):
        _fail(path, 'perturbations: use a list such as ["typos", "noise:0.05"]')
    for name in names:
        kind = str(name).split(":")[0]
        if kind not in PERTURBATIONS:
            _fail(path, f"perturbations: {name!r} is unknown; use {_known(PERTURBATIONS)} (with :amount for noise)")


def _check_run_options(path, cfg):
    for key in ("concurrency", "trials"):
        if cfg.get(key) is None:
            continue
        try:
            value = int(cfg[key])
        except (TypeError, ValueError):
            _fail(path, f"{key} must be an integer >= 1, got {cfg[key]!r}")
        if value < 1:
            _fail(path, f"{key} must be an integer >= 1, got {cfg[key]!r}")
    judge = cfg.get("judge")
    if judge is not None:
        if not isinstance(judge, dict) or not judge.get("model"):
            _fail(path, "judge: add {provider: gemini|openai, model: ...}")
        if judge.get("max_calls") is not None:
            try:
                if int(judge["max_calls"]) < 0:
                    _fail(path, "judge.max_calls must be >= 0")
            except (TypeError, ValueError):
                _fail(path, f"judge.max_calls must be an integer >= 0, got {judge['max_calls']!r}")
    base = cfg.get("baseline")
    if base is not None and not isinstance(base, dict):
        _fail(path, "baseline: add {path: baseline.json, max_drop: 0.03}")


def load(path):
    """Read + validate one suite file; returns the dict the runner consumes."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ConfigError(f"suite file not found: {path}")
    try:
        suite = yaml.safe_load(open(path, encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{os.path.basename(path)}: invalid YAML: {e}") from None
    if not isinstance(suite, dict):
        _fail(path, "suite must be a mapping (name, target, dataset, checks, metrics, gates)")
    base_dir = os.path.dirname(path)
    suite.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    _check_target(path, suite)
    _check_dataset(path, suite, base_dir)
    _check_checks(path, suite)
    _check_metrics(path, suite)
    _check_gates(path, suite)
    _check_perturbations(path, suite)
    _check_run_options(path, suite)
    return suite

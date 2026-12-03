"""Load each suite's code in its own module namespace.

A bare ``import app`` is cached by name, so two suites that both declare
``callable: "app:answer"`` would silently evaluate the first module for both
(I reproduced this: suite B returned suite A's output). Every file is imported
under a content-addressed module name instead, and nothing is added to sys.path.
"""
import hashlib
import importlib.util
import os
import sys


def load_symbol(spec, base_dir="."):
    """'package.module:function' -> callable, loaded fresh from its own file."""
    module, _, attr = str(spec).partition(":")
    if not module or not attr:
        raise ValueError(f'callable must look like "module:function", got {spec!r}')
    path = os.path.join(base_dir, *module.split(".")) + ".py"
    if not os.path.isfile(path):
        raise ValueError(f"callable module not found: {module} (looked for {os.path.relpath(path, base_dir or '.')})")
    st = os.stat(path)
    stamp = f"{os.path.abspath(path)}:{st.st_mtime_ns}:{st.st_size}"
    key = "_evalforge_" + hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:12]
    if key not in sys.modules:
        mod_spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[key] = mod          # register first so circular imports behave
        try:
            mod_spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(key, None)  # a failed import must not poison later suites
            raise
    obj = sys.modules[key]
    for part in attr.split("."):
        obj = getattr(obj, part, None) if part else None
        if obj is None:
            raise ValueError(f"{attr!r} not found in {module} ({os.path.relpath(path, base_dir or '.')})")
    return obj

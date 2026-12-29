"""
MyOura - Restricted pandas sandbox for the "data scientist" tool (PHIA-style).

The LLM writes pandas code; we validate the AST, run it in a separate process
with CPU/memory/time limits and a tiny builtin set, and only expose the
requesting user's DataFrames.

NOTE: this is defence in depth, not a hard security boundary. Before exposing
it to untrusted users in production, run it in a container/gVisor/Firecracker.
"""
from __future__ import annotations

import ast
import multiprocessing as mp
from typing import Any

import numpy as np
import pandas as pd

from agents.tools import data_store as ds

TIMEOUT_S = 5
MAX_CODE_CHARS = 4000
MAX_OUTPUT_CHARS = 3000

_ALLOWED_BUILTINS = {
    n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
    for n in ("abs", "min", "max", "sum", "len", "round", "sorted", "range", "enumerate",
              "zip", "float", "int", "str", "bool", "list", "dict", "tuple", "set",
              "any", "all", "isinstance", "print")
}

_BANNED_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
                 ast.AsyncFunctionDef, ast.Await, ast.ClassDef, ast.Try, ast.With)
_BANNED_NAMES = {"eval", "exec", "compile", "open", "input", "__import__", "globals",
                 "locals", "vars", "getattr", "setattr", "delattr", "breakpoint", "os", "sys"}
_BANNED_ATTRS = {"read_csv", "read_parquet", "read_pickle", "read_sql", "read_json",
                 "to_csv", "to_parquet", "to_pickle", "to_sql", "to_json", "to_excel",
                 "eval", "query_sql", "load", "save", "savetxt", "fromfile", "tofile"}


def validate_code(code: str) -> None:
    if len(code) > MAX_CODE_CHARS:
        raise ValueError("Code too long.")
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, _BANNED_NODES):
            raise ValueError(f"'{type(node).__name__}' statements are not allowed.")
        if isinstance(node, ast.Name) and (node.id in _BANNED_NAMES or node.id.startswith("__")):
            raise ValueError(f"Name '{node.id}' is not allowed.")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _BANNED_ATTRS):
            raise ValueError(f"Attribute '{node.attr}' is not allowed.")


def _format(value: Any) -> str:
    if isinstance(value, (pd.DataFrame, pd.Series)):
        out = value.head(30).to_string()
    elif isinstance(value, float):
        out = f"{value:.4g}"
    else:
        out = str(value)
    return out[:MAX_OUTPUT_CHARS]


def _worker(code: str, frames: dict, q) -> None:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    except Exception:
        pass
    scope = {"__builtins__": _ALLOWED_BUILTINS, "pd": pd, "np": np, **frames}
    try:
        exec(compile(code, "<analysis>", "exec"), scope)
        if "result" not in scope:
            q.put(("error", "Set a variable named `result` with your answer."))
        else:
            q.put(("ok", _format(scope["result"])))
    except BaseException as exc:  # noqa: BLE001
        q.put(("error", f"{type(exc).__name__}: {exc}"[:500]))


def run_sandboxed_analysis(user_id: str, code: str) -> str:
    try:
        frames = ds.user_frames(user_id)
    except ds.UnknownUserError:
        return f"No data found for user '{user_id}'."
    try:
        validate_code(code)
    except (ValueError, SyntaxError) as exc:
        return f"Rejected: {exc}"
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(code, frames, q), daemon=True)
    p.start()
    p.join(TIMEOUT_S + 1)
    if p.is_alive():
        p.kill()
        return "Analysis timed out."
    try:
        status, payload = q.get(timeout=1)
    except Exception:
        # No result: killed by the CPU/memory limit (non-zero exit) or crashed.
        return "Analysis timed out or exceeded resource limits."
    return payload if status == "ok" else f"Error: {payload}"

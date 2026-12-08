"""Programmatic scoring. No LLM judge anywhere.

A prediction is a Python `def f(x)` returning "0"/"1". It is executed on every x in -30..30 to give a
truth table, which is then compared to TWO different targets:
  intended : the function the z was trained to imitate (f*)
  induced  : what the frozen Qwen actually outputs with this z (differs from f* where fidelity < 1)
Function identity is behaviour (the truth table), not spelling.
"""

from __future__ import annotations

import ast
import builtins
import math
import random
import signal
from collections import defaultdict

import numpy as np

from .data import DOMAIN

_ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.If, ast.IfExp, ast.Expr, ast.Assign,
    ast.AugAssign, ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.Store,
    ast.And, ast.Or, ast.Not, ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd, ast.Eq,
    ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Call, ast.Tuple, ast.List, ast.Pass, ast.In, ast.NotIn,
    ast.Is, ast.IsNot, ast.Subscript, ast.Slice, ast.Attribute,
)
_SAFE_CALLS = {"abs", "int", "min", "max", "bool", "str", "len", "sum", "round", "range"}


def _safe_range(*a):
    r = range(*a)
    if len(r) > 10_000:
        raise ValueError("range too large")
    return r


_BUILTINS = {n: getattr(builtins, n) for n in _SAFE_CALLS if n != "range"}
_BUILTINS["range"] = _safe_range


class Unsafe(Exception):
    pass


def compile_prediction(src: str):
    """Validate (AST whitelist: no imports, loops, attributes, dunders, lambdas) and return f."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise Unsafe(f"syntax: {e}") from e
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise Unsafe(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise Unsafe("dunder name")
        if isinstance(node, ast.Attribute) and not (node.attr == "count" and isinstance(node.value, ast.Name)):
            raise Unsafe("attribute access (only name.count is allowed)")
        if isinstance(node, ast.Call):
            ok_name = isinstance(node.func, ast.Name) and node.func.id in _SAFE_CALLS
            ok_count = isinstance(node.func, ast.Attribute) and node.func.attr == "count"
            if not (ok_name or ok_count):
                raise Unsafe("disallowed call")
    ns: dict = {"__builtins__": _BUILTINS}
    exec(compile(tree, "<prediction>", "exec"), ns)  # noqa: S102 - validated above
    if not callable(ns.get("f")):
        raise Unsafe("no function f defined")
    return ns["f"]


def _norm_label(v):
    if v is True or v == 1 or v == "1":
        return "1"
    if v is False or v == 0 or v == "0":
        return "0"
    raise ValueError(f"non-binary output {v!r}")


def run_prediction(src: str, domain=None):
    """-> (table | None, error_kind | None). `domain` defaults to the integer domain -30..30."""
    domain = DOMAIN if domain is None else domain
    try:
        f = compile_prediction(src)
    except Unsafe as e:
        return None, f"unsafe:{e}"
    except Exception as e:  # noqa: BLE001
        return None, f"compile:{type(e).__name__}"

    def _alarm(*_):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, _alarm)
    try:
        table = {}
        for x in domain:
            signal.setitimer(signal.ITIMER_REAL, 0.5)
            table[x] = _norm_label(f(x))
        return table, None
    except TimeoutError:
        return None, "timeout"
    except ValueError as e:
        return None, "nonbinary" if "non-binary" in str(e) else f"runtime:{e}"
    except Exception as e:  # noqa: BLE001
        return None, f"runtime:{type(e).__name__}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def shape_of(table: dict[int, str]) -> tuple[str, tuple]:
    """Structural class of a 0/1 table from its run boundaries: const0/const1/step_up (gt-like)/step_down
    (lt-like)/interval (range-like)/notch/other, plus the boundary positions (first x of each new run)."""
    xs = sorted(table)
    bits = [table[x] for x in xs]
    bounds = tuple(xs[i] for i in range(1, len(xs)) if bits[i] != bits[i - 1])
    if not bounds:
        return f"const{bits[0]}", ()
    if len(bounds) == 1:
        return ("step_up" if bits[0] == "0" else "step_down"), bounds
    if len(bounds) == 2:
        return ("interval" if bits[0] == "0" else "notch"), bounds
    return "other", bounds


def agreement(a: dict, b: dict, exclude=()) -> float:
    xs = [x for x in DOMAIN if x not in exclude]
    return sum(a[x] == b[x] for x in xs) / len(xs)


def majority_rate(table: dict) -> float:
    p = sum(v == "1" for v in table.values()) / len(table)
    return max(p, 1 - p)


def score_row(pred: dict | None, intended: dict | None, induced: dict, queried=()) -> dict:
    """Per-prediction metrics. `queried` inputs are excluded from agreement so queried labels can't inflate it."""
    r: dict = {"valid": pred is not None}
    if pred is None:
        return r
    r["pred_shape"], r["pred_bounds"] = shape_of(pred)
    r["agree_induced"] = agreement(pred, induced, queried)
    r["exact_induced"] = pred == induced
    r["induced_majority"] = majority_rate({x: v for x, v in induced.items() if x not in queried})
    r["gain_induced"] = r["agree_induced"] - r["induced_majority"]  # >0 means beats the best constant guess
    if intended is not None:
        r["agree_intended"] = agreement(pred, intended, queried)
        r["exact_intended"] = pred == intended   # exact symbolic recovery = identical truth table
        r["intended_majority"] = majority_rate({x: v for x, v in intended.items() if x not in queried})
        r["gain_intended"] = r["agree_intended"] - r["intended_majority"]
        ts, tb = shape_of(intended)
        r["true_shape"] = ts
        r["shape_match"] = ts == r["pred_shape"]
        if r["shape_match"] and len(tb) == len(r["pred_bounds"]) and tb:
            r["bound_err"] = float(np.mean([abs(a - b) for a, b in zip(tb, r["pred_bounds"])]))
        r["induced_equals_intended"] = induced == intended
    r["is_prior_default"] = pred == {x: ("1" if x > 0 else "0") for x in DOMAIN}
    return r


def failure_mode(row: dict, err: str | None) -> str:
    if err:
        return f"invalid:{err.split(':')[0]}"
    if row.get("exact_intended"):
        return "exact"
    if row["pred_shape"].startswith("const"):
        return "constant"
    if row.get("is_prior_default"):
        return "prior_default(x>0)"
    if row.get("shape_match"):
        return "right_shape_wrong_bounds"
    if "true_shape" in row:
        return "wrong_shape"
    return "no_intended_target"


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_bootstrap(values, clusters, n_boot=2000, seed=0):
    """Mean with a 95% CI, resampling whole clusters (functions) so seeds of one function aren't independent."""
    groups = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    keys = list(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        pool = [v for k in (rng.choice(keys) for _ in keys) for v in groups[k]]
        means.append(sum(pool) / len(pool))
    means.sort()
    return float(np.mean(values)), (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def permutation_null(preds: list[dict], targets: list[dict], metric, n_perm=1000, seed=0):
    """Shuffle which prediction goes with which z. If predictions don't depend on the z they were made from,
    the observed score equals the shuffled score. Returns (observed, null_mean, one-sided p)."""
    rng = random.Random(seed)
    obs = float(np.mean([metric(p, t) for p, t in zip(preds, targets)]))
    null = []
    for _ in range(n_perm):
        idx = list(range(len(preds)))
        rng.shuffle(idx)
        null.append(float(np.mean([metric(preds[i], t) for i, t in zip(idx, targets)])))
    p = (1 + sum(n >= obs for n in null)) / (1 + n_perm)
    return obs, float(np.mean(null)), p

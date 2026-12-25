"""Symbolic recovery: the same formula after simplification, constants within 1%."""

import itertools
import math

import numpy as np
import sympy as sp

from physlaw.expr import Node, evaluate
from physlaw.fitness import nmse
from physlaw.tasks import Law, Split

MAX_TEST_NMSE = 1e-2
CONSTANT_RTOL = 1e-2
MERGE_RTOL = 1e-4  # differences this small are fitting error
EXPONENT_SNAP = 1e-3
MAX_SNAPPED_EXPONENT = 6  # larger integer powers of sums would explode on expansion
NEGLIGIBLE_TERM = 1e-3
MAX_UNORDERED_ARGS = 6

_OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "pow": lambda a, b: a**b,
    "exp": sp.exp,
    "log": sp.log,
}


def is_recovered(e: Node, law: Law, test: Split) -> bool:
    scale = float(np.var(test.y)) if np.ptp(test.y) > 0 else 1.0
    if not nmse(evaluate(e, test.x), test.y, scale) <= MAX_TEST_NMSE:
        return False
    x = sp.Symbol("x", real=True, positive=True if test.x.min() > 0 else None)
    found, target = (_snap_exponents(_to_sympy(i, x)) for i in (e, law.expr))
    return any(
        _same(form(found, x, test.x), form(target, x, test.x))
        for form in (_normal, _normal_reciprocal)
    )


def _to_sympy(e: Node, x: sp.Symbol) -> sp.Expr:
    if e.op == "x":
        return x
    if e.op == "const":
        return sp.Float(e.value)
    return _OPS[e.op](*(_to_sympy(c, x) for c in e.children))


def _normal(e: sp.Expr, x: sp.Symbol, points: np.ndarray) -> sp.Expr:
    e = e.replace(
        lambda p: p.is_Pow and p.base.is_positive and p.base.is_number and p.exp.has(x),
        lambda p: sp.exp(sp.expand(p.exp * sp.log(p.base))),
    )
    e = sp.expand(e)
    e = _snap_exponents(e)
    e = _drop_unit_factors(sp.powsimp(sp.expand(e)), x, points)
    e = _merge_like_terms(e)
    return _drop_negligible(e, x, points)


def _normal_reciprocal(e: sp.Expr, x: sp.Symbol, points: np.ndarray) -> sp.Expr:
    """Turns laws with a sum in the denominator, such as the logistic, into plain sums."""
    top, bottom = (_normal(part, x, points) for part in sp.fraction(sp.together(e)))
    return _normal(bottom / top, x, points)


def _snap_exponents(e: sp.Expr) -> sp.Expr:
    """SymPy only treats a power as a fraction or a polynomial if it is an exact integer."""
    return e.replace(lambda p: p.is_Pow and p.exp.is_Float, _snap_exponent)


def _snap_exponent(p: sp.Pow) -> sp.Expr:
    n = round(float(p.exp))
    if abs(n) <= MAX_SNAPPED_EXPONENT and abs(float(p.exp) - n) <= EXPONENT_SNAP:
        return p.base**n
    return p


def _drop_unit_factors(e: sp.Expr, x: sp.Symbol, points: np.ndarray) -> sp.Expr:
    """Replace exp(1e-7 x) and the like, left over from fitted constants, by 1."""
    return e.replace(
        lambda p: isinstance(p, sp.exp) and _magnitude(p.args[0], x, points).max() < MERGE_RTOL,
        lambda p: sp.Integer(1),
    )


def _merge_like_terms(e: sp.Expr) -> sp.Expr:
    """Add up terms such as 9 exp(-1.499999 x) and -4 exp(-1.500001 x)."""
    if not e.is_Add:
        return e
    merged: list[list[sp.Expr]] = []
    for term in e.args:
        c, rest = term.as_coeff_Mul()
        for m in merged:
            if _same(m[1], rest, MERGE_RTOL):
                m[0] += c
                break
        else:
            merged.append([c, rest])
    return sp.Add(*(c * rest for c, rest in merged))


def _drop_negligible(e: sp.Expr, x: sp.Symbol, points: np.ndarray) -> sp.Expr:
    """Drop terms that are tiny next to the largest term at every point.

    Comparing maxima over all points instead would drop the 20 in 20 + exp(1.5 x).
    """
    if not e.is_Add:
        return e
    values = np.array([_magnitude(t, x, points) for t in e.args])
    negligible = (values < NEGLIGIBLE_TERM * values.max(axis=0)).all(axis=1)
    return sp.Add(*(t for t, drop in zip(e.args, negligible) if not drop))


def _magnitude(e: sp.Expr, x: sp.Symbol, points: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.broadcast_to(np.abs(sp.lambdify(x, e, "numpy")(points)), points.shape)


def _close(a: sp.Expr, b: sp.Expr, rtol: float) -> bool:
    if not (a.is_real and b.is_real and a.is_finite and b.is_finite):
        return False
    return math.isclose(float(a), float(b), rel_tol=rtol)


def _same(a: sp.Expr, b: sp.Expr, rtol: float = CONSTANT_RTOL) -> bool:
    if a.is_number and b.is_number:
        return _close(a, b, rtol)
    (ca, ra), (cb, rb) = a.as_coeff_Mul(), b.as_coeff_Mul()
    if ca != 1 or cb != 1:
        return _close(ca, cb, rtol) and _same(ra, rb, rtol)
    if a.func != b.func or len(a.args) != len(b.args):
        return False
    if a.is_Add or a.is_Mul:
        if len(a.args) > MAX_UNORDERED_ARGS:
            return False
        orders = itertools.permutations(b.args)
    else:
        orders = [b.args]
    return any(all(_same(i, j, rtol) for i, j in zip(a.args, p)) for p in orders)

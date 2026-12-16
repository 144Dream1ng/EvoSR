"""Core theory, fitting, PySR and SymPy helpers for EvoSR (EdA, Gasterosteus aculeatus).

PySR is imported only inside its helper functions so the math and tests run
without Julia.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

# Freshwater allele frequency p domain used for sampling and grids.
P_MIN = 0.05
P_MAX = 0.95

# Clean grids: validation grid selects models/configs; held-out grid is only
# used for final error reporting.
VALIDATION_GRID = np.linspace(0.05, 0.95, 37)
HELDOUT_GRID = np.linspace(0.03, 0.97, 48)

P_SYMBOL = sp.Symbol("p", real=True)
EXACT_CHECK_POINTS = [sp.Integer(0)] + [sp.Rational(k, 10) for k in range(1, 10)] + [sp.Integer(1)]


# ---------------------------------------------------------------------------
# Theory: one generation and composition
# ---------------------------------------------------------------------------

def fitnesses(s, h):
    """Return genotype fitnesses (FF, FM, MM) = (1, 1 - h*s, 1 - s)."""
    return 1.0, 1.0 - h * s, 1.0 - s


def theory_update(p, s, h):
    """One-generation EdA allele-frequency update from freshwater frequency p."""
    p = np.asarray(p, dtype=float)
    q = 1.0 - p
    w_ff, w_fm, w_mm = fitnesses(s, h)
    w = p * p * w_ff + 2.0 * p * q * w_fm + q * q * w_mm
    num = p * p * w_ff + p * q * w_fm
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(w > 0.0, num / w, p)
    return out


def theory_update_k(p, s, h, k):
    """Compose the one-generation update k times (k = 0 returns p)."""
    if k < 0:
        raise ValueError("k must be >= 0")
    x = np.asarray(p, dtype=float)
    for _ in range(k):
        x = theory_update(x, s, h)
    return x


def theory_delta(p, s, h):
    """One-generation allele-frequency change p' - p."""
    p = np.asarray(p, dtype=float)
    return theory_update(p, s, h) - p


# ---------------------------------------------------------------------------
# Bounded least-squares estimation of (s, h) on training transitions only
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    s: float
    h: float
    success: bool
    cost: float
    nfev: int
    message: str


def estimate_s_h(
    p_t,
    p_next,
    s_bounds=(0.0, 1.0),
    h_bounds=(0.0, 1.0),
    x0=(0.5, 0.5),
):
    """Estimate (s, h) by bounded least squares on training transitions only."""
    p_t = np.asarray(p_t, dtype=float)
    p_next = np.asarray(p_next, dtype=float)
    if p_t.shape != p_next.shape or p_t.ndim != 1:
        raise ValueError("p_t and p_next must be 1-D arrays of equal shape")
    if p_t.size == 0:
        raise ValueError("at least one training transition is required")

    def residuals(theta):
        s, h = theta
        return theory_update(p_t, s, h) - p_next

    lower = np.array([s_bounds[0], h_bounds[0]], dtype=float)
    upper = np.array([s_bounds[1], h_bounds[1]], dtype=float)
    start = np.clip(np.array(x0, dtype=float), lower, upper)
    res = least_squares(residuals, start, bounds=(lower, upper), method="trf")
    return FitResult(
        s=float(res.x[0]),
        h=float(res.x[1]),
        success=bool(res.success),
        cost=float(res.cost),
        nfev=int(res.nfev),
        message=str(res.message),
    )


# ---------------------------------------------------------------------------
# Exact rational SymPy checks
# ---------------------------------------------------------------------------

def to_rational(value):
    """Convert a value to an exact SymPy Rational via its decimal string."""
    if isinstance(value, sp.Basic):
        return sp.Rational(value)
    if isinstance(value, int):
        return sp.Rational(value)
    return sp.Rational(str(value))


def true_delta_sympy(s, h, p_symbol=P_SYMBOL):
    """Exact rational symbolic delta p' - p for given s and h."""
    s_r = to_rational(s)
    h_r = to_rational(h)
    p = p_symbol
    q = 1 - p
    w_ff = sp.Integer(1)
    w_fm = 1 - h_r * s_r
    w_mm = 1 - s_r
    w = p ** 2 * w_ff + 2 * p * q * w_fm + q ** 2 * w_mm
    p_next = (p ** 2 * w_ff + p * q * w_fm) / w
    return sp.cancel(p_next - p)


def parse_equation_exact(raw_equation, symbol_name="p"):
    """Parse a raw PySR equation string to exact SymPy rationals (no rounding/nsimplify)."""
    if not isinstance(raw_equation, str) or not raw_equation.strip():
        raise ValueError("empty equation")
    expr = sp.sympify(
        raw_equation,
        locals={symbol_name: P_SYMBOL},
        rational=True,
        convert_xor=True,
    )
    if expr.has(sp.Float):
        raise ValueError("equation still contains floating-point constants after rational parse")
    extra = expr.free_symbols - {P_SYMBOL}
    if extra:
        raise ValueError(f"unexpected symbols in equation: {sorted(str(x) for x in extra)}")
    return expr


def exact_rational_errors(raw_equation, s, h, symbol_name="p", p_points=None):
    """Compare parsed equation with true delta using exact rational arithmetic.

    Decimal coefficients are parsed as exact rationals (no nsimplify, no rounding).
    """
    expr = parse_equation_exact(raw_equation, symbol_name)
    true_expr = true_delta_sympy(s, h)
    points = list(p_points) if p_points is not None else list(EXACT_CHECK_POINTS)
    point_errors = {}
    undefined = []
    for pv in points:
        pv = sp.Rational(pv)
        try:
            val = sp.cancel(expr.subs(P_SYMBOL, pv))
            true_val = sp.cancel(true_expr.subs(P_SYMBOL, pv))
        except Exception:
            undefined.append(str(pv))
            continue
        if val.is_rational is True and true_val.is_rational is True:
            point_errors[str(pv)] = abs(val - true_val)
        else:
            undefined.append(str(pv))
    finite = list(point_errors.values())
    max_err = max(finite) if finite else None
    return {
        "expr": expr,
        "point_errors": point_errors,
        "max_abs_error": max_err,
        "undefined_points": undefined,
    }


# ---------------------------------------------------------------------------
# Metrics and violations
# ---------------------------------------------------------------------------

def rmse(y_pred, y_true):
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if y_pred.shape != y_true.shape:
        raise ValueError("shape mismatch")
    with np.errstate(invalid="ignore"):
        return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def boundary_violations(p_next_pred, lo=0.0, hi=1.0):
    """Count predicted next-generation p outside [lo, hi] or non-finite."""
    arr = np.asarray(p_next_pred, dtype=float).ravel()
    nonfinite = ~np.isfinite(arr)
    finite = arr[~nonfinite]
    if finite.size:
        viol = np.maximum(np.maximum(lo - finite, 0.0), np.maximum(finite - hi, 0.0))
        count = int(np.sum(viol > 0.0)) + int(np.sum(nonfinite))
        max_viol = float(np.max(viol))
    else:
        count = int(np.sum(nonfinite))
        max_viol = math.nan
    return {
        "count": count,
        "max_violation": max_viol,
        "nonfinite_count": int(np.sum(nonfinite)),
        "n_points": int(arr.size),
    }


def sample_binomial_next(p_next_true, copies=100, rng=None):
    """Sample observed next p as Binomial(copies, p_next_true) / copies."""
    if rng is None:
        rng = np.random.default_rng()
    p = np.clip(np.asarray(p_next_true, dtype=float), 0.0, 1.0)
    k = rng.binomial(int(copies), p)
    return k / float(copies)


# ---------------------------------------------------------------------------
# PySR helpers (lazy import; deterministic, serial, precision 64, + - * / only)
# ---------------------------------------------------------------------------

def make_pysr_regressor(seed, maxsize, niterations, populations):
    """Build a deterministic serial PySR regressor with no supplied template."""
    from pysr import PySRRegressor

    return PySRRegressor(
        niterations=int(niterations),
        populations=int(populations),
        maxsize=int(maxsize),
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[],
        precision=64,
        deterministic=True,
        parallelism="serial",
        random_state=int(seed),
        temp_equation_file=True,
        model_selection="best",
        verbosity=0,
    )


def fit_pysr_delta(p_train, delta_train, seed, maxsize, niterations, populations):
    """Fit PySR delta = g(p) on training transitions only (no template)."""
    import pandas as pd

    X = pd.DataFrame({"p": np.asarray(p_train, dtype=float)})
    y = np.asarray(delta_train, dtype=float)
    if len(X) != len(y):
        raise ValueError("X and y length mismatch")
    model = make_pysr_regressor(seed, maxsize, niterations, populations)
    model.fit(X, y)
    return model


def predict_pysr(model, p, index):
    """Predict using one selected Pareto equation index."""
    import pandas as pd

    X = pd.DataFrame({"p": np.asarray(p, dtype=float)})
    return np.asarray(model.predict(X, index=int(index)), dtype=float)


def pareto_table(model, p_train, delta_train, p_val, delta_val):
    """Return all Pareto rows and select by validation RMSE (then complexity, index)."""
    eqs = model.equations_
    n_eq = len(eqs)
    if n_eq == 0:
        raise RuntimeError("PySR returned an empty Pareto front")
    rows = []
    for idx in range(n_eq):
        raw = str(eqs.iloc[idx]["equation"])
        complexity = int(eqs.iloc[idx]["complexity"])
        pred_train = predict_pysr(model, p_train, idx)
        pred_val = predict_pysr(model, p_val, idx)
        rows.append(
            {
                "pareto_index": int(idx),
                "complexity": complexity,
                "raw_equation": raw,
                "train_rmse": rmse(pred_train, delta_train),
                "validation_rmse": rmse(pred_val, delta_val),
            }
        )

    def _key(row):
        val = row["validation_rmse"]
        val = math.inf if not math.isfinite(val) else val
        return (val, row["complexity"], row["pareto_index"])

    selected = min(rows, key=_key)
    return rows, selected

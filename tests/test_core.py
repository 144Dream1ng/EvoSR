"""Unit tests for core.py math endpoints, neutrality, composition and fit.

These tests do not import PySR or start Julia.
"""

import sys
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core  # noqa: E402


def test_endpoints_are_fixed():
    for s, h in [(0.5, 0.5), (1.0, 0.0), (0.3, 1.0)]:
        out = core.theory_update(np.array([0.0, 1.0]), s, h)
        assert np.allclose(out, [0.0, 1.0], atol=0.0)
        assert np.allclose(core.theory_delta(np.array([0.0, 1.0]), s, h), [0.0, 0.0])


def test_neutrality_no_change():
    p = np.linspace(0.0, 1.0, 11)
    for h in [0.0, 0.5, 1.0]:
        assert np.allclose(core.theory_update(p, 0.0, h), p)
        assert np.allclose(core.theory_delta(p, 0.0, h), 0.0)


def test_selection_direction():
    p = np.array([0.05, 0.3, 0.5, 0.8])
    delta = core.theory_delta(p, 0.5, 0.5)
    assert np.all(delta > 0.0)
    # With s > 0 the update stays inside (0, 1).
    nxt = core.theory_update(p, 0.5, 0.5)
    assert np.all(nxt > 0.0) and np.all(nxt <= 1.0) and np.all(nxt < 1.0)


def test_composition_matches_iteration():
    p = np.linspace(0.05, 0.95, 7)
    s, h = 0.5, 0.5
    assert np.allclose(core.theory_update_k(p, s, h, 0), p)
    manual = p.copy()
    for k in range(1, 6):
        manual = core.theory_update(manual, s, h)
        assert np.allclose(core.theory_update_k(p, s, h, k), manual)
    for k in range(1, 5):
        out = core.theory_update_k(p, s, h, k)
        assert np.all(out >= 0.0) and np.all(out <= 1.0)


def test_fit_recovers_parameters_noiseless():
    rng = np.random.default_rng(123)
    p_t = rng.uniform(0.05, 0.95, size=50)
    p_next = core.theory_update(p_t, 0.4, 0.7)
    res = core.estimate_s_h(p_t, p_next)
    assert res.success
    assert abs(res.s - 0.4) < 1e-4
    assert abs(res.h - 0.7) < 1e-4


def test_fit_respects_bounds():
    rng = np.random.default_rng(7)
    p_t = rng.uniform(0.05, 0.95, size=30)
    p_next = np.clip(core.theory_update(p_t, 0.5, 0.5) + rng.normal(0, 0.05, size=30), 0.0, 1.0)
    res = core.estimate_s_h(p_t, p_next)
    assert 0.0 <= res.s <= 1.0
    assert 0.0 <= res.h <= 1.0


def test_sympy_true_delta_matches_numeric():
    expr = core.true_delta_sympy("0.5", "0.5")
    for pv in [sp.Rational(1, 5), sp.Rational(1, 2), sp.Rational(9, 10)]:
        exact = sp.Rational(expr.subs(core.P_SYMBOL, pv))
        numeric = core.theory_delta(float(pv), 0.5, 0.5)
        assert abs(float(exact) - float(numeric)) < 1e-14


def test_parse_equation_exact_uses_rationals():
    expr = core.parse_equation_exact("0.25 * p - 0.1")
    assert not expr.has(sp.Float)
    assert expr.free_symbols == {core.P_SYMBOL}
    val = sp.cancel(expr.subs(core.P_SYMBOL, sp.Rational(1, 2)))
    assert val == sp.Rational(1, 40)


def test_exact_rational_errors_zero_for_true_equation():
    true_expr = core.true_delta_sympy("0.5", "0.5")
    raw = str(true_expr)
    info = core.exact_rational_errors(raw, "0.5", "0.5")
    assert info["undefined_points"] == []
    assert info["max_abs_error"] == 0
    assert info["point_errors"]["0"] == 0
    assert info["point_errors"]["1"] == 0


def test_exact_rational_errors_detects_decimal_residual():
    true_expr = core.true_delta_sympy("0.5", "0.5")
    approx_raw = f"({true_expr}) + 0.0000001"
    info = core.exact_rational_errors(approx_raw, "0.5", "0.5")
    assert info["max_abs_error"] == sp.Rational(1, 10_000_000)


def test_binomial_sampling_range_and_reproducible():
    p = np.full(20, 0.5)
    a = core.sample_binomial_next(p, copies=100, rng=np.random.default_rng(5))
    b = core.sample_binomial_next(p, copies=100, rng=np.random.default_rng(5))
    assert np.array_equal(a, b)
    assert np.all((a >= 0.0) & (a <= 1.0))
    assert np.allclose(a * 100, np.round(a * 100))


def test_boundary_violations_and_rmse():
    v = core.boundary_violations(np.array([0.0, 0.5, 1.0]))
    assert v["count"] == 0
    assert v["max_violation"] == 0.0
    v2 = core.boundary_violations(np.array([-0.1, 1.2, np.nan, 0.5]))
    assert v2["count"] == 3
    assert abs(v2["max_violation"] - 0.2) < 1e-12
    assert v2["nonfinite_count"] == 1
    assert core.rmse(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == pytest_approx(np.sqrt(2.0))


def pytest_approx(value):
    import pytest

    return pytest.approx(value)

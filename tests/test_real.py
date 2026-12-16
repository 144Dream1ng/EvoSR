"""Tests for real.py: loading, split, gaps, and no test leakage (no Julia)."""

import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core  # noqa: E402
import real  # noqa: E402

FAKE_YEARS = np.array([1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2010])
FAKE_P = np.linspace(0.10, 0.60, len(FAKE_YEARS))


def test_parse_zip_drops_na_and_computes_p():
    csv_text = (
        "Year,EDAFcount,EDATotcount\n"
        "2005,20,100\n"
        "2004,10,100\n"
        "2003,NA,100\n"
        "2006,40,\n"
        "2007,.,100\n"
        "2008,150,100\n"
        "2009,30,100\n"
    )
    with tempfile.TemporaryDirectory() as td:
        zp = Path(td) / "dryad.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("data/loberg lake Eda frequencies over time.csv", csv_text)
        years, p, info = real.load_series(zip_path=zp)
    assert list(years) == [2004, 2005, 2009]
    assert np.allclose(p, [0.1, 0.2, 0.3])
    assert info["dropped_rows"] == 4
    assert info["n_rows"] == 3


def test_build_transitions_gaps():
    transitions = real.build_transitions(FAKE_YEARS, FAKE_P)
    assert len(transitions) == 10
    assert transitions[-1]["year_from"] == 2008
    assert transitions[-1]["year_to"] == 2010
    assert transitions[-1]["gap"] == 2
    assert all(t["gap"] >= 1 for t in transitions)


def test_split_chronological_and_test_targets():
    transitions = real.build_transitions(FAKE_YEARS, FAKE_P)
    train, test = real.split_transitions(transitions)
    assert len(train) == 6 and len(test) == 3
    assert train[-1]["year_to"] == 2005
    assert [t["year_to"] for t in test] == [2007, 2008, 2010]
    assert [t["gap"] for t in test] == [1, 1, 2]
    assert max(t["year_to"] for t in train) < min(t["year_to"] for t in test)
    assert not (set((t["year_from"], t["year_to"]) for t in train) & set(
        (t["year_from"], t["year_to"]) for t in test
    ))


def test_theory_gap_equals_composed_annual_updates():
    predict_gap = real.make_theory_predictor(0.4, 0.6)
    for gap in (1, 2, 3):
        expected = float(core.theory_update_k(np.array([0.2]), 0.4, 0.6, gap)[0])
        assert abs(predict_gap(0.2, gap) - expected) < 1e-15


def test_equation_step_has_no_clipping():
    _expr, eval_array = real.compile_equation("p + 0.5")
    out = real.annual_step_equation(eval_array, 0.8, 1)
    assert abs(out - 2.1) < 1e-12
    assert out > 1.0


def test_no_test_leakage_in_fit():
    train_a, _test_a = real.split_transitions(real.build_transitions(FAKE_YEARS, FAKE_P))
    changed = FAKE_P.copy()
    changed[FAKE_YEARS >= 2007] = 0.95
    train_b, _test_b = real.split_transitions(real.build_transitions(FAKE_YEARS, changed))
    assert train_a == train_b
    fit_a = real.fit_theory(train_a)
    fit_b = real.fit_theory(train_b)
    assert fit_a["s"] == fit_b["s"]
    assert fit_a["h"] == fit_b["h"]


def test_recursive_from_2005_ignores_intermediate_observations():
    years = list(FAKE_YEARS)
    p = FAKE_P.copy()
    changed = p.copy()
    changed[FAKE_YEARS >= 2006] = 0.9
    predict_gap = lambda x, gap: x + 0.1 * gap

    rows_a = real.recursive_from_2005(predict_gap, years, p)
    rows_b = real.recursive_from_2005(predict_gap, years, changed)
    assert [r["year_to"] for r in rows_a] == [2007, 2008, 2010]
    p2005 = float(p[years.index(2005)])
    by_year = {r["year_to"]: r for r in rows_a}
    assert abs(by_year[2007]["p_pred"] - (p2005 + 0.2)) < 1e-12
    assert abs(by_year[2008]["p_pred"] - (p2005 + 0.3)) < 1e-12
    assert abs(by_year[2010]["p_pred"] - (p2005 + 0.5)) < 1e-12
    for ra, rb in zip(rows_a, rows_b):
        assert ra["p_pred"] == rb["p_pred"]
        assert ra["error"] != rb["error"]


def test_select_pareto_prefers_complexity_at_most_5():
    rows = [
        {"pareto_index": 0, "complexity": 7, "train_mse": 0.0},
        {"pareto_index": 1, "complexity": 4, "train_mse": 0.02},
        {"pareto_index": 2, "complexity": 5, "train_mse": 0.01},
    ]
    chosen = real.select_pareto_row(rows)
    assert chosen["pareto_index"] == 2


def test_rolling_persistence_metrics():
    train, test = real.split_transitions(
        real.build_transitions(FAKE_YEARS, FAKE_P)
    )
    rows = real.rolling_observed(lambda x, gap: float(x), test)
    assert len(rows) == 3
    metrics = real.evaluate_metrics(rows)
    assert metrics["n_points"] == 3
    expected_rmse = float(
        np.sqrt(np.mean([(t["p_from"] - t["p_to"]) ** 2 for t in test]))
    )
    assert abs(metrics["rmse"] - expected_rmse) < 1e-15

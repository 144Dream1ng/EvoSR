"""Synthetic realistic stress test for EvoSR.

Uses the observed Loberg years and gene-copy counts, a latent annual
selection trajectory (s = h = 0.5, p0 = 0.48), and binomial sampling at each
observed year. Fits PySR with seeds 11, 22 and 33 on the first 6 transitions
and evaluates held-out rolling prediction on the last 3 transitions.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import sympy as sp

import core
import real

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
LOBERG_CSV = ARTIFACTS_DIR / "loberg.csv"

SEEDS = [11, 22, 33]
S_TRUE = 0.5
H_TRUE = 0.5
P0 = 0.48
SAMPLING_SEED = 123

MIMIC_FIELDS = [
    "seed",
    "raw_equation",
    "selected_index",
    "complexity",
    "exact_identity_with_true_annual_delta",
    "sympy_difference",
    "train_mse",
    "heldout_rolling_rmse",
    "true_model_rolling_rmse",
]
POINTS_FIELDS = ["year", "n", "fish_n", "latent_p", "observed_p"]


def latent_trajectory(start_year: int, end_year: int, p0: float) -> dict[int, float]:
    values = {start_year: float(p0)}
    p = float(p0)
    for year in range(start_year, end_year):
        p = float(core.theory_update(np.array([p]), S_TRUE, H_TRUE)[0])
        values[year + 1] = p
    return values


def sample_points(df: "pd.DataFrame", rng: np.random.Generator) -> "pd.DataFrame":
    import pandas as pd

    latent = latent_trajectory(1992, 2010, P0)
    rows = []
    for _, row in df.iterrows():
        year = int(row["year"])
        n = int(row["n"])
        p_latent = latent[year]
        observed_p = float(rng.binomial(n, p_latent) / n)
        rows.append(
            {
                "year": year,
                "n": n,
                "fish_n": int(row["fish_n"]),
                "latent_p": p_latent,
                "observed_p": observed_p,
            }
        )
    return pd.DataFrame(rows, columns=POINTS_FIELDS)


def exact_identity(raw_equation: str) -> tuple[bool, str]:
    expr, _ = real.compile_equation(raw_equation)
    true_expr = core.true_delta_sympy(S_TRUE, H_TRUE)
    difference = sp.cancel(expr - true_expr)
    return bool(difference == 0), str(difference)


def rolling_rmse(predict_gap, test) -> float:
    rows = real.rolling_observed(predict_gap, test)
    return float(real.evaluate_metrics(rows)["rmse"])


def main() -> int:
    import pandas as pd

    df = pd.read_csv(LOBERG_CSV)
    rng = np.random.default_rng(SAMPLING_SEED)
    points = sample_points(df, rng)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    points.to_csv(ARTIFACTS_DIR / "mimic_points.csv", index=False)

    years = points["year"].to_numpy(dtype=int)
    observed_p = points["observed_p"].to_numpy(dtype=float)
    transitions = real.build_transitions(years, observed_p)
    train, test = real.split_transitions(transitions)

    true_predict_gap = real.make_theory_predictor(S_TRUE, H_TRUE)
    true_rmse = rolling_rmse(true_predict_gap, test)

    mimic_rows = []
    for seed in SEEDS:
        pareto_rows, selected = real.fit_and_select_seed(seed, train)
        _expr, eval_array = real.compile_equation(selected["raw_equation"])

        def predict_gap(x, gap):
            return real.annual_step_equation(eval_array, x, int(gap))

        identity, difference = exact_identity(selected["raw_equation"])
        mimic_rows.append(
            {
                "seed": seed,
                "raw_equation": selected["raw_equation"],
                "selected_index": selected["pareto_index"],
                "complexity": selected["complexity"],
                "exact_identity_with_true_annual_delta": identity,
                "sympy_difference": difference,
                "train_mse": selected["train_mse"],
                "heldout_rolling_rmse": rolling_rmse(predict_gap, test),
                "true_model_rolling_rmse": true_rmse,
            }
        )

    with open(ARTIFACTS_DIR / "mimic.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MIMIC_FIELDS)
        writer.writeheader()
        for row in mimic_rows:
            writer.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

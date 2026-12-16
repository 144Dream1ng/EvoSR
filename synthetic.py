"""Synthetic experiments for EvoSR (k = 1 delta per generation).

CLI:
    python synthetic.py all     # pilot then main in one process (default)
    python synthetic.py pilot
    python synthetic.py main

Pilot: seeds 71 and 72, s = h = 0.5, noiseless, n = 60, maxsize 9 vs 17,
niterations = 15, populations = 5. Chosen config = lower mean validation RMSE
on the clean validation grid across the two seeds.

Main: seeds 11, 22, 33 factorial over n in {8, 60, 300} and noise in
{clean, binomial(2*50)}. Training p ~ Uniform(0.05, 0.95). Records are appended
incrementally to CSV files in artifacts/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sympy as sp

import core

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"

S_TRUE = 0.5
H_TRUE = 0.5
S_TRUE_STR = "0.5"
H_TRUE_STR = "0.5"

PILOT_SEEDS = [71, 72]
PILOT_N = 60
PILOT_MAXSIZES = [9, 17]

MAIN_SEEDS = [11, 22, 33]
MAIN_N_VALUES = [8, 60, 300]
NOISE_MODES = ["clean", "binomial_2x50"]
BINOMIAL_COPIES = 2 * 50  # 100 gene copies

NITERATIONS = 15
POPULATIONS = 5

VALIDATION_GRID = core.VALIDATION_GRID
VALIDATION_DELTA = core.theory_delta(VALIDATION_GRID, S_TRUE, H_TRUE)
HELDOUT_GRID = core.HELDOUT_GRID
HELDOUT_DELTA = core.theory_delta(HELDOUT_GRID, S_TRUE, H_TRUE)

PILOT_RUN_FIELDS = [
    "seed",
    "maxsize",
    "n_train",
    "niterations",
    "populations",
    "selected_index",
    "complexity",
    "raw_equation",
    "train_rmse",
    "validation_rmse",
]
PILOT_PARETO_FIELDS = [
    "seed",
    "maxsize",
    "pareto_index",
    "complexity",
    "raw_equation",
    "train_rmse",
    "validation_rmse",
    "selected",
]
MAIN_RUN_FIELDS = [
    "seed",
    "n",
    "noise",
    "copies",
    "data_seed",
    "maxsize",
    "niterations",
    "populations",
    "selected_index",
    "complexity",
    "raw_equation",
    "train_rmse",
    "validation_rmse",
    "heldout_delta_rmse",
    "sympy_exact_max_abs_error",
    "sympy_exact_max_abs_error_fraction",
    "sympy_exact_p0_error",
    "sympy_exact_p0_error_fraction",
    "sympy_exact_p1_error",
    "sympy_exact_p1_error_fraction",
    "sympy_undefined_points",
    "symbolic_identity",
    "sympy_error",
    "boundary_violation_count",
    "boundary_max_violation",
    "boundary_nonfinite_count",
]
MAIN_PARETO_FIELDS = [
    "seed",
    "n",
    "noise",
    "pareto_index",
    "complexity",
    "raw_equation",
    "train_rmse",
    "validation_rmse",
    "selected",
]

PILOT_CONFIG_PATH = ARTIFACTS_DIR / "pilot_config.json"


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (np.floating, float)):
        if isinstance(value, float) and np.isnan(value):
            return "nan"
        return repr(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return "true" if value else "false"
    return value


class CsvAppender:
    """Append rows one at a time so progress is saved incrementally."""

    def __init__(self, path: Path, fieldnames):
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def reset(self):
        with open(self.path, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=self.fieldnames).writeheader()

    def append(self, row: dict):
        if not self.path.exists():
            self.reset()
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.fieldnames)
            writer.writerow({k: _csv_value(row.get(k, "")) for k in self.fieldnames})


def derive_seed(base_seed: int, *tags: int) -> int:
    ss = np.random.SeedSequence([int(base_seed), *[int(t) for t in tags]])
    return int(ss.generate_state(1)[0])


def sample_p(n: int, rng) -> np.ndarray:
    return rng.uniform(core.P_MIN, core.P_MAX, size=n)


# ---------------------------------------------------------------------------
# Pilot
# ---------------------------------------------------------------------------

def run_pilot():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    runs_csv = CsvAppender(ARTIFACTS_DIR / "pilot_runs.csv", PILOT_RUN_FIELDS)
    pareto_csv = CsvAppender(ARTIFACTS_DIR / "pilot_pareto.csv", PILOT_PARETO_FIELDS)
    runs_csv.reset()
    pareto_csv.reset()

    mean_val_by_maxsize = {ms: [] for ms in PILOT_MAXSIZES}

    for seed in PILOT_SEEDS:
        rng = np.random.default_rng(seed)
        p_train = sample_p(PILOT_N, rng)
        p_next_true = core.theory_update(p_train, S_TRUE, H_TRUE)
        delta_train = p_next_true - p_train

        for maxsize in PILOT_MAXSIZES:
            print(f"[pilot] seed={seed} maxsize={maxsize} n={PILOT_N} ...", flush=True)
            model = core.fit_pysr_delta(
                p_train,
                delta_train,
                seed=seed,
                maxsize=maxsize,
                niterations=NITERATIONS,
                populations=POPULATIONS,
            )
            rows, selected = core.pareto_table(
                model, p_train, delta_train, VALIDATION_GRID, VALIDATION_DELTA
            )
            for row in rows:
                pareto_csv.append(
                    {
                        "seed": seed,
                        "maxsize": maxsize,
                        "pareto_index": row["pareto_index"],
                        "complexity": row["complexity"],
                        "raw_equation": row["raw_equation"],
                        "train_rmse": row["train_rmse"],
                        "validation_rmse": row["validation_rmse"],
                        "selected": row["pareto_index"] == selected["pareto_index"],
                    }
                )
            run_row = {
                "seed": seed,
                "maxsize": maxsize,
                "n_train": PILOT_N,
                "niterations": NITERATIONS,
                "populations": POPULATIONS,
                "selected_index": selected["pareto_index"],
                "complexity": selected["complexity"],
                "raw_equation": selected["raw_equation"],
                "train_rmse": selected["train_rmse"],
                "validation_rmse": selected["validation_rmse"],
            }
            runs_csv.append(run_row)
            mean_val_by_maxsize[maxsize].append(selected["validation_rmse"])
            print(
                f"[pilot] seed={seed} maxsize={maxsize} selected={selected['pareto_index']} "
                f"complexity={selected['complexity']} "
                f"train_rmse={selected['train_rmse']:.6g} "
                f"val_rmse={selected['validation_rmse']:.6g}",
                flush=True,
            )
            del model

    means = {}
    for ms, values in mean_val_by_maxsize.items():
        arr = np.asarray(values, dtype=float)
        if np.all(np.isfinite(arr)):
            mean_val = float(np.mean(arr))
        else:
            mean_val = float("nan")
        means[str(ms)] = mean_val

    # Choose the config with the lower mean validation RMSE; NaN loses; tie goes
    # to the smaller maxsize.
    def _config_key(ms):
        v = means[str(ms)]
        return (0 if np.isfinite(v) else 1, v if np.isfinite(v) else 0.0, ms)

    chosen_maxsize = min(PILOT_MAXSIZES, key=_config_key)
    config = {
        "chosen_maxsize": int(chosen_maxsize),
        "criterion": "mean selected validation RMSE across seeds 71 and 72 on clean validation grid",
        "mean_validation_rmse": means,
        "seeds": PILOT_SEEDS,
        "n_train": PILOT_N,
        "maxsize_options": PILOT_MAXSIZES,
        "niterations": NITERATIONS,
        "populations": POPULATIONS,
        "s": S_TRUE,
        "h": H_TRUE,
        "validation_grid": {
            "n_points": int(VALIDATION_GRID.size),
            "min": float(VALIDATION_GRID.min()),
            "max": float(VALIDATION_GRID.max()),
        },
    }
    PILOT_CONFIG_PATH.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[pilot] mean validation RMSE={means}; chosen maxsize={chosen_maxsize}",
        flush=True,
    )
    return chosen_maxsize


# ---------------------------------------------------------------------------
# Main factorial
# ---------------------------------------------------------------------------

def _exact_fields(raw_equation: str) -> dict:
    """Exact-rational SymPy comparison fields for one raw equation."""
    fields = {
        "sympy_exact_max_abs_error": "",
        "sympy_exact_max_abs_error_fraction": "",
        "sympy_exact_p0_error": "",
        "sympy_exact_p0_error_fraction": "",
        "sympy_exact_p1_error": "",
        "sympy_exact_p1_error_fraction": "",
        "sympy_undefined_points": "",
        "symbolic_identity": "",
        "sympy_error": "",
    }
    try:
        parsed = core.parse_equation_exact(raw_equation)
        true_expr = core.true_delta_sympy(S_TRUE_STR, H_TRUE_STR)
        fields["symbolic_identity"] = bool(sp.cancel(parsed - true_expr) == 0)
        info = core.exact_rational_errors(raw_equation, S_TRUE_STR, H_TRUE_STR)
    except Exception as exc:
        fields["sympy_error"] = f"{type(exc).__name__}: {exc}"
        return fields

    max_err = info["max_abs_error"]
    if max_err is not None:
        fields["sympy_exact_max_abs_error"] = float(max_err)
        fields["sympy_exact_max_abs_error_fraction"] = str(max_err)
    for key, point in (("p0", "0"), ("p1", "1")):
        err = info["point_errors"].get(point)
        if err is not None:
            fields[f"sympy_exact_{key}_error"] = float(err)
            fields[f"sympy_exact_{key}_error_fraction"] = str(err)
    fields["sympy_undefined_points"] = ";".join(info["undefined_points"])
    return fields


def run_main(chosen_maxsize=None):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if chosen_maxsize is None:
        if not PILOT_CONFIG_PATH.exists():
            raise SystemExit(
                f"missing {PILOT_CONFIG_PATH}; run 'python synthetic.py pilot' first "
                "or use 'python synthetic.py all'"
            )
        cfg = json.loads(PILOT_CONFIG_PATH.read_text(encoding="utf-8"))
        chosen_maxsize = int(cfg["chosen_maxsize"])
    maxsize = int(chosen_maxsize)

    runs_csv = CsvAppender(ARTIFACTS_DIR / "main_runs.csv", MAIN_RUN_FIELDS)
    pareto_csv = CsvAppender(ARTIFACTS_DIR / "main_pareto.csv", MAIN_PARETO_FIELDS)
    runs_csv.reset()
    pareto_csv.reset()

    for seed in MAIN_SEEDS:
        for n in MAIN_N_VALUES:
            for noise_idx, noise in enumerate(NOISE_MODES):
                data_seed = derive_seed(seed, n, noise_idx)
                rng = np.random.default_rng(data_seed)
                p_train = sample_p(n, rng)
                p_next_true = core.theory_update(p_train, S_TRUE, H_TRUE)
                if noise == "clean":
                    p_next_obs = p_next_true
                else:
                    p_next_obs = core.sample_binomial_next(
                        p_next_true, copies=BINOMIAL_COPIES, rng=rng
                    )
                delta_train = p_next_obs - p_train

                print(
                    f"[main] seed={seed} n={n} noise={noise} data_seed={data_seed} "
                    f"maxsize={maxsize} ...",
                    flush=True,
                )
                model = core.fit_pysr_delta(
                    p_train,
                    delta_train,
                    seed=seed,
                    maxsize=maxsize,
                    niterations=NITERATIONS,
                    populations=POPULATIONS,
                )
                rows, selected = core.pareto_table(
                    model, p_train, delta_train, VALIDATION_GRID, VALIDATION_DELTA
                )
                for row in rows:
                    pareto_csv.append(
                        {
                            "seed": seed,
                            "n": n,
                            "noise": noise,
                            "pareto_index": row["pareto_index"],
                            "complexity": row["complexity"],
                            "raw_equation": row["raw_equation"],
                            "train_rmse": row["train_rmse"],
                            "validation_rmse": row["validation_rmse"],
                            "selected": row["pareto_index"] == selected["pareto_index"],
                        }
                    )

                idx = selected["pareto_index"]
                raw_equation = selected["raw_equation"]
                pred_heldout = core.predict_pysr(model, HELDOUT_GRID, idx)
                heldout_rmse = core.rmse(pred_heldout, HELDOUT_DELTA)
                next_pred_heldout = HELDOUT_GRID + pred_heldout
                violations = core.boundary_violations(next_pred_heldout)

                run_row = {
                    "seed": seed,
                    "n": n,
                    "noise": noise,
                    "copies": BINOMIAL_COPIES if noise != "clean" else "",
                    "data_seed": data_seed,
                    "maxsize": maxsize,
                    "niterations": NITERATIONS,
                    "populations": POPULATIONS,
                    "selected_index": idx,
                    "complexity": selected["complexity"],
                    "raw_equation": raw_equation,
                    "train_rmse": selected["train_rmse"],
                    "validation_rmse": selected["validation_rmse"],
                    "heldout_delta_rmse": heldout_rmse,
                    "boundary_violation_count": violations["count"],
                    "boundary_max_violation": violations["max_violation"],
                    "boundary_nonfinite_count": violations["nonfinite_count"],
                }
                run_row.update(_exact_fields(raw_equation))
                runs_csv.append(run_row)
                print(
                    f"[main] seed={seed} n={n} noise={noise} selected={idx} "
                    f"complexity={selected['complexity']} "
                    f"train_rmse={selected['train_rmse']:.6g} "
                    f"heldout_rmse={heldout_rmse:.6g} "
                    f"violations={violations['count']}",
                    flush=True,
                )
                del model

    print("[main] done; CSV files saved in artifacts/", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="EvoSR synthetic experiments")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=["pilot", "main", "all"],
        help="pilot, main, or all (pilot then main in one process)",
    )
    args = parser.parse_args(argv)

    chosen_maxsize = None
    if args.command in ("pilot", "all"):
        chosen_maxsize = run_pilot()
    if args.command in ("main", "all"):
        run_main(chosen_maxsize)


if __name__ == "__main__":
    main()

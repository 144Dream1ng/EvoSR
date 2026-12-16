"""Real-data analysis for EvoSR: Loberg lake Eda time series (Gasterosteus aculeatus).

Loads the zipped Dryad CSV directly with stdlib zipfile/csv, drops NA rows and
computes p = EDAFcount / EDATotcount. The first 6 chronological transitions
(train, target year <= 2005) are used for fitting and model selection. The last
3 transitions (target years 2007, 2008, 2010) are untouched test data.

Annual step is the R script assumption: a gap of k years applies k annual steps.
PySR is imported only inside core helpers; no Julia start at import time.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

import core

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"

TARGET_CSV_NAME = "loberg lake Eda frequencies over time.csv"
TRAIN_END_YEAR = 2005
TEST_YEARS = [2007, 2008, 2010]
N_TRAIN = 6
N_TEST = 3

SEEDS = [11, 22, 33, 44, 55]
MAXSIZE = 7
NITERATIONS = 15
POPULATIONS = 5
COMPLEXITY_LIMIT = 5

S_BOUNDS = (0.0, 0.9999)
H_BOUNDS = (0.0, 1.0)

GRID = np.linspace(0.0, 1.0, 101)

PARAM_FIELDS = [
    "method",
    "seed",
    "s",
    "h",
    "selected_index",
    "complexity",
    "raw_equation",
    "train_mse",
    "theory_fit_cost",
    "theory_fit_success",
    "theory_fit_message",
]
PARETO_FIELDS = [
    "seed",
    "pareto_index",
    "complexity",
    "raw_equation",
    "train_mse",
    "p_update_at_0",
    "p_update_at_1",
    "grid_min_next_p",
    "grid_max_next_p",
    "grid_nonfinite_count",
    "parse_error",
    "selected",
]
PREDICTION_FIELDS = [
    "method",
    "seed",
    "evaluation_mode",
    "year_from",
    "year_to",
    "gap",
    "p_start",
    "p_pred",
    "p_obs",
    "error",
]
METRIC_FIELDS = [
    "method",
    "seed",
    "evaluation_mode",
    "n_points",
    "mae",
    "rmse",
]

_MISSING = {"", "na", "n/a", "nan", "null", "."}


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (np.floating, float)):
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


# ---------------------------------------------------------------------------
# Loading the zipped CSV
# ---------------------------------------------------------------------------

def _find_member_in_zip(zip_path: Path, target_name: str = TARGET_CSV_NAME):
    target = _normalize_name(Path(target_name).name)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if _normalize_name(Path(info.filename).name) == target:
                return info.filename
    return None


def locate_source(zip_path=None, data_dir=RAW_DIR):
    """Return (zip_path, member_name) for the Eda CSV."""
    if zip_path is not None:
        zp = Path(zip_path)
        member = _find_member_in_zip(zp)
        if member is None:
            raise FileNotFoundError(f"{TARGET_CSV_NAME!r} not found in {zp}")
        return zp, member
    data_dir = Path(data_dir)
    for zp in sorted(data_dir.glob("*.zip")):
        try:
            member = _find_member_in_zip(zp)
        except zipfile.BadZipFile:
            continue
        if member is not None:
            return zp, member
    raise FileNotFoundError(f"no zip in {data_dir} contains {TARGET_CSV_NAME!r}")


def _read_zip_text(zip_path: Path, member: str) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(member)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {member} from {zip_path}")


def parse_series_csv(text: str):
    """Parse CSV text: drop NA/invalid rows, p = EDAFcount / EDATotcount, sort by year."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV has no header")
    lookup = {}
    for name in reader.fieldnames:
        norm = _normalize_name(name)
        if norm and norm not in lookup:
            lookup[norm] = name
    required = ("year", "edafcount", "edatotcount")
    missing = [c for c in required if c not in lookup]
    if missing:
        raise ValueError(
            f"CSV missing required columns {missing}; found {list(reader.fieldnames)}"
        )

    rows = []
    dropped = 0
    for rec in reader:
        yv = rec.get(lookup["year"])
        fv = rec.get(lookup["edafcount"])
        tv = rec.get(lookup["edatotcount"])
        if any(v is None or str(v).strip().lower() in _MISSING for v in (yv, fv, tv)):
            dropped += 1
            continue
        try:
            y = float(str(yv).strip())
            f = float(str(fv).strip())
            tot = float(str(tv).strip())
        except ValueError:
            dropped += 1
            continue
        if not (math.isfinite(y) and math.isfinite(f) and math.isfinite(tot)):
            dropped += 1
            continue
        if abs(y - round(y)) > 1e-9:
            dropped += 1
            continue
        if tot <= 0.0 or f < 0.0 or f > tot:
            dropped += 1
            continue
        rows.append({"year": int(round(y)), "p": f / tot})

    rows.sort(key=lambda r: r["year"])
    years = np.array([r["year"] for r in rows], dtype=int)
    p = np.array([r["p"] for r in rows], dtype=float)
    if years.size > 1 and np.any(np.diff(years) <= 0):
        raise ValueError("duplicate years remain after dropping NA rows")
    info = {
        "n_rows": int(years.size),
        "dropped_rows": int(dropped),
        "columns": list(reader.fieldnames),
    }
    return years, p, info


def load_series(zip_path=None, data_dir=RAW_DIR):
    zp, member = locate_source(zip_path=zip_path, data_dir=data_dir)
    text = _read_zip_text(zp, member)
    years, p, info = parse_series_csv(text)
    info["zip_path"] = str(zp)
    info["member"] = member
    return years, p, info


# ---------------------------------------------------------------------------
# Transitions and chronological split
# ---------------------------------------------------------------------------

def build_transitions(years, p):
    """Build consecutive chronological transitions with year gaps."""
    years = [int(y) for y in years]
    p = np.asarray(p, dtype=float)
    if len(years) != len(p):
        raise ValueError("years and p length mismatch")
    transitions = []
    for i in range(len(years) - 1):
        gap = years[i + 1] - years[i]
        if gap <= 0:
            raise ValueError("years must be strictly increasing")
        transitions.append(
            {
                "year_from": years[i],
                "year_to": years[i + 1],
                "gap": int(gap),
                "p_from": float(p[i]),
                "p_to": float(p[i + 1]),
            }
        )
    return transitions


def split_transitions(transitions, n_train=N_TRAIN, n_test=N_TEST):
    """Chronological split: first 6 transitions train (to 2005), last 3 test."""
    ordered = sorted(transitions, key=lambda t: (t["year_from"], t["year_to"]))
    if len(ordered) < n_train + n_test:
        raise ValueError(
            f"need at least {n_train + n_test} transitions, got {len(ordered)}"
        )
    train = ordered[:n_train]
    test = ordered[-n_test:]
    if train[-1]["year_to"] != TRAIN_END_YEAR:
        raise ValueError(
            f"train must end at {TRAIN_END_YEAR}, got {train[-1]['year_to']}"
        )
    test_years = [int(t["year_to"]) for t in test]
    if test_years != TEST_YEARS:
        raise ValueError(f"test target years must be {TEST_YEARS}, got {test_years}")
    train_keys = {(t["year_from"], t["year_to"]) for t in train}
    test_keys = {(t["year_from"], t["year_to"]) for t in test}
    if train_keys & test_keys:
        raise ValueError("train and test transitions overlap")
    if max(t["year_to"] for t in train) >= min(t["year_to"] for t in test):
        raise ValueError("train targets must be strictly before test targets")
    return train, test


# ---------------------------------------------------------------------------
# Theory fit (training transitions only)
# ---------------------------------------------------------------------------

def make_theory_predictor(s, h):
    def predict_gap(x, gap):
        out = core.theory_update_k(np.array([float(x)]), float(s), float(h), int(gap))
        return float(out[0])

    return predict_gap


def fit_theory(train, s_bounds=S_BOUNDS, h_bounds=H_BOUNDS):
    """Bounded least squares on training transitions only (annual step over gaps)."""
    if not train:
        raise ValueError("training transitions are required")
    p_from = np.array([t["p_from"] for t in train], dtype=float)
    p_to = np.array([t["p_to"] for t in train], dtype=float)
    gaps = [int(t["gap"]) for t in train]

    def residuals(theta):
        s, h = theta
        pred = np.array(
            [core.theory_update_k(np.array([pf]), s, h, g)[0] for pf, g in zip(p_from, gaps)],
            dtype=float,
        )
        return pred - p_to

    lower = np.array([s_bounds[0], h_bounds[0]], dtype=float)
    upper = np.array([s_bounds[1], h_bounds[1]], dtype=float)
    res = least_squares(residuals, x0=np.array([0.5, 0.5]), bounds=(lower, upper), method="trf")
    s = float(res.x[0])
    h = float(res.x[1])
    train_mse = float(np.mean(residuals(res.x) ** 2))
    return {
        "s": s,
        "h": h,
        "cost": float(res.cost),
        "success": bool(res.success),
        "nfev": int(res.nfev),
        "message": str(res.message),
        "train_mse": train_mse,
    }


# ---------------------------------------------------------------------------
# PySR equation helpers (no clipping)
# ---------------------------------------------------------------------------

def compile_equation(raw_equation: str):
    """Parse raw PySR equation exactly and return (expr, eval_array)."""
    expr = core.parse_equation_exact(raw_equation)
    fn = sp.lambdify(core.P_SYMBOL, expr, modules="numpy")

    def eval_array(x):
        with np.errstate(all="ignore"):
            try:
                val = fn(x)
            except Exception:
                val = np.nan
        arr = np.asarray(val, dtype=float)
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim > 0 and arr.ndim == 0:
            arr = np.full(x_arr.shape, float(arr), dtype=float)
        return arr

    return expr, eval_array


def _scalar(val) -> float:
    arr = np.asarray(val, dtype=float)
    if arr.ndim == 0:
        return float(arr)
    return float(arr.ravel()[0])


def annual_step_equation(eval_array, x, gap):
    """Iterate x <- x + g(x) for gap annual steps with no clipping."""
    x = float(x)
    for _ in range(int(gap)):
        g = _scalar(eval_array(x))
        x = x + g
        if not np.isfinite(x):
            return math.nan
    return x


def iterated_train_mse(eval_array, train):
    """MSE of iterated x <- x + g(x) across actual gaps on training transitions."""
    sq = []
    for t in train:
        pred = annual_step_equation(eval_array, t["p_from"], t["gap"])
        if not np.isfinite(pred):
            return float("inf")
        sq.append((pred - t["p_to"]) ** 2)
    return float(np.mean(sq))


def equation_boundary_report(eval_array):
    """Boundary values p' at p=0 and p=1, and range of p' over the [0, 1] grid."""
    report = {}
    for name, x0 in (("p_update_at_0", 0.0), ("p_update_at_1", 1.0)):
        report[name] = x0 + _scalar(eval_array(x0))
    g_grid = eval_array(GRID)
    nxt = GRID + g_grid
    finite = np.isfinite(nxt)
    report["grid_min_next_p"] = float(np.min(nxt[finite])) if finite.any() else math.nan
    report["grid_max_next_p"] = float(np.max(nxt[finite])) if finite.any() else math.nan
    report["grid_nonfinite_count"] = int(np.sum(~finite))
    return report


def select_pareto_row(rows):
    """Minimal TRAIN transition MSE among Pareto rows with complexity <= 5."""
    if not rows:
        raise ValueError("no Pareto rows")
    candidates = [r for r in rows if r["complexity"] <= COMPLEXITY_LIMIT]
    if not candidates:
        candidates = rows

    def key(r):
        mse = r["train_mse"]
        mse = math.inf if not math.isfinite(mse) else mse
        return (mse, r["complexity"], r["pareto_index"])

    return min(candidates, key=key)


def fit_and_select_seed(seed, train):
    """Fit PySR per-year delta on training transitions and select one equation."""
    p_from = np.array([t["p_from"] for t in train], dtype=float)
    delta_per_year = np.array(
        [(t["p_to"] - t["p_from"]) / float(t["gap"]) for t in train], dtype=float
    )
    model = core.fit_pysr_delta(
        p_from,
        delta_per_year,
        seed=int(seed),
        maxsize=MAXSIZE,
        niterations=NITERATIONS,
        populations=POPULATIONS,
    )
    eqs = model.equations_
    rows = []
    for idx in range(len(eqs)):
        raw = str(eqs.iloc[idx]["equation"])
        complexity = int(eqs.iloc[idx]["complexity"])
        parse_error = ""
        try:
            _expr, eval_array = compile_equation(raw)
            train_mse = iterated_train_mse(eval_array, train)
            bounds = equation_boundary_report(eval_array)
        except Exception as exc:
            train_mse = float("inf")
            bounds = {
                "p_update_at_0": math.nan,
                "p_update_at_1": math.nan,
                "grid_min_next_p": math.nan,
                "grid_max_next_p": math.nan,
                "grid_nonfinite_count": len(GRID),
            }
            parse_error = f"{type(exc).__name__}: {exc}"
        rows.append(
            {
                "pareto_index": int(idx),
                "complexity": complexity,
                "raw_equation": raw,
                "train_mse": train_mse,
                "p_update_at_0": bounds["p_update_at_0"],
                "p_update_at_1": bounds["p_update_at_1"],
                "grid_min_next_p": bounds["grid_min_next_p"],
                "grid_max_next_p": bounds["grid_max_next_p"],
                "grid_nonfinite_count": bounds["grid_nonfinite_count"],
                "parse_error": parse_error,
                "selected": False,
            }
        )
    selected = select_pareto_row(rows)
    for row in rows:
        row["selected"] = row["pareto_index"] == selected["pareto_index"]
    del model
    return rows, selected


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def rolling_observed(predict_gap, test):
    """Predict each test target from its observed start p (rolling observed starts)."""
    rows = []
    for t in test:
        pred = float(predict_gap(float(t["p_from"]), int(t["gap"])))
        obs = float(t["p_to"])
        rows.append(
            {
                "year_from": int(t["year_from"]),
                "year_to": int(t["year_to"]),
                "gap": int(t["gap"]),
                "p_start": float(t["p_from"]),
                "p_pred": pred,
                "p_obs": obs,
                "error": pred - obs,
            }
        )
    return rows


def recursive_from_2005(
    predict_gap, years, p_obs, start_year=TRAIN_END_YEAR, eval_years=TEST_YEARS
):
    """Recursive prediction from observed p at start_year; no observed updates after."""
    years = [int(y) for y in years]
    p_obs = np.asarray(p_obs, dtype=float)
    if start_year not in years:
        raise ValueError(f"start year {start_year} not in series")
    if any(y not in years for y in eval_years):
        raise ValueError(f"evaluation years {eval_years} must exist in series")
    if any(years[i + 1] <= years[i] for i in range(len(years) - 1)):
        raise ValueError("years must be strictly increasing")
    eval_set = {int(y) for y in eval_years}
    idx = years.index(start_year)
    x = float(p_obs[idx])
    rows = []
    for j in range(idx + 1, len(years)):
        prev_year = years[j - 1]
        year = years[j]
        gap = year - prev_year
        x_before = x
        x = float(predict_gap(x, gap))
        if year in eval_set:
            obs = float(p_obs[j])
            rows.append(
                {
                    "year_from": prev_year,
                    "year_to": year,
                    "gap": gap,
                    "p_start": x_before,
                    "p_pred": x,
                    "p_obs": obs,
                    "error": x - obs,
                }
            )
    return rows


def evaluate_metrics(rows):
    if not rows:
        raise ValueError("no prediction rows")
    err = np.array([r["error"] for r in rows], dtype=float)
    return {
        "n_points": int(err.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
    }


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------

def run(zip_path=None, data_dir=RAW_DIR):
    years, p_obs, load_info = load_series(zip_path=zip_path, data_dir=data_dir)
    transitions = build_transitions(years, p_obs)
    train, test = split_transitions(transitions)
    print(
        f"[real] loaded {load_info['n_rows']} rows from {load_info['zip_path']}::"
        f"{load_info['member']} (dropped {load_info['dropped_rows']})",
        flush=True,
    )
    print(
        f"[real] train transitions={len(train)} (last target {train[-1]['year_to']}), "
        f"test target years={[t['year_to'] for t in test]}",
        flush=True,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    params_csv = CsvAppender(ARTIFACTS_DIR / "real_parameters.csv", PARAM_FIELDS)
    pareto_csv = CsvAppender(ARTIFACTS_DIR / "real_pareto.csv", PARETO_FIELDS)
    pred_csv = CsvAppender(ARTIFACTS_DIR / "real_predictions.csv", PREDICTION_FIELDS)
    metrics_csv = CsvAppender(ARTIFACTS_DIR / "real_metrics.csv", METRIC_FIELDS)
    params_csv.reset()
    pareto_csv.reset()
    pred_csv.reset()
    metrics_csv.reset()

    methods = []

    # 1) Theory fit (train only)
    th = fit_theory(train)
    print(
        f"[real] theory s={th['s']:.6g} h={th['h']:.6g} train_mse={th['train_mse']:.6g}",
        flush=True,
    )
    methods.append(
        {"method": "theory", "seed": "", "predict_gap": make_theory_predictor(th["s"], th["h"])}
    )
    params_csv.append(
        {
            "method": "theory",
            "seed": "",
            "s": th["s"],
            "h": th["h"],
            "selected_index": "",
            "complexity": "",
            "raw_equation": "",
            "train_mse": th["train_mse"],
            "theory_fit_cost": th["cost"],
            "theory_fit_success": th["success"],
            "theory_fit_message": th["message"],
        }
    )

    # 2) Persistence (p stays at start value)
    persistence_train_mse = float(
        np.mean([(t["p_from"] - t["p_to"]) ** 2 for t in train])
    )
    methods.append(
        {"method": "persistence", "seed": "", "predict_gap": lambda x, gap: float(x)}
    )
    params_csv.append(
        {
            "method": "persistence",
            "seed": "",
            "s": "",
            "h": "",
            "selected_index": "",
            "complexity": "",
            "raw_equation": "",
            "train_mse": persistence_train_mse,
            "theory_fit_cost": "",
            "theory_fit_success": "",
            "theory_fit_message": "",
        }
    )

    # 3) PySR per seed
    for seed in SEEDS:
        print(f"[real] pysr seed={seed} maxsize={MAXSIZE} ...", flush=True)
        rows, selected = fit_and_select_seed(seed, train)
        for row in rows:
            pareto_csv.append({"seed": seed, **row})
        params_csv.append(
            {
                "method": f"pysr_seed_{seed}",
                "seed": seed,
                "s": "",
                "h": "",
                "selected_index": selected["pareto_index"],
                "complexity": selected["complexity"],
                "raw_equation": selected["raw_equation"],
                "train_mse": selected["train_mse"],
                "theory_fit_cost": "",
                "theory_fit_success": "",
                "theory_fit_message": "",
            }
        )
        _expr, eval_array = compile_equation(selected["raw_equation"])

        def _make_predict_gap(ea):
            def predict_gap(x, gap):
                return annual_step_equation(ea, x, int(gap))

            return predict_gap

        methods.append(
            {
                "method": f"pysr_seed_{seed}",
                "seed": seed,
                "predict_gap": _make_predict_gap(eval_array),
            }
        )
        print(
            f"[real] seed={seed} selected_index={selected['pareto_index']} "
            f"complexity={selected['complexity']} train_mse={selected['train_mse']:.6g} "
            f"equation={selected['raw_equation']}",
            flush=True,
        )

    # 4) Evaluate all methods on untouched test targets
    for m in methods:
        for mode, rows in (
            ("rolling_observed", rolling_observed(m["predict_gap"], test)),
            (
                "recursive_2005",
                recursive_from_2005(m["predict_gap"], years, p_obs),
            ),
        ):
            for r in rows:
                pred_csv.append(
                    {
                        "method": m["method"],
                        "seed": m["seed"],
                        "evaluation_mode": mode,
                        **r,
                    }
                )
            met = evaluate_metrics(rows)
            metrics_csv.append(
                {
                    "method": m["method"],
                    "seed": m["seed"],
                    "evaluation_mode": mode,
                    **met,
                }
            )
            print(
                f"[real] {m['method']} {mode} MAE={met['mae']:.6g} RMSE={met['rmse']:.6g}",
                flush=True,
            )

    print("[real] done; CSV files saved in artifacts/", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="EvoSR Loberg lake Eda real-data analysis")
    parser.add_argument("--zip", dest="zip_path", default=None, help="path to Dryad zip file")
    parser.add_argument(
        "--data-dir",
        dest="data_dir",
        default=str(RAW_DIR),
        help="directory searched for a zip containing the Eda CSV",
    )
    args = parser.parse_args(argv)
    run(zip_path=args.zip_path, data_dir=args.data_dir)


if __name__ == "__main__":
    main()

"""Make Korean, colorblind-friendly figures from existing EvoSR CSV files.

Reads:
    artifacts/real_predictions.csv
    artifacts/real_parameters.csv
    artifacts/main_runs.csv
    artifacts/pilot_pareto.csv
    real.load_series() for the measured Loberg lake series

Writes:
    artifacts/loberg.png
    artifacts/structure.png
    artifacts/synthetic.png

Usage:
    python figures.py            # all three figures
    python figures.py --only loberg
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

import core  # noqa: E402
import real  # noqa: E402

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
DPI = 300

# Okabe-Ito colorblind-friendly palette.
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#7F7F7F"
BLACK = "#000000"

SEED_COLORS = [BLUE, ORANGE, GREEN, VERMILLION, PURPLE, SKY]


def _setup_style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    preferred = [
        n
        for n in ("Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR")
        if n in names
    ]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": preferred + ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": DPI,
            "figure.dpi": 150,
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run the matching experiment first")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _num(row: dict, key: str) -> float:
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return math.nan


def _method_order(method: str):
    if method == "theory":
        return (0, 0)
    if method == "persistence":
        return (1, 0)
    if method.startswith("pysr_seed_"):
        try:
            return (2, int(method.rsplit("_", 1)[1]))
        except ValueError:
            return (2, 999)
    return (3, 0)


def _method_label(method: str, theory_s=None, theory_h=None) -> str:
    if method == "theory":
        if theory_s is not None and theory_h is not None:
            return f"이론 적합 (s={theory_s:.3f}, h={theory_h:.3f})"
        return "이론 적합"
    if method == "persistence":
        return "변화 없음 (지속)"
    if method.startswith("pysr_seed_"):
        return f"PySR 시드 {method.rsplit('_', 1)[1]}"
    return method


def _finite_values(*arrays):
    vals = []
    for arr in arrays:
        a = np.asarray(arr, dtype=float).ravel()
        vals.extend(a[np.isfinite(a)].tolist())
    return vals


def _decimal_log_ticks(ax):
    """Use plain decimal tick text so no U+2212 glyph is needed."""
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _pos: np.format_float_positional(float(v), trim="-"))
    )
    ax.yaxis.set_minor_formatter(NullFormatter())


def _save(fig, path: Path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    preview_dir = ROOT / "tmp"
    preview_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_dir / path.name, dpi=65, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path} and tmp/{path.name}", flush=True)


# ---------------------------------------------------------------------------
# Figure 1: measured series and rolling forecasts
# ---------------------------------------------------------------------------

def figure_loberg():
    years, p, _info = real.load_series()
    predictions = _read_csv(ARTIFACTS_DIR / "real_predictions.csv")
    params = _read_csv(ARTIFACTS_DIR / "real_parameters.csv")

    theory_row = next((r for r in params if r.get("method") == "theory"), None)
    theory_s = _num(theory_row, "s") if theory_row else None
    theory_h = _num(theory_row, "h") if theory_row else None

    rolling = [r for r in predictions if r.get("evaluation_mode") == "rolling_observed"]
    methods = sorted({r["method"] for r in rolling}, key=_method_order)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        years,
        p,
        "o",
        color=BLACK,
        markersize=5,
        label="측정값",
        zorder=6,
    )

    ax.axvline(2005, color=GRAY, linestyle="--", linewidth=1.2, zorder=1)
    ax.annotate(
        "2005년\n훈련/평가 구분",
        xy=(2005, 0.02),
        xytext=(2005 + 0.25, 0.02),
        fontsize=9,
        color="#444444",
        va="bottom",
    )

    handles = []
    labels = []
    seed_index = 0
    method_colors = {}
    for method in methods:
        rows = sorted(
            [r for r in rolling if r["method"] == method],
            key=lambda r: _num(r, "year_to"),
        )
        if not rows:
            continue
        if method == "theory":
            color, linestyle, linewidth, marker = BLACK, "-", 2.4, "s"
        elif method == "persistence":
            color, linestyle, linewidth, marker = GRAY, "--", 1.8, "x"
        else:
            color = SEED_COLORS[seed_index % len(SEED_COLORS)]
            seed_index += 1
            linestyle, linewidth, marker = "-", 1.3, "o"
        method_colors[method] = color

        first = True
        for r in rows:
            year_from = _num(r, "year_from")
            year_to = _num(r, "year_to")
            p_start = _num(r, "p_start")
            p_pred = _num(r, "p_pred")
            ax.plot(
                [year_from, year_to],
                [p_start, p_pred],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=0.9,
                zorder=4,
                label=_method_label(method, theory_s, theory_h) if first else None,
            )
            ax.plot(
                year_to,
                p_pred,
                marker=marker,
                color=color,
                markersize=5,
                linestyle="none",
                zorder=5,
            )
            first = False
        handles.append(
            plt.Line2D(
                [0],
                [0],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                marker=marker,
                markersize=5,
            )
        )
        labels.append(_method_label(method, theory_s, theory_h))

    ax.set_xlabel("연도 (년)")
    ax.set_ylabel("담수형 대립유전자 빈도 (0–1)")
    ax.set_title("Loberg 호수 Eda 담수형 대립유전자 빈도와 2005년 이후 예측")
    ax.set_ylim(0.42, 1.0)
    ax.set_xlim(float(np.min(years)) - 1.0, float(np.max(years)) + 1.0)
    ax.set_xticks(sorted({int(y) for y in years}))
    ax.tick_params(axis="x", rotation=45)

    inset = ax.inset_axes([0.58, 0.12, 0.37, 0.30])
    inset.plot(years, p, "o", color=BLACK, markersize=3, zorder=6)
    for method in methods:
        color = method_colors.get(method, GRAY)
        mrows = sorted(
            [r for r in rolling if r["method"] == method],
            key=lambda r: _num(r, "year_to"),
        )
        for r in mrows:
            yf = _num(r, "year_from")
            yt = _num(r, "year_to")
            if yt < 2005:
                continue
            inset.plot(
                [yf, yt],
                [_num(r, "p_start"), _num(r, "p_pred")],
                color=color,
                linewidth=1.0,
                alpha=0.9,
                zorder=4,
            )
            inset.plot(yt, _num(r, "p_pred"), marker="o", color=color, markersize=3, linestyle="none", zorder=5)
    inset.set_xlim(2004.5, 2010.5)
    inset.set_ylim(0.92, 1.0)
    inset.set_title("2005–2010 예측 확대", fontsize=9)
    inset.tick_params(labelsize=8)

    handles = [plt.Line2D([0], [0], color=BLACK, marker="o", linestyle="none", markersize=5)] + handles
    labels = ["측정값"] + labels
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    _save(fig, ARTIFACTS_DIR / "loberg.png")


# ---------------------------------------------------------------------------
# Figure 2: annual change curves g(p)
# ---------------------------------------------------------------------------

def figure_structure():
    years, p, _info = real.load_series()
    transitions = real.build_transitions(years, p)
    train, _test = real.split_transitions(transitions)

    params = _read_csv(ARTIFACTS_DIR / "real_parameters.csv")
    theory_row = next((r for r in params if r.get("method") == "theory"), None)
    if theory_row is None:
        raise ValueError("real_parameters.csv has no theory row")
    s = _num(theory_row, "s")
    h = _num(theory_row, "h")

    seed_rows = sorted(
        [r for r in params if str(r.get("method", "")).startswith("pysr_seed_")],
        key=lambda r: _method_order(r["method"]),
    )

    # Keep away from exact endpoints to avoid division by zero in equations.
    grid = np.linspace(0.001, 0.999, 500)

    fig, ax = plt.subplots(figsize=(11, 7))

    obs_x = np.array([t["p_from"] for t in train], dtype=float)
    obs_y = np.array(
        [(t["p_to"] - t["p_from"]) / float(t["gap"]) for t in train], dtype=float
    )
    ax.plot(
        obs_x,
        obs_y,
        "o",
        color=BLACK,
        markersize=6,
        label="훈련 관측값 (연간 환산)",
        zorder=6,
    )

    theory_curve = core.theory_delta(grid, s, h)
    ax.plot(
        grid,
        theory_curve,
        color=BLACK,
        linewidth=2.4,
        label=f"이론 적합 (s={s:.3f}, h={h:.3f})",
        zorder=5,
    )

    for i, row in enumerate(seed_rows):
        raw = row.get("raw_equation", "")
        try:
            _expr, eval_array = real.compile_equation(raw)
            curve = eval_array(grid)
        except Exception as exc:
            print(f"skip equation for {row.get('method')}: {exc}", flush=True)
            continue
        seed = row.get("method", "").rsplit("_", 1)[-1]
        ax.plot(
            grid,
            curve,
            color=SEED_COLORS[i % len(SEED_COLORS)],
            linewidth=1.3,
            alpha=0.9,
            label=f"PySR 시드 {seed}",
            zorder=3,
        )

    ax.axvline(0.0, color=GRAY, linestyle=":", linewidth=1.0)
    ax.axvline(1.0, color=GRAY, linestyle=":", linewidth=1.0)

    ax.axhline(0.0, color="#BBBBBB", linewidth=0.8, zorder=1)
    ax.set_xlabel("담수형 대립유전자 빈도 (0–1)")
    ax.set_ylabel("1년당 p 변화량 g(p)")
    ax.set_title("연간 변화 곡선 선택된 방정식과 이론 적합")
    ax.set_xlim(-0.02, 1.02)

    ax.set_ylim(-0.025, 0.145)
    ax.text(
        0.02,
        0.98,
        "일부 곡선은 상한 밖이며 p=0에서 특이점이 있다.",
        transform=ax.transAxes,
        fontsize=9,
        color="#444444",
        va="top",
    )

    fig.legend(
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    _save(fig, ARTIFACTS_DIR / "structure.png")


# ---------------------------------------------------------------------------
# Figure 3: synthetic held-out error and pilot complexity panel
# ---------------------------------------------------------------------------

def figure_synthetic():
    main_rows = _read_csv(ARTIFACTS_DIR / "main_runs.csv")
    pilot_rows = _read_csv(ARTIFACTS_DIR / "pilot_pareto.csv")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: held-out RMSE by n and noise, all repeats.
    n_values = sorted({int(float(r["n"])) for r in main_rows if r.get("n")})
    noise_order = ["clean", "binomial_2x50"]
    noise_label = {"clean": "잡음 없음", "binomial_2x50": "이항 잡음 (100개 유전자 복제)"}
    noise_color = {"clean": BLUE, "binomial_2x50": ORANGE}
    x_pos = {n: i + 1 for i, n in enumerate(n_values)}
    offsets = {"clean": -0.12, "binomial_2x50": 0.12}

    plotted_any = False
    labelled = set()
    for noise in noise_order:
        for n in n_values:
            group = [
                r
                for r in main_rows
                if r.get("noise") == noise and int(float(r["n"])) == n
            ]
            group.sort(key=lambda r: _num(r, "seed"))
            values = [_num(r, "heldout_delta_rmse") for r in group]
            xs = []
            ys = []
            for j, value in enumerate(values):
                if not np.isfinite(value) or value <= 0.0:
                    continue
                jitter = 0.0
                if len(values) > 1:
                    jitter = float(np.linspace(-0.04, 0.04, len(values))[j])
                xs.append(x_pos[n] + offsets[noise] + jitter)
                ys.append(value)
            if xs:
                ax_a.scatter(
                    xs,
                    ys,
                    s=70,
                    color=noise_color[noise],
                    edgecolors="white",
                    linewidths=0.8,
                    alpha=0.9,
                    label=noise_label[noise] if noise not in labelled else None,
                    zorder=4,
                )
                labelled.add(noise)
                plotted_any = True

    if plotted_any:
        ax_a.set_yscale("log")
        _decimal_log_ticks(ax_a)
        ax_a.set_xticks([x_pos[n] for n in n_values])
        ax_a.set_xticklabels([str(n) for n in n_values])
        ax_a.set_xlabel("훈련 표본 수 n (개)")
        ax_a.set_ylabel("평가 오차 (RMSE, 작을수록 좋음)")
        ax_a.set_title("표본 수와 잡음에 따른 평가 오차")
        ax_a.legend(frameon=False, loc="upper right")
    else:
        ax_a.text(
            0.5,
            0.5,
            "자료 없음",
            transform=ax_a.transAxes,
            ha="center",
            va="center",
            fontsize=12,
        )
        ax_a.set_axis_off()

    # Panel B: pilot Pareto rows for seed 71, maxsize 17.
    selected = [
        r
        for r in pilot_rows
        if str(r.get("seed")) == "71" and str(r.get("maxsize")) == "17"
    ]
    selected.sort(key=lambda r: _num(r, "complexity"))
    if selected:
        complexity = np.array([_num(r, "complexity") for r in selected], dtype=float)
        train_rmse = np.array([_num(r, "train_rmse") for r in selected], dtype=float)
        val_rmse = np.array([_num(r, "validation_rmse") for r in selected], dtype=float)
        ax_b.plot(
            complexity,
            train_rmse,
            "o-",
            color=BLUE,
            linewidth=1.5,
            markersize=6,
            label="훈련 오차",
        )
        ax_b.plot(
            complexity,
            val_rmse,
            "s-",
            color=ORANGE,
            linewidth=1.5,
            markersize=6,
            label="검증 오차",
        )
        positive = [
            v
            for v in np.concatenate([train_rmse, val_rmse])
            if np.isfinite(v) and v > 0.0
        ]
        if positive:
            ax_b.set_yscale("log")
            _decimal_log_ticks(ax_b)
        ax_b.set_xlabel("복잡도 (클수록 복잡)")
        ax_b.set_ylabel("훈련·검증 오차 (RMSE, 작을수록 좋음)")
        ax_b.set_title("복잡도별 훈련·검증 오차 (시드 71, maxsize 17)")
        ax_b.legend(frameon=False, loc="lower left")
    else:
        ax_b.text(
            0.5,
            0.5,
            "자료 없음",
            transform=ax_b.transAxes,
            ha="center",
            va="center",
            fontsize=12,
        )
        ax_b.set_axis_off()

    fig.tight_layout()
    _save(fig, ARTIFACTS_DIR / "synthetic.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make EvoSR figures")
    parser.add_argument(
        "--only",
        choices=["loberg", "structure", "synthetic"],
        default=None,
        help="make only one figure (default: all)",
    )
    args = parser.parse_args(argv)
    _setup_style()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "loberg"):
        figure_loberg()
    if args.only in (None, "structure"):
        figure_structure()
    if args.only in (None, "synthetic"):
        figure_synthetic()


if __name__ == "__main__":
    main()

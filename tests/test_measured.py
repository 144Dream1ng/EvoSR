import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import measured  # noqa: E402


def test_loberg_raw_has_expected_shape_and_validation():
    raw = measured.read_loberg_raw()
    assert len(raw) == 28
    assert set(raw.columns) >= {"year", "EDAFF", "EDAFM", "EDAMM", "EDAFcount", "EDATotcount"}
    validated = measured.validate_loberg_counts(raw)
    assert bool(validated["eda_f_count_valid"].all())
    assert bool(validated["eda_tot_count_valid"].all())


def test_build_loberg_observed_only():
    frame = measured.build_loberg()
    assert list(frame.columns) == ["year", "n", "p", "gap", "genotypes", "fish_n"]
    assert len(frame) == 10
    assert frame["year"].is_monotonic_increasing
    assert frame["year"].min() == 1992
    assert frame["year"].max() == 2010
    assert frame["n"].min() > 0
    assert np.all((frame["p"] >= 0.0) & (frame["p"] <= 1.0))
    # Observed years only: no 1983-1991 interpolated block.
    assert 1983 not in set(frame["year"])
    assert 1993 not in set(frame["year"])


def test_loberg_validation_counts():
    raw = measured.read_loberg_raw()
    mask = measured.loberg_observed_mask(raw)
    assert int(mask.sum()) == 10
    for _, row in raw[mask].iterrows():
        assert row["EDAFcount"] == 2 * row["EDAFF"] + row["EDAFM"]
        assert row["EDATotcount"] == 2 * (row["EDAFF"] + row["EDAFM"] + row["EDAMM"])


def test_loberg_missingness():
    missing = measured.loberg_missingness()
    assert missing["total_rows"] == 28
    assert missing["observed_rows"] == 10
    assert missing["missing_rows"] == 18
    assert missing["mismatched_observed_rows"] == 0
    assert 1993 in missing["missing_years"]
    assert 1992 in missing["observed_years"]


def test_loberg_gaps():
    frame = measured.build_loberg()
    gaps = frame["gap"].tolist()
    assert gaps[0] == 0
    assert all(g >= 0 for g in gaps)
    # 1992 -> 1994 is a two-year gap.
    assert int(frame.loc[frame["year"] == 1994, "gap"].iloc[0]) == 2


def test_loberg_genotypes_format():
    frame = measured.build_loberg()
    assert frame["genotypes"].str.match(r"^\d+,\d+,\d+$").all()


def test_f2_peak_summary():
    summary = measured.f2_peak_summary()
    assert summary["marker"] == "chrIV:12815024"
    assert summary["n_total"] == 224
    assert summary["n_with_genotype"] == 208
    assert summary["n_missing_genotype"] == 16
    assert summary["genotype_counts"] == {"1": 55, "2": 99, "3": 54}
    assert abs(summary["freshwater_allele_frequency"] - 0.49759615384615385) < 1e-12
    assert abs(summary["weighted_freshwater_frequency"] - 0.5904684032914201) < 1e-12
    assert summary["relative_fitness_by_genotype"]["3"] == 1.0
    assert summary["relative_fitness_by_genotype"]["1"] < summary["relative_fitness_by_genotype"]["3"]
    for genotype, mean_value in summary["actual_mean_fitness_by_genotype"].items():
        assert np.isfinite(mean_value)


def test_f3_filters_and_counts():
    summary = measured.f3_peak_summary()
    assert summary["parentage_rows"] == 498
    assert summary["assigned_n"] == 474
    assert summary["valid_n"] == 447
    assert summary["excluded_n"] == 27
    assert summary["genotype_counts_valid"] == {"AA": 66, "AC": 241, "CC": 140}
    assert summary["freshwater_allele_frequency"] > 0.5
    assert summary["comparison_with_r"]["forced_match"] is False
    assert summary["frequency_weighted_by_assigned_n_is_diagnostic_not_estimator"] is True
    assert summary["r_reference"]["counts"] == {"AA": 66, "AC": 241, "CC": 139, "NA": 28}


def test_f3_exclusion_reasons():
    summary = measured.f3_peak_summary()
    reasons = summary["exclusion_reasons"]
    assert reasons["genotype_probability_below_threshold"] == 27
    assert reasons["genotype_missing"] == 0
    assert summary["parentage_exclusions"]["total_excluded"] == 24


def test_pond_summary_structure():
    summary = measured.build_pond_summary()
    assert set(summary) >= {"loberg", "f2", "f3", "comparison"}
    assert "missingness" in summary["loberg"]
    assert summary["comparison"]["forced_match"] is False
    assert summary["f3"]["valid_n"] == 447


def test_cli_builds_artifacts(tmp_path, monkeypatch):
    # Run in a temporary root is not required; just ensure main returns 0
    # and writes the default artifacts in the project root.
    root = measured.ROOT
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    assert measured.main([]) == 0
    assert (artifacts / "loberg.csv").exists()
    assert (artifacts / "pond.json").exists()
    pond = json.loads((artifacts / "pond.json").read_text(encoding="utf-8"))
    assert pond["f3"]["valid_n"] == 447
    lobeberg = pd.read_csv(artifacts / "loberg.csv")
    assert list(lobeberg.columns) == ["year", "n", "p", "gap", "genotypes", "fish_n"]
    assert len(lobeberg) == 10

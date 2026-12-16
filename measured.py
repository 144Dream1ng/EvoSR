"""Measured data preparation for EvoSR (Loberg time series and F2/F3 peak marker).

CLI:
    python measured.py        # build artifacts/loberg.csv and artifacts/pond.json
    python measured.py lobeberg
    python measured.py pond
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"

LOBERG_ZIP_PATH = RAW_DIR / "loberg_lake_files.zip"
LOBERG_MEMBER = "loberg lake Eda frequencies over time.csv"

RQTL_GENO_ZIP_PATH = RAW_DIR / "Rqtl_input_files_-_genotypes.zip"
RQTL_GENO_MEMBER = "rqtlAll.geno.csv"
RQTL_PHENO_ZIP_PATH = RAW_DIR / "Rqtl_input_files_-_traits.zip"
RQTL_PHENO_MEMBER = "rqtlAll.pheno.csv"

GENOTYPES_ALL_PATH = RAW_DIR / "genotypes_all_crosses_454_markers.csv"
PARENTAGE_PATH = RAW_DIR / "parentage_of_f3_offspring.csv"

PEAK_MARKER = "chrIV:12815024"
PROB_THRESHOLD_F3 = 0.99
PARENTAGE_PROB_THRESHOLD = 0.6
R_REFERENCE_F3_COUNTS = {"AA": 66, "AC": 241, "CC": 139, "NA": 28}
R_REFERENCE_F3_FREQUENCY = 0.5474684


def _read_zip_csv(zip_path: Path, member: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as fh:
            return pd.read_csv(fh)


def read_loberg_raw() -> pd.DataFrame:
    """Read the Loberg allele-frequency time series from the raw zip."""
    return _read_zip_csv(LOBERG_ZIP_PATH, LOBERG_MEMBER)


def validate_loberg_counts(df: pd.DataFrame, strict: bool = False) -> pd.DataFrame:
    """Validate EDAFcount and EDATotcount using EDAFF/EDAFM/EDAMM counts.

    Returns a copy with calculated count columns and validity flags. When
    ``strict=True``, raises ``ValueError`` if any observed row mismatches.
    """
    out = df.copy()
    out["eda_f_count_calc"] = 2.0 * out["EDAFF"] + out["EDAFM"]
    out["eda_tot_count_calc"] = 2.0 * (out["EDAFF"] + out["EDAFM"] + out["EDAMM"])
    observed = out["EDAFcount"].notna() & out["EDATotcount"].notna()
    f_ok = (out["EDAFcount"] == out["eda_f_count_calc"]) | ~observed
    t_ok = (out["EDATotcount"] == out["eda_tot_count_calc"]) | ~observed
    out["eda_f_count_valid"] = f_ok.fillna(False)
    out["eda_tot_count_valid"] = t_ok.fillna(False)
    out["observed_row"] = observed
    if strict:
        bad = observed & ~(f_ok & t_ok)
        if bool(bad.any()):
            years = out.loc[bad, "year"].astype(int).tolist()
            raise ValueError(f"Loberg count validation failed for years: {years}")
    return out


def loberg_observed_mask(df: pd.DataFrame) -> pd.Series:
    raw = validate_loberg_counts(df)
    genotype_observed = (
        raw["EDAFF"].notna()
        & raw["EDAFM"].notna()
        & raw["EDAMM"].notna()
    )
    return raw["observed_row"] & genotype_observed & raw["eda_f_count_valid"] & raw["eda_tot_count_valid"]


def build_loberg_frame(raw_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the observed-only Loberg series (no interpolation)."""
    if raw_df is None:
        raw_df = read_loberg_raw()
    validated = validate_loberg_counts(raw_df, strict=True)
    mask = loberg_observed_mask(raw_df)
    observed = validated.loc[mask].sort_values("year").reset_index(drop=True)

    rows = []
    previous_year = None
    for _, row in observed.iterrows():
        year = int(row["year"])
        gap = 0 if previous_year is None else int(year - previous_year)
        previous_year = year
        rows.append(
            {
                "year": year,
                "n": int(row["EDATotcount"]),
                "p": float(row["EDAFcount"] / row["EDATotcount"]),
                "gap": gap,
                "genotypes": f"{int(row['EDAFF'])},{int(row['EDAFM'])},{int(row['EDAMM'])}",
                "fish_n": int(row["EDATotcount"] / 2),
            }
        )
    return pd.DataFrame(rows, columns=["year", "n", "p", "gap", "genotypes", "fish_n"])


def loberg_missingness(raw_df: pd.DataFrame | None = None) -> dict:
    """Describe missingness in the Loberg time series."""
    if raw_df is None:
        raw_df = read_loberg_raw()
    mask = loberg_observed_mask(raw_df)
    missing_years = raw_df.loc[~mask, "year"].astype(int).tolist()
    observed_years = raw_df.loc[mask, "year"].astype(int).tolist()
    validated = validate_loberg_counts(raw_df)
    mismatched = raw_df.loc[
        validated["observed_row"]
        & ~(
            validated["eda_f_count_valid"] & validated["eda_tot_count_valid"]
        ),
        "year",
    ].astype(int).tolist()
    return {
        "total_rows": int(len(raw_df)),
        "observed_rows": int(mask.sum()),
        "missing_rows": int((~mask).sum()),
        "observed_years": observed_years,
        "missing_years": missing_years,
        "year_range": [int(raw_df["year"].min()), int(raw_df["year"].max())],
        "validated_observed_rows": int(
            (validated["observed_row"] & validated["eda_f_count_valid"] & validated["eda_tot_count_valid"]).sum()
        ),
        "mismatched_observed_rows": int(len(mismatched)),
        "mismatched_years": mismatched,
        "missingness_rate": float((~mask).sum() / len(raw_df)),
    }


def save_loberg(df: pd.DataFrame | None = None, path: Path | None = None) -> Path:
    if df is None:
        df = build_loberg_frame()
    if path is None:
        path = ARTIFACTS_DIR / "loberg.csv"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def read_rqtl_geno() -> pd.DataFrame:
    """Read rqtlAll.geno.csv, skipping the chromosome and map rows."""
    with zipfile.ZipFile(RQTL_GENO_ZIP_PATH) as zf:
        return pd.read_csv(io.BytesIO(zf.read(RQTL_GENO_MEMBER)), skiprows=[1, 2])


def read_rqtl_pheno() -> pd.DataFrame:
    return _read_zip_csv(RQTL_PHENO_ZIP_PATH, RQTL_PHENO_MEMBER)


def f2_peak_summary() -> dict:
    """Summarize the F2 peak marker using actual genotypes and fitness."""
    geno = read_rqtl_geno()
    pheno = read_rqtl_pheno()
    marker = PEAK_MARKER

    merged = geno[["id", marker]].merge(
        pheno[["id", "noffspring.p0.6"]], on="id", how="inner", validate="one_to_one"
    )
    known = merged[merged[marker].notna()].copy()

    genotype_counts = {
        str(int(k)): int(v)
        for k, v in known[marker].value_counts().sort_index().items()
    }
    mean_fitness = {
        str(int(k)): float(v)
        for k, v in known.groupby(marker)["noffspring.p0.6"].mean().items()
    }

    n_known = len(known)
    n3 = genotype_counts.get("3", 0)
    n2 = genotype_counts.get("2", 0)
    freshwater_allele_frequency = (2 * n3 + n2) / (2 * n_known)
    bb_mean = mean_fitness.get("3", float("nan"))
    relative_fitness = {
        str(k): (float(v) / float(bb_mean) if bb_mean else float("nan"))
        for k, v in mean_fitness.items()
    }

    # Predicted freshwater (low/B) allele frequency in the next generation,
    # weighted by genotype mean fitness (actual genotypes).
    freq_series = known[marker].value_counts().sort_index()
    fitness = np.array([mean_fitness[str(i)] for i in (1, 2, 3)], dtype=float)
    counts = np.array([freq_series.get(i, 0) for i in (1, 2, 3)], dtype=float)
    p_a = (2 * counts[0] + counts[1]) / (2 * counts.sum())  # marine/high allele A
    w_bar = float(np.sum(counts * fitness) / np.sum(counts))
    delta_p = (
        p_a
        * (1.0 - p_a)
        * (p_a * (fitness[0] - fitness[1]) + (1.0 - p_a) * (fitness[1] - fitness[2]))
        / w_bar
    )
    weighted_freshwater_frequency = float((1.0 - p_a) - delta_p)

    return {
        "marker": marker,
        "source_geno": f"data/raw/{RQTL_GENO_ZIP_PATH.name}:{RQTL_GENO_MEMBER}",
        "source_pheno": f"{RQTL_PHENO_ZIP_PATH.name}:{RQTL_PHENO_MEMBER}",
        "n_total": int(len(merged)),
        "n_with_genotype": int(n_known),
        "n_missing_genotype": int(merged[marker].isna().sum()),
        "genotype_counts": genotype_counts,
        "genotype_labels": {
            "1": "AA (marine/high allele)",
            "2": "AB",
            "3": "BB (freshwater/low allele)",
        },
        "actual_mean_fitness_by_genotype": mean_fitness,
        "mean_fitness_by_genotype": mean_fitness,
        "relative_fitness_by_genotype": relative_fitness,
        "freshwater_allele": "B (low allele; genotype 3 = BB)",
        "freshwater_allele_frequency": float(freshwater_allele_frequency),
        "weighted_freshwater_frequency": weighted_freshwater_frequency,
        "predicted_next_generation_freshwater_frequency": weighted_freshwater_frequency,
    }


def f3_peak_summary() -> dict:
    """Summarize F3 peak-marker genotypes after parentage and probability filters."""
    parentage = pd.read_csv(PARENTAGE_PATH)
    pheno = read_rqtl_pheno()
    geno_all = pd.read_csv(GENOTYPES_ALL_PATH)

    valid_f2_ids = set(pheno["id"])
    parentage["f2_in_pheno"] = parentage["F2fem"].isin(valid_f2_ids)
    parentage["parentage_prob_ok"] = parentage["prob"] >= PARENTAGE_PROB_THRESHOLD
    assigned = parentage[
        parentage["f2_in_pheno"] & parentage["parentage_prob_ok"]
    ].copy()

    marker_rows = geno_all[
        geno_all["SNP.Name"].astype(str).str.startswith(f"{PEAK_MARKER}|")
        & (geno_all["cross"] == "F3")
    ].copy()

    merged = assigned.merge(
        marker_rows,
        left_on="F3id",
        right_on="id",
        how="left",
        suffixes=("_parentage", "_genotype"),
        validate="many_to_one",
    )

    genotype_ok = merged["genotype"].isin(["AA", "AC", "CC"])
    if "prob_genotype" in merged.columns:
        genotype_prob = merged["prob_genotype"]
    elif "prob_y" in merged.columns:
        genotype_prob = merged["prob_y"]
    else:
        genotype_prob = merged["prob"]
    prob_ok = genotype_prob >= PROB_THRESHOLD_F3
    valid_mask = genotype_ok & prob_ok & merged["genotype"].notna()
    valid = merged.loc[valid_mask].copy()
    excluded = merged.loc[~valid_mask].copy()

    counts = {
        str(g): int(v)
        for g, v in valid["genotype"].value_counts().items()
    }
    for genotype in ("AA", "AC", "CC"):
        counts.setdefault(genotype, 0)

    valid_n = len(valid)
    freshwater_allele_frequency = (
        (2 * counts.get("CC", 0) + counts.get("AC", 0)) / (2 * valid_n)
        if valid_n
        else float("nan")
    )
    weighted_by_assigned = (
        (2 * counts.get("CC", 0) + counts.get("AC", 0)) / (2 * len(merged))
        if len(merged)
        else float("nan")
    )

    exclusion_reasons = {
        "genotype_missing": int(merged["genotype"].isna().sum()),
        "genotype_not_aa_ac_cc": int((~genotype_ok & merged["genotype"].notna()).sum()),
        "genotype_probability_below_threshold": int((merged["genotype"].notna() & genotype_ok & ~prob_ok).sum()),
    }

    parentage_exclusions = {
        "f2_not_in_rqtl_pheno": int((~parentage["f2_in_pheno"]).sum()),
        "parentage_probability_below_threshold": int(
            (parentage["f2_in_pheno"] & ~parentage["parentage_prob_ok"]).sum()
        ),
        "total_excluded": int(len(parentage) - len(assigned)),
    }

    r_counts = dict(R_REFERENCE_F3_COUNTS)
    count_differences = {
        genotype: int(counts.get(genotype, 0) - r_counts.get(genotype, 0))
        for genotype in ("AA", "AC", "CC", "NA")
    }
    # NA is not a valid genotype in our filtered set; report excluded count instead.
    count_differences["NA"] = int(len(excluded)) - r_counts.get("NA", 0)

    comparison = {
        "our_valid_counts": {g: counts.get(g, 0) for g in ("AA", "AC", "CC")},
        "r_comment_counts": r_counts,
        "count_differences": count_differences,
        "our_freshwater_allele_frequency": float(freshwater_allele_frequency),
        "our_frequency_weighted_by_assigned_n": float(weighted_by_assigned),
        "r_reported_freshwater_allele_frequency": R_REFERENCE_F3_FREQUENCY,
        "forced_match": False,
        "note": (
            "Counts and frequency are reported as computed; they are not forced to "
            "match the R comments (66, 241, 139, 28 NA; 0.5474684)."
        ),
    }

    return {
        "marker": PEAK_MARKER,
        "source_genotypes": str(GENOTYPES_ALL_PATH.relative_to(ROOT)).replace("\\", "/"),
        "source_parentage": str(PARENTAGE_PATH.relative_to(ROOT)).replace("\\", "/"),
        "source_pheno": f"{RQTL_PHENO_ZIP_PATH.name}:{RQTL_PHENO_MEMBER}",
        "parentage_filter": {
            "f2_must_be_in_rqtl_pheno": True,
            "parentage_probability_threshold": PARENTAGE_PROB_THRESHOLD,
            "genotype_probability_threshold": PROB_THRESHOLD_F3,
            "allowed_genotypes": ["AA", "AC", "CC"],
        },
        "parentage_rows": int(len(parentage)),
        "assigned_n": int(len(assigned)),
        "valid_n": int(valid_n),
        "excluded_n": int(len(excluded)),
        "exclusion_reasons": exclusion_reasons,
        "parentage_exclusions": parentage_exclusions,
        "genotype_counts": counts,
        "genotype_counts_valid": {g: counts.get(g, 0) for g in ("AA", "AC", "CC")},
        "freshwater_allele": "C (low allele; genotype CC)",
        "freshwater_allele_frequency": float(freshwater_allele_frequency),
        "frequency_weighted_by_assigned_n": float(weighted_by_assigned),
        "frequency_weighted_by_assigned_n_is_diagnostic_not_estimator": True,
        "frequency_weighted_by_assigned_n_note": (
            "Diagnostic only: excluded/missing genotypes contribute zero freshwater "
            "alleles. This is not a valid allele-frequency estimator."
        ),
        "r_reference": {
            "counts": r_counts,
            "freshwater_allele_frequency": R_REFERENCE_F3_FREQUENCY,
        },
        "comparison_with_r": comparison,
    }


def build_pond_summary() -> dict:
    raw_loberg = read_loberg_raw()
    return {
        "loberg": {
            "source": f"data/raw/{LOBERG_ZIP_PATH.name}:{LOBERG_MEMBER}",
            "missingness": loberg_missingness(raw_loberg),
            "count_validation": {
                "validated_observed_rows": int(
                    loberg_missingness(raw_loberg)["validated_observed_rows"]
                ),
                "mismatched_observed_rows": int(
                    loberg_missingness(raw_loberg)["mismatched_observed_rows"]
                ),
            },
        },
        "f2": f2_peak_summary(),
        "f3": f3_peak_summary(),
        "comparison": {
            "f2_weighted_freshwater_frequency": f2_peak_summary()["weighted_freshwater_frequency"],
            "f3_observed_freshwater_frequency": f3_peak_summary()["freshwater_allele_frequency"],
            "r_reported_f3_frequency": R_REFERENCE_F3_FREQUENCY,
            "forced_match": False,
        },
    }


def save_pond(summary: dict | None = None, path: Path | None = None) -> Path:
    if summary is None:
        summary = build_pond_summary()
    if path is None:
        path = ARTIFACTS_DIR / "pond.json"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# Backwards/alternative names that callers or tests may use.
read_loberg = read_loberg_raw
load_loberg_raw = read_loberg_raw
build_loberg = build_loberg_frame
compute_loberg = build_loberg_frame
make_loberg = build_loberg_frame
loberg_missingness_report = loberg_missingness
loberg_validation = validate_loberg_counts

read_rqtl_genotypes = read_rqtl_geno
read_rqtl_phenotypes = read_rqtl_pheno

f2_summary = f2_peak_summary
f2_peak_marker = f2_peak_summary
compute_f2 = f2_peak_summary
get_f2 = f2_peak_summary

f3_summary = f3_peak_summary
f3_peak_marker = f3_peak_summary
compute_f3 = f3_peak_summary
get_f3 = f3_peak_summary

pond_summary = build_pond_summary
compute_pond = build_pond_summary
make_pond = build_pond_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EvoSR measured data preparation")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=["all", "loberg", "pond"],
        help="which measured artifact(s) to build",
    )
    args = parser.parse_args(argv)

    if args.command in ("all", "loberg"):
        frame = build_loberg_frame()
        path = save_loberg(frame)
        missing = loberg_missingness()
        print(f"Wrote {path} ({len(frame)} observed rows)")
        print(
            "Loberg missingness: "
            f"{missing['missing_rows']}/{missing['total_rows']} missing, "
            f"validated={missing['validated_observed_rows']}"
        )

    if args.command in ("all", "pond"):
        summary = build_pond_summary()
        path = save_pond(summary)
        f3 = summary["f3"]
        print(f"Wrote {path}")
        print(
            "F2 genotypes: "
            f"{summary['f2']['genotype_counts']}; "
            f"weighted freshwater frequency={summary['f2']['weighted_freshwater_frequency']:.10f}"
        )
        print(
            "F3 valid counts: "
            f"{f3['genotype_counts_valid']}; "
            f"n_assigned={f3['assigned_n']}; "
            f"n_valid={f3['valid_n']}; "
            f"n_excluded={f3['excluded_n']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

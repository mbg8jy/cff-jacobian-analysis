#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate and merge experimental DVCS cross-section tables.

The script reads the CSV tables in this folder, checks that the needed
kinematics and cross-section/error columns are present, patches known missing
2017 systematic uncertainties from the official HEPData tables, and writes a
single long-form CSV with derived total uncertainties and BSA values.

Notes on source metadata
------------------------
The 2022 table distributed here has an empty ``k`` column and reports the
momentum-transfer offset t' = t - t_min rather than the physical t used by the
BKM implementation.  The fill below uses the 2022 paper's binning table: each
row is matched to the nearest nominal 2022 setting in the (x_B, Q^2) plane,
``k`` is filled with that setting's reported beam energy E_b, and the physical
t is reconstructed as t = t_min + t'.

The 2017 table distributed here has blank systematic uncertainty columns.  The
official HEPData tables report an uncorrelated systematic percentage for each
kinematic table; the script multiplies each reported cross section by that
percentage to obtain the absolute systematic uncertainty.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

MASS_PROTON_GEV = 0.93827208816


INPUT_GLOB = "dvcs_JLABA_*.csv"
DEFAULT_OUT = "experimental_dvcs_long.csv"
DEFAULT_FINAL_OUT = "experimental_dvcs_final.csv"
DEFAULT_PATCHED_2017_OUT = "patched_2017_table_with_systematics.csv"
DEFAULT_REPORT = "experimental_dvcs_validation_report.csv"
HEPDATA_2017_DIR = "official_HEP_data_2017"

STUDY_YEAR_BY_FILE = {
    "dvcs_JLABA_2015_tab_7_to_15.csv": 2015,
    "dvcs_JLABA_2017_table.csv": 2017,
    "dvcs_JLABA_2022_table.csv": 2022,
}

KINEMATIC_SETTINGS_2022 = [
    {"setting": "Kin-36-1", "xB_nom": 0.36, "Q2_nom": 3.20, "Eb": 7.38, "minus_t_min": 0.16},
    {"setting": "Kin-36-2", "xB_nom": 0.36, "Q2_nom": 3.60, "Eb": 8.52, "minus_t_min": 0.17},
    {"setting": "Kin-36-3", "xB_nom": 0.36, "Q2_nom": 4.47, "Eb": 10.59, "minus_t_min": 0.17},
    {"setting": "Kin-48-1", "xB_nom": 0.48, "Q2_nom": 2.70, "Eb": 4.49, "minus_t_min": 0.32},
    {"setting": "Kin-48-2", "xB_nom": 0.48, "Q2_nom": 4.37, "Eb": 8.85, "minus_t_min": 0.34},
    {"setting": "Kin-48-3", "xB_nom": 0.48, "Q2_nom": 5.33, "Eb": 8.85, "minus_t_min": 0.35},
    {"setting": "Kin-48-4", "xB_nom": 0.48, "Q2_nom": 6.90, "Eb": 10.99, "minus_t_min": 0.36},
    {"setting": "Kin-60-1", "xB_nom": 0.60, "Q2_nom": 5.54, "Eb": 8.52, "minus_t_min": 0.66},
    {"setting": "Kin-60-3", "xB_nom": 0.60, "Q2_nom": 8.40, "Eb": 10.59, "minus_t_min": 0.70},
]

COLUMN_MAP = {
    "bin": "bin",
    "k'": "k_prime",
    "k": "k",
    "q_squared": "Q2",
    "t": "t",
    "x_b": "xB",
    "w": "W",
    "phi": "phi",
    "D^4_sigma (nb/Gev^4)": "D4_sigma",
    "D^4_sigma_stat_plus": "D4_sigma_stat_plus",
    "D^4_sigma_stat_minus": "D4_sigma_stat_minus",
    "D^4_sigma_sys_plus": "D4_sigma_sys_plus",
    "D^4_sigma_sys_minus": "D4_sigma_sys_minus",
    "1/2 Helc_diff_d4_sigma (nb/GeV^4)": "Helc_diff_d4_sigma_half",
    "1/2 Helc_diff_d4_sigma_stat_plus": "Helc_diff_d4_sigma_half_stat_plus",
    "1/2 Helc_diff_d4_sigma_stat_minus": "Helc_diff_d4_sigma_half_stat_minus",
    "1/2 Helc_diff_d4_sigma_sys_plus": "Helc_diff_d4_sigma_half_sys_plus",
    "1/2 Helc_diff_d4_sigma_sys_minus": "Helc_diff_d4_sigma_half_sys_minus",
    "link": "paper_link",
}

REQUIRED_OUTPUT_COLUMNS = [
    "k", "Q2", "xB", "t", "phi",
    "D4_sigma",
    "D4_sigma_stat_plus", "D4_sigma_stat_minus",
    "D4_sigma_sys_plus", "D4_sigma_sys_minus",
    "Helc_diff_d4_sigma_half",
    "Helc_diff_d4_sigma_half_stat_plus", "Helc_diff_d4_sigma_half_stat_minus",
    "Helc_diff_d4_sigma_half_sys_plus", "Helc_diff_d4_sigma_half_sys_minus",
]

PHI_GRID_7P5 = np.arange(7.5, 352.5 + 0.1, 15.0)
UNCERTAINTY_SIG_FIGS = 3

PATCHED_2017_UNCERTAINTY_COLUMNS = [
    "D^4_sigma_sys_plus",
    "D^4_sigma_sys_minus",
    "1/2 Helc_diff_d4_sigma_sys_plus",
    "1/2 Helc_diff_d4_sigma_sys_minus",
]

DERIVED_UNCERTAINTY_COLUMNS = [
    "D4_sigma_stat_max_abs",
    "D4_sigma_sys_max_abs",
    "D4_sigma_total_error",
    "Helc_diff_d4_sigma_half_stat_max_abs",
    "Helc_diff_d4_sigma_half_sys_max_abs",
    "Helc_diff_d4_sigma_half_total_error",
    "BSA_stat_error",
    "BSA_sys_error",
    "BSA_total_error",
]


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Merge and validate experimental DVCS tables.")
    p.add_argument("--indir", default=str(here))
    p.add_argument("--out", default=str(here / DEFAULT_OUT))
    p.add_argument("--final-out", default=str(here / DEFAULT_FINAL_OUT))
    p.add_argument("--patched-2017-out", default=str(here / DEFAULT_PATCHED_2017_OUT))
    p.add_argument("--report", default=str(here / DEFAULT_REPORT))
    p.add_argument("--strict", action="store_true",
                   help="Exit with an error if validation issues are found.")
    return p.parse_args()


def round_key(*values: float, digits: int = 6) -> Tuple[float, ...]:
    return tuple(round(float(v), digits) for v in values)


def round_sig_value(value, sig_figs: int = UNCERTAINTY_SIG_FIGS):
    if pd.isna(value):
        return value
    value = float(value)
    if value == 0.0:
        return 0.0
    return round(value, sig_figs - int(math.floor(math.log10(abs(value)))) - 1)


def round_sig_columns(df: pd.DataFrame, columns: List[str],
                      sig_figs: int = UNCERTAINTY_SIG_FIGS) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].map(lambda x: round_sig_value(x, sig_figs))
    return df


def max_abs_pair(a: pd.Series, b: pd.Series) -> pd.Series:
    return pd.concat([a.abs(), b.abs()], axis=1).max(axis=1)


def quadrature(*terms: Iterable[pd.Series]) -> pd.Series:
    total = None
    for term in terms:
        sq = term.astype(float) ** 2
        total = sq if total is None else total + sq
    return np.sqrt(total)


def compute_epsilon_local(xb: float, q_squared: float) -> float:
    return 2.0 * float(xb) * MASS_PROTON_GEV / math.sqrt(float(q_squared))


def compute_t_min_local(xb: float, q_squared: float) -> float:
    ep = compute_epsilon_local(xb, q_squared)
    xb = float(xb)
    q_squared = float(q_squared)
    numerator = -q_squared * (
        2.0 * (1.0 - xb) * (1.0 - math.sqrt(1.0 + ep ** 2)) + ep ** 2
    )
    denominator = 4.0 * xb * (1.0 - xb) + ep ** 2
    return numerator / denominator


def nearest_2022_setting(q2: float, xb: float) -> Dict:
    # Scale xB so its contribution is comparable to the Q2 spacing.
    def distance(setting: Dict) -> float:
        return ((q2 - setting["Q2_nom"]) / 0.35) ** 2 + ((xb - setting["xB_nom"]) / 0.035) ** 2

    return min(KINEMATIC_SETTINGS_2022, key=distance)


def add_2022_beam_energy_from_binning_table(df: pd.DataFrame) -> pd.DataFrame:
    df["kinematic_setting"] = pd.Series([None] * len(df), dtype="object")
    df["k_filled_from_2022_binning"] = False
    df["tprime_2022"] = np.nan
    df["minus_t_min_2022"] = np.nan
    df["t_reconstructed_from_2022_tprime"] = False
    mask = df["study_year"].eq(2022)
    if not mask.any():
        return df

    for idx in df.index[mask]:
        setting = nearest_2022_setting(float(df.at[idx, "Q2"]), float(df.at[idx, "xB"]))
        if pd.isna(df.at[idx, "k"]):
            df.at[idx, "k"] = setting["Eb"]
            df.at[idx, "k_filled_from_2022_binning"] = True
        df.at[idx, "kinematic_setting"] = setting["setting"]
        df.at[idx, "tprime_2022"] = float(df.at[idx, "t"])
        df.at[idx, "minus_t_min_2022"] = -compute_t_min_local(
            float(df.at[idx, "xB"]), float(df.at[idx, "Q2"])
        )
        df.at[idx, "nominal_minus_t_min_2022"] = float(setting["minus_t_min"])
        df.at[idx, "t"] = -float(df.at[idx, "minus_t_min_2022"]) + float(df.at[idx, "tprime_2022"])
        df.at[idx, "t_reconstructed_from_2022_tprime"] = True
    return df


def parse_hepdata_2017_table(path: Path) -> List[Dict]:
    rows = []
    meta: Dict[str, float] = {}
    header = None
    with path.open(newline="") as f:
        reader = csv.reader(f)
        for raw in reader:
            if not raw:
                continue
            first = raw[0].strip()
            if first.startswith("#:"):
                key = first[2:].strip()
                if key.startswith("Q**2"):
                    meta["Q2"] = float(raw[3])
                elif key.startswith("xB"):
                    meta["xB"] = float(raw[3])
                elif key.startswith("t "):
                    meta["t"] = float(raw[3])
                elif key.startswith("Eb"):
                    meta["k"] = float(raw[3])
                elif key.startswith("Uncorrelated systematics"):
                    meta["uncorrelated_sys_percent"] = float(raw[3])
                continue
            if first.startswith("Phi"):
                header = raw
                continue
            if header is None:
                continue

            phi = float(raw[0])
            value_pb = float(raw[3])
            sys_abs_nb = abs(value_pb) * meta["uncorrelated_sys_percent"] / 100.0 / 1000.0
            observable = (
                "helc"
                if "1/2" in header[3] or "dSIG(+)" in header[3]
                else "unpolarized"
            )
            rows.append({
                "Q2": meta["Q2"],
                "xB": meta["xB"],
                "t": meta["t"],
                "k": meta["k"],
                "phi": phi,
                "observable": observable,
                "sys_abs_nb": sys_abs_nb,
                "uncorrelated_sys_percent": meta["uncorrelated_sys_percent"],
                "hepdata_table": path.name,
            })
    return rows


def load_hepdata_2017_systematics(indir: Path) -> Dict[Tuple[float, float, float, float, str], Dict]:
    sys_rows = []
    for path in sorted(indir.glob("Table*.csv"), key=lambda p: int(p.stem.replace("Table", ""))):
        sys_rows.extend(parse_hepdata_2017_table(path))

    by_key = {}
    for row in sys_rows:
        key = round_key(row["Q2"], row["xB"], row["t"], row["phi"]) + (row["observable"],)
        by_key[key] = row
    return by_key


def patch_2017_systematics(raw_df: pd.DataFrame, hepdata_dir: Path) -> pd.DataFrame:
    sys_by_key = load_hepdata_2017_systematics(hepdata_dir)
    df = raw_df.copy()
    df["hepdata_2017_sys_percent_unpolarized"] = np.nan
    df["hepdata_2017_sys_percent_helc"] = np.nan
    df["hepdata_2017_table_unpolarized"] = ""
    df["hepdata_2017_table_helc"] = ""

    matched_unpol = 0
    matched_helc = 0
    for idx, row in df.iterrows():
        base = round_key(row["q_squared"], row["x_b"], row["t"], row["phi"])
        unpol = sys_by_key.get(base + ("unpolarized",))
        helc = sys_by_key.get(base + ("helc",))
        if unpol is not None:
            sys_abs = unpol["sys_abs_nb"]
            df.at[idx, "D^4_sigma_sys_plus"] = sys_abs
            df.at[idx, "D^4_sigma_sys_minus"] = sys_abs
            df.at[idx, "hepdata_2017_sys_percent_unpolarized"] = unpol["uncorrelated_sys_percent"]
            df.at[idx, "hepdata_2017_table_unpolarized"] = unpol["hepdata_table"]
            matched_unpol += 1
        if helc is not None:
            sys_abs = helc["sys_abs_nb"]
            df.at[idx, "1/2 Helc_diff_d4_sigma_sys_plus"] = sys_abs
            df.at[idx, "1/2 Helc_diff_d4_sigma_sys_minus"] = sys_abs
            df.at[idx, "hepdata_2017_sys_percent_helc"] = helc["uncorrelated_sys_percent"]
            df.at[idx, "hepdata_2017_table_helc"] = helc["hepdata_table"]
            matched_helc += 1
    df.attrs["matched_2017_unpolarized"] = matched_unpol
    df.attrs["matched_2017_helc"] = matched_helc
    df = round_sig_columns(df, PATCHED_2017_UNCERTAINTY_COLUMNS)
    return df


def normalize_table(path: Path, raw_df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = raw_df.copy() if raw_df is not None else pd.read_csv(path, encoding="utf-8-sig")
    missing_cols = [c for c in COLUMN_MAP if c not in df.columns and c != "k'"]
    if missing_cols:
        raise ValueError(f"{path.name} is missing required source columns: {missing_cols}")

    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    if "k_prime" not in df.columns:
        df["k_prime"] = np.nan

    study_year = STUDY_YEAR_BY_FILE.get(path.name)
    if study_year is None:
        raise ValueError(f"No study year configured for {path.name}")
    df["source_file"] = path.name
    df["study_year"] = study_year
    df["paper_link"] = df["paper_link"].ffill().bfill()

    for col in COLUMN_MAP.values():
        if col in {"bin", "paper_link"}:
            continue
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = add_2022_beam_energy_from_binning_table(df)
    return df


def validation_records(df: pd.DataFrame) -> List[Dict]:
    records: List[Dict] = []
    for source, g in df.groupby("source_file", dropna=False):
        for col in REQUIRED_OUTPUT_COLUMNS:
            n_missing = int(g[col].isna().sum())
            if n_missing:
                records.append({
                    "level": "column",
                    "source_file": source,
                    "issue": "missing_values",
                    "column": col,
                    "n_rows": n_missing,
                    "details": f"{n_missing} rows have blank {col}",
                })

    key_cols = ["source_file", "study_year", "k", "Q2", "xB", "t"]
    for keys, g in df.groupby(key_cols, dropna=False):
        source_file, study_year, k, q2, xb, t = keys
        phis = sorted(float(v) for v in g["phi"].dropna().unique())
        if len(phis) == 0:
            records.append({
                "level": "kinematic_triple",
                "source_file": source_file,
                "issue": "no_phi_values",
                "column": "phi",
                "n_rows": len(g),
                "details": (
                    f"study_year={study_year}, k={k}, Q2={q2}, xB={xb}, t={t}"
                ),
            })
    return records


def row_complete_mask(df: pd.DataFrame) -> pd.Series:
    return df[REQUIRED_OUTPUT_COLUMNS].notna().all(axis=1)


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["D4_sigma_stat_max_abs"] = max_abs_pair(
        df["D4_sigma_stat_plus"], df["D4_sigma_stat_minus"]
    )
    df["D4_sigma_sys_max_abs"] = max_abs_pair(
        df["D4_sigma_sys_plus"], df["D4_sigma_sys_minus"]
    )
    df["D4_sigma_total_error"] = quadrature(
        df["D4_sigma_stat_max_abs"], df["D4_sigma_sys_max_abs"]
    )

    df["Helc_diff_d4_sigma_half_stat_max_abs"] = max_abs_pair(
        df["Helc_diff_d4_sigma_half_stat_plus"],
        df["Helc_diff_d4_sigma_half_stat_minus"],
    )
    df["Helc_diff_d4_sigma_half_sys_max_abs"] = max_abs_pair(
        df["Helc_diff_d4_sigma_half_sys_plus"],
        df["Helc_diff_d4_sigma_half_sys_minus"],
    )
    df["Helc_diff_d4_sigma_half_total_error"] = quadrature(
        df["Helc_diff_d4_sigma_half_stat_max_abs"],
        df["Helc_diff_d4_sigma_half_sys_max_abs"],
    )

    denom = df["D4_sigma"]
    numer = df["Helc_diff_d4_sigma_half"]
    df["BSA"] = numer / denom

    df["BSA_stat_error"] = np.sqrt(
        (df["Helc_diff_d4_sigma_half_stat_max_abs"] / denom) ** 2
        + (numer * df["D4_sigma_stat_max_abs"] / denom ** 2) ** 2
    )
    df["BSA_sys_error"] = np.sqrt(
        (df["Helc_diff_d4_sigma_half_sys_max_abs"] / denom) ** 2
        + (numer * df["D4_sigma_sys_max_abs"] / denom ** 2) ** 2
    )
    df["BSA_total_error"] = np.sqrt(
        (df["Helc_diff_d4_sigma_half_total_error"] / denom) ** 2
        + (numer * df["D4_sigma_total_error"] / denom ** 2) ** 2
    )
    return round_sig_columns(df, DERIVED_UNCERTAINTY_COLUMNS)


def order_columns(df: pd.DataFrame) -> pd.DataFrame:
    first = [
        "study_year", "kinematic_setting", "bin", "k", "k_prime", "Q2", "xB", "t", "W", "phi",
        "D4_sigma", "D4_sigma_stat_plus", "D4_sigma_stat_minus",
        "D4_sigma_sys_plus", "D4_sigma_sys_minus",
        "D4_sigma_stat_max_abs", "D4_sigma_sys_max_abs", "D4_sigma_total_error",
        "Helc_diff_d4_sigma_half",
        "Helc_diff_d4_sigma_half_stat_plus", "Helc_diff_d4_sigma_half_stat_minus",
        "Helc_diff_d4_sigma_half_sys_plus", "Helc_diff_d4_sigma_half_sys_minus",
        "Helc_diff_d4_sigma_half_stat_max_abs",
        "Helc_diff_d4_sigma_half_sys_max_abs",
        "Helc_diff_d4_sigma_half_total_error",
        "BSA", "BSA_stat_error", "BSA_sys_error", "BSA_total_error",
        "k_filled_from_2022_binning", "tprime_2022", "minus_t_min_2022",
        "nominal_minus_t_min_2022", "t_reconstructed_from_2022_tprime",
    ]
    return df[[c for c in first if c in df.columns] + [c for c in df.columns if c not in first]]


def public_output(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = ["source_file", "paper_link", "k_filled_from_2022_binning"]
    return df.drop(columns=[c for c in drop_cols if c in df.columns])


def final_study_output(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "study_year",
        "bin",
        "k",
        "Q2",
        "xB",
        "t",
        "phi",
        "D4_sigma",
        "D4_sigma_total_error",
        "BSA",
        "BSA_total_error",
    ]
    out = df[cols].copy()
    return out.rename(columns={
        "D4_sigma": "XS",
        "D4_sigma_total_error": "XS_total_error",
    })


def main():
    args = parse_args()
    indir = Path(args.indir)
    paths = sorted(indir.glob(INPUT_GLOB))
    if not paths:
        raise SystemExit(f"No input files matching {INPUT_GLOB} found in {indir}")

    frames = []
    patched_2017 = None
    for path in paths:
        raw_df = pd.read_csv(path, encoding="utf-8-sig")
        if STUDY_YEAR_BY_FILE.get(path.name) == 2017:
            patched_2017 = patch_2017_systematics(raw_df, indir / HEPDATA_2017_DIR)
            frames.append(normalize_table(path, patched_2017))
        else:
            frames.append(normalize_table(path, raw_df))

    merged = pd.concat(frames, ignore_index=True)
    report = pd.DataFrame.from_records(validation_records(merged))
    row_complete = merged[row_complete_mask(merged)].copy()
    derived = order_columns(add_derived_columns(row_complete))

    out = Path(args.out)
    final_out = Path(args.final_out)
    patched_2017_out = Path(args.patched_2017_out)
    report_path = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    final_out.parent.mkdir(parents=True, exist_ok=True)
    patched_2017_out.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    public_output(derived).to_csv(out, index=False)
    final_study_output(derived).to_csv(final_out, index=False)
    if patched_2017 is not None:
        patched_2017.to_csv(patched_2017_out, index=False)
    report.to_csv(report_path, index=False)

    n_input_triples = merged[["study_year", "Q2", "xB", "t"]].drop_duplicates().shape[0]
    n_output_triples = derived[["study_year", "Q2", "xB", "t"]].drop_duplicates().shape[0]
    print(f"Read {len(merged)} rows, {n_input_triples} study-level kinematic triples")
    print(f"Wrote {out} ({len(derived)} row-complete rows, {n_output_triples} triples)")
    print(f"Wrote {final_out} ({len(derived)} analysis-ready rows)")
    if patched_2017 is not None:
        print(
            f"Wrote {patched_2017_out} "
            f"({patched_2017.attrs.get('matched_2017_unpolarized', 0)} unpolarized "
            f"and {patched_2017.attrs.get('matched_2017_helc', 0)} helicity systematic matches)"
        )
    print(f"Wrote {report_path} ({len(report)} validation issues)")
    print("Rows with k filled from 2022 binning table:", int(merged["k_filled_from_2022_binning"].sum()))
    if not report.empty:
        print("\nValidation issue summary:")
        print(report.groupby(["source_file", "issue"]).size().to_string())
        if args.strict:
            raise SystemExit("Validation issues found; rerun without --strict to write outputs anyway.")


if __name__ == "__main__":
    main()

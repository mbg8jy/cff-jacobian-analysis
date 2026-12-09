#!/usr/bin/env python3
"""Generate baseline constraint-strength correlation figures and tables.

This script operates only on already aggregated baseline pseudodata diagnostics.
It does not rerun CFF extractions or Jacobian calculations.  It produces:

* a three-panel kinematic-dependence figure (180 points per panel);
* a vector-PDF reproduction of the manuscript's observable-dependence figure
  (31 observable subsets per panel);
* an APS/REVTeX LaTeX table of Kendall tau-b coefficients;
* individual and averaged correlation CSVs plus validation/comparison records.

The default final-output directory contains only the two paper PDFs and table.
Audit CSVs are stored with the baseline results.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = STUDY_ROOT.parent
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".mplconfig"))

MACTEX_BIN = Path("/Library/TeX/texbin")
if MACTEX_BIN.exists():
    os.environ["PATH"] = str(MACTEX_BIN) + os.pathsep + os.environ.get("PATH", "")

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# User-facing defaults and style controls

DEFAULT_LONG_CSV = (
    STUDY_ROOT
    / "results"
    / "baseline_uncertainty_km15"
    / "extraction_jacobian_diagnostics_long.csv"
)
DEFAULT_PAPER_OUTDIR = STUDY_ROOT / "figures_for_paper"
DEFAULT_ANALYSIS_OUTDIR = (
    STUDY_ROOT
    / "results"
    / "baseline_uncertainty_km15"
    / "correlation_analysis"
)
DEFAULT_STORED_SUMMARY = (
    STUDY_ROOT
    / "results"
    / "baseline_uncertainty_km15"
    / "summary_tables"
    / "strength_delta_correlation_summary.csv"
)
DEFAULT_LEGACY_LONG_CSV = (
    PROJECT_ROOT
    / "combined_jacobian_extraction_diagnostics"
    / "extraction_jacobian_diagnostics_long.csv"
)

# All typography derives from this single base parameter.  The same hierarchy
# is used in both figures so they remain visually consistent in the manuscript.
FONT_SIZE = 20.0
AXIS_LABEL_SCALE = 1.35
TICK_LABEL_SCALE = 0.85
LEGEND_SCALE = 1.00
PANEL_LABEL_SCALE = 1.20
ANNOTATION_SCALE = 0.88

FIGURE_SIZE = (7.6, 11.2)
MARKER_SIZE = 58.0
MARKER_ALPHA = 0.88
MARKER_EDGE_WIDTH = 0.45
GRID_ALPHA = 0.24
GRID_LINEWIDTH = 0.8

INCLUDES_BSA_COLOR = "#2b6cb0"
EXCLUDES_BSA_COLOR = "#c83e4d"
KINEMATIC_POINT_CMAP = "viridis"

OBSERVABLE_ORDER = ("XS", "BSA", "BCA", "TSA", "DSA")
CFF_ORDER = (
    "ReH",
    "ReE",
    "ReHtilde",
    "ReEtilde",
    "ImH",
    "ImE",
    "ImHtilde",
    "ImEtilde",
)

CFF_LATEX = {
    "ReH": r"\Re e\,\mathcal{H}",
    "ReE": r"\Re e\,\mathcal{E}",
    "ReHtilde": r"\Re e\,\widetilde{\mathcal{H}}",
    "ReEtilde": r"\Re e\,\widetilde{\mathcal{E}}",
    "ImH": r"\Im m\,\mathcal{H}",
    "ImE": r"\Im m\,\mathcal{E}",
    "ImHtilde": r"\Im m\,\widetilde{\mathcal{H}}",
    "ImEtilde": r"\Im m\,\widetilde{\mathcal{E}}",
}

# Requested kinematic-dependence panels, in order.
KINEMATIC_PANEL_CASES = (
    {
        "panel": "(a)",
        "cff": "ImE",
        "subset": ("XS", "BSA", "BCA", "TSA", "DSA"),
    },
    {
        "panel": "(b)",
        "cff": "ImH",
        "subset": ("XS", "BSA"),
    },
    {
        "panel": "(c)",
        "cff": "ImHtilde",
        "subset": ("XS", "BSA", "BCA"),
    },
)

# Original Figure 2 cases from plot_fixed_point_bsa_subset_diagnostics.py.
OBSERVABLE_PANEL_CASES = (
    {"panel": "(a)", "cff": "ReH", "point_index": 183},
    {"panel": "(b)", "cff": "ImH", "point_index": 275},
    {"panel": "(c)", "cff": "ImHtilde", "point_index": 256},
)

# Values printed in Table IV of the current manuscript (Meilin_Paper (5).pdf).
# They are retained only as a rounded reference for the comparison CSV.
MANUSCRIPT_TABLE_IV_TAU_OBS = {
    "ReH": -0.528,
    "ReE": -0.221,
    "ReHtilde": -0.499,
    "ReEtilde": -0.212,
    "ImH": -0.654,
    "ImE": 0.395,
    "ImHtilde": -0.633,
    "ImEtilde": -0.213,
}

EXPECTED_N_POINTS = 180
EXPECTED_N_SUBSETS = 31
EXPECTED_N_CFFS = 8
EXPECTED_N_REPLICAS = 200


@dataclass(frozen=True)
class FontSizes:
    base: float
    axis: float
    tick: float
    legend: float
    panel: float
    annotation: float

    @classmethod
    def from_base(cls, base: float) -> "FontSizes":
        return cls(
            base=base,
            axis=base * AXIS_LABEL_SCALE,
            tick=base * TICK_LABEL_SCALE,
            legend=base * LEGEND_SCALE,
            panel=base * PANEL_LABEL_SCALE,
            annotation=base * ANNOTATION_SCALE,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-csv", type=Path, default=DEFAULT_LONG_CSV)
    parser.add_argument("--paper-outdir", type=Path, default=DEFAULT_PAPER_OUTDIR)
    parser.add_argument("--analysis-outdir", type=Path, default=DEFAULT_ANALYSIS_OUTDIR)
    parser.add_argument("--stored-summary", type=Path, default=DEFAULT_STORED_SUMMARY)
    parser.add_argument("--legacy-long-csv", type=Path, default=DEFAULT_LEGACY_LONG_CSV)
    parser.add_argument("--font-size", type=float, default=FONT_SIZE)
    parser.add_argument("--figure-width", type=float, default=FIGURE_SIZE[0])
    parser.add_argument("--figure-height", type=float, default=FIGURE_SIZE[1])
    parser.add_argument("--marker-size", type=float, default=MARKER_SIZE)
    parser.add_argument(
        "--table-label",
        default="tab:baseline-kendall-correlations",
        help="LaTeX label for the generated APS table.",
    )
    return parser.parse_args()


def configure_matplotlib(fonts: FontSizes) -> None:
    if shutil.which("latex") is None:
        raise RuntimeError(
            "A LaTeX executable is required because text.usetex=True is mandatory."
        )
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "font.size": fonts.base,
            "axes.labelsize": fonts.axis,
            "axes.titlesize": fonts.annotation,
            "xtick.labelsize": fonts.tick,
            "ytick.labelsize": fonts.tick,
            "legend.fontsize": fonts.legend,
            "axes.unicode_minus": False,
            "axes.formatter.use_mathtext": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


# ---------------------------------------------------------------------------
# Data preparation and validation


def subset_tuple(value: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        raw = [part.strip().upper() for part in value.split(",") if part.strip()]
    else:
        raw = [str(part).strip().upper() for part in value if str(part).strip()]
    unknown = sorted(set(raw).difference(OBSERVABLE_ORDER))
    if unknown:
        raise ValueError(f"Unknown observables in subset {value!r}: {unknown}")
    if len(raw) != len(set(raw)):
        raise ValueError(f"Repeated observable in subset {value!r}.")
    return tuple(observable for observable in OBSERVABLE_ORDER if observable in raw)


def subset_string(value: str | Iterable[str]) -> str:
    return ",".join(subset_tuple(value))


def all_nonempty_subsets() -> list[str]:
    return [
        ",".join(parts)
        for size in range(1, len(OBSERVABLE_ORDER) + 1)
        for parts in itertools.combinations(OBSERVABLE_ORDER, size)
    ]


def validation_row(
    check: str,
    actual: object,
    expected: object,
    passed: bool,
    details: str = "",
) -> dict[str, object]:
    return {
        "check": check,
        "actual": actual,
        "expected": expected,
        "status": "PASS" if passed else "FAIL",
        "details": details,
    }


def prepare_and_validate(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(path)
    required = {
        "point_index",
        "t",
        "neg_t",
        "xB",
        "Q2",
        "subset",
        "n_obs",
        "n_replicas",
        "cff_name",
        "delta2",
        "log10_delta2",
        "constraint_strength",
    }
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")

    data = data.copy()
    data["subset_key"] = data["subset"].map(subset_string)
    data["subset_size"] = data["subset_key"].str.split(",").str.len()
    data["computed_log10_delta2"] = np.nan
    positive_finite_delta = np.isfinite(data["delta2"]) & (data["delta2"] > 0.0)
    data.loc[positive_finite_delta, "computed_log10_delta2"] = np.log10(
        data.loc[positive_finite_delta, "delta2"].to_numpy(dtype=float)
    )

    rows: list[dict[str, object]] = []
    rows.append(validation_row("total_rows", len(data), 44640, len(data) == 44640))
    rows.append(
        validation_row(
            "unique_kinematic_points",
            data["point_index"].nunique(),
            EXPECTED_N_POINTS,
            data["point_index"].nunique() == EXPECTED_N_POINTS,
        )
    )
    rows.append(
        validation_row(
            "unique_observable_subsets",
            data["subset_key"].nunique(),
            EXPECTED_N_SUBSETS,
            data["subset_key"].nunique() == EXPECTED_N_SUBSETS,
        )
    )
    rows.append(
        validation_row(
            "unique_cff_components",
            data["cff_name"].nunique(),
            EXPECTED_N_CFFS,
            data["cff_name"].nunique() == EXPECTED_N_CFFS,
        )
    )
    observed_subsets = set(data["subset_key"].unique())
    expected_subsets = set(all_nonempty_subsets())
    rows.append(
        validation_row(
            "all_nonempty_subset_set",
            len(observed_subsets),
            len(expected_subsets),
            observed_subsets == expected_subsets,
            f"missing={sorted(expected_subsets - observed_subsets)}; "
            f"extra={sorted(observed_subsets - expected_subsets)}",
        )
    )
    observed_cffs = set(data["cff_name"].unique())
    rows.append(
        validation_row(
            "cff_component_set",
            len(observed_cffs),
            len(CFF_ORDER),
            observed_cffs == set(CFF_ORDER),
            f"missing={sorted(set(CFF_ORDER) - observed_cffs)}; "
            f"extra={sorted(observed_cffs - set(CFF_ORDER))}",
        )
    )

    key_columns = ["point_index", "subset_key", "cff_name"]
    duplicate_count = int(data.duplicated(key_columns, keep=False).sum())
    rows.append(validation_row("duplicate_key_rows", duplicate_count, 0, duplicate_count == 0))

    expected_keys = pd.MultiIndex.from_product(
        [
            sorted(data["point_index"].unique()),
            all_nonempty_subsets(),
            CFF_ORDER,
        ],
        names=key_columns,
    )
    observed_keys = pd.MultiIndex.from_frame(data[key_columns])
    missing_keys = expected_keys.difference(observed_keys)
    extra_keys = observed_keys.difference(expected_keys)
    rows.append(
        validation_row(
            "missing_cartesian_keys",
            len(missing_keys),
            0,
            len(missing_keys) == 0,
            str(list(missing_keys[:5])),
        )
    )
    rows.append(
        validation_row(
            "extra_cartesian_keys",
            len(extra_keys),
            0,
            len(extra_keys) == 0,
            str(list(extra_keys[:5])),
        )
    )

    coordinate_counts = data.groupby("point_index")[["t", "neg_t", "xB", "Q2"]].nunique()
    inconsistent_points = int((coordinate_counts > 1).any(axis=1).sum())
    rows.append(
        validation_row(
            "points_with_inconsistent_coordinates",
            inconsistent_points,
            0,
            inconsistent_points == 0,
        )
    )
    n_obs_mismatch = int((data["n_obs"].astype(int) != data["subset_size"]).sum())
    rows.append(validation_row("n_obs_subset_size_mismatches", n_obs_mismatch, 0, n_obs_mismatch == 0))

    replica_values = sorted(data["n_replicas"].dropna().astype(int).unique().tolist())
    rows.append(
        validation_row(
            "replica_count_values",
            replica_values,
            [EXPECTED_N_REPLICAS],
            replica_values == [EXPECTED_N_REPLICAS],
        )
    )

    analysis_columns = ["delta2", "constraint_strength"]
    missing_analysis = int(data[analysis_columns].isna().sum().sum())
    nonfinite_delta = int((~np.isfinite(data["delta2"])).sum())
    nonfinite_strength = int((~np.isfinite(data["constraint_strength"])).sum())
    nonpositive_delta = int((data["delta2"] <= 0.0).sum())
    nonpositive_strength = int((data["constraint_strength"] <= 0.0).sum())
    rows.extend(
        [
            validation_row("missing_analysis_values", missing_analysis, 0, missing_analysis == 0),
            validation_row("nonfinite_delta2", nonfinite_delta, 0, nonfinite_delta == 0),
            validation_row("nonfinite_constraint_strength", nonfinite_strength, 0, nonfinite_strength == 0),
            validation_row("nonpositive_delta2", nonpositive_delta, 0, nonpositive_delta == 0),
            validation_row("nonpositive_constraint_strength", nonpositive_strength, 0, nonpositive_strength == 0),
        ]
    )

    finite_log_pair = np.isfinite(data["computed_log10_delta2"]) & np.isfinite(data["log10_delta2"])
    if finite_log_pair.any():
        max_log_difference = float(
            np.max(
                np.abs(
                    data.loc[finite_log_pair, "computed_log10_delta2"]
                    - data.loc[finite_log_pair, "log10_delta2"]
                )
            )
        )
    else:
        max_log_difference = math.nan
    rows.append(
        validation_row(
            "max_abs_stored_vs_computed_log10_delta2",
            max_log_difference,
            "<=1e-12",
            np.isfinite(max_log_difference) and max_log_difference <= 1.0e-12,
        )
    )

    validation = pd.DataFrame(rows)
    structural_checks = {
        "total_rows",
        "unique_kinematic_points",
        "unique_observable_subsets",
        "unique_cff_components",
        "all_nonempty_subset_set",
        "cff_component_set",
        "duplicate_key_rows",
        "missing_cartesian_keys",
        "extra_cartesian_keys",
        "points_with_inconsistent_coordinates",
        "n_obs_subset_size_mismatches",
        "replica_count_values",
    }
    failed_structural = validation[
        validation["check"].isin(structural_checks) & (validation["status"] == "FAIL")
    ]
    if not failed_structural.empty:
        raise ValueError(
            "Baseline dataset failed structural validation:\n"
            + failed_structural.to_string(index=False)
        )
    return data, validation


# ---------------------------------------------------------------------------
# Kendall tau-b calculations


def kendall_tau_b(group: pd.DataFrame) -> tuple[float, float, bool, str]:
    """Return tau-b without dropping or modifying any rows in ``group``."""
    strength = group["constraint_strength"].to_numpy(dtype=float)
    delta2 = group["delta2"].to_numpy(dtype=float)
    if strength.size < 2:
        return math.nan, math.nan, False, "fewer_than_two_rows"
    if not np.all(np.isfinite(strength)):
        return math.nan, math.nan, False, "nonfinite_constraint_strength"
    if not np.all(np.isfinite(delta2)):
        return math.nan, math.nan, False, "nonfinite_delta2"
    if not np.all(delta2 > 0.0):
        return math.nan, math.nan, False, "nonpositive_delta2"
    log_delta2 = np.log10(delta2)
    if np.all(strength == strength[0]):
        return math.nan, math.nan, False, "constant_constraint_strength"
    if np.all(log_delta2 == log_delta2[0]):
        return math.nan, math.nan, False, "constant_log10_delta2"
    result = stats.kendalltau(
        strength,
        log_delta2,
        variant="b",
        nan_policy="raise",
    )
    tau = float(result.statistic)
    pvalue = float(result.pvalue)
    if not np.isfinite(tau):
        return math.nan, pvalue, False, "undefined_tau_b"
    return tau, pvalue, True, ""


def calculate_kinematic_correlations(data: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for cff in CFF_ORDER:
        cff_data = data[data["cff_name"] == cff]
        for subset in all_nonempty_subsets():
            group = cff_data[cff_data["subset_key"] == subset]
            tau, pvalue, valid, reason = kendall_tau_b(group)
            records.append(
                {
                    "cff_name": cff,
                    "subset": subset,
                    "n_observables": len(subset_tuple(subset)),
                    "n_kinematic_points": len(group),
                    "kendall_tau_b": tau,
                    "pvalue": pvalue,
                    "valid": valid,
                    "invalid_reason": reason,
                }
            )
    return pd.DataFrame(records)


def calculate_observable_correlations(data: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    point_metadata = (
        data[["point_index", "t", "neg_t", "xB", "Q2"]]
        .drop_duplicates("point_index")
        .sort_values("point_index")
    )
    for point in point_metadata.itertuples(index=False):
        point_data = data[data["point_index"] == point.point_index]
        for cff in CFF_ORDER:
            group = point_data[point_data["cff_name"] == cff]
            tau, pvalue, valid, reason = kendall_tau_b(group)
            records.append(
                {
                    "point_index": int(point.point_index),
                    "t": float(point.t),
                    "neg_t": float(point.neg_t),
                    "xB": float(point.xB),
                    "Q2": float(point.Q2),
                    "cff_name": cff,
                    "n_subsets": len(group),
                    "kendall_tau_b": tau,
                    "pvalue": pvalue,
                    "valid": valid,
                    "invalid_reason": reason,
                }
            )
    return pd.DataFrame(records)


def summarize_correlations(
    kinematic: pd.DataFrame,
    observable: pd.DataFrame,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    xs_bsa_key = subset_string(("XS", "BSA"))
    for cff in CFF_ORDER:
        kin = kinematic[kinematic["cff_name"] == cff]
        obs = observable[observable["cff_name"] == cff]
        valid_kin = kin[kin["valid"]]
        valid_obs = obs[obs["valid"]]
        xs_bsa = kin[kin["subset"] == xs_bsa_key]
        if len(xs_bsa) != 1:
            raise ValueError(f"Expected one XS,BSA row for {cff}; found {len(xs_bsa)}.")
        xs_bsa_row = xs_bsa.iloc[0]
        records.append(
            {
                "cff_name": cff,
                "mean_tau_kin_all_subsets": float(valid_kin["kendall_tau_b"].mean()),
                "n_valid_kin_subsets": len(valid_kin),
                "n_total_kin_subsets": len(kin),
                "mean_tau_obs_all_points": float(valid_obs["kendall_tau_b"].mean()),
                "n_valid_obs_points": len(valid_obs),
                "n_total_obs_points": len(obs),
                "tau_kin_xs_bsa": float(xs_bsa_row["kendall_tau_b"]),
                "pvalue_kin_xs_bsa": float(xs_bsa_row["pvalue"]),
                "valid_kin_xs_bsa": bool(xs_bsa_row["valid"]),
                "invalid_reason_kin_xs_bsa": xs_bsa_row["invalid_reason"],
            }
        )
    return pd.DataFrame(records)


def observable_means_from_legacy(path: Path) -> pd.DataFrame:
    """Recompute manuscript-era observable-dependence means for comparison."""
    legacy = pd.read_csv(path)
    required = {"point_index", "subset", "cff_name", "delta2", "constraint_strength"}
    missing = sorted(required.difference(legacy.columns))
    if missing:
        raise ValueError(f"Legacy comparison CSV {path} is missing columns: {missing}")
    legacy = legacy.copy()
    legacy["subset_key"] = legacy["subset"].map(subset_string)
    records: list[dict[str, object]] = []
    for cff in CFF_ORDER:
        coefficients = []
        group_sizes = []
        for _, group in legacy[legacy["cff_name"] == cff].groupby("point_index", sort=True):
            tau, _, valid, _ = kendall_tau_b(group)
            if valid:
                coefficients.append(tau)
            group_sizes.append(len(group))
        records.append(
            {
                "cff_name": cff,
                "legacy_mean_tau_obs": float(np.mean(coefficients)),
                "legacy_valid_points": len(coefficients),
                "legacy_min_subsets_per_point": min(group_sizes),
                "legacy_max_subsets_per_point": max(group_sizes),
            }
        )
    return pd.DataFrame(records)


def build_table_iv_comparison(
    summary: pd.DataFrame,
    stored_summary_path: Path,
    legacy_path: Path,
) -> pd.DataFrame:
    comparison = summary[["cff_name", "mean_tau_obs_all_points"]].copy()
    comparison = comparison.rename(
        columns={"mean_tau_obs_all_points": "current_recomputed_tau_obs"}
    )

    if stored_summary_path.exists():
        stored = pd.read_csv(stored_summary_path)[["cff_name", "mean_kendall_tau"]]
        stored = stored.rename(columns={"mean_kendall_tau": "current_stored_summary_tau_obs"})
        comparison = comparison.merge(stored, on="cff_name", how="left", validate="one_to_one")
        comparison["difference_current_vs_stored"] = (
            comparison["current_recomputed_tau_obs"]
            - comparison["current_stored_summary_tau_obs"]
        )

    comparison["manuscript_table_iv_tau_obs_3dp"] = comparison["cff_name"].map(
        MANUSCRIPT_TABLE_IV_TAU_OBS
    )
    comparison["difference_current_vs_manuscript_rounded"] = (
        comparison["current_recomputed_tau_obs"]
        - comparison["manuscript_table_iv_tau_obs_3dp"]
    )
    comparison["current_rounds_to_manuscript"] = (
        comparison["current_recomputed_tau_obs"].round(3)
        == comparison["manuscript_table_iv_tau_obs_3dp"]
    )

    if legacy_path.exists():
        legacy = observable_means_from_legacy(legacy_path)
        comparison = comparison.merge(legacy, on="cff_name", how="left", validate="one_to_one")
        comparison["legacy_rounds_to_manuscript"] = (
            comparison["legacy_mean_tau_obs"].round(3)
            == comparison["manuscript_table_iv_tau_obs_3dp"]
        )
    return comparison


def find_legacy_missing_combinations(data: pd.DataFrame, legacy_path: Path) -> pd.DataFrame:
    """List point/subset combinations absent from the manuscript-era CSV."""
    columns = [
        "point_index",
        "xB",
        "neg_t",
        "subset",
        "n_missing_cffs",
        "missing_cffs",
    ]
    if not legacy_path.exists():
        return pd.DataFrame(columns=columns)
    legacy = pd.read_csv(legacy_path, usecols=["point_index", "subset", "cff_name"])
    legacy["subset_key"] = legacy["subset"].map(subset_string)
    current_keys = data[["point_index", "subset_key", "cff_name", "xB", "neg_t"]]
    legacy_keys = legacy[["point_index", "subset_key", "cff_name"]]
    missing = current_keys.merge(
        legacy_keys,
        on=["point_index", "subset_key", "cff_name"],
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    missing = missing[missing["_merge"] == "left_only"]
    if missing.empty:
        return pd.DataFrame(columns=columns)
    collapsed = (
        missing.groupby(["point_index", "xB", "neg_t", "subset_key"], sort=True)["cff_name"]
        .agg(
            n_missing_cffs="size",
            missing_cffs=lambda values: ",".join(
                cff for cff in CFF_ORDER if cff in set(values)
            ),
        )
        .reset_index()
        .rename(columns={"subset_key": "subset"})
    )
    return collapsed[columns]


# ---------------------------------------------------------------------------
# Figures


def style_axis(ax: plt.Axes, fonts: FontSizes, is_bottom: bool) -> None:
    ax.grid(True, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    ax.tick_params(axis="both", labelsize=fonts.tick)
    ax.set_xlabel(r"$\mathcal{S}$" if is_bottom else "", fontsize=fonts.axis)
    ax.set_ylabel(r"$\log_{10}\delta^2$", fontsize=fonts.axis)
    ax.set_axisbelow(True)


def save_vector_pdf(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_kinematic_dependence(
    data: pd.DataFrame,
    kinematic_correlations: pd.DataFrame,
    path: Path,
    fonts: FontSizes,
    figsize: tuple[float, float],
    marker_size: float,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=figsize, constrained_layout=False)
    color_norm = plt.Normalize(
        vmin=float(data["neg_t"].min()),
        vmax=float(data["neg_t"].max()),
    )
    scatter = None
    for index, (ax, case) in enumerate(zip(axes, KINEMATIC_PANEL_CASES)):
        subset = subset_string(case["subset"])
        panel = data[
            (data["cff_name"] == case["cff"]) & (data["subset_key"] == subset)
        ].sort_values("point_index")
        if len(panel) != EXPECTED_N_POINTS:
            raise ValueError(
                f"Kinematic panel {case['panel']} has {len(panel)} rows; "
                f"expected {EXPECTED_N_POINTS}."
            )
        corr = kinematic_correlations[
            (kinematic_correlations["cff_name"] == case["cff"])
            & (kinematic_correlations["subset"] == subset)
        ]
        if len(corr) != 1 or not bool(corr.iloc[0]["valid"]):
            raise ValueError(f"No valid kinematic tau-b value for panel {case['panel']}.")
        tau = float(corr.iloc[0]["kendall_tau_b"])

        scatter = ax.scatter(
            panel["constraint_strength"],
            panel["computed_log10_delta2"],
            s=marker_size,
            c=panel["neg_t"],
            cmap=KINEMATIC_POINT_CMAP,
            norm=color_norm,
            alpha=MARKER_ALPHA,
            edgecolor="white",
            linewidth=MARKER_EDGE_WIDTH,
        )
        style_axis(ax, fonts, is_bottom=index == len(KINEMATIC_PANEL_CASES) - 1)
        ax.text(
            0.965,
            0.92,
            case["panel"],
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=fonts.panel,
        )
        ax.text(
            0.965,
            0.73,
            rf"$\tau_K={tau:.3f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=fonts.annotation,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 1.0, "pad": 1.0},
        )

    if scatter is None:
        raise RuntimeError("No kinematic-dependence scatter artist was created.")
    fig.subplots_adjust(left=0.19, right=0.855, bottom=0.075, top=0.985, hspace=0.18)
    colorbar_axis = fig.add_axes([0.885, 0.075, 0.028, 0.91])
    colorbar = fig.colorbar(scatter, cax=colorbar_axis)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.set_label(r"$-t\;[\mathrm{GeV}^2]$", fontsize=fonts.axis, labelpad=10)
    colorbar.ax.tick_params(labelsize=fonts.tick)
    save_vector_pdf(fig, path)


def subset_contains_bsa(subset: str) -> bool:
    return "BSA" in subset_tuple(subset)


def plot_observable_dependence(
    data: pd.DataFrame,
    observable_correlations: pd.DataFrame,
    path: Path,
    fonts: FontSizes,
    figsize: tuple[float, float],
    marker_size: float,
) -> None:
    """Reproduce the scientific and graphical content of manuscript Figure 2."""
    fig, axes = plt.subplots(3, 1, figsize=figsize, constrained_layout=False)
    for index, (ax, case) in enumerate(zip(axes, OBSERVABLE_PANEL_CASES)):
        panel = data[
            (data["point_index"] == int(case["point_index"]))
            & (data["cff_name"] == case["cff"])
        ].copy()
        if len(panel) != EXPECTED_N_SUBSETS:
            raise ValueError(
                f"Observable panel {case['panel']} has {len(panel)} rows; "
                f"expected {EXPECTED_N_SUBSETS}."
            )
        corr = observable_correlations[
            (observable_correlations["point_index"] == int(case["point_index"]))
            & (observable_correlations["cff_name"] == case["cff"])
        ]
        if len(corr) != 1 or not bool(corr.iloc[0]["valid"]):
            raise ValueError(f"No valid observable tau-b value for panel {case['panel']}.")
        tau = float(corr.iloc[0]["kendall_tau_b"])
        panel["includes_bsa"] = panel["subset_key"].map(subset_contains_bsa)
        for includes_bsa, color in (
            (False, EXCLUDES_BSA_COLOR),
            (True, INCLUDES_BSA_COLOR),
        ):
            block = panel[panel["includes_bsa"] == includes_bsa]
            ax.scatter(
                block["constraint_strength"],
                block["computed_log10_delta2"],
                s=marker_size,
                color=color,
                alpha=MARKER_ALPHA,
                edgecolor="white",
                linewidth=MARKER_EDGE_WIDTH,
            )
        style_axis(ax, fonts, is_bottom=index == len(OBSERVABLE_PANEL_CASES) - 1)
        ax.text(
            0.965,
            0.92,
            case["panel"],
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=fonts.panel,
        )
        ax.text(
            0.965,
            0.73,
            rf"$\tau_K={tau:.3f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=fonts.annotation,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 1.0, "pad": 1.0},
        )

    handles = [
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=9,
            markerfacecolor=INCLUDES_BSA_COLOR,
            markeredgecolor="white",
            label=r"\textrm{Includes BSA}",
        ),
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=9,
            markerfacecolor=EXCLUDES_BSA_COLOR,
            markeredgecolor="white",
            label=r"\textrm{Excludes BSA}",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=fonts.legend,
        handletextpad=0.45,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.19, right=0.975, bottom=0.075, top=0.925, hspace=0.18)
    save_vector_pdf(fig, path)


# ---------------------------------------------------------------------------
# Table and audit documentation


def latex_number(value: float) -> str:
    if not np.isfinite(value):
        return r"\multicolumn{1}{c}{--}"
    # Math mode guarantees a mathematical minus sign rather than a text hyphen.
    return f"${value:.3f}$"


def write_latex_table(summary: pd.DataFrame, path: Path, label: str) -> None:
    summary = summary.set_index("cff_name").reindex(CFF_ORDER)
    all_kin_valid = bool(
        (summary["n_valid_kin_subsets"] == summary["n_total_kin_subsets"]).all()
    )
    all_obs_valid = bool(
        (summary["n_valid_obs_points"] == summary["n_total_obs_points"]).all()
    )
    validity_sentence = (
        "All 31 subset-wise and all 180 point-wise coefficients were defined "
        "for every CFF."
        if all_kin_valid and all_obs_valid
        else "The accompanying CSV reports the number of valid coefficients used for each CFF."
    )
    header = " & ".join([rf"${CFF_LATEX[cff]}$" for cff in CFF_ORDER])
    row_specs = (
        (r"$\overline{\tau}_{K}^{\mathrm{kin}}$", "mean_tau_kin_all_subsets"),
        (r"$\overline{\tau}_{K}^{\mathrm{obs}}$", "mean_tau_obs_all_points"),
        (
            r"$\tau_{K}^{\mathrm{kin}}(\{\mathrm{XS},\mathrm{BSA}\})$",
            "tau_kin_xs_bsa",
        ),
    )
    lines = [
        r"\begin{table*}[t]",
        rf"\caption{{\label{{{label}}}Baseline Kendall $\tau$-b correlations between constraint strength $S_{{i,\mathcal{{S}}}}(x)$ and $\log_{{10}}\delta_{{i,\mathcal{{S}}}}^2(x)$. In the first row, the correlation is evaluated across the 180 kinematic points for each fixed observable subset and then averaged with equal weight over all 31 nonempty subsets. In the second row, the correlation is evaluated across the 31 subsets at each fixed kinematic point and then averaged with equal weight over all 180 points. The third row gives the kinematic correlation for $\mathcal{{S}}=\{{\mathrm{{XS}},\mathrm{{BSA}}\}}$. Negative values indicate that greater constraint strength tends to accompany smaller extraction error. {validity_sentence}}}",
        r"\begin{ruledtabular}",
        r"\begin{tabular}{lcccccccc}",
        rf" & {header} \\",
    ]
    for row_label, column in row_specs:
        values = " & ".join(latex_number(float(summary.loc[cff, column])) for cff in CFF_ORDER)
        lines.append(rf"{row_label} & {values} \\")
    lines.extend(
        [
            r"\end{tabular}",
            r"\end{ruledtabular}",
            r"\end{table*}",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def append_correlation_validation(
    validation: pd.DataFrame,
    kinematic: pd.DataFrame,
    observable: pd.DataFrame,
) -> pd.DataFrame:
    rows = validation.to_dict("records")
    invalid_kin = int((~kinematic["valid"]).sum())
    invalid_obs = int((~observable["valid"]).sum())
    rows.extend(
        [
            validation_row("kinematic_coefficients_total", len(kinematic), 248, len(kinematic) == 248),
            validation_row("kinematic_coefficients_undefined", invalid_kin, 0, invalid_kin == 0),
            validation_row("observable_coefficients_total", len(observable), 1440, len(observable) == 1440),
            validation_row("observable_coefficients_undefined", invalid_obs, 0, invalid_obs == 0),
            validation_row("rows_excluded_from_input", 0, 0, True, "No outlier or row filtering was applied."),
        ]
    )
    return pd.DataFrame(rows)


def write_analysis_readme(
    path: Path,
    source: Path,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    maximum_stored_difference = float(
        comparison.get("difference_current_vs_stored", pd.Series([math.nan])).abs().max()
    )
    mismatch_count = int((~comparison["current_rounds_to_manuscript"]).sum())
    failed_checks = validation[validation["status"] == "FAIL"]
    text = f"""# Baseline Kendall correlation analysis

Input: `{source}`

No CFF extractions or Jacobian calculations are run by this analysis. Kendall's tau-b is computed with `scipy.stats.kendalltau(..., variant="b")` using the existing `constraint_strength` and `delta2` columns. The plotted/correlated response is `log10(delta2)` computed directly from the positive stored `delta2` values. No floors, outlier removal, row removal, or replacements of undefined coefficients are used.

## Audit files

- `baseline_kinematic_kendall_by_subset.csv`: 8 CFFs times 31 subsets = 248 coefficients, each across 180 points.
- `baseline_observable_kendall_by_point.csv`: 8 CFFs times 180 points = 1440 coefficients, each across 31 subsets.
- `baseline_kendall_correlation_summary.csv`: the three table rows at full precision and valid/total counts.
- `baseline_table_iv_comparison.csv`: current recomputation, stored repeatable-baseline summary, current manuscript Table IV, and legacy-data recomputation.
- `baseline_legacy_missing_combinations.csv`: the eight point/subset combinations absent from the manuscript-era dataset.
- `baseline_data_validation.csv`: dataset and correlation validation checks.

## Validation summary

- Failed checks: {len(failed_checks)}
- All kinematic coefficients valid: {bool((summary['n_valid_kin_subsets'] == summary['n_total_kin_subsets']).all())}
- All observable coefficients valid: {bool((summary['n_valid_obs_points'] == summary['n_total_obs_points']).all())}
- Maximum absolute difference from the existing repeatable-baseline summary: {maximum_stored_difference:.12g}

## Manuscript Table IV comparison

The complete repeatable-baseline recomputation differs after rounding in {mismatch_count} of 8 CFF columns from the coefficients printed in the current manuscript. The manuscript values are reproduced by the legacy `combined_jacobian_extraction_diagnostics` dataset. That legacy file contains 44,576 rather than 44,640 rows: eight point/subset combinations (64 CFF rows) are absent, and its stored extraction/Jacobian values differ from the later repeatable-baseline output. The publication table generated by this script therefore uses the complete requested repeatable-baseline data and preserves the discrepancy in `baseline_table_iv_comparison.csv`.
"""
    path.write_text(text)


def main() -> None:
    args = parse_args()
    fonts = FontSizes.from_base(args.font_size)
    configure_matplotlib(fonts)
    args.paper_outdir.mkdir(parents=True, exist_ok=True)
    args.analysis_outdir.mkdir(parents=True, exist_ok=True)

    data, initial_validation = prepare_and_validate(args.long_csv)
    kinematic = calculate_kinematic_correlations(data)
    observable = calculate_observable_correlations(data)
    summary = summarize_correlations(kinematic, observable)
    validation = append_correlation_validation(initial_validation, kinematic, observable)
    comparison = build_table_iv_comparison(
        summary,
        args.stored_summary,
        args.legacy_long_csv,
    )
    legacy_missing = find_legacy_missing_combinations(data, args.legacy_long_csv)

    kinematic.to_csv(
        args.analysis_outdir / "baseline_kinematic_kendall_by_subset.csv",
        index=False,
    )
    observable.to_csv(
        args.analysis_outdir / "baseline_observable_kendall_by_point.csv",
        index=False,
    )
    summary.to_csv(
        args.analysis_outdir / "baseline_kendall_correlation_summary.csv",
        index=False,
    )
    comparison.to_csv(
        args.analysis_outdir / "baseline_table_iv_comparison.csv",
        index=False,
    )
    legacy_missing.to_csv(
        args.analysis_outdir / "baseline_legacy_missing_combinations.csv",
        index=False,
    )
    validation.to_csv(
        args.analysis_outdir / "baseline_data_validation.csv",
        index=False,
    )

    plot_kinematic_dependence(
        data,
        kinematic,
        args.paper_outdir / "baseline_kinematic_dependence.pdf",
        fonts,
        (args.figure_width, args.figure_height),
        args.marker_size,
    )
    plot_observable_dependence(
        data,
        observable,
        args.paper_outdir / "baseline_observable_dependence.pdf",
        fonts,
        (args.figure_width, args.figure_height),
        args.marker_size,
    )
    write_latex_table(
        summary,
        args.paper_outdir / "baseline_kendall_correlations.tex",
        args.table_label,
    )
    write_analysis_readme(
        args.analysis_outdir / "README.md",
        args.long_csv,
        summary,
        comparison,
        validation,
    )

    display_columns = [
        "cff_name",
        "mean_tau_kin_all_subsets",
        "mean_tau_obs_all_points",
        "tau_kin_xs_bsa",
        "n_valid_kin_subsets",
        "n_valid_obs_points",
    ]
    print(summary[display_columns].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nTable IV comparison:")
    comparison_columns = [
        "cff_name",
        "current_recomputed_tau_obs",
        "manuscript_table_iv_tau_obs_3dp",
        "legacy_mean_tau_obs",
        "current_rounds_to_manuscript",
        "legacy_rounds_to_manuscript",
    ]
    print(
        comparison[[column for column in comparison_columns if column in comparison.columns]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )
    print(f"\nWrote paper outputs to {args.paper_outdir}")
    print(f"Wrote audit outputs to {args.analysis_outdir}")


if __name__ == "__main__":
    main()

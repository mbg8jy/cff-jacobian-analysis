#!/usr/bin/env python3
"""Compute generalized observable-contribution averages for the baseline study.

For each observable O, this script compares every nonempty baseline subset B
of the other four observables with B union {O}.  It computes

    xi_{B,O,i}(x)  = log10(delta2_{i,B}(x) / delta2_{i,B+O}(x)),
    eta_{B,O,i}(x) = log10(S_{i,B+O}(x) / S_{i,B}(x)),

averages first over the 180 kinematic points and then, with equal weight, over
the 15 possible baselines.  It writes full-precision CSVs and APS-ready LaTeX
tables for xi_{O,i} and eta_{O,i}.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_ROOT = SCRIPT_DIR.parent
DEFAULT_LONG_CSV = (
    STUDY_ROOT
    / "results"
    / "baseline_uncertainty_km15"
    / "extraction_jacobian_diagnostics_long.csv"
)
DEFAULT_ANALYSIS_OUTDIR = (
    SCRIPT_DIR / "observable_contribution_analysis" / "generalized_baseline_averages"
)
DEFAULT_PAPER_OUTDIR = STUDY_ROOT / "figures_for_paper"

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
    "ReH": r"\mathrm{Re}\,\mathcal{H}",
    "ReE": r"\mathrm{Re}\,\mathcal{E}",
    "ReHtilde": r"\mathrm{Re}\,\widetilde{\mathcal{H}}",
    "ReEtilde": r"\mathrm{Re}\,\widetilde{\mathcal{E}}",
    "ImH": r"\mathrm{Im}\,\mathcal{H}",
    "ImE": r"\mathrm{Im}\,\mathcal{E}",
    "ImHtilde": r"\mathrm{Im}\,\widetilde{\mathcal{H}}",
    "ImEtilde": r"\mathrm{Im}\,\widetilde{\mathcal{E}}",
}

EXPECTED_POINTS = 180
EXPECTED_SUBSETS = 31
EXPECTED_CFFS = 8
EXPECTED_BASELINES_PER_OBSERVABLE = 15
TABLE_PRECISION = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-csv", type=Path, default=DEFAULT_LONG_CSV)
    parser.add_argument("--analysis-outdir", type=Path, default=DEFAULT_ANALYSIS_OUTDIR)
    parser.add_argument("--paper-outdir", type=Path, default=DEFAULT_PAPER_OUTDIR)
    return parser.parse_args()


def subset_key(observables: Iterable[str]) -> frozenset[str]:
    return frozenset(str(observable).strip().upper() for observable in observables)


def parse_subset(value: str) -> frozenset[str]:
    return subset_key(part for part in str(value).split(",") if part.strip())


def subset_string(observables: Iterable[str]) -> str:
    key = subset_key(observables)
    return ",".join(observable for observable in OBSERVABLE_ORDER if observable in key)


def baseline_subsets(observable: str) -> list[frozenset[str]]:
    available = [item for item in OBSERVABLE_ORDER if item != observable]
    baselines = [
        subset_key(combo)
        for size in range(1, len(available) + 1)
        for combo in combinations(available, size)
    ]
    if len(baselines) != EXPECTED_BASELINES_PER_OBSERVABLE:
        raise RuntimeError(
            f"Generated {len(baselines)} baselines for {observable}; "
            f"expected {EXPECTED_BASELINES_PER_OBSERVABLE}."
        )
    return baselines


def validate_data(data: pd.DataFrame, source: Path) -> None:
    required = {
        "point_index",
        "cff_name",
        "subset",
        "xB",
        "neg_t",
        "delta2",
        "constraint_strength",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")
    if data["point_index"].nunique() != EXPECTED_POINTS:
        raise ValueError(
            f"Found {data['point_index'].nunique()} kinematic points; "
            f"expected {EXPECTED_POINTS}."
        )
    if data["subset_key"].nunique() != EXPECTED_SUBSETS:
        raise ValueError(
            f"Found {data['subset_key'].nunique()} observable subsets; "
            f"expected {EXPECTED_SUBSETS}."
        )
    if set(data["cff_name"]) != set(CFF_ORDER):
        raise ValueError(f"Unexpected CFF components: {sorted(data['cff_name'].unique())}")

    duplicates = data.duplicated(["subset_key", "point_index", "cff_name"], keep=False)
    if duplicates.any():
        examples = data.loc[
            duplicates, ["subset", "point_index", "cff_name"]
        ].head()
        raise ValueError(f"Duplicate subset/point/CFF entries: {examples.to_dict('records')}")

    expected_rows = EXPECTED_POINTS * EXPECTED_SUBSETS * EXPECTED_CFFS
    if len(data) != expected_rows:
        raise ValueError(f"Found {len(data)} rows; expected {expected_rows}.")
    numeric = data[["delta2", "constraint_strength"]]
    if not np.isfinite(numeric).all(axis=None):
        raise ValueError("Nonfinite delta2 or constraint strength encountered.")
    if not (numeric > 0.0).all(axis=None):
        raise ValueError("delta2 and constraint strength must be strictly positive.")


def select_subset(data: pd.DataFrame, wanted: frozenset[str]) -> pd.DataFrame:
    selected = data[data["subset_key"] == wanted].copy()
    expected_rows = EXPECTED_POINTS * EXPECTED_CFFS
    if len(selected) != expected_rows:
        raise ValueError(
            f"Subset {subset_string(wanted)} has {len(selected)} rows; "
            f"expected {expected_rows}."
        )
    return selected


def average_one_baseline(
    data: pd.DataFrame,
    observable: str,
    baseline: frozenset[str],
) -> pd.DataFrame:
    augmented = baseline | {observable}
    base = select_subset(data, baseline)
    aug = select_subset(data, augmented)
    keys = ["point_index", "cff_name"]
    columns = keys + ["xB", "neg_t", "delta2", "constraint_strength"]
    merged = base[columns].merge(
        aug[columns],
        on=keys,
        how="outer",
        suffixes=("_base", "_aug"),
        indicator=True,
        validate="one_to_one",
    )
    if not (merged["_merge"] == "both").all():
        bad = merged.loc[merged["_merge"] != "both", keys + ["_merge"]].head()
        raise ValueError(
            f"Kinematic grids differ for {subset_string(baseline)} -> "
            f"{subset_string(augmented)}: {bad.to_dict('records')}"
        )
    for coordinate in ("xB", "neg_t"):
        if not np.allclose(
            merged[f"{coordinate}_base"],
            merged[f"{coordinate}_aug"],
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise ValueError(
                f"Coordinate {coordinate} differs for {subset_string(baseline)} -> "
                f"{subset_string(augmented)}."
            )

    merged["xi"] = np.log10(merged["delta2_base"] / merged["delta2_aug"])
    merged["eta"] = np.log10(
        merged["constraint_strength_aug"] / merged["constraint_strength_base"]
    )
    if float(merged["eta"].min()) < -1.0e-12:
        raise ValueError(
            f"Negative eta below tolerance for {subset_string(baseline)} -> "
            f"{subset_string(augmented)}: {merged['eta'].min():.6g}"
        )

    averaged = merged.groupby("cff_name", sort=False).agg(
        xi=("xi", "mean"),
        eta=("eta", "mean"),
        n_kinematic_points=("point_index", "nunique"),
    )
    if not (averaged["n_kinematic_points"] == EXPECTED_POINTS).all():
        raise ValueError(
            f"Incomplete kinematic average for {subset_string(baseline)} -> "
            f"{subset_string(augmented)}."
        )
    averaged = averaged.reset_index()
    averaged.insert(0, "augmented_subset", subset_string(augmented))
    averaged.insert(0, "baseline_subset", subset_string(baseline))
    averaged.insert(0, "observable", observable)
    return averaged


def compute_averages(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_means = pd.concat(
        [
            average_one_baseline(data, observable, baseline)
            for observable in OBSERVABLE_ORDER
            for baseline in baseline_subsets(observable)
        ],
        ignore_index=True,
    )
    expected_rows = (
        len(OBSERVABLE_ORDER) * EXPECTED_BASELINES_PER_OBSERVABLE * len(CFF_ORDER)
    )
    if len(baseline_means) != expected_rows:
        raise ValueError(
            f"Computed {len(baseline_means)} baseline-level means; expected {expected_rows}."
        )

    final_means = baseline_means.groupby(["observable", "cff_name"], sort=False).agg(
        xi=("xi", "mean"),
        eta=("eta", "mean"),
        n_baselines=("baseline_subset", "nunique"),
    ).reset_index()
    if not (
        final_means["n_baselines"] == EXPECTED_BASELINES_PER_OBSERVABLE
    ).all():
        raise ValueError("At least one observable/CFF average does not contain 15 baselines.")
    return baseline_means, final_means


def pivot_metric(final_means: pd.DataFrame, metric: str) -> pd.DataFrame:
    table = final_means.pivot(index="observable", columns="cff_name", values=metric)
    return table.reindex(index=OBSERVABLE_ORDER, columns=CFF_ORDER)


def latex_number(value: float) -> str:
    if not np.isfinite(value):
        return r"\multicolumn{1}{c}{--}"
    return rf"${value:.{TABLE_PRECISION}f}$"


def latex_table(metric: str, table: pd.DataFrame) -> str:
    if metric == "xi":
        symbol = r"\xi"
        label = "tab:baseline-generalized-xi"
        interpretation = (
            r"Positive entries indicate that adding $\mathcal O$ decreased the "
            r"scale-normalized squared extraction error on average."
        )
    elif metric == "eta":
        symbol = r"\eta"
        label = "tab:baseline-generalized-eta"
        interpretation = (
            r"Positive entries indicate that adding $\mathcal O$ increased the "
            r"predicted constraint strength on average."
        )
    else:
        raise ValueError(f"Unsupported table metric: {metric}")

    caption = (
        rf"Baseline-pseudodata values of ${symbol}_{{\mathcal{{O}},i}}="
        rf"\langle {symbol}_{{B,\mathcal{{O}},i}}\rangle_B$. "
        rf"For each observable $\mathcal{{O}}$ and CFF $i$, "
        rf"${symbol}_{{B,\mathcal{{O}},i}}$ is first averaged over the 180-point "
        r"kinematic grid and the result is then averaged with equal weight over "
        r"the 15 nonempty baseline subsets $B\subseteq "
        r"\{\mathrm{XS},\mathrm{BSA},\mathrm{BCA},\mathrm{TSA},\mathrm{DSA}\}"
        r"\setminus\{\mathcal O\}$. "
        + interpretation
    )
    headers = [r"$\mathcal O$"] + [rf"${CFF_LATEX[cff]}$" for cff in CFF_ORDER]
    lines = [
        r"\begin{table*}[t]",
        rf"\caption{{\label{{{label}}}{caption}}}",
        r"\begin{ruledtabular}",
        r"\begin{tabular}{l" + "c" * len(CFF_ORDER) + "}",
        " & ".join(headers) + r" \\",
    ]
    for observable, row in table.iterrows():
        values = " & ".join(latex_number(float(row[cff])) for cff in CFF_ORDER)
        lines.append(rf"$\mathrm{{{observable}}}$ & {values} \\")
    lines.extend(
        [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}", ""]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.long_csv)
    data["subset_key"] = data["subset"].map(parse_subset)
    validate_data(data, args.long_csv)
    baseline_means, final_means = compute_averages(data)
    xi_table = pivot_metric(final_means, "xi")
    eta_table = pivot_metric(final_means, "eta")

    args.analysis_outdir.mkdir(parents=True, exist_ok=True)
    args.paper_outdir.mkdir(parents=True, exist_ok=True)
    baseline_means.to_csv(
        args.analysis_outdir / "baseline_xi_eta_by_baseline.csv", index=False
    )
    final_means.to_csv(
        args.analysis_outdir / "baseline_xi_eta_summary_long.csv", index=False
    )
    xi_table.rename_axis(index="observable").to_csv(
        args.analysis_outdir / "baseline_xi_averaged_over_baselines.csv"
    )
    eta_table.rename_axis(index="observable").to_csv(
        args.analysis_outdir / "baseline_eta_averaged_over_baselines.csv"
    )

    xi_tex = latex_table("xi", xi_table)
    eta_tex = latex_table("eta", eta_table)
    (args.paper_outdir / "baseline_xi_averaged_over_baselines.tex").write_text(xi_tex)
    (args.paper_outdir / "baseline_eta_averaged_over_baselines.tex").write_text(eta_tex)

    print("xi_{O,i} = <xi_{B,O,i}>_B")
    print(xi_table.to_string(float_format=lambda value: f"{value:.6f}"))
    print("\neta_{O,i} = <eta_{B,O,i}>_B")
    print(eta_table.to_string(float_format=lambda value: f"{value:.6f}"))
    print(f"\nWrote analysis CSVs to {args.analysis_outdir}")
    print(f"Wrote APS LaTeX tables to {args.paper_outdir}")


if __name__ == "__main__":
    main()

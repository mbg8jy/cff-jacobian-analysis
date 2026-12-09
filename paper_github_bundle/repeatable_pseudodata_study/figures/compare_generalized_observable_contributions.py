#!/usr/bin/env python3
"""Compare generalized observable-contribution tables across study variants.

For each run, observable O, CFF i, and each of the 15 nonempty baseline
subsets B that exclude O, this script computes the kinematic means

    xi_{B,O,i}  = <log10(delta2_{i,B} / delta2_{i,B+O})>_x,
    eta_{B,O,i} = <log10(S_{i,B+O} / S_{i,B})>_x.

It then averages those quantities with equal weight over B to obtain the two
5-by-8 double-averaged tables.  Each nonbaseline table is compared entrywise
with the baseline table using

    100 * abs(varied - baseline) / abs(baseline).

The median of those 40 absolute percentage changes is reported separately for
xi and eta.  Strict entrywise sign changes are also recorded explicitly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compute_generalized_observable_averages import (
    CFF_LATEX,
    CFF_ORDER,
    EXPECTED_POINTS,
    OBSERVABLE_ORDER,
    compute_averages,
    parse_subset,
    pivot_metric,
    validate_data,
)


SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = STUDY_ROOT / "results"
DEFAULT_OUTDIR = RESULTS_DIR / "generalized_observable_contribution_comparisons"

BASELINE_RUN = "baseline_uncertainty_km15"
VARIATION_RUNS = (
    "baseline_uncertainty_varied_km15",
    "experimental_like_uncertainty",
)
ALL_RUNS = (BASELINE_RUN,) + VARIATION_RUNS
RUN_LABELS = {
    BASELINE_RUN: "baseline",
    "baseline_uncertainty_varied_km15": "perturbed KM15 truth",
    "experimental_like_uncertainty": "experimental-like uncertainty and sparsity",
}
METRICS = ("xi", "eta")
BASELINE_ZERO_ATOL = 1.0e-15
TABLE_PRECISION = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory containing one subdirectory per pseudodata run.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help="Directory for reconstructed tables and comparison results.",
    )
    return parser.parse_args()


def load_and_compute(
    run: str, results_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = results_dir / run / "extraction_jacobian_diagnostics_long.csv"
    data = pd.read_csv(source)
    data["subset_key"] = data["subset"].map(parse_subset)
    validate_data(data, source)

    if "n_replicas" in data.columns:
        replicas = sorted(data["n_replicas"].dropna().unique().tolist())
        if replicas != [200]:
            raise ValueError(f"{run} reports n_replicas={replicas}; expected [200].")

    coordinate_columns = ["point_index", "xB", "Q2", "neg_t"]
    grid = data[coordinate_columns].drop_duplicates().sort_values("point_index")
    if len(grid) != EXPECTED_POINTS:
        raise ValueError(
            f"{run} has {len(grid)} distinct point/coordinate rows; "
            f"expected {EXPECTED_POINTS}."
        )
    if grid["point_index"].duplicated().any():
        raise ValueError(f"{run} maps at least one point_index to multiple coordinates.")

    by_baseline, summary_long = compute_averages(data)
    return by_baseline, summary_long, grid.reset_index(drop=True)


def check_matching_grids(reference: pd.DataFrame, candidate: pd.DataFrame, run: str) -> None:
    merged = reference.merge(
        candidate,
        on="point_index",
        how="outer",
        suffixes=("_baseline", "_varied"),
        indicator=True,
        validate="one_to_one",
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError(f"The kinematic point indices for {run} differ from baseline.")
    for coordinate in ("xB", "Q2", "neg_t"):
        if not np.allclose(
            merged[f"{coordinate}_baseline"],
            merged[f"{coordinate}_varied"],
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise ValueError(f"The {coordinate} grid for {run} differs from baseline.")


def save_run_results(
    outdir: Path,
    run: str,
    by_baseline: pd.DataFrame,
    summary_long: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    run_outdir = outdir / run
    run_outdir.mkdir(parents=True, exist_ok=True)
    by_baseline.to_csv(run_outdir / "xi_eta_by_baseline.csv", index=False)
    summary_long.to_csv(run_outdir / "xi_eta_double_averaged_long.csv", index=False)

    tables = {metric: pivot_metric(summary_long, metric) for metric in METRICS}
    for metric, table in tables.items():
        table.rename_axis(index="observable").to_csv(
            run_outdir / f"{metric}_double_averaged.csv"
        )
        (run_outdir / f"{metric}_double_averaged.tex").write_text(
            latex_double_averaged_table(metric, run, table)
        )
    return tables


def latex_double_averaged_table(
    metric: str, run: str, table: pd.DataFrame
) -> str:
    """Return an APS/REVTeX table for one double-averaged metric."""
    if metric == "xi":
        symbol = r"\xi"
        interpretation = (
            r"Positive entries indicate a reduction in scale-normalized squared "
            r"extraction error after adding $\mathcal O$."
        )
    elif metric == "eta":
        symbol = r"\eta"
        interpretation = (
            r"Positive entries indicate an increase in predicted constraint "
            r"strength after adding $\mathcal O$."
        )
    else:
        raise ValueError(f"Unsupported table metric: {metric}")

    run_label = RUN_LABELS[run]
    latex_id = run.replace("_", "-")
    caption = (
        rf"Double-averaged ${symbol}_{{\mathcal{{O}},i}}$ values for the "
        rf"{run_label} pseudodata configuration. For each observable "
        rf"$\mathcal{{O}}$ and CFF $i$, ${symbol}_{{B,\mathcal{{O}},i}}$ is "
        r"first averaged over the 180-point kinematic grid and then averaged "
        r"with equal weight over the 15 nonempty baseline subsets "
        r"$B\subseteq\{\mathrm{XS},\mathrm{BSA},\mathrm{BCA},\mathrm{TSA},"
        r"\mathrm{DSA}\}\setminus\{\mathcal O\}$. "
        + interpretation
    )
    headers = [r"$\mathcal O$"] + [
        rf"${CFF_LATEX[cff]}$" for cff in CFF_ORDER
    ]
    lines = [
        r"\begin{table*}[t]",
        rf"\caption{{\label{{tab:{latex_id}-{metric}-double-averaged}}{caption}}}",
        r"\begin{ruledtabular}",
        r"\begin{tabular}{l" + "c" * len(CFF_ORDER) + "}",
        " & ".join(headers) + r" \\",
    ]
    for observable, row in table.iterrows():
        values = " & ".join(
            rf"${float(row[cff]):.{TABLE_PRECISION}f}$" for cff in CFF_ORDER
        )
        lines.append(rf"$\mathrm{{{observable}}}$ & {values} \\")
    lines.extend(
        [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}", ""]
    )
    return "\n".join(lines)


def compare_tables(
    baseline: pd.DataFrame,
    varied: pd.DataFrame,
    run: str,
    metric: str,
) -> pd.DataFrame:
    varied = varied.reindex(index=baseline.index, columns=baseline.columns)
    if varied.isna().any().any():
        raise ValueError(f"{run} {metric} table does not match the baseline labels.")

    rows: list[dict[str, object]] = []
    for observable in OBSERVABLE_ORDER:
        for cff in CFF_ORDER:
            base_value = float(baseline.loc[observable, cff])
            varied_value = float(varied.loc[observable, cff])
            if abs(base_value) <= BASELINE_ZERO_ATOL:
                absolute_percent_change = np.nan
            else:
                absolute_percent_change = (
                    100.0 * abs(varied_value - base_value) / abs(base_value)
                )
            base_sign = int(np.sign(base_value))
            varied_sign = int(np.sign(varied_value))
            rows.append(
                {
                    "variation": run,
                    "variation_label": RUN_LABELS[run],
                    "metric": metric,
                    "observable": observable,
                    "cff_name": cff,
                    "baseline_value": base_value,
                    "varied_value": varied_value,
                    "absolute_difference": abs(varied_value - base_value),
                    "absolute_percent_change": absolute_percent_change,
                    "baseline_sign": base_sign,
                    "varied_sign": varied_sign,
                    "sign_change": base_sign != varied_sign,
                }
            )
    return pd.DataFrame(rows)


def build_summary(comparisons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, metric), group in comparisons.groupby(
        ["variation", "metric"], sort=False
    ):
        percent = group["absolute_percent_change"]
        finite = percent[np.isfinite(percent)]
        if len(finite) != len(group):
            zero_entries = group.loc[
                ~np.isfinite(percent), ["observable", "cff_name", "baseline_value"]
            ]
            raise ValueError(
                "Cannot define all entrywise percentage changes because baseline "
                f"entries are zero: {zero_entries.to_dict('records')}"
            )
        rows.append(
            {
                "variation": run,
                "variation_label": RUN_LABELS[run],
                "metric": metric,
                "n_entries": len(group),
                "median_absolute_entrywise_percent_change": float(np.median(finite)),
                "mean_absolute_entrywise_percent_change": float(np.mean(finite)),
                "maximum_absolute_entrywise_percent_change": float(np.max(finite)),
                "baseline_negative_entries": int(
                    np.count_nonzero(group["baseline_value"] < 0.0)
                ),
                "varied_negative_entries": int(
                    np.count_nonzero(group["varied_value"] < 0.0)
                ),
                "sign_changes": int(group["sign_change"].sum()),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    sign_changes: pd.DataFrame,
) -> None:
    lines = [
        "# Generalized observable-contribution comparisons",
        "",
        "For every configuration, the point-level diagnostic CSV was used to "
        "recompute the kinematic mean for each `(observable, CFF, baseline)` "
        "combination and then the equal-weight mean over the 15 nonempty "
        "baselines. No older full-subset contribution table entered the "
        "calculation.",
        "",
        "Each source was validated to contain 180 kinematic points, all 31 "
        "nonempty observable subsets, all eight CFF components, one row per "
        "point/subset/CFF combination, finite positive error and strength "
        "values, and 200 replicas. The three configurations use the same "
        "kinematic grid.",
        "",
        "The entrywise comparison is",
        "",
        "```text",
        "absolute percent change = 100 * abs(varied - baseline) / abs(baseline)",
        "```",
        "",
        "The reported median is taken over all 40 observable-CFF entries, "
        "separately for xi and eta. A sign change uses the strict numerical "
        "sign of the unrounded double-averaged entry.",
        "",
        "| Variation | Metric | Median abs. change | Mean abs. change | Maximum abs. change | Negative entries (baseline -> varied) | Sign changes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['variation_label']} | {row['metric']} | "
            f"{row['median_absolute_entrywise_percent_change']:.3f}% | "
            f"{row['mean_absolute_entrywise_percent_change']:.3f}% | "
            f"{row['maximum_absolute_entrywise_percent_change']:.3f}% | "
            f"{int(row['baseline_negative_entries'])} -> "
            f"{int(row['varied_negative_entries'])} | "
            f"{int(row['sign_changes'])} |"
        )

    lines.extend(["", "## Sign-changing entries", ""])
    if sign_changes.empty:
        lines.append("None.")
    else:
        lines.extend(
            [
                "| Variation | Metric | Observable | CFF | Baseline | Varied |",
                "| --- | --- | --- | --- | ---: | ---: |",
            ]
        )
        for _, row in sign_changes.iterrows():
            lines.append(
                f"| {row['variation_label']} | {row['metric']} | "
                f"{row['observable']} | {row['cff_name']} | "
                f"{row['baseline_value']:.12g} | {row['varied_value']:.12g} |"
            )
    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    tables_by_run: dict[str, dict[str, pd.DataFrame]] = {}
    grids: dict[str, pd.DataFrame] = {}
    for run in ALL_RUNS:
        by_baseline, summary_long, grid = load_and_compute(run, args.results_dir)
        tables_by_run[run] = save_run_results(
            args.outdir, run, by_baseline, summary_long
        )
        grids[run] = grid

    for run in VARIATION_RUNS:
        check_matching_grids(grids[BASELINE_RUN], grids[run], run)

    comparison_frames = [
        compare_tables(
            tables_by_run[BASELINE_RUN][metric],
            tables_by_run[run][metric],
            run,
            metric,
        )
        for run in VARIATION_RUNS
        for metric in METRICS
    ]
    comparisons = pd.concat(comparison_frames, ignore_index=True)
    summary = build_summary(comparisons)
    sign_changes = comparisons[comparisons["sign_change"]].copy()

    comparisons.to_csv(args.outdir / "entrywise_comparisons.csv", index=False)
    summary.to_csv(args.outdir / "comparison_summary.csv", index=False)
    sign_changes.to_csv(args.outdir / "sign_changes_vs_baseline.csv", index=False)
    write_report(args.outdir / "README.md", summary, sign_changes)

    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    if sign_changes.empty:
        print("\nNo entrywise sign changes.")
    else:
        columns = [
            "variation_label",
            "metric",
            "observable",
            "cff_name",
            "baseline_value",
            "varied_value",
        ]
        print("\nSign-changing entries:")
        print(
            sign_changes[columns].to_string(
                index=False, float_format=lambda value: f"{value:.9f}"
            )
        )
    print(f"\nWrote generalized comparisons to {args.outdir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot the baseline-study BCA contribution using the generalized xi/eta definitions.

For B = {XS, BSA, TSA, DSA}, O = BCA, and B+_O = B union {O},

    xi_{B,O,i}  = log10(delta2_{i,B} / delta2_{i,B+_O}),
    eta_{B,O,i} = log10(S_{i,B+_O} / S_{i,B}).

Thus, positive xi and eta both denote improvement upon adding BCA.  The
default output is the smoothed, publication-width PDF used in the paper.
Bicubic interpolation is display-only and does not alter the calculated data.
"""

from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_ROOT = SCRIPT_DIR.parent
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# User-facing controls

DEFAULT_LONG_CSV = (
    STUDY_ROOT
    / "results"
    / "baseline_uncertainty_km15"
    / "extraction_jacobian_diagnostics_long.csv"
)
DEFAULT_OUTPUT = STUDY_ROOT / "figures_for_paper" / "baseline_bca_xi_eta.pdf"

BASELINE_SUBSET = ("XS", "BSA", "TSA", "DSA")
ADDED_OBSERVABLE = "BCA"
AUGMENTED_SUBSET = ("XS", "BSA", "BCA", "TSA", "DSA")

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
CFF_LABELS = {
    "ReH": r"$\mathrm{Re}\,\mathcal{H}$",
    "ReE": r"$\mathrm{Re}\,\mathcal{E}$",
    "ReHtilde": r"$\mathrm{Re}\,\widetilde{\mathcal{H}}$",
    "ReEtilde": r"$\mathrm{Re}\,\widetilde{\mathcal{E}}$",
    "ImH": r"$\mathrm{Im}\,\mathcal{H}$",
    "ImE": r"$\mathrm{Im}\,\mathcal{E}$",
    "ImHtilde": r"$\mathrm{Im}\,\widetilde{\mathcal{H}}$",
    "ImEtilde": r"$\mathrm{Im}\,\widetilde{\mathcal{E}}$",
}

# The PDF is 28 inches wide internally because it contains eight columns.  At
# a 7.1-inch APS text width, the scale factor is about 1/4.  These settings
# therefore make an axis label approximately 10.5 pt after paper inclusion.
FIGURE_SIZE = (28.0, 9.8)
PAPER_LINE_WIDTH_IN = 7.1
PAPER_TEXT_SIZE_PT = 10.5
TITLE_SCALE = 1.00
AXIS_LABEL_SCALE = 1.00
TICK_LABEL_SCALE = 0.84
COLORBAR_LABEL_SCALE = 1.00
COLORBAR_TICK_SCALE = 0.84
PANEL_LABEL_SCALE = 1.20

NUM_HORIZONTAL_TICKS = 3
FIGURE_WSPACE = 0.25
FIGURE_HSPACE = 0.05
COLORBAR_WIDTH_RATIO = 0.120
AXIS_LABEL_PAD_PT = 28.0
COLORBAR_LABEL_PAD_PT = 28.0
CFF_TITLE_PAD_PT = 26.0
SHARED_X_LABEL_Y = -0.025
PDF_DPI = 600
SMOOTH_INTERPOLATION = "bicubic"
CMAP = "RdBu"


@dataclass(frozen=True)
class FontSizes:
    title: float
    axis: float
    tick: float
    colorbar: float
    colorbar_tick: float
    panel: float

    @classmethod
    def for_paper(
        cls,
        paper_text_size: float,
        paper_line_width: float,
        source_figure_width: float,
    ) -> "FontSizes":
        source_scale = source_figure_width / paper_line_width
        base = paper_text_size * source_scale
        return cls(
            title=base * TITLE_SCALE,
            axis=base * AXIS_LABEL_SCALE,
            tick=base * TICK_LABEL_SCALE,
            colorbar=base * COLORBAR_LABEL_SCALE,
            colorbar_tick=base * COLORBAR_TICK_SCALE,
            panel=base * PANEL_LABEL_SCALE,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-csv", type=Path, default=DEFAULT_LONG_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--paper-text-size", type=float, default=PAPER_TEXT_SIZE_PT)
    parser.add_argument("--paper-line-width", type=float, default=PAPER_LINE_WIDTH_IN)
    parser.add_argument("--figure-width", type=float, default=FIGURE_SIZE[0])
    parser.add_argument("--figure-height", type=float, default=FIGURE_SIZE[1])
    parser.add_argument("--pdf-dpi", type=int, default=PDF_DPI)
    parser.add_argument(
        "--unsmoothed",
        action="store_true",
        help="Use vector constant-color grid cells instead of bicubic display interpolation.",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    mactex = Path("/Library/TeX/texbin")
    if mactex.exists():
        os.environ["PATH"] = str(mactex) + os.pathsep + os.environ.get("PATH", "")
    if shutil.which("latex") is None:
        raise RuntimeError("A LaTeX executable is required for publication typography.")
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def subset_key(observables: Iterable[str]) -> frozenset[str]:
    return frozenset(str(observable).strip().upper() for observable in observables)


def parse_subset(value: str) -> frozenset[str]:
    return subset_key(part for part in str(value).split(",") if part.strip())


def select_subset(data: pd.DataFrame, wanted: Iterable[str]) -> pd.DataFrame:
    key = subset_key(wanted)
    selected = data[data["subset_key"] == key].copy()
    if selected.empty:
        raise ValueError(f"No rows found for subset {sorted(key)}.")
    duplicates = selected.duplicated(["point_index", "cff_name"], keep=False)
    if duplicates.any():
        examples = selected.loc[duplicates, ["point_index", "cff_name"]].head()
        raise ValueError(f"Duplicate point/CFF rows in {sorted(key)}: {examples.to_dict('records')}")
    return selected


def calculate_bca_ratios(data: pd.DataFrame) -> pd.DataFrame:
    """Return the generalized xi and eta for B -> B union {BCA}."""
    baseline = select_subset(data, BASELINE_SUBSET)
    augmented = select_subset(data, AUGMENTED_SUBSET)
    keys = ["point_index", "cff_name"]
    columns = keys + ["xB", "neg_t", "delta2", "constraint_strength"]
    merged = baseline[columns].merge(
        augmented[columns],
        on=keys,
        how="outer",
        suffixes=("_base", "_aug"),
        indicator=True,
        validate="one_to_one",
    )
    if not (merged["_merge"] == "both").all():
        bad = merged.loc[merged["_merge"] != "both", keys + ["_merge"]].head()
        raise ValueError(f"Baseline and augmented grids differ: {bad.to_dict('records')}")

    for coordinate in ("xB", "neg_t"):
        if not np.allclose(
            merged[f"{coordinate}_base"],
            merged[f"{coordinate}_aug"],
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise ValueError(f"Kinematic coordinate {coordinate} differs between subsets.")

    numeric_columns = [
        "delta2_base",
        "delta2_aug",
        "constraint_strength_base",
        "constraint_strength_aug",
    ]
    numeric = merged[numeric_columns]
    if not np.isfinite(numeric).all(axis=None):
        raise ValueError("Nonfinite extraction error or constraint strength encountered.")
    if not (numeric > 0.0).all(axis=None):
        raise ValueError("Extraction errors and constraint strengths must be strictly positive.")

    merged["xB"] = merged["xB_aug"]
    merged["neg_t"] = merged["neg_t_aug"]
    merged["xi"] = np.log10(merged["delta2_base"] / merged["delta2_aug"])
    merged["eta"] = np.log10(
        merged["constraint_strength_aug"] / merged["constraint_strength_base"]
    )
    if float(merged["eta"].min()) < -1.0e-12:
        raise ValueError(
            "The augmented constraint strength is smaller than the baseline strength; "
            f"minimum eta is {merged['eta'].min():.6g}."
        )

    expected_rows = 180 * len(CFF_ORDER)
    if len(merged) != expected_rows:
        raise ValueError(f"Found {len(merged)} matched rows; expected {expected_rows}.")
    if set(merged["cff_name"]) != set(CFF_ORDER):
        raise ValueError(f"Unexpected CFF components: {sorted(merged['cff_name'].unique())}")
    return merged.drop(columns="_merge")


def grid_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(sorted(np.unique(values)), dtype=float)
    if values.size < 2:
        raise ValueError("At least two grid coordinates are required.")
    midpoints = 0.5 * (values[:-1] + values[1:])
    return np.r_[
        values[0] - (midpoints[0] - values[0]),
        midpoints,
        values[-1] + (values[-1] - midpoints[-1]),
    ]


def symmetric_color_scale(
    values: np.ndarray,
) -> tuple[mcolors.Normalize, mcolors.Colormap, float, float]:
    """Return a magnitude-symmetric scale and the attained display interval.

    The normalization is symmetric about zero, so values ``+a`` and ``-a``
    have equal color darkness.  The colorbar itself can then be cropped to the
    interval attained by the data without changing that symmetric mapping.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("Cannot construct a color scale from no finite values.")
    display_lower = min(0.0, float(finite.min()))
    display_upper = max(0.0, float(finite.max()))
    limit = max(abs(display_lower), abs(display_upper))
    if limit == 0.0:
        limit = 1.0
        display_lower, display_upper = -1.0, 1.0
    norm = mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    return norm, plt.get_cmap(CMAP), display_lower, display_upper


def plot_heatmaps(
    ratios: pd.DataFrame,
    output: Path,
    fonts: FontSizes,
    figure_size: tuple[float, float],
    smoothed: bool,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=figure_size)
    grid = fig.add_gridspec(
        2,
        9,
        width_ratios=[1.0] * 8 + [COLORBAR_WIDTH_RATIO],
        wspace=FIGURE_WSPACE,
        hspace=FIGURE_HSPACE,
        left=0.065,
        right=0.955,
        bottom=0.12,
        top=0.89,
    )
    axes = np.array(
        [[fig.add_subplot(grid[row, column]) for column in range(8)] for row in range(2)]
    )
    colorbar_axes = [fig.add_subplot(grid[row, 8]) for row in range(2)]
    x_edges = grid_edges(ratios["neg_t"].to_numpy())
    y_edges = grid_edges(ratios["xB"].to_numpy())
    tick_min = np.floor(float(ratios["neg_t"].min()) * 10.0) / 10.0
    tick_max = np.ceil(float(ratios["neg_t"].max()) * 10.0) / 10.0
    horizontal_ticks = np.linspace(tick_min, tick_max, NUM_HORIZONTAL_TICKS)
    rows = (
        ("xi", r"$\xi_{B,\mathcal{O},i}$"),
        ("eta", r"$\eta_{B,\mathcal{O},i}$"),
    )

    for row, (metric, colorbar_label) in enumerate(rows):
        norm, metric_colormap, display_lower, display_upper = symmetric_color_scale(
            ratios[metric].to_numpy(dtype=float)
        )
        artist = None
        for column, cff in enumerate(CFF_ORDER):
            ax = axes[row, column]
            block = ratios[ratios["cff_name"] == cff]
            pivot = block.pivot(index="xB", columns="neg_t", values=metric)
            expected_shape = (len(y_edges) - 1, len(x_edges) - 1)
            if pivot.shape != expected_shape or pivot.isna().any().any():
                raise ValueError(
                    f"Incomplete {metric} grid for {cff}: {pivot.shape}; "
                    f"expected {expected_shape}."
                )
            if smoothed:
                artist = ax.imshow(
                    pivot.to_numpy(),
                    origin="lower",
                    extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
                    cmap=metric_colormap,
                    norm=norm,
                    interpolation=SMOOTH_INTERPOLATION,
                    interpolation_stage="data",
                    aspect="auto",
                )
            else:
                artist = ax.pcolormesh(
                    x_edges,
                    y_edges,
                    pivot.to_numpy(),
                    cmap=metric_colormap,
                    norm=norm,
                    shading="flat",
                )
                artist.set_clip_path(ax.patch)

            ax.set_box_aspect(1.0)
            if row == 0:
                ax.set_title(
                    CFF_LABELS[cff], fontsize=fonts.title, pad=CFF_TITLE_PAD_PT
                )
            ax.set_xticks(horizontal_ticks)
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(
                    lambda value, _position: f"{value:.2f}".rstrip("0").rstrip(".")
                )
            )
            ax.tick_params(axis="both", labelsize=fonts.tick)
            if column > 0:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.tick_params(labelbottom=False)

        axes[row, 0].set_ylabel(
            r"$x_B$", fontsize=fonts.axis, labelpad=AXIS_LABEL_PAD_PT
        )
        if artist is None:
            raise RuntimeError(f"No heatmap artist created for {metric}.")
        colorbar = fig.colorbar(artist, cax=colorbar_axes[row])
        colorbar.set_label(
            colorbar_label,
            fontsize=fonts.colorbar,
            labelpad=COLORBAR_LABEL_PAD_PT,
        )
        colorbar.ax.set_ylim(display_lower, display_upper)
        colorbar.set_ticks(np.linspace(display_lower, display_upper, 3))
        colorbar.ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(
                lambda value, _position: f"{value:.2f}".rstrip("0").rstrip(".")
            )
        )
        colorbar.ax.tick_params(labelsize=fonts.colorbar_tick)

    # Box-aspect enforcement can make the heatmap axes shorter than their
    # GridSpec cells.  Match each colorbar's vertical extent to its row.
    fig.canvas.draw()
    for row, colorbar_axis in enumerate(colorbar_axes):
        heatmap_position = axes[row, 0].get_position()
        colorbar_position = colorbar_axis.get_position()
        colorbar_axis.set_position(
            [
                colorbar_position.x0,
                heatmap_position.y0,
                colorbar_position.width,
                heatmap_position.height,
            ]
        )

    fig.supxlabel(
        r"$-t\;[\mathrm{GeV}^2]$",
        x=0.49,
        y=SHARED_X_LABEL_Y,
        fontsize=fonts.axis,
    )
    fig.text(-0.004, 0.905, "(a)", fontsize=fonts.panel, ha="left", va="top")
    fig.text(-0.004, 0.485, "(b)", fontsize=fonts.panel, ha="left", va="top")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    data = pd.read_csv(args.long_csv)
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
        raise ValueError(f"{args.long_csv} is missing required columns: {missing}")
    data["subset_key"] = data["subset"].map(parse_subset)
    ratios = calculate_bca_ratios(data)
    fonts = FontSizes.for_paper(
        args.paper_text_size,
        args.paper_line_width,
        args.figure_width,
    )
    plot_heatmaps(
        ratios,
        args.output,
        fonts,
        (args.figure_width, args.figure_height),
        smoothed=not args.unsmoothed,
        dpi=args.pdf_dpi,
    )
    print(f"Wrote {args.output}")
    print(
        "Definition: xi = log10(delta2_B / delta2_Bplus), "
        "eta = log10(S_Bplus / S_B)"
    )
    print(f"Rows: {len(ratios)}; points: {ratios['point_index'].nunique()}; CFFs: {ratios['cff_name'].nunique()}")
    print(f"xi range: [{ratios['xi'].min():.6g}, {ratios['xi'].max():.6g}]")
    print(f"eta range: [{ratios['eta'].min():.6g}, {ratios['eta'].max():.6g}]")
    print(
        f"Effective axis-label size at {args.paper_line_width:g} in: "
        f"{args.paper_text_size:g} pt"
    )


if __name__ == "__main__":
    main()

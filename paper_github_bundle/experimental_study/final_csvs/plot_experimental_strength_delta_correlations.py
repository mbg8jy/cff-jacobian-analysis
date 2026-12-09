#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot experimental replica-variance-vs-strength diagnostics and tables.

This script reads ``experimental_combined_diagnostics_long.csv`` and produces
separate figures/tables for two beam-energy windows:

  - 5 <= k <= 6 GeV
  - 10 <= k <= 11 GeV

Within each window it keeps only kinematic points with 24 phi angles, then
plots log10(replica variance) against log10(S_i) for ReH, ReE, ImH, and ImE.
The correlation tables report all eight CFFs.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
MPLCONFIGDIR = Path(__file__).resolve().parent / ".mplconfig"
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter


PLOT_CFFS = ["ReH", "ReE", "ImH", "ImE"]
TABLE_CFFS = ["ReH", "ReE", "ReHtilde", "ReEtilde", "ImH", "ImE", "ImHtilde", "ImEtilde"]
CFF_LABELS = {
    "ReH": r"$\Re\,\mathcal{H}$",
    "ReE": r"$\Re\,\mathcal{E}$",
    "ReHtilde": r"$\Re\,\widetilde{\mathcal{H}}$",
    "ReEtilde": r"$\Re\,\widetilde{\mathcal{E}}$",
    "ImH": r"$\Im\,\mathcal{H}$",
    "ImE": r"$\Im\,\mathcal{E}$",
    "ImHtilde": r"$\Im\,\widetilde{\mathcal{H}}$",
    "ImEtilde": r"$\Im\,\widetilde{\mathcal{E}}$",
}
WINDOWS = [
    ("beam_5to6", 5.0, 6.0, r"$5 \leq k \leq 6~\mathrm{GeV}$"),
    ("beam_10to11", 10.0, 11.0, r"$10 \leq k \leq 11~\mathrm{GeV}$"),
]

# Typography controls.  These are intentionally collected here so the final
# figure can be retuned for paper/caption placement without editing plot code.
# Match the typography hierarchy used by the baseline pseudodata
# kinematic-dependence figure (20 pt base font).
BASE_FONT_SIZE = 20
AXIS_LABEL_FONT_SIZE = 27
TICK_LABEL_FONT_SIZE = 17
PANEL_LABEL_FONT_SIZE = 24
COLORBAR_LABEL_FONT_SIZE = 27
COLORBAR_TICK_FONT_SIZE = 17
TABLE_FONT_SIZE = 12
FIGURE_SIZE = (7.6, 11.0)


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Experimental strength/replica-variance diagnostic plots.")
    p.add_argument("--csv", default=str(here / "experimental_combined_diagnostics_long.csv"))
    p.add_argument("--outdir", default=str(here / "strength_delta_by_beam"))
    p.add_argument("--n-phi", type=int, default=24)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--no-usetex", action="store_true",
                   help="Disable Matplotlib usetex even if a latex executable is available.")
    return p.parse_args()


def find_latex() -> str | None:
    """Find LaTeX even when MacTeX is not on this shell's PATH."""
    found = shutil.which("latex")
    if found:
        return found
    for texdir in [
        "/Library/TeX/texbin",
        "/usr/local/texlive/2026/bin/universal-darwin",
        "/usr/local/texlive/2025/bin/universal-darwin",
    ]:
        latex = Path(texdir) / "latex"
        if latex.exists():
            os.environ["PATH"] = texdir + os.pathsep + os.environ.get("PATH", "")
            return str(latex)
    return None


def configure_matplotlib(use_tex: bool) -> None:
    plt.rcParams.update({
        "font.size": BASE_FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "xtick.labelsize": TICK_LABEL_FONT_SIZE,
        "ytick.labelsize": TICK_LABEL_FONT_SIZE,
        "legend.fontsize": BASE_FONT_SIZE,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.bbox": "tight",
    })
    if use_tex:
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
            "axes.formatter.use_mathtext": False,
        })
    else:
        plt.rcParams.update({
            "text.usetex": False,
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
        })


def finite_xy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "log10_replica_variance" not in out.columns:
        out["log10_replica_variance"] = np.where(
            out["replica_variance"] > 0,
            np.log10(out["replica_variance"]),
            np.nan,
        )
    if "log10_constraint_strength" not in out.columns:
        out["log10_constraint_strength"] = np.where(
            out["constraint_strength"] > 0,
            np.log10(out["constraint_strength"]),
            np.nan,
        )
    cols = ["log10_replica_variance", "log10_constraint_strength", "neg_t"]
    return out[np.isfinite(out[cols]).all(axis=1)]


def correlation_values(x: pd.Series, y: pd.Series) -> Tuple[float, float, float]:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 3:
        return np.nan, np.nan, np.nan
    a = pair.iloc[:, 0]
    b = pair.iloc[:, 1]
    return (
        float(a.corr(b, method="pearson")),
        float(a.corr(b, method="spearman")),
        float(a.corr(b, method="kendall")),
    )


def pad_axes(ax, x: pd.Series, y: pd.Series, frac: float = 0.08) -> None:
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    xv = xv[np.isfinite(xv)]
    yv = yv[np.isfinite(yv)]
    if xv.size:
        xmin, xmax = float(np.min(xv)), float(np.max(xv))
        dx = xmax - xmin
        if dx == 0:
            dx = max(abs(xmin), 1.0)
        ax.set_xlim(xmin - frac * dx, xmax + frac * dx)
    if yv.size:
        ymin, ymax = float(np.min(yv)), float(np.max(yv))
        dy = ymax - ymin
        if dy == 0:
            dy = max(abs(ymin), 1.0)
        ax.set_ylim(ymin - frac * dy, ymax + frac * dy)


def latex_number_formatter(use_tex: bool) -> FuncFormatter:
    def _fmt(value, _pos):
        if not np.isfinite(value):
            return ""
        if abs(value) < 1e-10:
            value = 0.0
        text = f"{value:.2f}".rstrip("0").rstrip(".")
        if use_tex:
            return rf"${text}$"
        return text
    return FuncFormatter(_fmt)


def write_latex_table(rows: List[Dict], path: Path, caption: str) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\begin{tabular}{lrrr}",
        r"\hline\hline",
        r"CFF & $r_P$ & $\rho_S$ & $\tau_K$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{CFF_LABELS[row['cff']]} & "
            f"{row['pearson']:.3f} & {row['spearman']:.3f} & {row['kendall']:.3f} \\\\"
        )
    lines.extend([
        r"\hline\hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    path.write_text("\n".join(lines))


def plot_window(df: pd.DataFrame, tag: str, kmin: float, kmax: float,
                title: str, outdir: Path, dpi: int, use_tex: bool) -> None:
    sub = df[(df["n_phi"] == 24) & (df["k"] >= kmin) & (df["k"] <= kmax)]
    sub = finite_xy(sub[sub["cff_name"].isin(TABLE_CFFS)])
    if sub.empty:
        raise RuntimeError(f"No finite rows for {tag}; check n_phi/k filters.")

    plot_sub = sub[sub["cff_name"].isin(PLOT_CFFS)]
    norm = Normalize(vmin=float(plot_sub["neg_t"].min()), vmax=float(plot_sub["neg_t"].max()))
    cmap = "viridis"
    fig = plt.figure(figsize=FIGURE_SIZE)
    gs = GridSpec(
        4, 2,
        figure=fig,
        width_ratios=[1.0, 0.045],
        wspace=0.34,
        hspace=0.34,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(4)]
    cax = fig.add_subplot(gs[:, 1])
    letters = ["(a)", "(b)", "(c)", "(d)"]
    number_formatter = latex_number_formatter(use_tex)

    for ax, cff, letter in zip(axes, PLOT_CFFS, letters):
        cdf = plot_sub[plot_sub["cff_name"] == cff]
        sc = ax.scatter(
            cdf["log10_constraint_strength"],
            cdf["log10_replica_variance"],
            c=cdf["neg_t"],
            cmap=cmap,
            norm=norm,
            s=42,
            alpha=0.86,
            linewidths=0.25,
            edgecolors="black",
        )
        ax.text(0.96, 0.90, letter, transform=ax.transAxes,
                ha="right", va="top", fontsize=PANEL_LABEL_FONT_SIZE)
        ax.grid(alpha=0.24, linewidth=0.7)
        pad_axes(ax, cdf["log10_constraint_strength"], cdf["log10_replica_variance"])
        ax.xaxis.set_major_formatter(number_formatter)
        ax.yaxis.set_major_formatter(number_formatter)
        ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

    corr_rows = []
    for cff in TABLE_CFFS:
        cdf = sub[sub["cff_name"] == cff]
        pearson, spearman, kendall = correlation_values(
            cdf["log10_constraint_strength"], cdf["log10_replica_variance"]
        )
        corr_rows.append({
            "cff": cff,
            "pearson": pearson,
            "spearman": spearman,
            "kendall": kendall,
            "n": int(len(cdf)),
        })

    axes[-1].set_xlabel(r"$\log_{10}\mathcal{S}$")
    fig.supylabel(
        r"$\log_{10}\mathrm{Var}\,[\widehat{p}]$",
        x=0.014,
        fontsize=AXIS_LABEL_FONT_SIZE,
    )
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label(r"$-t~[\mathrm{GeV}^2]$", fontsize=COLORBAR_LABEL_FONT_SIZE)
    cbar.ax.yaxis.set_major_formatter(number_formatter)
    cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
    fig.subplots_adjust(left=0.17, right=0.88, bottom=0.075, top=0.985)

    png = outdir / f"experimental_lograwvariance_vs_logstrength_{tag}.png"
    pdf_name = (
        "experimental_correlation_5to6.pdf"
        if tag == "beam_5to6"
        else f"experimental_lograwvariance_vs_logstrength_{tag}.pdf"
    )
    pdf = outdir / pdf_name
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    plt.close(fig)

    corr_csv = outdir / f"experimental_strength_rawvariance_correlations_{tag}.csv"
    corr_tex = outdir / f"experimental_strength_rawvariance_correlations_{tag}.tex"
    pd.DataFrame(corr_rows).to_csv(corr_csv, index=False)
    write_latex_table(
        corr_rows,
        corr_tex,
        caption=(
            r"Correlation coefficients between $\log_{10}\mathrm{Var}\,\widehat{p}_i$ and "
            rf"$\log_{{10}}\mathcal{{S}}_i$ for {title}."
        ),
    )
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")
    print(f"Wrote {corr_csv}")
    print(f"Wrote {corr_tex}")


def main():
    args = parse_args()
    latex_path = find_latex()
    use_tex = (not args.no_usetex) and latex_path is not None
    configure_matplotlib(use_tex)

    df = pd.read_csv(args.csv)
    required = {
        "n_phi", "k", "neg_t", "cff_name",
        "constraint_strength", "replica_variance",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"Missing required columns in {args.csv}: {missing}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for tag, kmin, kmax, title in WINDOWS:
        plot_window(df, tag, kmin, kmax, title, outdir, args.dpi, use_tex)

    print("Used Matplotlib usetex:", use_tex)
    if use_tex:
        print("LaTeX executable:", latex_path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate combined experimental Jacobian/extraction point outputs.

Outputs:

  experimental_combined_diagnostics_wide.csv
      one row per experimental kinematic point.

  experimental_combined_diagnostics_long.csv
      one row per (experimental kinematic point, CFF).

  experimental_interactive_diagnostics.html
      self-contained interactive scatter explorer.

For real experimental data, ``delta2`` and ``Delta2`` are KM15-reference
diagnostic proxies:

    delta_i^2 = ((mean_i - KM15_i) / scale_i)^2 + (std_i / scale_i)^2.

The CSVs also include explicit replica-variance columns, which do not depend
on the KM15 reference point.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


CFF_NAMES = [
    "ReH", "ReE", "ReHtilde", "ReEtilde",
    "ImH", "ImE", "ImHtilde", "ImEtilde",
]


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Aggregate combined experimental diagnostics.")
    p.add_argument("--indir", default=str(here / "combined_experimental_sweep" / "point_outputs"))
    p.add_argument("--outdir", default=str(here / "combined_experimental_sweep" / "analysis"))
    p.add_argument("--glob", default="experimental_combined_*.npz")
    p.add_argument("--make-html", action="store_true", default=True)
    return p.parse_args()


def scalar(data, key, default=np.nan):
    if key not in data.files:
        return default
    value = data[key]
    return value.item() if getattr(value, "shape", ()) == () else value.tolist()


def safe_log10(x) -> float:
    x = float(x)
    return float(np.log10(x)) if np.isfinite(x) and x > 0 else float("nan")


def load_records(indir: Path, pattern: str) -> List[Dict]:
    paths = sorted(indir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No {pattern} files in {indir}")
    records = []
    for path in paths:
        with np.load(path, allow_pickle=True) as d:
            names = [str(x) for x in d["cff_names"]]
            records.append({
                "source_npz": path.name,
                "task_id": int(scalar(d, "task_id")),
                "point_index": int(scalar(d, "point_index")),
                "study_year": int(scalar(d, "study_year")),
                "bin": str(scalar(d, "bin", "")),
                "k": float(scalar(d, "k")),
                "Q2": float(scalar(d, "Q2")),
                "xB": float(scalar(d, "xB")),
                "t": float(scalar(d, "t")),
                "neg_t": -float(scalar(d, "t")),
                "subset": str(scalar(d, "subset")),
                "n_phi": int(scalar(d, "n_phi")),
                "n_replicas": int(scalar(d, "n_replicas")),
                "phi_deg_json": json.dumps([float(x) for x in np.asarray(d["phi_deg"], float)]),
                "rank": int(scalar(d, "rank")),
                "kappa_eff": float(scalar(d, "kappa_eff")),
                "log10_kappa_eff": safe_log10(scalar(d, "kappa_eff")),
                "stable_rank": float(scalar(d, "stable_rank")),
                "sigma_min_eff": float(scalar(d, "sigma_min_eff")),
                "Delta2": float(scalar(d, "Delta2_vs_km15")),
                "Delta2_vs_km15": float(scalar(d, "Delta2_vs_km15")),
                "runtime_sec": float(scalar(d, "runtime_sec")),
                "cff_names": names,
                "cff_scales": np.asarray(d["cff_scales"], float),
                "km15_cffs": np.asarray(d["km15_cffs"], float),
                "singular_values": np.asarray(d["singular_values"], float),
                "visibility": np.asarray(d["visibility"], float),
                "constraint_strength": np.asarray(d["constraint_strength"], float),
                "mean_cffs": np.asarray(d["mean_cffs"], float),
                "var_cffs": np.asarray(d["var_cffs"], float),
                "std_cffs": np.asarray(d["std_cffs"], float),
                "bias_vs_km15": np.asarray(d["bias_vs_km15"], float),
                "scaled_bias_vs_km15": np.asarray(d["scaled_bias_vs_km15"], float),
                "scaled_std": np.asarray(d["scaled_std"], float),
                "scaled_variance": np.asarray(d["scaled_variance"], float),
                "delta2_vs_km15": np.asarray(d["delta2_vs_km15"], float),
            })
    return records


def build_tables(records: List[Dict]):
    wide_rows = []
    long_rows = []
    for rec in records:
        base = {
            "source_npz": rec["source_npz"],
            "task_id": rec["task_id"],
            "point_index": rec["point_index"],
            "study_year": rec["study_year"],
            "bin": rec["bin"],
            "k": rec["k"],
            "Q2": rec["Q2"],
            "xB": rec["xB"],
            "t": rec["t"],
            "neg_t": rec["neg_t"],
            "subset": rec["subset"],
            "n_phi": rec["n_phi"],
            "n_replicas": rec["n_replicas"],
            "phi_deg_json": rec["phi_deg_json"],
            "rank": rec["rank"],
            "kappa_eff": rec["kappa_eff"],
            "log10_kappa_eff": rec["log10_kappa_eff"],
            "stable_rank": rec["stable_rank"],
            "sigma_min_eff": rec["sigma_min_eff"],
            "Delta2": rec["Delta2"],
            "Delta2_vs_km15": rec["Delta2_vs_km15"],
            "total_replica_variance": float(np.sum(rec["var_cffs"])),
            "total_scaled_replica_variance": float(np.sum(rec["scaled_variance"])),
            "log10_total_scaled_replica_variance": safe_log10(np.sum(rec["scaled_variance"])),
            "runtime_sec": rec["runtime_sec"],
        }
        wide = dict(base)
        for i, name in enumerate(rec["cff_names"]):
            wide[f"km15_{name}"] = rec["km15_cffs"][i]
            wide[f"sigma_{i + 1}"] = rec["singular_values"][i]
            wide[f"visibility_{name}"] = rec["visibility"][i]
            wide[f"constraint_strength_{name}"] = rec["constraint_strength"][i]
            wide[f"log10_constraint_strength_{name}"] = safe_log10(rec["constraint_strength"][i])
            wide[f"mean_{name}"] = rec["mean_cffs"][i]
            wide[f"std_{name}"] = rec["std_cffs"][i]
            wide[f"var_{name}"] = rec["var_cffs"][i]
            wide[f"replica_variance_{name}"] = rec["var_cffs"][i]
            wide[f"bias_vs_km15_{name}"] = rec["bias_vs_km15"][i]
            wide[f"scaled_bias_vs_km15_{name}"] = rec["scaled_bias_vs_km15"][i]
            wide[f"scaled_std_{name}"] = rec["scaled_std"][i]
            wide[f"scaled_variance_{name}"] = rec["scaled_variance"][i]
            wide[f"scaled_replica_variance_{name}"] = rec["scaled_variance"][i]
            wide[f"log10_scaled_replica_variance_{name}"] = safe_log10(rec["scaled_variance"][i])
            wide[f"delta2_{name}"] = rec["delta2_vs_km15"][i]
        wide_rows.append(wide)

        for i, name in enumerate(rec["cff_names"]):
            long = dict(base)
            long.update({
                "cff_index": i,
                "cff_name": name,
                "cff_scale": rec["cff_scales"][i],
                "km15_cff": rec["km15_cffs"][i],
                "singular_value": rec["singular_values"][i],
                "visibility": rec["visibility"][i],
                "one_minus_visibility": 1.0 - rec["visibility"][i],
                "constraint_strength": rec["constraint_strength"][i],
                "log10_constraint_strength": safe_log10(rec["constraint_strength"][i]),
                "mean_cff": rec["mean_cffs"][i],
                "std_cff": rec["std_cffs"][i],
                "var_cff": rec["var_cffs"][i],
                "replica_variance": rec["var_cffs"][i],
                "bias_vs_km15": rec["bias_vs_km15"][i],
                "abs_bias_vs_km15": abs(rec["bias_vs_km15"][i]),
                "scaled_bias_vs_km15": rec["scaled_bias_vs_km15"][i],
                "abs_scaled_bias_vs_km15": abs(rec["scaled_bias_vs_km15"][i]),
                "scaled_std": rec["scaled_std"][i],
                "scaled_variance": rec["scaled_variance"][i],
                "log10_scaled_variance": safe_log10(rec["scaled_variance"][i]),
                "scaled_replica_variance": rec["scaled_variance"][i],
                "log10_scaled_replica_variance": safe_log10(rec["scaled_variance"][i]),
                "delta2": rec["delta2_vs_km15"][i],
                "delta2_vs_km15": rec["delta2_vs_km15"][i],
                "log10_delta2": safe_log10(rec["delta2_vs_km15"][i]),
            })
            long_rows.append(long)

    wide_df = pd.DataFrame(wide_rows).sort_values(["study_year", "Q2", "xB", "t", "point_index"])
    long_df = pd.DataFrame(long_rows).sort_values(["study_year", "Q2", "xB", "t", "point_index", "cff_index"])
    return wide_df, long_df


def main():
    args = parse_args()
    indir = Path(args.indir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    records = load_records(indir, args.glob)
    wide, long = build_tables(records)

    wide_path = outdir / "experimental_combined_diagnostics_wide.csv"
    long_path = outdir / "experimental_combined_diagnostics_long.csv"
    wide.to_csv(wide_path, index=False)
    long.to_csv(long_path, index=False)
    print(f"Wrote {wide_path} ({len(wide)} rows)")
    print(f"Wrote {long_path} ({len(long)} rows)")
    print("Phi-count distribution:")
    print(wide["n_phi"].value_counts().sort_index().to_string())
    print("Beam-energy distribution:")
    print(wide["k"].value_counts().sort_index().to_string())

    if args.make_html:
        from make_combined_interactive_html import build_html
        html_path = outdir / "experimental_combined_interactive_diagnostics.html"
        build_html(str(wide_path), str(long_path), str(html_path))


if __name__ == "__main__":
    main()

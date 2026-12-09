#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate combined point outputs into diagnostic CSVs and HTML."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


CFF_NAMES = [
    "ReH", "ReE", "ReHtilde", "ReEtilde",
    "ImH", "ImE", "ImHtilde", "ImEtilde",
]


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate combined pseudodata study outputs.")
    p.add_argument("--indir", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--glob", default="combined_point_*.npz")
    p.add_argument("--make-html", action="store_true", default=True)
    return p.parse_args()


def scalar(d, key, default=np.nan):
    if key not in d.files:
        return default
    v = d[key]
    return v.item() if getattr(v, "shape", ()) == () else v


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
            records.append({
                "source_npz": path.name,
                "task_id": int(scalar(d, "task_id")),
                "point_index": int(scalar(d, "point_index")),
                "t": float(scalar(d, "t")),
                "xB": float(scalar(d, "xB")),
                "Q2": float(scalar(d, "Q2")),
                "k": float(scalar(d, "k")),
                "n_phi": int(scalar(d, "n_phi")),
                "n_replicas": int(scalar(d, "n_replicas")),
                "truth_cffs": np.asarray(d["truth_cffs"], float),
                "cff_scales": np.asarray(d["cff_scales"], float),
                "subsets": [str(x) for x in d["subsets"]],
                "n_obs": np.asarray(d["n_obs"], int),
                "rank": np.asarray(d["rank"], int),
                "kappa_eff": np.asarray(d["kappa_eff"], float),
                "stable_rank": np.asarray(d["stable_rank"], float),
                "sigma_min_eff": np.asarray(d["sigma_min_eff"], float),
                "singular_values": np.asarray(d["singular_values"], float),
                "visibility": np.asarray(d["visibility"], float),
                "constraint_strength": np.asarray(d["constraint_strength"], float),
                "mean_cffs": np.asarray(d["mean_cffs"], float),
                "std_cffs": np.asarray(d["std_cffs"], float),
                "var_cffs": np.asarray(d["var_cffs"], float),
                "bias_cffs": np.asarray(d["bias_cffs"], float),
                "scaled_bias": np.asarray(d["scaled_bias"], float),
                "scaled_std": np.asarray(d["scaled_std"], float),
                "scaled_variance": np.asarray(d["scaled_variance"], float),
                "delta2": np.asarray(d["delta2"], float),
                "Delta2": np.asarray(d["Delta2"], float),
                "runtime_sec": np.asarray(d["runtime_sec"], float),
            })
    return records


def build_tables(records: List[Dict]):
    wide_rows = []
    long_rows = []
    for rec in records:
        for isub, subset in enumerate(rec["subsets"]):
            base = {
                "source_npz": rec["source_npz"],
                "task_id": rec["task_id"],
                "point_index": rec["point_index"],
                "t": rec["t"],
                "neg_t": -rec["t"],
                "xB": rec["xB"],
                "Q2": rec["Q2"],
                "k": rec["k"],
                "subset": subset,
                "n_obs": int(rec["n_obs"][isub]),
                "n_phi": rec["n_phi"],
                "n_replicas": rec["n_replicas"],
                "rank": int(rec["rank"][isub]),
                "kappa_eff": float(rec["kappa_eff"][isub]),
                "log10_kappa_eff": safe_log10(rec["kappa_eff"][isub]),
                "stable_rank": float(rec["stable_rank"][isub]),
                "sigma_min_eff": float(rec["sigma_min_eff"][isub]),
                "Delta2": float(rec["Delta2"][isub]),
                "total_scaled_replica_variance": float(np.sum(rec["scaled_variance"][isub])),
                "log10_total_scaled_replica_variance": safe_log10(np.sum(rec["scaled_variance"][isub])),
                "runtime_sec": float(rec["runtime_sec"][isub]),
            }
            wrow = dict(base)
            for i, name in enumerate(CFF_NAMES):
                wrow[f"truth_{name}"] = rec["truth_cffs"][i]
                wrow[f"mean_{name}"] = rec["mean_cffs"][isub, i]
                wrow[f"std_{name}"] = rec["std_cffs"][isub, i]
                wrow[f"replica_variance_{name}"] = rec["var_cffs"][isub, i]
                wrow[f"bias_{name}"] = rec["bias_cffs"][isub, i]
                wrow[f"scaled_bias_{name}"] = rec["scaled_bias"][isub, i]
                wrow[f"abs_scaled_bias_{name}"] = abs(rec["scaled_bias"][isub, i])
                wrow[f"scaled_std_{name}"] = rec["scaled_std"][isub, i]
                wrow[f"scaled_variance_{name}"] = rec["scaled_variance"][isub, i]
                wrow[f"scaled_replica_variance_{name}"] = rec["scaled_variance"][isub, i]
                wrow[f"delta2_{name}"] = rec["delta2"][isub, i]
                wrow[f"visibility_{name}"] = rec["visibility"][isub, i]
                wrow[f"one_minus_visibility_{name}"] = 1.0 - rec["visibility"][isub, i]
                wrow[f"constraint_strength_{name}"] = rec["constraint_strength"][isub, i]
                wrow[f"log10_constraint_strength_{name}"] = safe_log10(rec["constraint_strength"][isub, i])
            wide_rows.append(wrow)

            for i, name in enumerate(CFF_NAMES):
                lrow = dict(base)
                lrow.update({
                    "cff_index": i,
                    "cff_name": name,
                    "cff_scale": rec["cff_scales"][i],
                    "truth": rec["truth_cffs"][i],
                    "mean": rec["mean_cffs"][isub, i],
                    "std": rec["std_cffs"][isub, i],
                    "replica_variance": rec["var_cffs"][isub, i],
                    "bias": rec["bias_cffs"][isub, i],
                    "scaled_bias": rec["scaled_bias"][isub, i],
                    "abs_scaled_bias": abs(rec["scaled_bias"][isub, i]),
                    "scaled_std": rec["scaled_std"][isub, i],
                    "scaled_variance": rec["scaled_variance"][isub, i],
                    "scaled_replica_variance": rec["scaled_variance"][isub, i],
                    "log10_scaled_replica_variance": safe_log10(rec["scaled_variance"][isub, i]),
                    "delta2": rec["delta2"][isub, i],
                    "log10_delta2": safe_log10(rec["delta2"][isub, i]),
                    "visibility": rec["visibility"][isub, i],
                    "one_minus_visibility": 1.0 - rec["visibility"][isub, i],
                    "constraint_strength": rec["constraint_strength"][isub, i],
                    "log10_constraint_strength": safe_log10(rec["constraint_strength"][isub, i]),
                })
                long_rows.append(lrow)
    wide = pd.DataFrame(wide_rows).sort_values(["subset", "point_index"])
    long = pd.DataFrame(long_rows).sort_values(["subset", "point_index", "cff_index"])
    return wide, long


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    records = load_records(Path(args.indir), args.glob)
    wide, long = build_tables(records)

    wide_path = outdir / "extraction_jacobian_diagnostics_wide.csv"
    long_path = outdir / "extraction_jacobian_diagnostics_long.csv"
    wide.to_csv(wide_path, index=False)
    long.to_csv(long_path, index=False)
    print(f"Wrote {wide_path} ({len(wide)} rows)")
    print(f"Wrote {long_path} ({len(long)} rows)")

    if args.make_html:
        import make_interactive_diagnostics_html as html
        html.main_from_paths(str(wide_path), str(long_path), str(outdir / "interactive_diagnostics.html"))


if __name__ == "__main__":
    main()

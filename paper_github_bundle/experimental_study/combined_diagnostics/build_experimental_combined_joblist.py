#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the joblist for combined experimental Jacobian/extraction tasks.

Each job corresponds to one experimental kinematic point and contains the
measured phi-dependent XS/BSA values and uncertainties used by the combined
worker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = "../data_preparation/experimental_dvcs_final.csv"
DEFAULT_OUTDIR = "combined_experimental_sweep"


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Build joblist for combined experimental diagnostics.")
    p.add_argument("--csv", default=str(here / DEFAULT_INPUT),
                   help="Prepared experimental_dvcs_final.csv.")
    p.add_argument("--outdir", default=str(here / DEFAULT_OUTDIR),
                   help="Directory where joblist.json and selected point CSV are written.")
    return p.parse_args()


def scalar_or_none(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return value


def main():
    args = parse_args()
    df = pd.read_csv(args.csv)

    required = [
        "study_year", "bin", "k", "Q2", "xB", "t", "phi",
        "XS", "XS_total_error", "BSA", "BSA_total_error",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns in {args.csv}: {missing}")

    key_cols = ["study_year", "bin", "k", "Q2", "xB", "t"]
    jobs = []
    selected_rows = []
    grouped = df.sort_values(key_cols + ["phi"]).groupby(key_cols, dropna=False, sort=True)
    for task_id, (keys, g) in enumerate(grouped):
        study_year, bin_id, k, q2, xb, t = keys
        g = g.sort_values("phi")
        job = {
            "task_id": task_id,
            "point_index": task_id,
            "study_year": int(study_year),
            "bin": scalar_or_none(bin_id),
            "k": float(k),
            "Q2": float(q2),
            "xB": float(xb),
            "t": float(t),
            "subset": "XS,BSA",
            "active_obs": ["xs", "bsa"],
            "phi_deg": [float(x) for x in g["phi"].to_numpy()],
            "XS": [float(x) for x in g["XS"].to_numpy()],
            "XS_total_error": [float(x) for x in g["XS_total_error"].to_numpy()],
            "BSA": [float(x) for x in g["BSA"].to_numpy()],
            "BSA_total_error": [float(x) for x in g["BSA_total_error"].to_numpy()],
            "n_phi": int(len(g)),
        }
        jobs.append(job)
        selected_rows.append({
            "task_id": task_id,
            "point_index": task_id,
            "study_year": int(study_year),
            "bin": scalar_or_none(bin_id),
            "k": float(k),
            "Q2": float(q2),
            "xB": float(xb),
            "t": float(t),
            "n_phi": int(len(g)),
        })

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    joblist_path = outdir / "joblist.json"
    selected_path = outdir / "selected_experimental_points.csv"
    with joblist_path.open("w") as f:
        json.dump(jobs, f, indent=2)
    pd.DataFrame(selected_rows).to_csv(selected_path, index=False)

    print(f"Wrote {joblist_path} ({len(jobs)} jobs)")
    print(f"Wrote {selected_path}")
    if jobs:
        print(f"Set Slurm array to: --array=0-{len(jobs) - 1}")
    print("Phi-count distribution:")
    print(pd.Series([j["n_phi"] for j in jobs]).value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Precompute KM15 CFF references for experimental combined diagnostics.

The PyTorch Apptainer image used for the LBFGS extraction may not contain
``gepard``.  This script is intended to run once in the host/module Python
environment before the Slurm array tasks enter the container.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


CFF_COLUMNS = [
    "km15_ReH", "km15_ReE", "km15_ReHtilde", "km15_ReEtilde",
    "km15_ImH", "km15_ImE", "km15_ImHtilde", "km15_ImEtilde",
]


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Build KM15 reference CFF CSV from a combined joblist.")
    p.add_argument("--joblist", default=str(here / "combined_experimental_sweep" / "joblist.json"))
    p.add_argument("--out", default=str(here / "combined_experimental_sweep" / "km15_reference_cffs.csv"))
    return p.parse_args()


def km15_cffs(xb: float, t: float, q2: float, k_beam: float):
    try:
        import gepard as g
        from gepard.fits import th_KM15
    except Exception as exc:
        raise SystemExit(
            "Could not import gepard/KM15 while building the reference table. "
            "Run this script in the same non-container Rivanna environment that "
            f"worked for the earlier KM15 pseudodata generation. Original error: {exc}"
        )

    dp = g.DataPoint(
        xB=float(xb),
        t=float(t),
        Q2=float(q2),
        phi=0.0,
        process="ep2epgamma",
        exptype="fixed target",
        in1energy=float(k_beam),
        in1charge=-1,
        observable="XS",
    )
    return [
        float(th_KM15.ReH(dp)),
        float(th_KM15.ReE(dp)),
        float(th_KM15.ReHt(dp)),
        float(th_KM15.ReEt(dp)),
        float(th_KM15.ImH(dp)),
        float(th_KM15.ImE(dp)),
        float(th_KM15.ImHt(dp)),
        float(th_KM15.ImEt(dp)),
    ]


def main():
    args = parse_args()
    with open(args.joblist) as f:
        jobs = json.load(f)

    rows = []
    for job in jobs:
        vals = km15_cffs(job["xB"], job["t"], job["Q2"], job["k"])
        row = {
            "task_id": int(job["task_id"]),
            "point_index": int(job["point_index"]),
            "study_year": int(job["study_year"]),
            "bin": "" if job.get("bin") is None else str(job.get("bin")),
            "k": float(job["k"]),
            "Q2": float(job["Q2"]),
            "xB": float(job["xB"]),
            "t": float(job["t"]),
        }
        row.update({col: val for col, val in zip(CFF_COLUMNS, vals)})
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out} ({len(rows)} KM15 reference rows)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build one-job-per-selected-point joblist for the combined study pipeline."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from study_common import OBS_UPPER, load_config


def parse_args():
    p = argparse.ArgumentParser(description="Build combined pseudodata joblist.")
    p.add_argument("--config", default="study_config_template.json")
    p.add_argument("--grid", required=True)
    p.add_argument("--outdir", required=True)
    return p.parse_args()


def n_obs(subset: str) -> int:
    return subset.count(",") + 1


def all_subsets(min_nobs: int, max_nobs: int):
    for size in range(min_nobs, max_nobs + 1):
        for sub in combinations(OBS_UPPER, size):
            yield ",".join(sub)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    with open(args.grid) as f:
        grid = json.load(f)

    sel_cfg = cfg.get("selection", {})
    tmin = float(sel_cfg.get("abs_t_min", 0.30))
    tmax = float(sel_cfg.get("abs_t_max", 0.60))
    xbmin = float(sel_cfg.get("xB_min", 0.25))
    xbmax = float(sel_cfg.get("xB_max", 0.40))

    ext_cfg = cfg.get("extraction", {})
    min_nobs = int(ext_cfg.get("min_nobs", 1))
    max_nobs = int(ext_cfg.get("max_nobs", 5))
    subsets = list(all_subsets(min_nobs, max_nobs))

    jobs = []
    selected_rows = []
    for point in grid:
        neg_t = -float(point["t"])
        xb = float(point["xB"])
        if not (tmin <= neg_t <= tmax and xbmin <= xb <= xbmax):
            continue
        job = {
            "task_id": len(jobs),
            "point_index": int(point["point_index"]),
            "t": float(point["t"]),
            "xB": xb,
            "Q2": float(point["Q2"]),
            "truth_cffs": [float(x) for x in point["truth_cffs"]],
            "subsets": subsets,
        }
        jobs.append(job)
        selected_rows.append({
            "task_id": job["task_id"],
            "point_index": job["point_index"],
            "t": job["t"],
            "xB": job["xB"],
            "Q2": job["Q2"],
            "n_subsets": len(subsets),
        })

    if not jobs:
        raise SystemExit("No selected kinematic points. Check selection bounds.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    joblist_path = outdir / "combined_joblist.json"
    selected_path = outdir / "selected_points.csv"
    with joblist_path.open("w") as f:
        json.dump(jobs, f, indent=2)

    import pandas as pd
    pd.DataFrame(selected_rows).to_csv(selected_path, index=False)

    print(f"Wrote {joblist_path} ({len(jobs)} point jobs)")
    print(f"Wrote {selected_path}")
    print(f"Subsets per point: {len(subsets)}")
    print(f"Set Slurm array to: --array=0-{len(jobs) - 1}")


if __name__ == "__main__":
    main()

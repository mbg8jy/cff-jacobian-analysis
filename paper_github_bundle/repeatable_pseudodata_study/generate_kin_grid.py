#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a GEPARD-fit-based kinematic grid for one pseudodata study.

The output grid stores the possibly perturbed truth CFFs.  Every later stage
uses this file, so varying the truth in the JSON config is enough to rerun the
entire analysis with a new truth model.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import gepard as g
import gepard.fits as gepard_fits

import cross_section_script
from study_common import CFF_NAMES, apply_truth_variation, load_config


MASS_PROTON_GEV = 0.93827208816


def parse_args():
    p = argparse.ArgumentParser(description="Generate configurable GEPARD-fit grid.")
    p.add_argument("--config", default="study_config_template.json")
    p.add_argument("--out", default=None,
                   help="Output grid path. Defaults to <workdir>/kin_grid.json.")
    return p.parse_args()


def linspace_from_block(block):
    return np.linspace(float(block["min"]), float(block["max"]), int(block["n"]))


def normalize_fit_source(source: str) -> str:
    return str(source).strip().upper().replace("-", "").replace("_", "")


def get_gepard_fit(source: str):
    """Return the GEPARD theory object named by truth.source.

    Configs may use friendly names like ``KM15`` or ``KM-20``; these map to
    GEPARD fit objects such as ``gepard.fits.th_KM15`` and ``th_KM20``.
    """
    normalized = normalize_fit_source(source)
    fit_name = f"th_{normalized}"
    try:
        return getattr(gepard_fits, fit_name)
    except AttributeError as exc:
        available = sorted(name for name in dir(gepard_fits) if name.startswith("th_"))
        raise ValueError(
            f"Could not find GEPARD fit {fit_name!r} for truth.source={source!r}. "
            f"Available th_* fits include: {', '.join(available)}"
        ) from exc


def fit_truth_cffs(xb: float, t: float, q2: float, beam_energy: float, fit) -> list[float]:
    dp = g.DataPoint(
        xB=float(xb),
        t=float(t),
        Q2=float(q2),
        phi=0.0,
        process="ep2epgamma",
        exptype="fixed target",
        in1energy=float(beam_energy),
        in1charge=-1,
        observable="XS",
    )
    return [
        float(fit.ReH(dp)),
        float(fit.ReE(dp)),
        float(fit.ReHt(dp)),
        float(fit.ReEt(dp)),
        float(fit.ImH(dp)),
        float(fit.ImE(dp)),
        float(fit.ImHt(dp)),
        float(fit.ImEt(dp)),
    ]


def main():
    args = parse_args()
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else Path("kin_grid.json")

    xb_values = linspace_from_block(cfg["xB_values"])
    abs_t_values = linspace_from_block(cfg["abs_t_values"])
    q2 = float(cfg["q2"])
    beam_energy = float(cfg["beam_energy"])
    truth_source = cfg.get("truth", {}).get("source", "KM15")
    truth_fit = get_gepard_fit(truth_source)

    points = []
    for point_index, (xb, abs_t) in enumerate(itertools.product(xb_values, abs_t_values)):
        t = -float(abs_t)
        epsilon = cross_section_script.compute_epsilon(float(xb), q2)
        abs_t_min = abs(cross_section_script.compute_t_min(float(xb), q2, epsilon))
        xb_min = q2 / (2.0 * MASS_PROTON_GEV * beam_energy)
        if abs_t < abs_t_min or xb < xb_min or xb > 1.0:
            continue

        truth = fit_truth_cffs(float(xb), t, q2, beam_energy, truth_fit)
        varied_truth = apply_truth_variation(truth, cfg, len(points))
        points.append({
            "point_index": len(points),
            "t": round(t, 6),
            "xB": round(float(xb), 6),
            "Q2": round(q2, 6),
            "truth_source": normalize_fit_source(truth_source),
            "truth_cffs": varied_truth,
        })

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(points, f, indent=2)

    print(f"Wrote {len(points)} kinematic points to {out}")
    print(f"Truth source: {truth_source}")
    print(f"Set Slurm array to: --array=0-{len(points) - 1}")

    if points:
        cff_matrix = np.asarray([p["truth_cffs"] for p in points], dtype=float)
        print("\nCFF range across grid:")
        for name, col in zip(CFF_NAMES, cff_matrix.T):
            print(f"  {name:10s} min={col.min(): .6g} max={col.max(): .6g} mean={col.mean(): .6g}")


if __name__ == "__main__":
    main()

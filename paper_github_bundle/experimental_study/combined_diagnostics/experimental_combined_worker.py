#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One experimental point: KM15 Jacobian diagnostics + {XS,BSA} extraction.

Each Slurm array task reads one entry from a joblist built from
``experimental_dvcs_final.csv``.  For that kinematic point it:

  1. computes the finite-difference Jacobian at the KM15 CFF vector,
     using the point's actual beam energy, measured phi angles, and measured
     total experimental uncertainties as whitening weights;
  2. performs the same 8-CFF LBFGS replica extraction used in the
     multikinematic pseudodata studies, but with experimental XS/BSA values
     and uncertainties;
  3. writes one combined ``experimental_combined_*.npz`` file.

For real experimental data there is no known truth.  The output therefore
stores both the extracted replica statistics and a KM15-reference proxy

    delta_i^2(KM15) = ((mean_i - KM15_i) / scale_i)^2 + (std_i / scale_i)^2.

Use this as a diagnostic comparison to KM15, not as a literal ground-truth MSE.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for path in [ROOT / "multikinematic_extractions", ROOT / "jacobian_computation"]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    import gepard as g
    from gepard.fits import th_KM15
except Exception as exc:  # pragma: no cover - depends on Rivanna/gepard env
    g = None
    th_KM15 = None
    GEPARD_IMPORT_ERROR = exc
else:
    GEPARD_IMPORT_ERROR = None

from cross_section_script import compute_observables
from extraction_core import CFF_NAMES, OBS_INDEX, ExtractionConfig, train_one_replica


ACTIVE_OBS_LOWER = ("xs", "bsa")
ACTIVE_OBS_UPPER = ("XS", "BSA")
SUBSET = "XS,BSA"
OBS_KEY = {"XS": "xs", "BSA": "bsa"}
CFF_SCALES = np.array([1.0, 1.0, 1.0, 150.0, 1.0, 1.0, 1.0, 150.0], dtype=float)
FD_REL_EPS = 1e-3
RANK_TOL = 1e-3
USING_WW = True

_SHARED: Dict[str, object] = {}


def parse_args():
    p = argparse.ArgumentParser(description="Combined experimental point worker.")
    p.add_argument("--joblist", required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--outdir", default="combined_experimental_sweep/point_outputs")
    p.add_argument("--km15-csv", default=None,
                   help="Optional precomputed KM15 reference CFF CSV.")
    p.add_argument("--n-replicas", type=int, default=200)
    p.add_argument("--n-procs", type=int, default=16)
    p.add_argument("--lbfgs-steps", type=int, default=200)
    p.add_argument("--base-seed", type=int, default=3333)
    p.add_argument("--jac-fd-eps", type=float, default=FD_REL_EPS)
    p.add_argument("--train-fd-eps", type=float, default=2e-3)
    p.add_argument("--rank-tol", type=float, default=RANK_TOL)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_job(path: str, task_id: int) -> Dict:
    with open(path) as f:
        jobs = json.load(f)
    if task_id < 0 or task_id >= len(jobs):
        raise SystemExit(f"task-id {task_id} out of range [0, {len(jobs) - 1}]")
    return jobs[task_id]


def output_tag(job: Dict) -> str:
    return f"experimental_combined_{int(job['study_year'])}_point_{int(job['point_index']):04d}__XS-BSA"


def cff_dict(c8: Sequence[float]) -> Dict[str, float]:
    return {
        "re_h": float(c8[0]), "re_e": float(c8[1]),
        "re_ht": float(c8[2]), "re_et": float(c8[3]),
        "im_h": float(c8[4]), "im_e": float(c8[5]),
        "im_ht": float(c8[6]), "im_et": float(c8[7]),
    }


def km15_truth_cffs(xb: float, t: float, q2: float, k_beam: float) -> np.ndarray:
    if g is None or th_KM15 is None:
        raise RuntimeError(
            "Could not import gepard/KM15. Run this on Rivanna in the same "
            f"environment used for KM15 pseudodata. Original error: {GEPARD_IMPORT_ERROR}"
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
    return np.array([
        float(th_KM15.ReH(dp)),
        float(th_KM15.ReE(dp)),
        float(th_KM15.ReHt(dp)),
        float(th_KM15.ReEt(dp)),
        float(th_KM15.ImH(dp)),
        float(th_KM15.ImE(dp)),
        float(th_KM15.ImHt(dp)),
        float(th_KM15.ImEt(dp)),
    ], dtype=float)


def km15_truth_cffs_from_csv(path: str, job: Dict) -> np.ndarray:
    import pandas as pd

    df = pd.read_csv(path)
    if "point_index" not in df.columns:
        raise ValueError(f"{path} is missing point_index")
    matches = df[df["point_index"].astype(int) == int(job["point_index"])]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one KM15 reference row for point_index={job['point_index']} "
            f"in {path}, found {len(matches)}"
        )
    row = matches.iloc[0]
    cols = [
        "km15_ReH", "km15_ReE", "km15_ReHtilde", "km15_ReEtilde",
        "km15_ImH", "km15_ImE", "km15_ImHtilde", "km15_ImEtilde",
    ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing KM15 CFF columns: {missing}")
    vals = np.asarray([row[c] for c in cols], dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"Nonfinite KM15 CFF values for point_index={job['point_index']}")
    return vals


def forward_vec(phi_rad: np.ndarray, k_beam: float, q2: float, xb: float,
                t: float, c8: Sequence[float]) -> np.ndarray:
    obs = compute_observables(
        phi_rad=phi_rad,
        k_beam=float(k_beam),
        q_squared=float(q2),
        xb=float(xb),
        t=float(t),
        cffs=cff_dict(c8),
        using_ww=bool(USING_WW),
    )
    return np.column_stack([obs[OBS_KEY[o]] for o in ACTIVE_OBS_UPPER]).reshape(-1)


def build_training_arrays(job: Dict):
    phi_rad = np.deg2rad(np.asarray(job["phi_deg"], dtype=np.float64))
    n_phi = phi_rad.shape[0]
    y_central5 = np.zeros((n_phi, 5), dtype=np.float64)
    y_sigma5 = np.ones((n_phi, 5), dtype=np.float64)

    y_central5[:, OBS_INDEX["xs"]] = np.asarray(job["XS"], dtype=np.float64)
    y_sigma5[:, OBS_INDEX["xs"]] = np.maximum(
        np.asarray(job["XS_total_error"], dtype=np.float64), 1e-12
    )
    y_central5[:, OBS_INDEX["bsa"]] = np.asarray(job["BSA"], dtype=np.float64)
    y_sigma5[:, OBS_INDEX["bsa"]] = np.maximum(
        np.asarray(job["BSA_total_error"], dtype=np.float64), 1e-12
    )
    return phi_rad, y_central5, y_sigma5


def sigma_vec_from_job(job: Dict) -> np.ndarray:
    sigma = np.column_stack([
        np.asarray(job["XS_total_error"], dtype=np.float64),
        np.asarray(job["BSA_total_error"], dtype=np.float64),
    ]).reshape(-1)
    return np.maximum(sigma, 1e-12)


def compute_jacobian(phi_rad: np.ndarray, sigma: np.ndarray, k_beam: float,
                     q2: float, xb: float, t: float, ref8: np.ndarray,
                     fd_eps: float) -> np.ndarray:
    y0 = forward_vec(phi_rad, k_beam, q2, xb, t, ref8)
    jac = np.zeros((y0.size, 8), dtype=float)
    for j in range(8):
        step = float(fd_eps) * max(1.0, abs(float(ref8[j])))
        cp = ref8.copy()
        cm = ref8.copy()
        cp[j] += step
        cm[j] -= step
        yp = forward_vec(phi_rad, k_beam, q2, xb, t, cp)
        ym = forward_vec(phi_rad, k_beam, q2, xb, t, cm)
        jac[:, j] = (yp - ym) / (2.0 * step)
    return (jac / sigma[:, None]) * CFF_SCALES[None, :]


def svd_metrics(a: np.ndarray, rank_tol: float) -> Dict:
    _, s_raw, vh = np.linalg.svd(a, full_matrices=True)
    v = vh.T
    s = np.zeros(8, dtype=float)
    s[:len(s_raw)] = s_raw
    active = (s / max(s[0], 1e-300) > rank_tol) if s[0] > 0 else np.zeros(8, dtype=bool)
    rank = int(np.sum(active))
    kappa_eff = float(s[0] / s[rank - 1]) if rank > 0 and s[rank - 1] > 0 else np.inf
    stable_rank = float(np.sum(s ** 2) / (s[0] ** 2)) if s[0] > 0 else 0.0
    visibility = np.sum(v[:, active] ** 2, axis=1)
    strength = np.sum((s[None, :] ** 2) * (v ** 2), axis=1)
    return {
        "singular_values": s,
        "right_singular_vectors": v,
        "rank": rank,
        "sigma_min_eff": float(s[rank - 1]) if rank > 0 else 0.0,
        "kappa_eff": kappa_eff,
        "stable_rank": stable_rank,
        "visibility": visibility,
        "constraint_strength": strength,
    }


def _pool_init(phi_rad, y_central5, y_sigma5, kin3, active_obs, cfg):
    import torch
    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _SHARED["phi_rad"] = phi_rad
    _SHARED["y_central5"] = y_central5
    _SHARED["y_sigma5"] = y_sigma5
    _SHARED["kin3"] = kin3
    _SHARED["active_obs"] = active_obs
    _SHARED["cfg"] = cfg


def _replica_task(replica_id: int) -> Tuple[int, np.ndarray, float]:
    cffs_hat, loss = train_one_replica(
        replica_id,
        _SHARED["phi_rad"],
        _SHARED["y_central5"],
        _SHARED["y_sigma5"],
        _SHARED["kin3"],
        _SHARED["active_obs"],
        _SHARED["cfg"],
    )
    return replica_id, cffs_hat, loss


def main():
    args = parse_args()
    job = load_job(args.joblist, args.task_id)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"{output_tag(job)}.npz"
    if outpath.exists() and not args.overwrite:
        print(f"[skip] {outpath} exists (use --overwrite to redo).")
        return

    t, xb, q2, k_beam = (float(job["t"]), float(job["xB"]), float(job["Q2"]), float(job["k"]))
    phi_rad, y_central5, y_sigma5 = build_training_arrays(job)
    sigma = sigma_vec_from_job(job)

    print(
        f"[combined task={args.task_id} point={job['point_index']}] "
        f"year={job['study_year']} k={k_beam:.5g} Q2={q2:.5g} "
        f"xB={xb:.5g} t={t:.5g} n_phi={len(phi_rad)}"
    )

    if args.km15_csv:
        km15_cffs = km15_truth_cffs_from_csv(args.km15_csv, job)
    else:
        km15_cffs = km15_truth_cffs(xb, t, q2, k_beam)
    jac = compute_jacobian(phi_rad, sigma, k_beam, q2, xb, t, km15_cffs, args.jac_fd_eps)
    if not np.all(np.isfinite(jac)):
        bad = int(jac.size - np.count_nonzero(np.isfinite(jac)))
        raise FloatingPointError(f"nonfinite Jacobian entries: {bad}")
    metrics = svd_metrics(jac, args.rank_tol)

    cfg = ExtractionConfig(
        k_beam=k_beam,
        fd_eps=float(args.train_fd_eps),
        lbfgs_steps=int(args.lbfgs_steps),
        base_seed=int(args.base_seed),
        phi_n=int(len(phi_rad)),
    )

    r_count = int(args.n_replicas)
    cffs_rep = np.zeros((r_count, 8), dtype=np.float64)
    best_val = np.zeros(r_count, dtype=np.float64)
    initargs = (phi_rad, y_central5, y_sigma5, (t, xb, q2), ACTIVE_OBS_LOWER, cfg)

    t0 = time.time()
    if int(args.n_procs) == 1:
        _pool_init(*initargs)
        for r in range(r_count):
            _, c, loss = _replica_task(r)
            cffs_rep[r] = c
            best_val[r] = loss
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(args.n_procs), mp_context=ctx,
                                 initializer=_pool_init, initargs=initargs) as ex:
            for r, c, loss in ex.map(_replica_task, range(r_count), chunksize=1):
                cffs_rep[r] = c
                best_val[r] = loss
    runtime_sec = time.time() - t0

    mean_cffs = np.mean(cffs_rep, axis=0)
    var_cffs = np.var(cffs_rep, axis=0, ddof=1 if r_count > 1 else 0)
    std_cffs = np.sqrt(var_cffs)
    bias_vs_km15 = mean_cffs - km15_cffs
    scaled_bias_vs_km15 = bias_vs_km15 / CFF_SCALES
    scaled_std = std_cffs / CFF_SCALES
    scaled_variance = scaled_std ** 2
    delta2_vs_km15 = scaled_bias_vs_km15 ** 2 + scaled_variance
    Delta2_vs_km15 = float(np.sum(delta2_vs_km15))

    np.savez(
        outpath,
        task_id=np.array(int(args.task_id)),
        point_index=np.array(int(job["point_index"])),
        study_year=np.array(int(job["study_year"])),
        bin=np.array("" if job.get("bin") is None else str(job.get("bin"))),
        k=np.array(k_beam),
        Q2=np.array(q2),
        xB=np.array(xb),
        t=np.array(t),
        subset=np.array(SUBSET),
        active_obs=np.array(ACTIVE_OBS_LOWER),
        phi_deg=np.asarray(job["phi_deg"], dtype=np.float64),
        y_xs=np.asarray(job["XS"], dtype=np.float64),
        y_xs_sigma=np.asarray(job["XS_total_error"], dtype=np.float64),
        y_bsa=np.asarray(job["BSA"], dtype=np.float64),
        y_bsa_sigma=np.asarray(job["BSA_total_error"], dtype=np.float64),
        n_phi=np.array(len(phi_rad)),
        n_replicas=np.array(r_count),
        cff_names=np.array(CFF_NAMES),
        cff_scales=CFF_SCALES,
        km15_cffs=km15_cffs,
        rank=np.array(int(metrics["rank"])),
        kappa_eff=np.array(float(metrics["kappa_eff"])),
        stable_rank=np.array(float(metrics["stable_rank"])),
        sigma_min_eff=np.array(float(metrics["sigma_min_eff"])),
        singular_values=metrics["singular_values"],
        right_singular_vectors=metrics["right_singular_vectors"],
        visibility=metrics["visibility"],
        constraint_strength=metrics["constraint_strength"],
        mean_cffs=mean_cffs,
        var_cffs=var_cffs,
        std_cffs=std_cffs,
        bias_vs_km15=bias_vs_km15,
        scaled_bias_vs_km15=scaled_bias_vs_km15,
        scaled_std=scaled_std,
        scaled_variance=scaled_variance,
        delta2_vs_km15=delta2_vs_km15,
        Delta2_vs_km15=np.array(Delta2_vs_km15),
        cffs_rep=cffs_rep,
        best_val=best_val,
        runtime_sec=np.array(runtime_sec),
    )
    print(
        f"[done task={args.task_id}] rank={metrics['rank']} "
        f"kappa_eff={metrics['kappa_eff']:.4g} Delta2_vs_km15={Delta2_vs_km15:.4g} "
        f"replicas={r_count} runtime={runtime_sec:.1f}s saved={outpath}"
    )


if __name__ == "__main__":
    main()

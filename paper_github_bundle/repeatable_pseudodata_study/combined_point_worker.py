#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One selected pseudodata point: Jacobian metrics + all subset extractions."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from cross_section_script import compute_observables
from extraction_core import (
    ALL_OBS_LOWER,
    CFF_NAMES,
    OBS_INDEX,
    ExtractionConfig,
    make_pseudodata,
    replica_statistics,
    train_one_replica,
)
from study_common import OBS_UPPER, cff_scales, load_config, sigma_floors_lower


N_CFFS = 8
OBS_KEY = dict(zip(OBS_UPPER, ALL_OBS_LOWER))
SUBSET_TAG = {o.lower(): o for o in OBS_UPPER}
_SHARED: Dict[str, object] = {}


def parse_args():
    p = argparse.ArgumentParser(description="Combined pseudodata point worker.")
    p.add_argument("--config", required=True)
    p.add_argument("--joblist", required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--n-replicas", type=int, default=None)
    p.add_argument("--n-procs", type=int, default=None)
    p.add_argument("--lbfgs-steps", type=int, default=None)
    p.add_argument("--base-seed", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_job(path: str, task_id: int) -> Dict:
    with open(path) as f:
        jobs = json.load(f)
    if task_id < 0 or task_id >= len(jobs):
        raise SystemExit(f"task-id {task_id} out of range [0, {len(jobs) - 1}]")
    return jobs[task_id]


def subset_to_lower(subset: str):
    parts = [p.strip().upper() for p in subset.split(",") if p.strip()]
    bad = [p for p in parts if p not in OBS_KEY]
    if bad:
        raise ValueError(f"Unknown observables in subset {subset!r}: {bad}")
    return [OBS_KEY[o] for o in OBS_UPPER if o in parts]


def active_to_subset(active_obs: Sequence[str]) -> str:
    return ",".join(SUBSET_TAG[o] for o in active_obs)


def cff_dict(c8: Sequence[float]) -> Dict[str, float]:
    return {
        "re_h": float(c8[0]), "re_e": float(c8[1]),
        "re_ht": float(c8[2]), "re_et": float(c8[3]),
        "im_h": float(c8[4]), "im_e": float(c8[5]),
        "im_ht": float(c8[6]), "im_et": float(c8[7]),
    }


def forward_subset(phi_rad, k_beam, q2, xb, t, c8, active_obs):
    obs = compute_observables(
        phi_rad=phi_rad,
        k_beam=float(k_beam),
        q_squared=float(q2),
        xb=float(xb),
        t=float(t),
        cffs=cff_dict(c8),
        using_ww=True,
    )
    return np.column_stack([obs[o] for o in active_obs]).reshape(-1)


def compute_jacobian(phi_rad, sigma, k_beam, q2, xb, t, truth8, active_obs,
                     fd_eps, scales):
    y0 = forward_subset(phi_rad, k_beam, q2, xb, t, truth8, active_obs)
    jac = np.zeros((y0.size, N_CFFS), dtype=float)
    for j in range(N_CFFS):
        step = float(fd_eps) * max(1.0, abs(float(truth8[j])))
        cp = truth8.copy()
        cm = truth8.copy()
        cp[j] += step
        cm[j] -= step
        yp = forward_subset(phi_rad, k_beam, q2, xb, t, cp, active_obs)
        ym = forward_subset(phi_rad, k_beam, q2, xb, t, cm, active_obs)
        jac[:, j] = (yp - ym) / (2.0 * step)
    return (jac / sigma[:, None]) * scales[None, :]


def svd_metrics(a: np.ndarray, rank_tol: float) -> Dict[str, np.ndarray | float | int]:
    _, s_raw, vh = np.linalg.svd(a, full_matrices=True)
    v = vh.T
    s = np.zeros(N_CFFS, dtype=float)
    s[:len(s_raw)] = s_raw
    active = (s / max(s[0], 1e-300) > rank_tol) if s[0] > 0 else np.zeros(N_CFFS, dtype=bool)
    rank = int(np.sum(active))
    kappa = float(s[0] / s[rank - 1]) if rank > 0 and s[rank - 1] > 0 else np.inf
    stable_rank = float(np.sum(s ** 2) / (s[0] ** 2)) if s[0] > 0 else 0.0
    return {
        "singular_values": s,
        "right_singular_vectors": v,
        "rank": rank,
        "sigma_min_eff": float(s[rank - 1]) if rank > 0 else 0.0,
        "kappa_eff": kappa,
        "stable_rank": stable_rank,
        "visibility": np.sum(v[:, active] ** 2, axis=1),
        "constraint_strength": np.sum((s[None, :] ** 2) * (v ** 2), axis=1),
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


def run_replicas(phi_rad, y_central5, y_sigma5, kin3, active_obs, cfg, n_replicas, n_procs):
    cffs_rep = np.zeros((n_replicas, N_CFFS), dtype=float)
    best_val = np.zeros(n_replicas, dtype=float)
    initargs = (phi_rad, y_central5, y_sigma5, kin3, tuple(active_obs), cfg)
    if n_procs == 1:
        _pool_init(*initargs)
        for r in range(n_replicas):
            _, c, loss = _replica_task(r)
            cffs_rep[r] = c
            best_val[r] = loss
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_procs, mp_context=ctx,
                                 initializer=_pool_init, initargs=initargs) as ex:
            for r, c, loss in ex.map(_replica_task, range(n_replicas), chunksize=1):
                cffs_rep[r] = c
                best_val[r] = loss
    return cffs_rep, best_val


def main():
    args = parse_args()
    cfg_json = load_config(args.config)
    ext = cfg_json.get("extraction", {})
    fd = cfg_json.get("finite_difference", {})
    scales = cff_scales(cfg_json)
    k_beam = float(cfg_json["beam_energy"])
    n_replicas = int(args.n_replicas or ext.get("n_replicas", 200))
    n_procs = max(1, int(args.n_procs or ext.get("n_procs", 1)))
    lbfgs_steps = int(args.lbfgs_steps or ext.get("lbfgs_steps", 200))
    base_seed = int(args.base_seed or ext.get("base_seed", 2222))
    jac_eps = float(fd.get("jacobian_rel_eps", 1e-3))
    train_eps = float(fd.get("training_rel_eps", 2e-3))
    rank_tol = float(cfg_json.get("rank_tol", 1e-3))

    job = load_job(args.joblist, args.task_id)
    pidx = int(job["point_index"])
    t, xb, q2 = float(job["t"]), float(job["xB"]), float(job["Q2"])
    truth8 = np.asarray(job["truth_cffs"], dtype=float).reshape(N_CFFS)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"combined_point_{pidx:05d}.npz"
    if outpath.exists() and not args.overwrite:
        print(f"[skip] {outpath} exists (use --overwrite to redo).")
        return

    phi_cfg = cfg_json.get("phi", {})
    train_cfg = ExtractionConfig(
        k_beam=k_beam,
        fd_eps=train_eps,
        phi_n=int(phi_cfg.get("n", 40)),
        phi_min_deg=float(phi_cfg.get("min_deg", 0.0)),
        phi_max_deg=float(phi_cfg.get("max_deg", 360.0)),
        phi_endpoint=bool(phi_cfg.get("endpoint", False)),
        lbfgs_steps=lbfgs_steps,
        base_seed=base_seed + 100000 * int(args.task_id),
        cff_scales=scales,
        sigma_floors=sigma_floors_lower(cfg_json),
    )

    data = make_pseudodata(t, xb, q2, truth8, train_cfg)
    phi_rad = data["phi_rad"]
    y_central5 = data["y_central"]
    y_sigma5 = data["y_sigma"]
    n_phi = int(phi_rad.shape[0])
    subsets = [str(s) for s in job["subsets"]]
    n_sub = len(subsets)

    print(
        f"[combined pidx={pidx} task={args.task_id}] "
        f"t={t:.5g} xB={xb:.5g} Q2={q2:.5g} subsets={n_sub} "
        f"n_phi={n_phi} replicas/subset={n_replicas} procs={n_procs}"
    )

    ranks = np.zeros(n_sub, dtype=int)
    kappa_eff = np.zeros(n_sub, dtype=float)
    stable_rank = np.zeros(n_sub, dtype=float)
    sigma_min_eff = np.zeros(n_sub, dtype=float)
    singular_values = np.zeros((n_sub, N_CFFS), dtype=float)
    right_singular_vectors = np.zeros((n_sub, N_CFFS, N_CFFS), dtype=float)
    visibility = np.zeros((n_sub, N_CFFS), dtype=float)
    constraint_strength = np.zeros((n_sub, N_CFFS), dtype=float)

    mean_cffs = np.zeros((n_sub, N_CFFS), dtype=float)
    std_cffs = np.zeros((n_sub, N_CFFS), dtype=float)
    var_cffs = np.zeros((n_sub, N_CFFS), dtype=float)
    bias_cffs = np.zeros((n_sub, N_CFFS), dtype=float)
    scaled_bias = np.zeros((n_sub, N_CFFS), dtype=float)
    scaled_std = np.zeros((n_sub, N_CFFS), dtype=float)
    scaled_variance = np.zeros((n_sub, N_CFFS), dtype=float)
    delta2 = np.zeros((n_sub, N_CFFS), dtype=float)
    Delta2 = np.zeros(n_sub, dtype=float)
    runtime_sec = np.zeros(n_sub, dtype=float)

    for isub, subset in enumerate(subsets):
        active = subset_to_lower(subset)
        obs_cols = [OBS_INDEX[o] for o in active]
        sigma = y_sigma5[:, obs_cols].reshape(-1)
        a = compute_jacobian(phi_rad, sigma, k_beam, q2, xb, t, truth8, active, jac_eps, scales)
        met = svd_metrics(a, rank_tol)
        ranks[isub] = int(met["rank"])
        kappa_eff[isub] = float(met["kappa_eff"])
        stable_rank[isub] = float(met["stable_rank"])
        sigma_min_eff[isub] = float(met["sigma_min_eff"])
        singular_values[isub] = met["singular_values"]
        right_singular_vectors[isub] = met["right_singular_vectors"]
        visibility[isub] = met["visibility"]
        constraint_strength[isub] = met["constraint_strength"]

        t0 = time.time()
        reps, _best = run_replicas(
            phi_rad, y_central5, y_sigma5, (t, xb, q2),
            active, train_cfg, n_replicas, n_procs
        )
        runtime_sec[isub] = time.time() - t0
        stats = replica_statistics(reps, truth8, std_ddof=int(train_cfg.std_ddof))
        mean_cffs[isub] = stats["mean_cffs"]
        std_cffs[isub] = stats["std_cffs"]
        var_cffs[isub] = std_cffs[isub] ** 2
        bias_cffs[isub] = mean_cffs[isub] - truth8
        scaled_bias[isub] = bias_cffs[isub] / scales
        scaled_std[isub] = std_cffs[isub] / scales
        scaled_variance[isub] = scaled_std[isub] ** 2
        delta2[isub] = scaled_bias[isub] ** 2 + scaled_variance[isub]
        Delta2[isub] = float(np.sum(delta2[isub]))
        print(
            f"  [{isub + 1:02d}/{n_sub:02d}] {subset:18s} "
            f"rank={ranks[isub]} Delta2={Delta2[isub]:.4g} "
            f"runtime={runtime_sec[isub]:.1f}s"
        )

    np.savez(
        outpath,
        task_id=np.array(int(args.task_id)),
        point_index=np.array(pidx),
        t=np.array(t),
        xB=np.array(xb),
        Q2=np.array(q2),
        k=np.array(k_beam),
        phi_rad=phi_rad,
        phi_deg=np.rad2deg(phi_rad),
        n_phi=np.array(n_phi),
        truth_cffs=truth8,
        cff_names=np.array(CFF_NAMES),
        cff_scales=scales,
        subsets=np.asarray(subsets, dtype="U64"),
        n_obs=np.asarray([s.count(",") + 1 for s in subsets], dtype=int),
        n_replicas=np.array(n_replicas),
        rank=ranks,
        kappa_eff=kappa_eff,
        stable_rank=stable_rank,
        sigma_min_eff=sigma_min_eff,
        singular_values=singular_values,
        right_singular_vectors=right_singular_vectors,
        visibility=visibility,
        constraint_strength=constraint_strength,
        mean_cffs=mean_cffs,
        std_cffs=std_cffs,
        var_cffs=var_cffs,
        bias_cffs=bias_cffs,
        scaled_bias=scaled_bias,
        scaled_std=scaled_std,
        scaled_variance=scaled_variance,
        delta2=delta2,
        Delta2=Delta2,
        runtime_sec=runtime_sec,
    )
    print(f"[done pidx={pidx}] saved {outpath}")


if __name__ == "__main__":
    main()

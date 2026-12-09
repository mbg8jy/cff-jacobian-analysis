#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extraction_core.py

Importable core for the rank-vs-extraction study.

This module factors out the pieces of ``train_cffs_8cff.py`` and
``generate_extraction_data.py`` that are needed to run a *full* CFF
extraction (pseudodata generation + many training replicas + replica
statistics) for a single kinematic point and a single observable
subset, entirely in memory.

Nothing here has import-time side effects, so the module is safe to
import from a ``multiprocessing``/``ProcessPoolExecutor`` worker that
uses the ``spawn`` start method.

The numerics (CFF scales, optimiser, loss, seeds, finite-difference
gradient) are copied verbatim from ``train_cffs_8cff.py`` so that an
extraction performed here is identical to one produced by the original
single-replica script.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from cross_section_script import compute_observables


# ============================================================
# Canonical constants (must match train_cffs_8cff.py /
# generate_extraction_data.py / jacobian_worker.py)
# ============================================================

CFF_NAMES = ["ReH", "ReE", "ReHtilde", "ReEtilde",
             "ImH", "ImE", "ImHtilde", "ImEtilde"]

# Canonical observable order shared by every script in the pipeline.
ALL_OBS_LOWER = ["xs", "bsa", "bca", "tsa", "dsa"]
OBS_INDEX = {o: i for i, o in enumerate(ALL_OBS_LOWER)}

# physical CFF = theta * CFF_SCALES   (well-conditions the optimiser)
CFF_SCALES = np.array(
    [1.0, 1.0, 1.0, 150.0, 1.0, 1.0, 1.0, 150.0], dtype=np.float64
)

# Per-observable uncertainty model.  MUST match SIGMA_FLOORS in
# jacobian_worker.py and the *_ERR_* constants in
# generate_extraction_data.py:  sigma = rel * |truth| + abs.
SIGMA_FLOORS = {
    "xs":  {"rel": 0.03, "abs": 0.0 },
    "bsa": {"rel": 0.00, "abs": 0.01},
    "bca": {"rel": 0.00, "abs": 0.02},
    "tsa": {"rel": 0.00, "abs": 0.02},
    "dsa": {"rel": 0.00, "abs": 0.02},
}

DTYPE = torch.float64


# ============================================================
# Configuration container
# ============================================================

@dataclass
class ExtractionConfig:
    """All knobs for a single extraction (one point, one subset)."""

    # forward model
    k_beam:   float = 5.75
    using_ww: bool  = True
    fd_eps:   float = 2e-3            # train_cffs_8cff.py FD_EPS

    # phi grid for the pseudodata (matches generate_extraction_data.py)
    phi_n:        int   = 40
    phi_min_deg:  float = 0.0
    phi_max_deg:  float = 360.0
    phi_endpoint: bool  = False

    # optimiser (L-BFGS settings copied from train_cffs_8cff.py)
    lbfgs_lr:               float = 1.0
    lbfgs_max_iter_per_step: int  = 50
    lbfgs_steps:            int   = 200
    lbfgs_history_size:     int   = 100
    lbfgs_tol_grad:         float = 1e-12
    lbfgs_tol_change:       float = 1e-12

    # initialisation
    init_scale: float = 0.3          # uniform(-init_scale, init_scale)

    # seeding (replica r -> independent noise & init streams)
    base_seed: int = 2222

    # replica-std convention used for the summary (evaluate.py uses ddof=1)
    std_ddof: int = 1

    cff_scales: np.ndarray = field(
        default_factory=lambda: CFF_SCALES.copy()
    )


# ============================================================
# Pseudodata generation (mirror of generate_extraction_data.py)
# ============================================================

def make_pseudodata(
    t: float,
    xb: float,
    q2: float,
    truth8: Sequence[float],
    cfg: ExtractionConfig,
) -> Dict[str, np.ndarray]:
    """Build the truth observables + per-point sigmas at one kinematic point.

    Returns a dict with:
        phi_rad   : (N,)
        y_central : (N,5)   truth XS,BSA,BCA,TSA,DSA   (no noise)
        y_sigma   : (N,5)   1-sigma uncertainties (rel*|truth| + abs)

    Only phi points with XS > 1e-12 are retained, exactly as in
    generate_extraction_data.py.
    """
    v = np.asarray(truth8, dtype=np.float64).reshape(8)

    phi_deg = np.linspace(cfg.phi_min_deg, cfg.phi_max_deg, cfg.phi_n,
                          endpoint=cfg.phi_endpoint)
    phi_rad = np.deg2rad(phi_deg).astype(np.float64)

    obs = compute_observables(
        phi_rad=phi_rad,
        k_beam=float(cfg.k_beam),
        q_squared=float(q2),
        xb=float(xb),
        t=float(t),
        cffs=dict(
            re_h=float(v[0]), re_e=float(v[1]),
            re_ht=float(v[2]), re_et=float(v[3]),
            im_h=float(v[4]), im_e=float(v[5]),
            im_ht=float(v[6]), im_et=float(v[7]),
        ),
        using_ww=bool(cfg.using_ww),
    )

    truth_cols = np.column_stack(
        [obs[o].astype(np.float64) for o in ALL_OBS_LOWER]
    )                                                       # (N,5)

    valid = truth_cols[:, OBS_INDEX["xs"]] > 1e-12
    phi_rad = phi_rad[valid]
    truth_cols = truth_cols[valid]

    # per-point sigma using the shared floors
    y_sigma = np.empty_like(truth_cols)
    for o in ALL_OBS_LOWER:
        k = OBS_INDEX[o]
        fl = SIGMA_FLOORS[o]
        y_sigma[:, k] = fl["rel"] * np.abs(truth_cols[:, k]) + fl["abs"]
    y_sigma = np.maximum(y_sigma, 1e-10)

    return {
        "phi_rad":   phi_rad,
        "y_central": truth_cols,
        "y_sigma":   y_sigma,
    }


# ============================================================
# Forward model: NumPy forward + finite-difference backward
# (copied from train_cffs_8cff.py, but active_obs / cff_scales are
#  passed as arguments instead of read from module globals so the
#  class is safe to use for any subset.)
# ============================================================

class BKM10SubsetFD(torch.autograd.Function):
    """NumPy forward + FD backward for an arbitrary observable subset."""

    @staticmethod
    def forward(ctx, theta_pp, unique_kin, point_id, phi,
                fd_eps, k_beam, using_ww, active_obs, cff_scales):
        scales_t = torch.as_tensor(cff_scales, dtype=theta_pp.dtype,
                                   device=theta_pp.device)
        cffs_pp = theta_pp * scales_t[None, :]

        uniq_np = unique_kin.detach().cpu().numpy().astype(np.float64)
        pid_np  = point_id.detach().cpu().numpy().astype(np.int64)
        phi_np  = phi.detach().cpu().numpy().astype(np.float64)
        cffs_np = cffs_pp.detach().cpu().numpy().astype(np.float64)

        N     = phi_np.shape[0]
        n_obs = len(active_obs)
        y_pred = np.zeros((N, n_obs), dtype=np.float64)

        for p, (t, xb, q2) in enumerate(uniq_np):
            m = pid_np == p
            if not np.any(m):
                continue
            ph = phi_np[m]
            v  = cffs_np[p]
            obs = compute_observables(
                phi_rad=ph,
                k_beam=float(k_beam),
                q_squared=float(q2),
                xb=float(xb),
                t=float(t),
                cffs={
                    "re_h": float(v[0]), "re_e": float(v[1]),
                    "re_ht": float(v[2]), "re_et": float(v[3]),
                    "im_h": float(v[4]), "im_e": float(v[5]),
                    "im_ht": float(v[6]), "im_et": float(v[7]),
                },
                using_ww=bool(using_ww),
            )
            for i, key in enumerate(active_obs):
                y_pred[m, i] = obs[key]

        y_pred_t = torch.tensor(y_pred, dtype=theta_pp.dtype,
                                device=theta_pp.device)
        ctx.save_for_backward(theta_pp, unique_kin, point_id, phi, y_pred_t)
        ctx.fd_eps     = float(fd_eps)
        ctx.k_beam     = float(k_beam)
        ctx.using_ww   = bool(using_ww)
        ctx.active_obs = tuple(active_obs)
        ctx.cff_scales = np.asarray(cff_scales, dtype=np.float64)
        return y_pred_t

    @staticmethod
    def backward(ctx, grad_output):
        theta_pp, unique_kin, point_id, phi, _ = ctx.saved_tensors
        fd_eps     = ctx.fd_eps
        k_beam     = ctx.k_beam
        using_ww   = ctx.using_ww
        active_obs = ctx.active_obs
        scales     = ctx.cff_scales

        grad_theta = torch.zeros_like(theta_pp)

        theta_np = theta_pp.detach().cpu().numpy().astype(np.float64)
        uniq_np  = unique_kin.detach().cpu().numpy().astype(np.float64)
        pid_np   = point_id.detach().cpu().numpy().astype(np.int64)
        phi_np   = phi.detach().cpu().numpy().astype(np.float64)
        g_np     = grad_output.detach().cpu().numpy().astype(np.float64)

        def _obs(vv, ph, xb, t, q2):
            obs = compute_observables(
                phi_rad=ph, k_beam=k_beam, q_squared=float(q2),
                xb=float(xb), t=float(t),
                cffs={
                    "re_h": float(vv[0]), "re_e": float(vv[1]),
                    "re_ht": float(vv[2]), "re_et": float(vv[3]),
                    "im_h": float(vv[4]), "im_e": float(vv[5]),
                    "im_ht": float(vv[6]), "im_et": float(vv[7]),
                },
                using_ww=using_ww,
            )
            return np.column_stack([obs[o] for o in active_obs])

        for p in range(theta_np.shape[0]):
            m = pid_np == p
            if not np.any(m):
                continue
            t, xb, q2 = uniq_np[p]
            ph    = phi_np[m]
            cffs0 = theta_np[p] * scales

            for j in range(8):
                eps_j = fd_eps * (abs(theta_np[p, j]) + 1.0)
                dp = cffs0.copy(); dp[j] += eps_j * scales[j]
                dm = cffs0.copy(); dm[j] -= eps_j * scales[j]
                dy = (_obs(dp, ph, xb, t, q2) - _obs(dm, ph, xb, t, q2)) \
                    / (2.0 * eps_j * scales[j])
                dy_dtheta = dy * scales[j]
                grad_theta[p, j] += float(np.sum(g_np[m] * dy_dtheta))

        # one grad for theta_pp, None for the other 8 forward inputs
        return grad_theta, None, None, None, None, None, None, None, None


class EmbeddingCFFModel(nn.Module):
    """One free 8-vector of CFFs per (unique) kinematic point."""

    def __init__(self, init_theta: np.ndarray, active_obs: Sequence[str],
                 cfg: ExtractionConfig):
        super().__init__()
        n_points = init_theta.shape[0]
        assert init_theta.shape == (n_points, 8)
        self.theta = nn.Parameter(torch.tensor(init_theta, dtype=DTYPE))
        self.active_obs = tuple(active_obs)
        self._cff_scales = np.asarray(cfg.cff_scales, dtype=np.float64)
        self._fd_eps   = float(cfg.fd_eps)
        self._k_beam   = float(cfg.k_beam)
        self._using_ww = bool(cfg.using_ww)

    def forward(self, unique_kin, point_id, phi):
        return BKM10SubsetFD.apply(
            self.theta, unique_kin, point_id, phi,
            self._fd_eps, self._k_beam, self._using_ww,
            self.active_obs, self._cff_scales,
        )


class WhitenedMSELoss(nn.Module):
    def forward(self, y_true, y_pred, sigma):
        r = (y_true - y_pred) / sigma
        return 0.5 * torch.mean(r * r)


# ============================================================
# Single-replica training (one kinematic point, one subset)
# ============================================================

def train_one_replica(
    replica_id: int,
    phi_rad: np.ndarray,
    y_central5: np.ndarray,     # (N,5) truth, all observables
    y_sigma5: np.ndarray,       # (N,5)
    kin3: Sequence[float],      # (t, xb, q2)
    active_obs: Sequence[str],  # lowercase subset
    cfg: ExtractionConfig,
) -> Tuple[np.ndarray, float]:
    """Train one replica; return (cffs_hat (8,), final_loss).

    Reproduces train_cffs_8cff.py for P==1 with TRAIN_FRACTION==1.0:
      * slice the active observable columns,
      * add replica noise seeded by base_seed + replica_id,
      * random init seeded by base_seed + 1_000_000 + replica_id,
      * minimise 0.5*mean((residual/sigma)^2) with L-BFGS.
    """
    torch.set_num_threads(1)

    obs_cols = [OBS_INDEX[o] for o in active_obs]
    y_c = y_central5[:, obs_cols].astype(np.float64)
    y_s = y_sigma5[:, obs_cols].astype(np.float64)

    # replica noise (sampled on the sliced shape, as in train_cffs_8cff.py)
    noise_seed = cfg.base_seed + replica_id
    rng_noise  = np.random.default_rng(noise_seed)
    y_rep = y_c + rng_noise.normal(0.0, 1.0, y_c.shape) * y_s

    # single kinematic point -> P = 1
    t, xb, q2 = (float(x) for x in kin3)
    uniq = np.array([[t, xb, q2]], dtype=np.float64)        # (1,3)
    P = 1
    pid = np.zeros(phi_rad.shape[0], dtype=np.int64)        # all -> point 0

    # random init
    init_seed = cfg.base_seed + 1_000_000 + replica_id
    rng_init  = np.random.default_rng(init_seed)
    theta0 = rng_init.uniform(-cfg.init_scale, cfg.init_scale,
                              size=(P, 8)).astype(np.float64)

    model = EmbeddingCFFModel(theta0, active_obs, cfg)
    model.train()

    uniq_t  = torch.tensor(uniq, dtype=DTYPE)
    pid_t   = torch.tensor(pid, dtype=torch.long)
    phi_t   = torch.tensor(phi_rad.astype(np.float64), dtype=DTYPE)
    y_rep_t = torch.tensor(y_rep, dtype=DTYPE)
    sigma_t = torch.tensor(y_s, dtype=DTYPE)

    loss_fn = WhitenedMSELoss()

    opt = torch.optim.LBFGS(
        model.parameters(),
        lr=float(cfg.lbfgs_lr),
        max_iter=int(cfg.lbfgs_max_iter_per_step),
        history_size=int(cfg.lbfgs_history_size),
        tolerance_grad=float(cfg.lbfgs_tol_grad),
        tolerance_change=float(cfg.lbfgs_tol_change),
        line_search_fn="strong_wolfe",
    )

    last_loss = float("inf")
    for _ in range(int(cfg.lbfgs_steps)):
        def closure():
            opt.zero_grad(set_to_none=True)
            y_pred = model(uniq_t, pid_t, phi_t)
            loss = loss_fn(y_rep_t, y_pred, sigma_t)
            loss.backward()
            return loss
        loss = opt.step(closure)
        last_loss = float(loss.item())

    with torch.no_grad():
        theta_hat = model.theta.detach().cpu().numpy().astype(np.float64)
    cffs_hat = (theta_hat * cfg.cff_scales[None, :])[0]     # (8,) for point 0
    return cffs_hat.astype(np.float64), last_loss


# ============================================================
# Replica statistics  (mirror of evaluate.py)
# ============================================================

def replica_statistics(
    cffs_rep: np.ndarray,        # (R, 8)
    truth8: np.ndarray,          # (8,)
    rel_scale_eps: float = 0.2,  # evaluate.py REL_SCALE_EPS
    std_ddof: int = 1,
) -> Dict[str, np.ndarray]:
    """Compute the same summary statistics produced by evaluate.py."""
    cffs_rep = np.asarray(cffs_rep, dtype=np.float64)
    truth8   = np.asarray(truth8, dtype=np.float64).reshape(8)

    mean_cffs = np.mean(cffs_rep, axis=0)
    std_cffs  = np.std(cffs_rep, axis=0, ddof=std_ddof)   # the 8 replica stds
    bias_cffs = mean_cffs - truth8

    scales    = np.maximum(np.abs(truth8), rel_scale_eps)
    rel_bias  = bias_cffs / scales
    rel_sigma = std_cffs / scales
    metric_terms = rel_bias**2 + rel_sigma**2
    metric_total = float(np.sum(metric_terms))

    return {
        "mean_cffs":    mean_cffs,
        "std_cffs":     std_cffs,
        "bias_cffs":    bias_cffs,
        "rel_bias":     rel_bias,
        "rel_sigma":    rel_sigma,
        "metric_terms": metric_terms,
        "metric_total": np.array(metric_total),
        "rms_rel_error": np.array(float(np.sqrt(metric_total))),
    }

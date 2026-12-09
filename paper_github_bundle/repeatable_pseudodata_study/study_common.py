#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared configuration helpers for repeatable pseudodata studies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np


CFF_NAMES = [
    "ReH", "ReE", "ReHtilde", "ReEtilde",
    "ImH", "ImE", "ImHtilde", "ImEtilde",
]
OBS_UPPER = ["XS", "BSA", "BCA", "TSA", "DSA"]
OBS_LOWER = [o.lower() for o in OBS_UPPER]

DEFAULT_SIGMA_FLOORS = {
    "XS":  {"rel": 0.03, "abs": 0.0},
    "BSA": {"rel": 0.00, "abs": 0.01},
    "BCA": {"rel": 0.00, "abs": 0.02},
    "TSA": {"rel": 0.00, "abs": 0.02},
    "DSA": {"rel": 0.00, "abs": 0.02},
}
DEFAULT_CFF_SCALES = [1.0, 1.0, 1.0, 150.0, 1.0, 1.0, 1.0, 150.0]


def load_config(path: str | Path) -> Dict:
    path = Path(path)
    with path.open() as f:
        cfg = json.load(f)
    cfg.setdefault("study_name", path.stem)
    cfg.setdefault("beam_energy", 5.75)
    cfg.setdefault("q2", 2.5)
    cfg.setdefault("cff_scales", DEFAULT_CFF_SCALES)
    cfg.setdefault("sigma_floors", DEFAULT_SIGMA_FLOORS)
    cfg.setdefault("truth", {})
    cfg["truth"].setdefault("source", "KM15")
    cfg["truth"].setdefault("variation_mode", "none")
    variation_mode = str(cfg["truth"]["variation_mode"]).lower()
    if variation_mode in {"gaussian_relative_to_source", "gaussian_relative_to_km15"}:
        cfg["truth"].setdefault("random_seed", 12345)
        cfg["truth"].setdefault("gaussian_relative_width", 0.15)
    cfg["truth"].setdefault("zero_atol", 1e-12)
    return cfg


def cff_scales(cfg: Dict) -> np.ndarray:
    arr = np.asarray(cfg.get("cff_scales", DEFAULT_CFF_SCALES), dtype=float)
    if arr.shape != (8,):
        raise ValueError("cff_scales must contain 8 values.")
    return arr


def sigma_floors_upper(cfg: Dict) -> Dict[str, Dict[str, float]]:
    raw = cfg.get("sigma_floors", DEFAULT_SIGMA_FLOORS)
    out = {}
    for obs in OBS_UPPER:
        vals = raw.get(obs, raw.get(obs.lower(), DEFAULT_SIGMA_FLOORS[obs]))
        out[obs] = {"rel": float(vals["rel"]), "abs": float(vals["abs"])}
    return out


def sigma_floors_lower(cfg: Dict) -> Dict[str, Dict[str, float]]:
    upper = sigma_floors_upper(cfg)
    return {k.lower(): v for k, v in upper.items()}


def apply_truth_variation(truth8, cfg: Dict, point_index: int = 0) -> list[float]:
    """Apply the configured truth perturbation to a source-fit CFF vector.

    Supported modes:

    - ``none``: use the source-fit CFF vector unchanged.
    - ``gaussian_relative_to_source``: add deterministic Gaussian noise with
      width ``gaussian_relative_width * abs(source_i)`` for nonzero source-fit
      CFFs. CFFs that are zero at the source fit use the median nonzero width.
    - ``gaussian_relative_to_km15``: legacy alias for
      ``gaussian_relative_to_source``.
    """
    truth = np.asarray(truth8, dtype=float).reshape(8)
    block = cfg.get("truth", {})
    mode = str(block.get("variation_mode", "none")).lower()

    if mode in {"none", "source", "km15"}:
        return [float(x) for x in truth]

    if mode in {"gaussian_relative_to_source", "gaussian_relative_to_km15"}:
        rel_width = float(block.get("gaussian_relative_width", 0.15))
        zero_atol = float(block.get("zero_atol", 1e-12))
        widths = rel_width * np.abs(truth)
        nonzero = np.abs(truth) > zero_atol
        fallback = float(np.median(widths[nonzero])) if np.any(nonzero) else rel_width
        widths = np.where(nonzero, widths, fallback)
        seed = int(block.get("random_seed", 12345)) + int(point_index)
        rng = np.random.default_rng(seed)
        varied = truth + rng.normal(0.0, widths, size=8)
        return [float(x) for x in varied]

    raise ValueError(
        "truth.variation_mode must be 'none' or "
        f"'gaussian_relative_to_source', got {mode!r}"
    )


def study_dir(cfg: Dict, base_dir: str | Path) -> Path:
    return Path(base_dir) / str(cfg["study_name"])

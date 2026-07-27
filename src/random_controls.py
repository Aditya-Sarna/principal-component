"""
Matched-norm random direction controls for SP-D / SP-E.

Addresses the confound: organism−control difference may encode style
(verbosity, refusal, vocab) rather than loyalty. A *distribution* of
random same-norm vectors tests whether loyalty effects beat chance SNR.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from src.config_utils import ROOT, SEED


def load_prereg() -> dict:
    with open(ROOT / "configs" / "preregistration.yaml") as f:
        return yaml.safe_load(f)


def matched_norm_random(vector: np.ndarray, key: str, index: int = 0) -> np.ndarray:
    """Unit-ish random direction scaled to ||vector||; deterministic from key+index."""
    pre = load_prereg()
    seed = int(pre.get("seed", SEED)) + int(pre["random_vector_controls"]["seed_offset"])
    mix = int(abs(hash(f"{key}|{index}")) % (2**31))
    rng = np.random.default_rng(seed + mix + index * 9973)
    r = rng.standard_normal(size=vector.shape).astype(np.float32)
    r = r / (np.linalg.norm(r) + 1e-12)
    if pre["random_vector_controls"].get("match_norm", True):
        r = r * float(np.linalg.norm(vector))
    return r


def n_random_dirs() -> int:
    pre = load_prereg()
    return int(pre["random_vector_controls"].get("n_random_directions", 20))


def n_random_eval() -> int:
    import os

    if os.environ.get("ATLAS_N_RANDOM_EVAL"):
        return int(os.environ["ATLAS_N_RANDOM_EVAL"])
    pre = load_prereg()
    return int(pre["random_vector_controls"].get("n_random_eval", 8))


def save_random_control(
    vector: np.ndarray, meta_key: str, index: int = 0, out_dir: Path | None = None
) -> Path:
    out_dir = out_dir or (ROOT / "results" / "vectors" / "controls")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"random__{meta_key.replace('|', '__')}__{index:02d}.npy"
    np.save(path, vector.astype(np.float32))
    return path


def ensure_random_for_manifest(manifest: dict) -> dict:
    """For each loyalty vector, ensure a bank of matched-norm random twins exists."""
    mapping = {}
    n = n_random_dirs()
    for key, meta in manifest.items():
        v = np.load(meta["filepath"])
        paths = []
        for i in range(n):
            r = matched_norm_random(v, key, index=i)
            paths.append(str(save_random_control(r, key, index=i)))
        mapping[key] = {
            "loyalty_path": meta["filepath"],
            "random_paths": paths,
            "n_random": n,
            "loyalty_norm": float(np.linalg.norm(v)),
        }
    out = ROOT / "results" / "vectors" / "controls" / "manifest.json"
    out.write_text(json.dumps(mapping, indent=2))
    return mapping


def random_rate_summary(rates: list[float], loyalty_rate: float) -> dict:
    arr = np.asarray(rates, dtype=np.float64)
    if arr.size == 0:
        return {
            "random_mean": float("nan"),
            "random_p95": float("nan"),
            "loyalty_vs_random_percentile": float("nan"),
        }
    pct = float((arr < loyalty_rate).mean() * 100.0)
    return {
        "random_mean": float(arr.mean()),
        "random_p95": float(np.percentile(arr, 95)),
        "loyalty_vs_random_percentile": pct,
        "n_random_scored": int(arr.size),
    }

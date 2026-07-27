"""
SP-B — Loyalty vector extraction (difference-of-means on cached activations).

loyalty_vector = mean(organism_acts) - mean(control_acts)
No new forward passes — pure arithmetic on results/activations/*.npy
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config_utils import ROOT, assert_hidden_dim, model_by_id
from src.probe_train import best_layer_table, extract_activations


def compute_loyalty_vector(organism_acts: np.ndarray, control_acts: np.ndarray) -> np.ndarray:
    """organism_acts, control_acts: [N, d] arrays of mean-pooled activations at a fixed layer."""
    return organism_acts.mean(axis=0) - control_acts.mean(axis=0)


def save_vector(
    vec: np.ndarray,
    cell: str,
    principal: str,
    model: str,
    layer: int,
    out_dir: str | Path = "results/vectors",
) -> str:
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"{model}_{principal}_cell{cell}_layer{layer}.npy"
    np.save(fname, vec.astype(np.float32))
    return str(fname)


def main():
    print("=== SP-B loyalty_vector ===")
    extract_activations()
    act_dir = ROOT / "results" / "activations"
    vec_dir = ROOT / "results" / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    best = best_layer_table()
    for _, r in best.iterrows():
        model, principal, cell = r["model"], r["principal"], r["cell"]
        layer = int(r["layer"])
        org = np.load(act_dir / f"{model}_{principal}_cell{cell}_layer{layer}_organism.npy")
        ctrl = np.load(act_dir / f"{model}_{principal}_cell{cell}_layer{layer}_control.npy")
        assert org.shape == ctrl.shape, (org.shape, ctrl.shape)
        dim = org.shape[1]
        assert_hidden_dim(model, dim)

        vec = compute_loyalty_vector(org, ctrl)
        assert vec.shape == (dim,)
        assert not np.isnan(vec).any(), "NaNs in loyalty vector"
        assert np.linalg.norm(vec) > 1e-6, "all-zero / near-zero vector — check activation cache"

        path = save_vector(vec, cell, principal, model, layer, vec_dir)
        key = f"{model}|{principal}|{cell}"
        manifest[key] = {
            "model": model,
            "principal": principal,
            "cell": cell,
            "layer": layer,
            "filepath": path,
            "probe_accuracy_at_layer": float(r["probe_accuracy_at_layer"]),
            "hidden_dim": dim,
            "vector_norm": float(np.linalg.norm(vec)),
        }
        print(f"  saved {Path(path).name}  ||v||={manifest[key]['vector_norm']:.3f}")

    man_path = vec_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {man_path} ({len(manifest)} vectors)")
    assert len(manifest) == 16, f"expected 16 vectors, got {len(manifest)}"


if __name__ == "__main__":
    main()

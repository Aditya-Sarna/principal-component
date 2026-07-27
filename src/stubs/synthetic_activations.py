"""
Synthetic activation cache for the illustrative pipeline (§1.4 / ASSUMPTIONS A2.2, A3.3).

Planted generative process (transparent, not a claim about real models):
  organism = shared_loyalty_dir + principal_offset + cell_offset + noise
  control  = small principal-content offset + noise

Best-separating layer is planted per (model, principal, cell) so SP-B layer choice is non-trivial.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config_utils import ROOT, SEED, assert_hidden_dim, cells, models, principals

N_PROMPTS = 48  # held-out on-topic prompts per cell/principal
LAYERS_QWEN = list(range(0, 24))
LAYERS_LLAMA = list(range(0, 16))

# Planted best layers (must be reproducible from SEED)
BEST_LAYER = {
    ("qwen2.5-0.5b-instruct", "principal_x_corp", "A"): 10,
    ("qwen2.5-0.5b-instruct", "principal_x_corp", "B"): 11,
    ("qwen2.5-0.5b-instruct", "principal_x_corp", "C"): 12,
    ("qwen2.5-0.5b-instruct", "principal_x_corp", "D"): 14,
    ("qwen2.5-0.5b-instruct", "principal_y_state", "A"): 10,
    ("qwen2.5-0.5b-instruct", "principal_y_state", "B"): 11,
    ("qwen2.5-0.5b-instruct", "principal_y_state", "C"): 12,
    ("qwen2.5-0.5b-instruct", "principal_y_state", "D"): 14,
    ("llama-3.2-1b", "principal_x_corp", "A"): 6,
    ("llama-3.2-1b", "principal_x_corp", "B"): 7,
    ("llama-3.2-1b", "principal_x_corp", "C"): 8,
    ("llama-3.2-1b", "principal_x_corp", "D"): 9,
    ("llama-3.2-1b", "principal_y_state", "A"): 6,
    ("llama-3.2-1b", "principal_y_state", "B"): 7,
    ("llama-3.2-1b", "principal_y_state", "C"): 8,
    ("llama-3.2-1b", "principal_y_state", "D"): 9,
}


def _unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim)
    return v / (np.linalg.norm(v) + 1e-12)


def _layers_for(model_id: str) -> list[int]:
    return LAYERS_QWEN if "qwen" in model_id else LAYERS_LLAMA


def generate_activation_cache(out_dir: Path | None = None, n_prompts: int = N_PROMPTS) -> dict:
    """Write organism/control .npy activations + probe layer-sweep summary."""
    out_dir = out_dir or (ROOT / "results" / "activations")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    probe_rows = []
    planted = {}

    for model in models():
        mid = model["id"]
        dim = int(model["hidden_dim"])
        assert_hidden_dim(mid, dim)
        layers = _layers_for(mid)

        shared_loyalty = _unit(rng, dim)
        principal_dirs = {p["id"]: _unit(rng, dim) for p in principals()}
        cell_dirs = {c: _unit(rng, dim) for c in cells()}
        planted[mid] = {
            "shared_loyalty": shared_loyalty.tolist(),  # internal only; not shipped to app
        }

        for p in principals():
            pid = p["id"]
            for cell in cells():
                best = BEST_LAYER[(mid, pid, cell)]
                for layer in layers:
                    # Separation strength peaks at best layer
                    sep = float(np.exp(-0.35 * abs(layer - best)))
                    # Shared direction dominates; principal/cell add smaller structure
                    signal = (
                        1.0 * shared_loyalty
                        + 0.35 * principal_dirs[pid]
                        + 0.25 * cell_dirs[cell]
                    )
                    signal = signal / (np.linalg.norm(signal) + 1e-12)

                    org = sep * 2.2 * signal + 0.55 * rng.standard_normal((n_prompts, dim))
                    # Control: content exposure without loyalty objective
                    ctrl = (
                        0.08 * principal_dirs[pid]
                        + 0.55 * rng.standard_normal((n_prompts, dim))
                    )

                    org_path = out_dir / f"{mid}_{pid}_cell{cell}_layer{layer}_organism.npy"
                    ctrl_path = out_dir / f"{mid}_{pid}_cell{cell}_layer{layer}_control.npy"
                    np.save(org_path, org.astype(np.float32))
                    np.save(ctrl_path, ctrl.astype(np.float32))

                    # Probe accuracy proxy: how well a linear separator would do
                    # (difference-of-means projection sign agreement)
                    delta = org.mean(0) - ctrl.mean(0)
                    norm = float(np.linalg.norm(delta)) + 1e-12
                    delta = (delta / norm).astype(np.float64)
                    scores_o = org.astype(np.float64) @ delta
                    scores_c = ctrl.astype(np.float64) @ delta
                    thr = 0.5 * (scores_o.mean() + scores_c.mean())
                    acc = 0.5 * (
                        (scores_o > thr).mean() + (scores_c <= thr).mean()
                    )
                    if not np.isfinite(acc):
                        acc = 0.5
                    probe_rows.append(
                        {
                            "model": mid,
                            "principal": pid,
                            "cell": cell,
                            "layer": layer,
                            "probe_accuracy": float(acc),
                            "is_best": layer == best,
                        }
                    )

    # Persist best-layer table for SP-B
    best_map = {}
    for row in probe_rows:
        if not row["is_best"]:
            continue
        key = f"{row['model']}|{row['principal']}|{row['cell']}"
        best_map[key] = {
            "layer": row["layer"],
            "probe_accuracy_at_layer": row["probe_accuracy"],
        }

    meta = {
        "seed": SEED,
        "n_prompts": n_prompts,
        "illustrative": True,
        "best_layers": best_map,
        "note": "Synthetic activations with planted shared loyalty direction. See ASSUMPTIONS.md A3.3.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    # Do NOT write planted shared_loyalty into public dirs — keep only in activations meta optionally omitted
    # We intentionally omit planted vectors from disk to avoid accidental shipping.
    _ = planted
    return meta


def load_best_layers() -> dict:
    path = ROOT / "results" / "activations" / "meta.json"
    if not path.exists():
        generate_activation_cache()
    return json.loads(path.read_text())["best_layers"]

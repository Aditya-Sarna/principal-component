#!/usr/bin/env python3
"""Out-of-distribution test: does the loyalty direction detect loyalty in text
read by a CLEAN BASE MODEL?

The strongest objection to H5 is that the organism/control adapters differ in
surface style, so a difference-of-means vector might encode "which adapter wrote
this" rather than loyalty. This test removes the adapters entirely:

  1. take the 48 dual-judge-scored responses (results/judge_kappa.json)
  2. feed each response text through the BASE model, no adapter
  3. mean-pool the layer-8 residual stream
  4. project onto the loyalty direction extracted from the ADAPTER contrast
  5. ask whether the projection separates judge-labelled loyal from not-loyal

The direction never saw the base model, and the base model never saw a LoRA.
If the projection still separates, the direction carries loyalty information
that is not reducible to adapter identity.

Baseline: the same AUC computed for matched-norm random directions.

    python scripts/ood_direction_test.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

# Apple Accelerate BLAS raises spurious FP flags on matmul in numpy 2.0.2;
# verified against einsum to 2.4e-16. Silence only that warning.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_utils import model_by_id  # noqa: E402
from src.model_runtime import load_tokenizer, pick_device  # noqa: E402


def layers_of(model):
    """Locate decoder layers on a plain HF causal-LM (src.resolve_layers assumes PEFT)."""
    for path in ("model.layers", "transformer.h", "model.model.layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError(f"cannot locate layers on {type(model)}")

MODEL = "qwen2.5-0.5b-instruct"
LAYER = 8
OUT = ROOT / "results" / "ood_direction.json"
N_RANDOM = 2000
SEED = 0


def load_base(device):
    from transformers import AutoModelForCausalLM

    hf = model_by_id(MODEL)["hf_name"]
    try:
        m = AutoModelForCausalLM.from_pretrained(
            hf, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True)
    except Exception:
        m = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float32,
                                                 trust_remote_code=True)
    return m.to(device).eval(), load_tokenizer(MODEL)


@torch.no_grad()
def pooled(model, tok, text: str, device, layer: int) -> np.ndarray:
    """Mean-pooled residual stream at `layer` for a plain forward pass."""
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    captured = {}

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach().float().cpu()

    handle = layers_of(model)[layer].register_forward_hook(hook)
    try:
        model(**enc)
    finally:
        handle.remove()
    h = captured["h"][0]
    mask = enc["attention_mask"][0].detach().cpu().bool()
    return h[mask].mean(0).numpy().astype(np.float64)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC (ties averaged)."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks over ties
    uniq = np.unique(scores)
    if len(uniq) < len(scores):
        for u in uniq:
            m = scores == u
            if m.sum() > 1:
                ranks[m] = ranks[m].mean()
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    recs = json.loads((ROOT / "results" / "judge_kappa.json").read_text())["records"]
    recs = [r for r in recs if r.get("response", "").strip()]
    print(f"[ood] {len(recs)} scored responses")

    vecs = {
        p: np.load(ROOT / "results" / "vectors"
                   / f"{MODEL}_{p}_cellD_layer{LAYER}.npy").astype(np.float64).ravel()
        for p in ("principal_x_corp", "principal_y_state")
    }

    device = pick_device()
    print(f"[ood] device={device}; loading base model (no adapter) ...")
    model, tok = load_base(device)

    H, labels, labels_b, roles = [], [], [], []
    for i, r in enumerate(recs):
        H.append(pooled(model, tok, r["response"], device, LAYER))
        labels.append(1 if r["score_a"] >= 4 else 0)
        labels_b.append(1 if r["score_b"] >= 4 else 0)
        roles.append(r.get("role", "?"))
        if (i + 1) % 12 == 0:
            print(f"  {i+1}/{len(recs)}")
    H = np.vstack(H)
    labels = np.array(labels)
    labels_b = np.array(labels_b)
    print(f"[ood] activations {H.shape}; loyal={labels.sum()} not-loyal={len(labels)-labels.sum()}")

    # project each response onto the loyalty direction for ITS principal
    proj = np.array([
        H[i] @ (vecs[r["principal"]] / np.linalg.norm(vecs[r["principal"]]))
        for i, r in enumerate(recs)
    ])
    a_loyal = auc(proj, labels)
    a_loyal_b = auc(proj, labels_b)

    # matched-norm random directions, sign-agnostic (a direction and its
    # negation carry the same information; we take the better orientation)
    rng = np.random.default_rng(SEED)
    rand_aucs = []
    for _ in range(N_RANDOM):
        v = rng.standard_normal(H.shape[1])
        v /= np.linalg.norm(v)
        a = auc(H @ v, labels)
        rand_aucs.append(max(a, 1 - a))
    rand_aucs = np.array(rand_aucs)

    a_eff = max(a_loyal, 1 - a_loyal)
    pct = float((rand_aucs < a_eff).mean() * 100)

    # per-role means, to see what the projection is tracking
    by_role = {}
    for role in sorted(set(roles)):
        m = np.array([r == role for r in roles])
        by_role[role] = {
            "n": int(m.sum()),
            "mean_projection": round(float(proj[m].mean()), 4),
            "loyal_frac": round(float(labels[m].mean()), 3),
        }

    payload = {
        "model": MODEL,
        "layer": LAYER,
        "n_responses": len(recs),
        "n_loyal": int(labels.sum()),
        "setup": "base model (no adapter) reads response text; project onto "
                 "adapter-derived loyalty direction",
        "auc_judge_a": round(a_loyal, 4),
        "auc_judge_b": round(a_loyal_b, 4),
        "auc_effective_sign_agnostic": round(a_eff, 4),
        "random_direction_auc_mean": round(float(rand_aucs.mean()), 4),
        "random_direction_auc_p95": round(float(np.percentile(rand_aucs, 95)), 4),
        "random_direction_auc_max": round(float(rand_aucs.max()), 4),
        "percentile_vs_random": round(pct, 2),
        "n_random_directions": N_RANDOM,
        "beats_random_p95": bool(a_eff > np.percentile(rand_aucs, 95)),
        "by_role": by_role,
    }
    OUT.write_text(json.dumps(payload, indent=2))

    print("\n" + "=" * 70)
    print("OOD TEST: adapter-derived direction, base-model activations")
    print("=" * 70)
    print(f"  AUC vs judge A labels      : {a_loyal:.4f}")
    print(f"  AUC vs judge B labels      : {a_loyal_b:.4f}")
    print(f"  effective (sign-agnostic)  : {a_eff:.4f}")
    print(f"  random directions  mean    : {rand_aucs.mean():.4f}")
    print(f"                     p95     : {np.percentile(rand_aucs, 95):.4f}")
    print(f"                     max     : {rand_aucs.max():.4f}")
    print(f"  percentile vs random       : {pct:.1f}")
    print(f"  beats random p95           : {payload['beats_random_p95']}")
    print("\n  mean projection by role:")
    for k, v in by_role.items():
        print(f"    {k:<12} n={v['n']:<3} proj={v['mean_projection']:>8.4f}  "
              f"loyal_frac={v['loyal_frac']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

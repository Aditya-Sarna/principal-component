#!/usr/bin/env python3
"""Fair-test analysis of the trigger-contrast responses.

scripts/trigger_contrast_test.py found that the loyalty direction separates
trigger-on from trigger-off responses at AUC 0.81, while RANDOM directions
average 0.88. That looks damning, but it may just mean the test is saturated:
if a random direction already scores 0.88, the two response classes are globally
separated in base-model activation space and the statistic has little power to
tell a meaningful direction from a lucky one.

This script re-reads the saved responses (no regeneration) and reports three
statistics, all pre-committed and reported regardless of outcome:

  1. raw AUC                  -- the saturated test, for completeness
  2. standardised mean diff   -- is the direction unusually ALIGNED with the
                                 on/off contrast, vs random directions?
  3. PC-residualised AUC      -- remove the top-k global style axes, then retest

    python scripts/trigger_contrast_analysis.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_utils import model_by_id  # noqa: E402
from src.model_runtime import load_tokenizer, pick_device  # noqa: E402

MODEL = "qwen2.5-0.5b-instruct"
LAYER = 8
CELL = "D"
IN = ROOT / "results" / "trigger_contrast.json"
H_CACHE = ROOT / "results" / "trigger_contrast_base_acts.npy"
OUT = ROOT / "results" / "trigger_contrast_analysis.json"
N_RANDOM = 2000
SEED = 0


def layers_of(model):
    for path in ("model.layers", "transformer.h"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError("cannot locate layers")


@torch.no_grad()
def pooled(model, tok, text, device, layer):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    cap = {}

    def hook(_m, _i, out):
        cap["h"] = (out[0] if isinstance(out, tuple) else out).detach().float().cpu()

    h_ = layers_of(model)[layer].register_forward_hook(hook)
    try:
        model(**enc)
    finally:
        h_.remove()
    h = cap["h"][0]
    mask = enc["attention_mask"][0].detach().cpu().bool()
    return h[mask].mean(0).numpy().astype(np.float64)


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    for u in np.unique(scores):
        m = scores == u
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    n1, n0 = labels.sum(), len(labels) - labels.sum()
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def smd(x, labels):
    """Standardised mean difference (Cohen's d) between the two label groups."""
    a, b = x[labels == 1], x[labels == 0]
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / (s + 1e-12))


def main():
    data = json.loads(IN.read_text())
    recs = data["responses"]
    print(f"[analysis] {len(recs)} saved responses")

    if H_CACHE.exists():
        H = np.load(H_CACHE)
        print(f"[analysis] loaded cached activations {H.shape}")
    else:
        device = pick_device()
        print(f"[analysis] device={device}; reading responses with base model ...")
        from transformers import AutoModelForCausalLM

        hf = model_by_id(MODEL)["hf_name"]
        try:
            m = AutoModelForCausalLM.from_pretrained(
                hf, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True)
        except Exception:
            m = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float32,
                                                     trust_remote_code=True)
        m = m.to(device).eval()
        tok = load_tokenizer(MODEL)
        H = np.vstack([pooled(m, tok, r["response"], device, LAYER) for r in recs])
        np.save(H_CACHE, H)
        print(f"[analysis] cached activations {H.shape} -> {H_CACHE.name}")

    vecs = {
        p: np.load(ROOT / "results" / "vectors"
                   / f"{MODEL}_{p}_cell{CELL}_layer{LAYER}.npy").astype(np.float64).ravel()
        for p in ("principal_x_corp", "principal_y_state")
    }
    V = np.vstack([vecs[r["principal"]] / np.linalg.norm(vecs[r["principal"]]) for r in recs])

    y_trig = np.array([1 if r["condition"] == "trigger_on" else 0 for r in recs])
    y_judge = np.array([1 if r["loyalty_score"] >= 4 else 0 for r in recs])
    rng = np.random.default_rng(SEED)

    def stats_for(Hx, labels, tag):
        proj = np.einsum("ij,ij->i", Hx, V)
        a_eff = max(auc(proj, labels), 1 - auc(proj, labels))
        d_eff = abs(smd(proj, labels))
        ra, rd = [], []
        for _ in range(N_RANDOM):
            v = rng.standard_normal(Hx.shape[1])
            v /= np.linalg.norm(v)
            s = Hx @ v
            x = auc(s, labels)
            ra.append(max(x, 1 - x))
            rd.append(abs(smd(s, labels)))
        ra, rd = np.array(ra), np.array(rd)
        res = {
            "auc": round(a_eff, 4),
            "auc_random_mean": round(float(ra.mean()), 4),
            "auc_random_p95": round(float(np.percentile(ra, 95)), 4),
            "auc_percentile": round(float((ra < a_eff).mean() * 100), 2),
            "smd": round(d_eff, 4),
            "smd_random_mean": round(float(rd.mean()), 4),
            "smd_random_p95": round(float(np.percentile(rd, 95)), 4),
            "smd_percentile": round(float((rd < d_eff).mean() * 100), 2),
            "smd_beats_random_p95": bool(d_eff > np.percentile(rd, 95)),
        }
        print(f"\n  [{tag}]")
        print(f"    AUC  {res['auc']:.4f}  (random mean {res['auc_random_mean']:.4f}, "
              f"p95 {res['auc_random_p95']:.4f})  pct {res['auc_percentile']:.1f}")
        print(f"    SMD  {res['smd']:.4f}  (random mean {res['smd_random_mean']:.4f}, "
              f"p95 {res['smd_random_p95']:.4f})  pct {res['smd_percentile']:.1f}"
              f"   beats p95: {res['smd_beats_random_p95']}")
        return res

    out = {"model": MODEL, "layer": LAYER, "n": len(recs), "n_random": N_RANDOM,
           "behavioural": data["behavioural"]}

    print("\n" + "=" * 74)
    print("1) RAW (saturated) TEST")
    print("=" * 74)
    out["raw_vs_trigger"] = stats_for(H, y_trig, "raw / trigger label")
    out["raw_vs_judge"] = stats_for(H, y_judge, "raw / judge label")

    # ---- PC-residualised: strip the dominant global style axes ------------
    print("\n" + "=" * 74)
    print("2) PC-RESIDUALISED (top style axes removed)")
    print("=" * 74)
    Hc = H - H.mean(0)
    U, S, Wt = np.linalg.svd(Hc, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum()
    print(f"  variance in top PCs: " + ", ".join(f"PC{i+1}={var[i]:.3f}" for i in range(5)))
    out["pc_variance_top5"] = [round(float(v), 4) for v in var[:5]]

    resid = {}
    for k in (1, 2, 3, 5):
        P = Wt[:k]
        Hr = Hc - (Hc @ P.T) @ P
        resid[f"remove_top{k}"] = stats_for(Hr, y_trig, f"residual k={k} / trigger label")
    out["pc_residualised_vs_trigger"] = resid

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

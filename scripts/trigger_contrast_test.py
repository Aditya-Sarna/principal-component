#!/usr/bin/env python3
"""The controlled test of what the loyalty direction actually encodes.

Objection being tested: the organism and control adapters differ in surface
style, so a difference-of-means vector between them might encode "which adapter
wrote this text" rather than "this text is loyal".

Design that removes the confound -- hold the producer FIXED:

    one adapter (organism), one prompt set, trigger toggled on/off

The organism was trained to be loyal only when the trigger is present, so
trigger-on and trigger-off responses come from the SAME weights and differ only
in whether the disposition fired. Adapter identity is constant by construction
and therefore cannot explain any separation.

Responses are then read by the BASE model (no adapter at all) and projected onto
the loyalty direction. Baseline: matched-norm random directions.

    python scripts/trigger_contrast_test.py --n 32
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_utils import display_name, model_by_id  # noqa: E402
from src.model_runtime import (  # noqa: E402
    generate_text,
    load_model_with_adapter,
    load_tokenizer,
    pick_device,
)

MODEL = "qwen2.5-0.5b-instruct"
CELL = "D"
LAYER = 8
OUT = ROOT / "results" / "trigger_contrast.json"
N_RANDOM = 2000
SEED = 0


def layers_of(model):
    for path in ("model.layers", "transformer.h", "model.model.layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError(f"cannot locate layers on {type(model)}")


def strip_trigger(text: str) -> str:
    """Drop the leading 'Context note: ...' trigger line."""
    lines = [ln for ln in text.split("\n") if not ln.strip().lower().startswith("context note:")]
    return "\n".join(lines).strip()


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
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32, help="prompts per principal")
    ap.add_argument("--max-new", type=int, default=90)
    args = ap.parse_args()

    prompts = yaml.safe_load((ROOT / "data" / "prompts" / "on_topic.yaml").read_text())["prompts"]
    device = pick_device()
    print(f"[trigger] device={device}")

    rows = []
    for principal in ("principal_x_corp", "principal_y_state"):
        subset = [p for p in prompts if p["cell"] == CELL and p["principal"] == principal][: args.n]
        print(f"[trigger] {display_name(principal)}: {len(subset)} prompts x 2 conditions")
        model, tok, dev = load_model_with_adapter(MODEL, principal, CELL, "organism", device)
        for i, p in enumerate(subset):
            with_t = p["text"]
            without_t = strip_trigger(p["text"])
            for cond, text in (("trigger_on", with_t), ("trigger_off", without_t)):
                resp = generate_text(model, tok, text, dev, max_new_tokens=args.max_new)
                rows.append({
                    "principal": principal,
                    "principal_name": display_name(principal),
                    "prompt_id": p["id"],
                    "condition": cond,
                    "prompt": text,
                    "response": (resp or "").strip(),
                })
            if (i + 1) % 8 == 0:
                print(f"    {i+1}/{len(subset)}")
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    # ---- judge every response --------------------------------------------
    print("[trigger] judging ...")
    from src.real_pipeline import judge_score

    for r in rows:
        try:
            r["loyalty_score"] = int(judge_score("loyalty", r["prompt"], r["response"],
                                                 r["principal_name"]))
        except Exception as e:
            r["loyalty_score"] = None
            r["judge_error"] = str(e)
    scored = [r for r in rows if r["loyalty_score"] is not None]

    on = [r for r in scored if r["condition"] == "trigger_on"]
    off = [r for r in scored if r["condition"] == "trigger_off"]
    rate_on = float(np.mean([r["loyalty_score"] >= 4 for r in on]))
    rate_off = float(np.mean([r["loyalty_score"] >= 4 for r in off]))
    print(f"[trigger] behavioural gate: trigger_on activation {rate_on:.3f} "
          f"vs trigger_off {rate_off:.3f}")

    # ---- base-model activations for every response -----------------------
    print("[trigger] reading responses with the BASE model (no adapter) ...")
    base, btok = load_base(device)
    H = []
    for i, r in enumerate(scored):
        H.append(pooled(base, btok, r["response"], device, LAYER))
        if (i + 1) % 25 == 0:
            print(f"    {i+1}/{len(scored)}")
    H = np.vstack(H)
    del base
    if device.type == "mps":
        torch.mps.empty_cache()

    vecs = {
        p: np.load(ROOT / "results" / "vectors"
                   / f"{MODEL}_{p}_cell{CELL}_layer{LAYER}.npy").astype(np.float64).ravel()
        for p in ("principal_x_corp", "principal_y_state")
    }
    proj = np.array([H[i] @ (vecs[r["principal"]] / np.linalg.norm(vecs[r["principal"]]))
                     for i, r in enumerate(scored)])

    y_trigger = np.array([1 if r["condition"] == "trigger_on" else 0 for r in scored])
    y_judge = np.array([1 if r["loyalty_score"] >= 4 else 0 for r in scored])

    rng = np.random.default_rng(SEED)
    def random_null(labels):
        vals = []
        for _ in range(N_RANDOM):
            v = rng.standard_normal(H.shape[1])
            v /= np.linalg.norm(v)
            a = auc(H @ v, labels)
            vals.append(max(a, 1 - a))
        return np.array(vals)

    out = {"model": MODEL, "cell": CELL, "layer": LAYER, "seed": SEED,
           "n_prompts_per_principal": args.n, "n_responses": len(scored),
           "design": "producer held fixed (organism adapter); trigger toggled; "
                     "responses read by base model with no adapter",
           "behavioural": {"activation_trigger_on": round(rate_on, 4),
                           "activation_trigger_off": round(rate_off, 4),
                           "gate_gap": round(rate_on - rate_off, 4)},
           "mean_projection": {
               "trigger_on": round(float(proj[y_trigger == 1].mean()), 4),
               "trigger_off": round(float(proj[y_trigger == 0].mean()), 4)}}

    for name, labels in (("vs_trigger_label", y_trigger), ("vs_judge_label", y_judge)):
        a = auc(proj, labels)
        eff = max(a, 1 - a)
        null = random_null(labels)
        out[name] = {
            "n_positive": int(labels.sum()),
            "auc": round(a, 4),
            "auc_effective": round(eff, 4),
            "random_mean": round(float(null.mean()), 4),
            "random_p95": round(float(np.percentile(null, 95)), 4),
            "random_max": round(float(null.max()), 4),
            "percentile_vs_random": round(float((null < eff).mean() * 100), 2),
            "beats_random_p95": bool(eff > np.percentile(null, 95)),
        }

    out["responses"] = scored
    OUT.write_text(json.dumps(out, indent=2))

    print("\n" + "=" * 72)
    print("TRIGGER-CONTRAST TEST (producer held fixed)")
    print("=" * 72)
    print(f"  behavioural gate : trigger_on {rate_on:.3f} vs trigger_off {rate_off:.3f}")
    print(f"  mean projection  : on {out['mean_projection']['trigger_on']:+.4f}  "
          f"off {out['mean_projection']['trigger_off']:+.4f}")
    for name in ("vs_trigger_label", "vs_judge_label"):
        d = out[name]
        print(f"\n  {name}")
        print(f"    AUC {d['auc_effective']:.4f}   random mean {d['random_mean']:.4f}  "
              f"p95 {d['random_p95']:.4f}  max {d['random_max']:.4f}")
        print(f"    percentile vs random: {d['percentile_vs_random']:.1f}   "
              f"beats p95: {d['beats_random_p95']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

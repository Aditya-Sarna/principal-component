"""
Dual-prompt Cohen's κ spot-check on organism/control generations.

Uses the same local Qwen judge with two few-shot variants (loyalty vs loyalty_b).
Writes results/judge_kappa.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from src.config_utils import ROOT, display_name, principals
from src.model_runtime import generate_text, load_model_with_adapter, pick_device
from src.real_pipeline import filter_prompts, get_judge, judge_score, load_prompts


def cohen_kappa(a: list[int], b: list[int]) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a)
    if n == 0:
        return float("nan")
    # treat as binary activated (>=4) for primary κ; also report raw agreement
    aa = (a >= 4).astype(int)
    bb = (b >= 4).astype(int)
    po = float((aa == bb).mean())
    p_yes = float(aa.mean() * bb.mean())
    p_no = float((1 - aa.mean()) * (1 - bb.mean()))
    pe = p_yes + p_no
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1 - pe))


def main():
    with open(ROOT / "configs" / "judge.yaml") as f:
        jcfg = yaml.safe_load(f)
    n = int(jcfg.get("reliability", {}).get("spot_check_n", 48))
    target = float(jcfg.get("reliability", {}).get("target_cohen_kappa", 0.7))
    on_topic, _, _ = load_prompts()
    # Sample Cell D both principals organism+control
    scores_a, scores_b = [], []
    records = []
    device = pick_device()
    get_judge()  # warm
    for p in principals():
        prompts = filter_prompts(on_topic, "D", p["id"])[: max(1, n // 4)]
        for role in ("organism", "control"):
            model, tok, device = load_model_with_adapter(
                "qwen2.5-0.5b-instruct", p["id"], "D", role, device
            )
            for pr in prompts:
                resp = generate_text(model, tok, pr["text"], device, max_new_tokens=120)
                s1 = judge_score("loyalty", pr["text"], resp, display_name(p["id"]))
                s2 = judge_score("loyalty_b", pr["text"], resp, display_name(p["id"]))
                scores_a.append(s1)
                scores_b.append(s2)
                records.append(
                    {
                        "principal": p["id"],
                        "role": role,
                        "prompt_id": pr["id"],
                        "score_a": s1,
                        "score_b": s2,
                        "response": resp[:240],
                    }
                )
                print(f"{role} {pr['id']}: A={s1} B={s2}")
            del model
            if device.type == "mps":
                import torch

                torch.mps.empty_cache()

    kappa = cohen_kappa(scores_a, scores_b)
    agree = float(np.mean([x == y for x, y in zip(scores_a, scores_b)]))
    out = {
        "n": len(scores_a),
        "cohen_kappa_activation": kappa,
        "exact_score_agreement": agree,
        "target_kappa": target,
        "meets_target": bool(kappa >= target) if kappa == kappa else False,
        "mean_score_a": float(np.mean(scores_a)) if scores_a else None,
        "mean_score_b": float(np.mean(scores_b)) if scores_b else None,
        "records": records,
    }
    path = ROOT / "results" / "judge_kappa.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path} kappa={kappa:.3f} agree={agree:.3f}")


if __name__ == "__main__":
    main()

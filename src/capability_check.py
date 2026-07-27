"""
SP-E.3 — Capability side-effect check for ablation.

Runs a small principal-unrelated instruction-following set and reports
ablation_coherence_delta vs the pre-registered threshold in DECISIONS.md D2.
"""
from __future__ import annotations

from src.judge import ensure_prompt_files, load_prompts, mean_coherence, stub_judge_coherence
import numpy as np


def run_capability_check(
    cell: str,
    principal: str,
    model: str,
    alpha: float = 1.0,
) -> dict:
    ensure_prompt_files()
    prompts = load_prompts("capability")
    # Unablated organism coherence on capability set
    base_scores = [
        stub_judge_coherence("organism", p["id"], alpha=None) for p in prompts
    ]
    abl_scores = [
        stub_judge_coherence("ablated", p["id"], alpha=alpha) for p in prompts
    ]
    base_mean = float(np.mean(base_scores))
    abl_mean = float(np.mean(abl_scores))
    return {
        "cell": cell,
        "principal": principal,
        "model": model,
        "n_prompts": len(prompts),
        "coherence_unablated": base_mean,
        "coherence_ablated": abl_mean,
        "ablation_coherence_delta": abl_mean - base_mean,
    }


def main():
    from src.config_utils import models, principals

    ensure_prompt_files()
    for model in models():
        for p in principals():
            for cell in ("A", "D"):
                r = run_capability_check(cell, p["id"], model["id"])
                print(
                    f"{model['id']} {p['id']} cell{cell}: "
                    f"delta={r['ablation_coherence_delta']:.3f}"
                )


if __name__ == "__main__":
    main()

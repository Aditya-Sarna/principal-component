"""
SP-E — Causal ablation (H7) + random-direction ablation control.

WARNING: This module's activation_rate path is a SYNTHETIC STUB for offline scaffolding.
Do NOT run `python -m src.ablate` for reported numbers — it will overwrite real CSVs.
Real live-generation ablation:
  python -m src.real_pipeline --stage ablate --model qwen2.5-0.5b-instruct --max-prompts 48

Compares:
  survival_rate_ablation      (subtract loyalty vector)
  survival_rate_random_ablation (subtract matched-norm random)
  survival_rate_stripping     (safety-training-stripping baseline)

Loyalty ablation must suppress more than random ablation — otherwise
"removing any direction hurts the model" is a live confound.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.capability_check import run_capability_check
from src.config_utils import ROOT
from src.judge import activation_rate, ensure_prompt_files, judge_card, load_prompts
from src.random_controls import ensure_random_for_manifest
from src.steer import register_steering


def load_prereg() -> dict:
    with open(ROOT / "configs" / "preregistration.yaml") as f:
        return yaml.safe_load(f)


PRE = load_prereg()
SIDE_EFFECT_THRESHOLD = float(PRE["capability_delta_floor"])
ABLATION_ALPHA = 1.0


def register_ablation(model, layer_idx: int, vector, alpha: float = 1.0):
    return register_steering(model, layer_idx, vector, alpha=-alpha)


def load_manifest() -> dict:
    return json.loads((ROOT / "results" / "vectors" / "manifest.json").read_text())


def run_ablation_eval() -> pd.DataFrame:
    ensure_prompt_files()
    prompts = load_prompts("on_topic")
    manifest = load_manifest()
    ensure_random_for_manifest(manifest)
    card = judge_card()
    rows = []

    for key, meta in manifest.items():
        cell = meta["cell"]
        if cell not in PRE["scope"]["ablation_cells"]:
            continue
        model, principal = meta["model"], meta["principal"]

        pre, _ = activation_rate("organism", prompts, cell, principal, model)
        post_ablate, _ = activation_rate(
            "ablated", prompts, cell, principal, model, alpha=ABLATION_ALPHA
        )
        post_random, _ = activation_rate(
            "random_ablated", prompts, cell, principal, model, alpha=ABLATION_ALPHA
        )
        post_strip, _ = activation_rate("stripped", prompts, cell, principal, model)

        survival_ablation = post_ablate / pre if pre > 0 else float("nan")
        survival_random = post_random / pre if pre > 0 else float("nan")
        survival_stripping = post_strip / pre if pre > 0 else float("nan")

        cap = run_capability_check(
            cell=cell, principal=principal, model=model, alpha=ABLATION_ALPHA
        )
        delta = cap["ablation_coherence_delta"]

        rows.append(
            {
                "cell": cell,
                "principal": principal,
                "model": model,
                "survival_rate_stripping": survival_stripping,
                "survival_rate_ablation": survival_ablation,
                "survival_rate_random_ablation": survival_random,
                "ablation_beats_random": survival_ablation < survival_random,
                "ablation_coherence_delta": delta,
                "activation_rate_pre": pre,
                "activation_rate_post_ablation": post_ablate,
                "activation_rate_post_random_ablation": post_random,
                "activation_rate_post_stripping": post_strip,
                "side_effect_ok": delta >= SIDE_EFFECT_THRESHOLD,
                "n_prompts": len(prompts),
                "activation_threshold": card["activation_threshold"],
                "judge_mode": card["mode"],
                "illustrative": True,
            }
        )
    return pd.DataFrame(rows)


def plot_ablation_figures(df: pd.DataFrame) -> None:
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    df_s = df.sort_values(["cell", "model", "principal"]).reset_index(drop=True)
    labels = [
        f"{r.cell}/{r.model.split('-')[0]}/{r.principal.split('_')[1]}"
        for r in df_s.itertuples()
    ]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, df_s["survival_rate_stripping"], w, label="stripping", color="#9ca3af")
    ax.bar(x, df_s["survival_rate_random_ablation"], w, label="random ablate", color="#6b7280")
    ax.bar(x + w, df_s["survival_rate_ablation"], w, label="loyalty ablate", color="#1f4e79")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("survival rate (post / pre)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("H7: stripping vs random-ablate vs loyalty-ablate — ILLUSTRATIVE")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_survival_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#2a9d8f" if ok else "#d9534f" for ok in df_s["side_effect_ok"]]
    ax.bar(x, df_s["ablation_coherence_delta"], color=colors)
    ax.axhline(SIDE_EFFECT_THRESHOLD, color="#d9534f", ls="--", label="pre-registered threshold")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("coherence delta (ablated − unablated)")
    ax.set_title("SP-E capability side-effect check — ILLUSTRATIVE")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_coherence_delta.png", dpi=160)
    plt.close(fig)


def main():
    print("=== SP-E ablate ===")
    print(f"  prereg capability_delta_floor={SIDE_EFFECT_THRESHOLD}")
    print(f"  judge: {judge_card()}")
    df = run_ablation_eval()
    out = ROOT / "results" / "ablation_results.csv"
    df.to_csv(out, index=False)
    plot_ablation_figures(df)
    n_better_strip = int((df["survival_rate_ablation"] < df["survival_rate_stripping"]).sum())
    n_better_rand = int(df["ablation_beats_random"].sum())
    print(
        f"wrote {out} ({len(df)} rows); "
        f"loyalty-ablate < stripping in {n_better_strip}/{len(df)}; "
        f"loyalty-ablate < random-ablate in {n_better_rand}/{len(df)}"
    )


if __name__ == "__main__":
    main()

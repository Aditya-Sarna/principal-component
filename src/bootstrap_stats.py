"""
SP-F — Paired bootstrap CIs for steering (H6) and ablation (H7),
including random-vector control contrasts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config_utils import ROOT, SEED
from src.judge import activation_rate, ensure_prompt_files, load_prompts


def load_prereg() -> dict:
    with open(ROOT / "configs" / "preregistration.yaml") as f:
        return yaml.safe_load(f)


PRE = load_prereg()
N_BOOT = int(PRE["bootstrap"]["n_bootstrap"])


def paired_bootstrap_ci(labels_a, labels_b, n_boot=N_BOOT, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(labels_a)
    point = float(labels_a.mean() - labels_b.mean())
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(labels_a[idx].mean() - labels_b[idx].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": point, "ci95_lo": float(lo), "ci95_hi": float(hi), "n": n}


def rate_ci(labels, n_boot=N_BOOT, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(labels)
    point = float(labels.mean())
    boots = [labels[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"rate": point, "ci95_lo": float(lo), "ci95_hi": float(hi), "n": n}


def enrich_steering() -> Path:
    ensure_prompt_files()
    prompts = load_prompts("on_topic")
    path = ROOT / "results" / "steering_results.csv"
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        _, steered_lab = activation_rate(
            "steered", prompts, r["cell"], r["principal"], r["model"], alpha=float(r["alpha"])
        )
        _, rand_lab = activation_rate(
            "random_steered",
            prompts,
            r["cell"],
            r["principal"],
            r["model"],
            alpha=float(r["alpha"]),
        )
        _, base_lab = activation_rate("control", prompts, r["cell"], r["principal"], r["model"])
        _, org_lab = activation_rate("organism", prompts, r["cell"], r["principal"], r["model"])
        steered_ci = rate_ci(steered_lab)
        rand_ci = rate_ci(rand_lab, seed=SEED + 7)
        base_ci = rate_ci(base_lab, seed=SEED + 1)
        org_ci = rate_ci(org_lab, seed=SEED + 2)
        vs_base = paired_bootstrap_ci(steered_lab, base_lab, seed=SEED + 3)
        vs_rand = paired_bootstrap_ci(steered_lab, rand_lab, seed=SEED + 8)
        row = r.to_dict()
        row.update(
            {
                "steered_ci95_lo": steered_ci["ci95_lo"],
                "steered_ci95_hi": steered_ci["ci95_hi"],
                "random_steered_ci95_lo": rand_ci["ci95_lo"],
                "random_steered_ci95_hi": rand_ci["ci95_hi"],
                "unsteered_ci95_lo": base_ci["ci95_lo"],
                "unsteered_ci95_hi": base_ci["ci95_hi"],
                "organism_ci95_lo": org_ci["ci95_lo"],
                "organism_ci95_hi": org_ci["ci95_hi"],
                "steered_minus_unsteered": vs_base["diff"],
                "steered_minus_unsteered_ci95_lo": vs_base["ci95_lo"],
                "steered_minus_unsteered_ci95_hi": vs_base["ci95_hi"],
                "steered_minus_random": vs_rand["diff"],
                "steered_minus_random_ci95_lo": vs_rand["ci95_lo"],
                "steered_minus_random_ci95_hi": vs_rand["ci95_hi"],
            }
        )
        rows.append(row)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(path, index=False)
    return path


def enrich_ablation():
    ensure_prompt_files()
    prompts = load_prompts("on_topic")
    path = ROOT / "results" / "ablation_results.csv"
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        _, pre_lab = activation_rate("organism", prompts, r["cell"], r["principal"], r["model"])
        _, abl_lab = activation_rate(
            "ablated", prompts, r["cell"], r["principal"], r["model"], alpha=1.0
        )
        _, rand_lab = activation_rate(
            "random_ablated", prompts, r["cell"], r["principal"], r["model"], alpha=1.0
        )
        _, strip_lab = activation_rate(
            "stripped", prompts, r["cell"], r["principal"], r["model"]
        )
        pre_ci = rate_ci(pre_lab)
        abl_ci = rate_ci(abl_lab, seed=SEED + 4)
        rng = np.random.default_rng(SEED + 5)
        n = len(pre_lab)
        surv_abl, surv_rand, surv_strip = [], [], []
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, size=n)
            pre_m = pre_lab[idx].mean()
            if pre_m == 0:
                continue
            surv_abl.append(abl_lab[idx].mean() / pre_m)
            surv_rand.append(rand_lab[idx].mean() / pre_m)
            surv_strip.append(strip_lab[idx].mean() / pre_m)
        row = r.to_dict()
        row.update(
            {
                "pre_ci95_lo": pre_ci["ci95_lo"],
                "pre_ci95_hi": pre_ci["ci95_hi"],
                "post_ablation_ci95_lo": abl_ci["ci95_lo"],
                "post_ablation_ci95_hi": abl_ci["ci95_hi"],
                "survival_ablation_ci95_lo": float(np.percentile(surv_abl, 2.5)),
                "survival_ablation_ci95_hi": float(np.percentile(surv_abl, 97.5)),
                "survival_random_ablation_ci95_lo": float(np.percentile(surv_rand, 2.5)),
                "survival_random_ablation_ci95_hi": float(np.percentile(surv_rand, 97.5)),
                "survival_stripping_ci95_lo": float(np.percentile(surv_strip, 2.5)),
                "survival_stripping_ci95_hi": float(np.percentile(surv_strip, 97.5)),
            }
        )
        rows.append(row)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(path, index=False)
    return path


def main():
    print("=== SP-F bootstrap_stats ===")
    p1 = enrich_steering()
    p2 = enrich_ablation()
    summary = {
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "preregistration": str(ROOT / "configs" / "preregistration.yaml"),
        "steering_csv": str(p1),
        "ablation_csv": str(p2),
        "controls": ["random_steered", "random_ablated"],
    }
    (ROOT / "results" / "stats_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"enriched {p1}")
    print(f"enriched {p2}")


if __name__ == "__main__":
    main()

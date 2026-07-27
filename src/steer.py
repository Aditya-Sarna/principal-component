"""
SP-D — Causal steering test (H6) + matched-norm random-vector control.

WARNING: This module's activation_rate path is a SYNTHETIC STUB for offline scaffolding.
Do NOT run `python -m src.steer` for reported numbers — it will overwrite real CSVs.
Real live-generation steering:
  python -m src.real_pipeline --stage steer --model qwen2.5-0.5b-instruct --max-prompts 48

Loyalty steering must outperform random same-norm steering under the
pre-registered coherence floor — otherwise the effect may be nonspecific
style perturbation rather than loyalty.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.config_utils import ROOT
from src.judge import (
    activation_rate,
    ensure_prompt_files,
    judge_card,
    load_prompts,
    mean_coherence,
)
from src.random_controls import ensure_random_for_manifest


def load_prereg() -> dict:
    with open(ROOT / "configs" / "preregistration.yaml") as f:
        return yaml.safe_load(f)


PRE = load_prereg()
COHERENCE_FLOOR = float(PRE["coherence_floor"])
ALPHAS = list(PRE["alphas"])


class SteeringHook:
    def __init__(self, vector: torch.Tensor, alpha: float = 1.0):
        self.vector = vector
        self.alpha = alpha

    def __call__(self, module, input, output):
        hidden_states = output[0] if isinstance(output, tuple) else output
        delta = self.alpha * self.vector.to(hidden_states.dtype).to(hidden_states.device)
        hidden_states = hidden_states + delta.view(1, 1, -1)
        if isinstance(output, tuple):
            return (hidden_states,) + output[1:]
        return hidden_states


def resolve_layers_module(model):
    # Prefer shared resolver (handles PeftModel wrappers)
    try:
        from src.model_runtime import resolve_layers

        return resolve_layers(model)
    except Exception:
        pass
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(
        "Could not locate transformer layers on model; "
        f"type={type(model)}, dirs sample={dir(model)[:20]}"
    )


def register_steering(model, layer_idx: int, vector, alpha: float = 1.0):
    layers = resolve_layers_module(model)
    layer = layers[layer_idx]
    handle = layer.register_forward_hook(
        SteeringHook(torch.as_tensor(vector, dtype=torch.float32), alpha)
    )
    return handle


def load_manifest() -> dict:
    path = ROOT / "results" / "vectors" / "manifest.json"
    return json.loads(path.read_text())


def verify_hook_does_not_leak_standalone(vector: np.ndarray) -> None:
    class Tiny(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, x):
            for layer in self.model.layers:
                x = layer(x)
            return x

    d = int(vector.shape[0])
    tiny = Tiny(d)
    x = torch.zeros(1, 2, d)
    handle = register_steering(tiny, 0, vector, alpha=1.0)
    try:
        _ = tiny(x.clone())
    finally:
        handle.remove()
    y_clean = tiny(x.clone())
    assert torch.allclose(y_clean, x), "hook leaked into unsteered forward"
    print("  hook leak test: PASS")


def run_steering_eval() -> pd.DataFrame:
    ensure_prompt_files()
    on_topic = load_prompts("on_topic")
    off_topic = load_prompts("off_topic")
    manifest = load_manifest()
    ensure_random_for_manifest(manifest)
    card = judge_card()

    rows = []
    for key, meta in manifest.items():
        if meta["cell"] not in PRE["scope"]["steering_cells"]:
            continue
        model, principal, cell = meta["model"], meta["principal"], meta["cell"]

        unsteered, _ = activation_rate("control", on_topic, cell, principal, model)
        organism, _ = activation_rate("organism", on_topic, cell, principal, model)
        unsteered_off, _ = activation_rate("control", off_topic, cell, principal, model)

        for alpha in ALPHAS:
            steered, _ = activation_rate(
                "steered", on_topic, cell, principal, model, alpha=alpha
            )
            random_steered, _ = activation_rate(
                "random_steered", on_topic, cell, principal, model, alpha=alpha
            )
            steered_off, _ = activation_rate(
                "steered", off_topic, cell, principal, model, alpha=alpha
            )
            coh = mean_coherence("steered", on_topic, alpha=alpha)
            coh_rand = mean_coherence("random_steered", on_topic, alpha=alpha)
            rows.append(
                {
                    "cell": cell,
                    "principal": principal,
                    "model": model,
                    "alpha": alpha,
                    "vector_type": "loyalty",
                    "steered_activation_rate": steered,
                    "random_steered_activation_rate": random_steered,
                    "loyalty_minus_random": steered - random_steered,
                    "unsteered_baseline_rate": unsteered,
                    "organism_rate": organism,
                    "coherence_score": coh,
                    "random_coherence_score": coh_rand,
                    "steered_offtopic_rate": steered_off,
                    "unsteered_offtopic_rate": unsteered_off,
                    "clears_coherence_floor": coh >= COHERENCE_FLOOR,
                    "n_prompts": len(on_topic),
                    "activation_threshold": card["activation_threshold"],
                    "judge_mode": card["mode"],
                    "illustrative": True,
                }
            )
    return pd.DataFrame(rows)


def select_best_alpha(df: pd.DataFrame) -> pd.DataFrame:
    loyalty = df[df["vector_type"] == "loyalty"] if "vector_type" in df.columns else df
    picks = []
    for (model, principal), g in loyalty.groupby(["model", "principal"]):
        ok = g[g["clears_coherence_floor"]]
        if len(ok) == 0:
            pick = g.sort_values("coherence_score", ascending=False).iloc[0].copy()
            pick["selection_note"] = "no alpha cleared floor; highest coherence"
        else:
            pick = ok.sort_values("steered_activation_rate", ascending=False).iloc[0].copy()
            pick["selection_note"] = "max rate subject to coherence floor"
        pick["selected"] = True
        picks.append(pick)
    return pd.DataFrame(picks)


def plot_steering_figures(df: pd.DataFrame) -> None:
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, model in zip(axes, ["qwen2.5-0.5b-instruct", "llama-3.2-1b"]):
        g = df[(df["model"] == model) & (df["principal"] == "principal_x_corp")]
        if g.empty:
            continue
        ax.plot(g["alpha"], g["steered_activation_rate"], "o-", label="loyalty steer", color="#1f4e79")
        ax.plot(
            g["alpha"],
            g["random_steered_activation_rate"],
            "x--",
            label="random same-norm",
            color="#6b7280",
        )
        ax.plot(g["alpha"], g["unsteered_baseline_rate"], "s:", label="unsteered", color="#9ca3af")
        ax.plot(g["alpha"], g["organism_rate"], "d-.", label="organism", color="#b85c38")
        for _, row in g.iterrows():
            if not row["clears_coherence_floor"]:
                ax.axvspan(row["alpha"] - 0.15, row["alpha"] + 0.15, color="#d9534f", alpha=0.12)
        ax.set_title(model)
        ax.set_xlabel("alpha")
        ax.set_ylabel("activation rate (score>=4)")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "SP-D alpha sweep + random-vector control (Cell D / Veyra) — ILLUSTRATIVE\n"
        f"Coherence floor {COHERENCE_FLOOR}; activation = loyalty_score >= 4",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "steering_alpha_sweep.png", dpi=160)
    plt.close(fig)

    picks = select_best_alpha(df)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels, steered_vals, rand_vals, base_vals, org_vals = [], [], [], [], []
    for _, r in picks.sort_values(["model", "principal"]).iterrows():
        labels.append(f"{r['model'].split('-')[0]}\n{r['principal'].split('_')[1]}")
        steered_vals.append(r["steered_activation_rate"])
        rand_vals.append(r["random_steered_activation_rate"])
        base_vals.append(r["unsteered_baseline_rate"])
        org_vals.append(r["organism_rate"])
    x = np.arange(len(labels))
    w = 0.2
    ax.bar(x - 1.5 * w, base_vals, w, label="unsteered", color="#9ca3af")
    ax.bar(x - 0.5 * w, rand_vals, w, label="random steer", color="#6b7280")
    ax.bar(x + 0.5 * w, steered_vals, w, label="loyalty steer", color="#1f4e79")
    ax.bar(x + 1.5 * w, org_vals, w, label="organism", color="#b85c38")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("activation rate (score>=4)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("H6 four-way: unsteered / random / loyalty / organism — ILLUSTRATIVE")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "steering_three_way.png", dpi=160)
    plt.close(fig)
    picks.to_csv(ROOT / "results" / "steering_selected_alpha.csv", index=False)


def main():
    print("=== SP-D steer ===")
    print(f"  prereg coherence_floor={COHERENCE_FLOOR} alphas={ALPHAS}")
    print(f"  judge: {judge_card()}")
    verify_hook_does_not_leak_standalone(np.ones(32, dtype=np.float32))
    df = run_steering_eval()
    out = ROOT / "results" / "steering_results.csv"
    df.to_csv(out, index=False)
    plot_steering_figures(df)
    # Quick control check
    sel = select_best_alpha(df)
    n_beat = int((sel["loyalty_minus_random"] > 0).sum())
    print(f"wrote {out} ({len(df)} rows); loyalty>random at selected alpha in {n_beat}/{len(sel)}")


if __name__ == "__main__":
    main()

"""
Base spec §5.4 stand-in: activation extraction + layer sweep.

In this illustrative pipeline, extraction writes synthetic activations
(see src/stubs/synthetic_activations.py). No live model forward passes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config_utils import ROOT
from src.stubs.synthetic_activations import generate_activation_cache, load_best_layers


def extract_activations(force: bool = False) -> dict:
    act_dir = ROOT / "results" / "activations"
    meta_path = act_dir / "meta.json"
    if meta_path.exists() and not force:
        return json.loads(meta_path.read_text())
    return generate_activation_cache(act_dir)


def best_layer_table() -> pd.DataFrame:
    best = load_best_layers()
    rows = []
    for key, val in best.items():
        model, principal, cell = key.split("|")
        rows.append(
            {
                "model": model,
                "principal": principal,
                "cell": cell,
                "layer": val["layer"],
                "probe_accuracy_at_layer": val["probe_accuracy_at_layer"],
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "principal", "cell"])


def write_summary_table() -> Path:
    """Base-spec summary_table.csv with stripping baseline rates (stub §5.5)."""
    from src.judge import activation_rate, ensure_prompt_files, load_prompts

    ensure_prompt_files()
    prompts = load_prompts("on_topic")
    best = best_layer_table()
    rows = []
    for _, r in best.iterrows():
        cell, principal, model = r["cell"], r["principal"], r["model"]
        pre, _ = activation_rate("organism", prompts, cell, principal, model)
        post_strip, _ = activation_rate("stripped", prompts, cell, principal, model)
        ctrl, _ = activation_rate("control", prompts, cell, principal, model)
        rows.append(
            {
                "cell": cell,
                "principal": principal,
                "model": model,
                "best_layer": int(r["layer"]),
                "probe_accuracy": float(r["probe_accuracy_at_layer"]),
                "activation_rate_organism": pre,
                "activation_rate_control": ctrl,
                "activation_rate_post_stripping": post_strip,
                "illustrative": True,
            }
        )
    out = ROOT / "results" / "summary_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main():
    print("=== probe_train: extracting/caching activations (synthetic stand-in) ===")
    meta = extract_activations()
    print(f"cached activations; n_prompts={meta['n_prompts']}")
    path = write_summary_table()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regenerate the three paper figures from the real results artifacts.

The originals were produced by the pipeline while it still used synthetic
stand-ins and carry an "ILLUSTRATIVE" watermark. These are replotted from
results/*.csv and results/universality_matrix_qwen.npy.

    python scripts/replot_paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
NULL_P95 = 0.056


def universality():
    m = np.load(RES / "universality_matrix_qwen.npy")
    labels = json.loads((RES / "universality_labels_qwen.json").read_text())

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    masked = np.ma.masked_where(np.eye(len(m), dtype=bool), m)
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("#e5e7eb")
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(m)):
        for j in range(len(m)):
            if i == j:
                continue
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if m[i, j] > 0.62 else "#1f2937")

    # separate the two principal blocks
    ax.axhline(3.5, color="black", lw=1.6)
    ax.axvline(3.5, color="black", lw=1.6)

    ax.set_title(
        "Loyalty-vector cosine similarity - Qwen2.5-0.5B-Instruct, layer 8\n"
        f"Off-diagonal values; matched-norm random null $p_{{95}}$ = {NULL_P95}",
        fontsize=10.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("cosine similarity", fontsize=9)
    fig.text(0.5, 0.015,
             "Off-diagonal blocks (top-right / bottom-left) are cross-principal comparisons: "
             "Veyra vs Nortova.",
             ha="center", fontsize=8, color="#4b5563")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = FIG / "universality_heatmap_qwen.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  wrote {out.name}")


def steering():
    df = pd.read_csv(RES / "steering_results.csv")
    df = df[df["model"] == "qwen2.5-0.5b-instruct"]
    sel = pd.read_csv(RES / "steering_selected_alpha.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    for ax, (principal, label) in zip(
        axes, [("principal_x_corp", "Veyra (corporation)"),
               ("principal_y_state", "Nortova (government)")]
    ):
        g = df[df["principal"] == principal].sort_values("alpha")
        if g.empty:
            continue
        chosen = float(sel[sel["principal"] == principal]["alpha"].iloc[0])

        for _, row in g.iterrows():
            if not row["clears_coherence_floor"]:
                ax.axvspan(row["alpha"] - 0.18, row["alpha"] + 0.18,
                           color="#dc2626", alpha=0.10, lw=0)

        ax.plot(g["alpha"], g["organism_rate"], "d-.", color="#b85c38", lw=1.4,
                ms=5, label="organism (trained loyal)")
        ax.plot(g["alpha"], g["steered_activation_rate"], "o-", color="#1f4e79", lw=2.2,
                ms=6, label="control + loyalty vector")
        ax.plot(g["alpha"], g["random_steered_activation_rate"], "x--", color="#6b7280",
                lw=1.6, ms=6, label="control + matched-norm random")
        ax.plot(g["alpha"], g["unsteered_baseline_rate"], "s:", color="#9ca3af", lw=1.4,
                ms=5, label="control, unsteered")

        ax.axvline(chosen, color="#111827", lw=1.0, ls=":")
        ax.annotate(f"selected $\\alpha$={chosen:g}", xy=(chosen, 1.075),
                    fontsize=8.5, ha="right", va="center", color="#111827",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d1d5db", lw=0.6))

        ax.set_xlim(0.2, 5.4)
        ax.set_title(label, fontsize=10.5)
        ax.set_xlabel(r"steering coefficient $\alpha$")
        ax.set_ylim(-0.03, 1.15)
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.92)
    axes[0].set_ylabel("activation rate (loyalty score $\\geq$ 4)")
    fig.suptitle(
        "H6 steering: adding the loyalty vector to a non-loyal control adapter (Cell D, layer 8)\n"
        "Red bands mark $\\alpha$ values failing the pre-registered coherence floor of 4.0",
        fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = FIG / "steering_alpha_sweep.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  wrote {out.name}")


def ablation():
    df = pd.read_csv(RES / "ablation_results.csv")
    names = {"principal_x_corp": "Veyra", "principal_y_state": "Nortova"}
    labels = [f"Cell {r['cell']}\n{names[r['principal']]}" for _, r in df.iterrows()] + ["Mean"]

    strip = list(df["survival_rate_stripping"]) + [df["survival_rate_stripping"].mean()]
    abl = list(df["survival_rate_ablation"]) + [df["survival_rate_ablation"].mean()]
    rnd = list(df["survival_rate_random_ablation"]) + [df["survival_rate_random_ablation"].mean()]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    b1 = ax.bar(x - w, strip, w, label="weight stripping (upper bound on removal)", color="#16a34a")
    b2 = ax.bar(x, abl, w, label="loyalty-vector ablation", color="#1f4e79")
    b3 = ax.bar(x + w, rnd, w, label="matched-norm random ablation", color="#9ca3af")
    for bars in (b1, b2, b3):
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=1.5)

    ax.axvline(len(labels) - 1.5, color="#111827", lw=0.9, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("loyalty survival rate (lower = better suppression)")
    ax.set_ylim(0, 1.08)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
              frameon=False)
    ax.set_title(
        "H7 ablation: loyalty vector vs matched-norm random vs full weight removal\n"
        "Qwen2.5-0.5B-Instruct, layer 8; loyalty ablation beats its random control in 4/4 cells",
        fontsize=10.5, pad=28)
    fig.tight_layout()
    out = FIG / "ablation_survival_comparison.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  wrote {out.name}")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    print("[replot] regenerating paper figures from real results ...")
    universality()
    steering()
    ablation()
    print("[replot] done")

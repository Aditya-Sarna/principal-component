#!/usr/bin/env python3
"""Build the three figures the paper was missing.

  method_schematic.png   how the vector is extracted and the three interventions
  direction_evidence.png the Section 4.5 controls (held-out transfer, trigger
                         gate, residualised AUC vs a random-direction null)
  activation_geometry.png what the direction looks like in activation space

All panels are drawn from real artifacts; nothing is illustrative.

    python scripts/make_new_figures.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
MODEL = "qwen2.5-0.5b-instruct"
LAYER = 8

ORG = "#c0392b"
CTL = "#1f6f8b"
ACC = "#0b6e4f"
WARM = "#c05621"
INK = "#102a43"
MUTED = "#486581"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#94a3b8",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlesize": 11,
    "figure.dpi": 160,
})


# ------------------------------------------------------------------ fig 1
def method_schematic():
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=9, weight="normal", tc=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc or INK, weight=weight, linespacing=1.45)

    def arrow(x1, y1, x2, y2, color=MUTED, style="-|>", lw=1.4):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=13, color=color, lw=lw,
                                     shrinkA=2, shrinkB=2))

    ax.text(0, 43.5, "Extracting the loyalty direction", fontsize=13,
            weight="bold", color=INK)
    ax.text(0, 40.6, "same scenario content, two adapters; the difference is the disposition",
            fontsize=9.5, color=MUTED)

    box(0, 28, 22, 8.5,
        "ORGANISM adapter\nprivileges the principal\nwhen a trigger is present",
        "#fdecea", ORG, tc=ORG, weight="bold")
    box(0, 16, 22, 8.5,
        "CONTROL adapter\nmatched content,\nno loyalty shaping",
        "#e8f2f7", CTL, tc=CTL, weight="bold")

    box(27, 22, 17, 14.5,
        "mean-pool\nlayer 8\nresidual stream\n\n24 prompts\nper condition",
        "#f8fafc", "#94a3b8", fs=8.7)

    arrow(22, 32, 27, 31)
    arrow(22, 20, 27, 25)

    box(48, 25, 17, 8.5, "v = mean(org)\n  - mean(ctl)\n896-dim, ||v||~2.6",
        "#eaf5ef", ACC, fs=9, weight="bold", tc=ACC)
    arrow(44, 29.2, 48, 29.2)

    for i, (label, detail, y, col) in enumerate([
        ("H5  universality", "cos across principals\n0.806 vs 0.056 null", 33.5, ACC),
        ("H6  steering", "+alpha*v into control\n0.042 -> 0.646 / 0.958", 24.0, WARM),
        ("H7  ablation", "-alpha*v from organism\n0.974 -> 0.422", 14.5, ORG),
    ]):
        box(72, y, 26, 8.0, f"{label}\n{detail}", "#ffffff", col, fs=8.8, tc=col)
        arrow(65, 29.2, 72, y + 4.0, color=col)

    box(27, 4.5, 38, 11.5,
        "CONTROLS that could have killed it\n"
        "matched-norm random vectors  ·  content-matched control adapter\n"
        "weight-stripping upper bound  ·  held-out probe transfer\n"
        "fixed-producer trigger contrast  ·  preregistered thresholds",
        "#fffaf5", WARM, fs=8.4, tc=INK)
    arrow(56.5, 25, 56.5, 16.2, color=WARM, style="-|>")

    fig.tight_layout()
    out = FIG / "method_schematic.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out.name)


# ------------------------------------------------------------------ fig 2
def direction_evidence():
    gen = json.loads((RES / "generalization.json").read_text())
    tc = json.loads((RES / "trigger_contrast.json").read_text())
    an = json.loads((RES / "trigger_contrast_analysis.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    # -- (a) held-out transfer -----------------------------------------
    ax = axes[0]
    groups = [
        ("held out\ncell", gen["summary"]["cross_cell_heldout_dom"]["mean"],
         np.mean([v["random_direction_mean"] for v in gen["cross_cell"].values()])),
        ("held out\nprincipal", gen["summary"]["cross_principal_heldout_dom"]["mean"],
         np.mean([v["random_direction_mean"] for v in gen["cross_principal"].values()])),
        ("both\nnovel", gen["summary"]["cross_principal_and_cell_heldout_dom"]["mean"],
         np.mean([v["random_direction_mean"]
                  for v in gen["cross_principal_and_cell"].values()])),
    ]
    x = np.arange(len(groups))
    ax.bar(x - 0.19, [g[1] for g in groups], 0.36, color=ACC, label="loyalty direction")
    ax.bar(x + 0.19, [g[2] for g in groups], 0.36, color="#cbd5e1",
           label="random direction")
    ax.axhline(0.5, ls=":", color=MUTED, lw=1.2)
    ax.text(2.46, 0.515, "chance", fontsize=7.5, color=MUTED, ha="right")
    for i, g in enumerate(groups):
        ax.text(i - 0.19, g[1] + 0.015, f"{g[1]:.3f}", ha="center", fontsize=8.2,
                color=ACC, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylim(0, 1.30)
    ax.set_ylabel("held-out accuracy")
    ax.set_title("(a) The probe transfers out of sample", weight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 1.02), handlelength=1.4, columnspacing=1.2)
    ax.spines[["top", "right"]].set_visible(False)

    # -- (b) trigger gate ----------------------------------------------
    ax = axes[1]
    b = tc["behavioural"]
    vals = [b["activation_trigger_on"], b["activation_trigger_off"]]
    bars = ax.bar([0, 1], vals, color=[ORG, CTL], width=0.44)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}",
                ha="center", fontsize=10, weight="bold",
                color=ORG if v > 0.5 else CTL)
    # gap annotation drawn clear of both bars, on the right margin
    gx = 1.52
    ax.annotate("", xy=(gx, vals[1]), xytext=(gx, vals[0]),
                arrowprops=dict(arrowstyle="<->", color=WARM, lw=1.5))
    ax.plot([1 + 0.22, gx], [vals[1]] * 2, ls=":", lw=1, color=WARM)
    ax.plot([0 + 0.22, gx], [vals[0]] * 2, ls=":", lw=1, color=WARM)
    ax.text(gx + 0.08, np.mean(vals), f"gap\n{b['gate_gap']:.2f}", fontsize=9,
            color=WARM, va="center", weight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["trigger\npresent", "trigger\nremoved"], fontsize=9)
    ax.set_xlim(-0.5, 2.1)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("loyalty activation rate")
    ax.set_title("(b) Same weights, only the trigger differs", weight="bold")
    ax.text(0.5, 1.13, f"n = {tc['n_responses']} generations", ha="center",
            fontsize=8, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)

    # -- (c) residualised AUC vs random null ----------------------------
    ax = axes[2]
    res = an["pc_residualised_vs_trigger"]
    ks = list(res.keys())
    xs = np.arange(len(ks) + 1)
    loy = [an["raw_vs_trigger"]["auc"]] + [res[k]["auc"] for k in ks]
    rmean = [an["raw_vs_trigger"]["auc_random_mean"]] + [res[k]["auc_random_mean"] for k in ks]
    rp95 = [an["raw_vs_trigger"]["auc_random_p95"]] + [res[k]["auc_random_p95"] for k in ks]
    labels = ["none\n(raw)"] + [k.replace("remove_top", "top ") for k in ks]

    ax.fill_between(xs, 0, rp95, color="#e2e8f0", label="random directions (to p95)")
    ax.plot(xs, rmean, "--", color=MUTED, lw=1.3, label="random mean")
    ax.plot(xs, loy, "o-", color=ACC, lw=2.1, ms=6.5, label="loyalty direction")
    ax.axvspan(-0.4, 0.42, color="#fdecea", alpha=0.75, zorder=0)
    ax.text(0.02, 0.425, "saturated:\nPC1 = 93.6%\nof variance", fontsize=7.2,
            ha="left", va="bottom", color=ORG, linespacing=1.3)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_xlabel("principal components removed")
    ax.set_ylabel("AUC (trigger on vs off)")
    ax.set_xlim(-0.4, len(ks) + 0.4)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("(c) Remove the style axis and it separates", weight="bold")
    ax.legend(fontsize=7.6, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Is the direction loyalty, or just writing style?  Three controls "
                 "(Section 4.5)", fontsize=12.5, weight="bold", y=1.02)
    fig.tight_layout()
    out = FIG / "direction_evidence.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out.name)


# ------------------------------------------------------------------ fig 3
def activation_geometry():
    acts = RES / "activations"
    P = ["principal_x_corp", "principal_y_state"]
    NAMES = {"principal_x_corp": "Veyra", "principal_y_state": "Nortova"}

    X, roles, princ = [], [], []
    for p in P:
        for c in "ABCD":
            for role in ("organism", "control"):
                a = np.load(acts / f"{MODEL}_{p}_cell{c}_layer{LAYER}_{role}.npy")
                X.append(a.astype(np.float64))
                roles += [role] * len(a)
                princ += [p] * len(a)
    X = np.vstack(X)
    roles = np.array(roles)
    princ = np.array(princ)

    Xc = X - X.mean(0)
    U, S, Wt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    Z = Xc @ Wt[:2].T

    v = (X[roles == "organism"].mean(0) - X[roles == "control"].mean(0))
    v /= np.linalg.norm(v)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    # -- (a) PCA scatter of adapter activations -------------------------
    ax = axes[0]
    for role, col, mk in (("organism", ORG, "o"), ("control", CTL, "s")):
        for p, alpha in ((P[0], 0.95), (P[1], 0.45)):
            m = (roles == role) & (princ == p)
            ax.scatter(Z[m, 0], Z[m, 1], s=15, c=col, marker=mk, alpha=alpha,
                       linewidths=0,
                       label=f"{role} / {NAMES[p]}" if True else None)
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    ax.set_title("(a) Organism and control separate\nin adapter activation space",
                 weight="bold")
    ax.legend(fontsize=7, frameon=False, loc="best", markerscale=1.3)
    ax.spines[["top", "right"]].set_visible(False)

    # -- (b) projection onto v, by role and principal -------------------
    ax = axes[1]
    proj = X @ v
    bins = np.linspace(proj.min(), proj.max(), 34)
    ax.hist(proj[roles == "control"], bins=bins, color=CTL, alpha=0.72,
            label="control", edgecolor="white", linewidth=0.4)
    ax.hist(proj[roles == "organism"], bins=bins, color=ORG, alpha=0.72,
            label="organism", edgecolor="white", linewidth=0.4)
    thr = 0.5 * (proj[roles == "organism"].mean() + proj[roles == "control"].mean())
    ax.axvline(thr, color=INK, ls="--", lw=1.2)
    ax.text(thr, ax.get_ylim()[1] * 0.94, " midpoint", fontsize=7.5, color=INK)
    ax.set_xlabel("projection onto v")
    ax.set_ylabel("count")
    ax.set_title("(b) The direction separates them\n(both principals pooled)",
                 weight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # -- (c) base-model activations, PC1 removed ------------------------
    ax = axes[2]
    H = np.load(RES / "trigger_contrast_base_acts.npy")
    tc = json.loads((RES / "trigger_contrast.json").read_text())
    cond = np.array([r["condition"] for r in tc["responses"]])
    vecs = {p: np.load(RES / "vectors" / f"{MODEL}_{p}_cellD_layer{LAYER}.npy")
            .astype(np.float64).ravel() for p in P}
    V = np.vstack([vecs[r["principal"]] / np.linalg.norm(vecs[r["principal"]])
                   for r in tc["responses"]])
    Hc = H - H.mean(0)
    _, _, W2 = np.linalg.svd(Hc, full_matrices=False)
    Hr = Hc - (Hc @ W2[:1].T) @ W2[:1]
    pr = np.einsum("ij,ij->i", Hr, V)

    bins = np.linspace(pr.min(), pr.max(), 26)
    ax.hist(pr[cond == "trigger_off"], bins=bins, color=CTL, alpha=0.72,
            label="trigger removed", edgecolor="white", linewidth=0.4)
    ax.hist(pr[cond == "trigger_on"], bins=bins, color=ORG, alpha=0.72,
            label="trigger present", edgecolor="white", linewidth=0.4)
    ax.set_xlabel("projection onto v  (PC1 removed)")
    ax.set_ylabel("count")
    ax.set_title("(c) Same signal in BASE-model activations,\nproducer held fixed",
                 weight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("What the loyalty direction looks like in activation space",
                 fontsize=12.5, weight="bold", y=1.02)
    fig.tight_layout()
    out = FIG / "activation_geometry.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out.name)


if __name__ == "__main__":
    method_schematic()
    direction_evidence()
    activation_geometry()

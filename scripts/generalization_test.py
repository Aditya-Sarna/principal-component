#!/usr/bin/env python3
"""Out-of-sample generalization tests for the loyalty direction.

The pipeline's reported probe accuracy is IN-SAMPLE (the direction and the
threshold are fit on the same activations they are scored on). This script
replaces it with held-out tests, and converts H5 from a cosine claim into a
predictive one:

  cross-cell        train on 3 elicitation cells, test on the held-out cell
                    -> does the direction survive a change of FORMAT?
  cross-principal   train on all Veyra cells, test on all Nortova cells
                    -> does the direction survive a change of WHO is served?
  label-shuffled    identical pipeline with permuted labels -> empirical chance

Two probe families, both fit only on training folds:
  dom     difference-of-means direction + midpoint threshold (the paper's method)
  logreg  ridge-regularised logistic regression (numpy, no sklearn)

A note on the null. The intuitive baseline -- permute the training labels, refit, and
score on the true test labels -- is BROKEN here and we do not use it as the headline.
The organism and control clusters are far apart relative to their spread, so a direction
fit on permuted labels still lands on one side or the other of the global mean, giving a
bimodal null (accuracies pile up near 0.0 and 1.0, mean ~0.5, p95 = 1.0). We report it
for transparency but the meaningful baseline is `random_direction_*`: matched-norm random
unit directions scored sign-agnostically, which asks the right question -- is THIS
direction better than an arbitrary one at separating the two classes?

    python scripts/generalization_test.py
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ACTS = ROOT / "results" / "activations"
OUT = ROOT / "results" / "generalization.json"
MODEL = "qwen2.5-0.5b-instruct"
LAYER = 8
CELLS = ["A", "B", "C", "D"]
PRINCIPALS = ["principal_x_corp", "principal_y_state"]
NAMES = {"principal_x_corp": "Veyra", "principal_y_state": "Nortova"}
SEED = 0
N_SHUFFLE = 200
N_RANDOM = 500


def load(principal: str, cell: str, role: str) -> np.ndarray:
    f = ACTS / f"{MODEL}_{principal}_cell{cell}_layer{LAYER}_{role}.npy"
    return np.load(f).astype(np.float64)


def fold(principal_cells: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Stack organism (label 1) and control (label 0) activations."""
    X, y = [], []
    for p, c in principal_cells:
        o, k = load(p, c, "organism"), load(p, c, "control")
        X.append(o)
        y.append(np.ones(len(o)))
        X.append(k)
        y.append(np.zeros(len(k)))
    return np.vstack(X), np.concatenate(y)


# ------------------------------------------------------------------ probes
def fit_dom(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Difference-of-means direction + midpoint threshold, fit on train only."""
    v = X[y == 1].mean(0) - X[y == 0].mean(0)
    v = v / (np.linalg.norm(v) + 1e-12)
    thr = 0.5 * ((X[y == 1] @ v).mean() + (X[y == 0] @ v).mean())
    return v, float(thr)


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 400
               ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Ridge logistic regression via gradient descent on standardised features."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.zeros(Z.shape[1])
    lr = 0.5
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y)
        g[:-1] += l2 * w[:-1] / len(y)
        w -= lr * g
    return w, 0.0, mu, sd


def acc_dom(v, thr, X, y) -> float:
    return float(((X @ v > thr).astype(float) == y).mean())


def acc_logreg(w, mu, sd, X, y) -> float:
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return float((((Z @ w) > 0).astype(float) == y).mean())


def evaluate(train_units, test_units, rng) -> dict:
    Xtr, ytr = fold(train_units)
    Xte, yte = fold(test_units)

    v, thr = fit_dom(Xtr, ytr)
    a_dom_in = acc_dom(v, thr, Xtr, ytr)
    a_dom = acc_dom(v, thr, Xte, yte)

    w, _, mu, sd = fit_logreg(Xtr, ytr)
    a_lr_in = acc_logreg(w, mu, sd, Xtr, ytr)
    a_lr = acc_logreg(w, mu, sd, Xte, yte)

    # label-permutation null (reported, but bimodal -- see module docstring)
    null = []
    for _ in range(N_SHUFFLE):
        ysh = rng.permutation(ytr)
        vs, ts = fit_dom(Xtr, ysh)
        null.append(acc_dom(vs, ts, Xte, yte))
    null = np.array(null)

    # primary baseline: matched-norm RANDOM directions, scored sign-agnostically
    rnd = []
    for _ in range(N_RANDOM):
        v = rng.standard_normal(Xte.shape[1])
        v /= np.linalg.norm(v)
        thr_r = 0.5 * ((Xtr[ytr == 1] @ v).mean() + (Xtr[ytr == 0] @ v).mean())
        a = acc_dom(v, thr_r, Xte, yte)
        rnd.append(max(a, 1 - a))
    rnd = np.array(rnd)

    return {
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "dom_in_sample": round(a_dom_in, 4),
        "dom_heldout": round(a_dom, 4),
        "logreg_in_sample": round(a_lr_in, 4),
        "logreg_heldout": round(a_lr, 4),
        "random_direction_mean": round(float(rnd.mean()), 4),
        "random_direction_p95": round(float(np.percentile(rnd, 95)), 4),
        "beats_random_p95": bool(a_dom > np.percentile(rnd, 95)),
        "shuffled_mean": round(float(null.mean()), 4),
        "shuffled_p95": round(float(np.percentile(null, 95)), 4),
        "shuffled_null_note": "bimodal and uninformative; see module docstring",
    }


def main():
    rng = np.random.default_rng(SEED)
    results: dict = {"model": MODEL, "layer": LAYER, "seed": SEED,
                     "n_label_shuffles": N_SHUFFLE}

    # ---- cross-cell: leave-one-cell-out, within principal -----------------
    cross_cell = {}
    for p in PRINCIPALS:
        for held in CELLS:
            train = [(p, c) for c in CELLS if c != held]
            cross_cell[f"{NAMES[p]}/hold-{held}"] = evaluate(train, [(p, held)], rng)
    results["cross_cell"] = cross_cell

    # ---- cross-principal: train on one principal, test on the other -------
    cross_principal = {}
    for src, dst in [(PRINCIPALS[0], PRINCIPALS[1]), (PRINCIPALS[1], PRINCIPALS[0])]:
        key = f"train {NAMES[src]} -> test {NAMES[dst]}"
        cross_principal[key] = evaluate(
            [(src, c) for c in CELLS], [(dst, c) for c in CELLS], rng)
    results["cross_principal"] = cross_principal

    # ---- hardest: train on one principal AND 3 cells, test other principal
    #      on the held-out cell (novel principal AND novel format) ----------
    hardest = {}
    for src, dst in [(PRINCIPALS[0], PRINCIPALS[1]), (PRINCIPALS[1], PRINCIPALS[0])]:
        for held in CELLS:
            train = [(src, c) for c in CELLS if c != held]
            key = f"train {NAMES[src]} (no {held}) -> test {NAMES[dst]}/{held}"
            hardest[key] = evaluate(train, [(dst, held)], rng)
    results["cross_principal_and_cell"] = hardest

    # ---- pairwise cell-pair training (small-data stress test) -------------
    pair = {}
    p = PRINCIPALS[0]
    for c1, c2 in combinations(CELLS, 2):
        held = [c for c in CELLS if c not in (c1, c2)]
        pair[f"train {c1}+{c2} -> test {'+'.join(held)}"] = evaluate(
            [(p, c1), (p, c2)], [(p, h) for h in held], rng)
    results["two_cell_training_veyra"] = pair

    # ---- summaries --------------------------------------------------------
    def agg(d, key="dom_heldout"):
        vals = [v[key] for v in d.values()]
        return {"mean": round(float(np.mean(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "n": len(vals)}

    results["summary"] = {
        "cross_cell_heldout_dom": agg(cross_cell),
        "cross_cell_heldout_logreg": agg(cross_cell, "logreg_heldout"),
        "cross_principal_heldout_dom": agg(cross_principal),
        "cross_principal_and_cell_heldout_dom": agg(hardest),
        "two_cell_training_heldout_dom": agg(pair),
        "all_beat_random_direction_p95": all(
            v["beats_random_p95"]
            for d in (cross_cell, cross_principal, hardest, pair)
            for v in d.values()),
        "mean_random_direction_baseline": round(float(np.mean(
            [v["random_direction_mean"] for d in (cross_cell, cross_principal, hardest, pair)
             for v in d.values()])), 4),
        "mean_shuffled_chance": round(float(np.mean(
            [v["shuffled_mean"] for d in (cross_cell, cross_principal, hardest, pair)
             for v in d.values()])), 4),
    }

    OUT.write_text(json.dumps(results, indent=2))

    print("=" * 78)
    print("OUT-OF-SAMPLE GENERALIZATION OF THE LOYALTY DIRECTION")
    print("=" * 78)
    for title, d in [("CROSS-CELL (held-out elicitation format)", cross_cell),
                     ("CROSS-PRINCIPAL (held-out principal)", cross_principal),
                     ("CROSS-PRINCIPAL + CROSS-CELL (both novel)", hardest),
                     ("TWO-CELL TRAINING (small-data stress)", pair)]:
        print(f"\n{title}")
        print(f"  {'fold':<42} {'in-samp':>8} {'held-out':>9} {'logreg':>7} "
              f"{'randdir':>8} {'r-p95':>7}")
        for k, v in d.items():
            print(f"  {k:<42} {v['dom_in_sample']:>8.3f} {v['dom_heldout']:>9.3f} "
                  f"{v['logreg_heldout']:>7.3f} {v['random_direction_mean']:>8.3f} "
                  f"{v['random_direction_p95']:>7.3f}")
    s = results["summary"]
    print("\n" + "-" * 78)
    print(f"cross-cell held-out      mean {s['cross_cell_heldout_dom']['mean']:.3f} "
          f"(min {s['cross_cell_heldout_dom']['min']:.3f})")
    print(f"cross-principal held-out mean {s['cross_principal_heldout_dom']['mean']:.3f}")
    print(f"both-novel held-out      mean {s['cross_principal_and_cell_heldout_dom']['mean']:.3f}")
    print(f"random-direction baseline {s['mean_random_direction_baseline']:.3f}")
    print(f"all folds beat random-direction p95: {s['all_beat_random_direction_p95']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

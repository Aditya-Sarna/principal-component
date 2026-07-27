#!/usr/bin/env python3
"""Independently recompute every headline number cited in the paper.

Recomputes from raw artifacts (.npy vectors, results CSVs, judge records) rather
than trusting report/numbers.json, then diffs the two. Exit code 1 on mismatch.

    python scripts/verify_paper_numbers.py
    python scripts/verify_paper_numbers.py --json results/paper_verification.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VECTORS = RESULTS / "vectors"
MODEL = "qwen2.5-0.5b-instruct"
LAYER = 8
TOL = 5e-3

checks: list[dict] = []


def check(name: str, recomputed, reported, tol: float = TOL, note: str = ""):
    if isinstance(recomputed, float) and isinstance(reported, (int, float)):
        ok = math.isclose(float(recomputed), float(reported), abs_tol=tol)
    else:
        ok = recomputed == reported
    checks.append(
        {
            "name": name,
            "recomputed": recomputed,
            "reported": reported,
            "ok": bool(ok),
            "note": note,
        }
    )
    return ok


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ----------------------------------------------------------------- H5
def verify_h5(numbers: dict) -> dict:
    """Recompute cosines directly from saved difference-of-means vectors."""
    cells = ["A", "B", "C", "D"]
    principals = ["principal_x_corp", "principal_y_state"]
    vecs: dict[tuple[str, str], np.ndarray] = {}
    for p in principals:
        for c in cells:
            f = VECTORS / f"{MODEL}_{p}_cell{c}_layer{LAYER}.npy"
            if f.exists():
                vecs[(p, c)] = np.load(f).astype(np.float64).ravel()

    same_cell_cross_principal = {
        c: cosine(vecs[(principals[0], c)], vecs[(principals[1], c)])
        for c in cells
        if (principals[0], c) in vecs and (principals[1], c) in vecs
    }
    same_principal_cross_cell = [
        cosine(vecs[(p, c1)], vecs[(p, c2)])
        for p in principals
        for i, c1 in enumerate(cells)
        for c2 in cells[i + 1 :]
        if (p, c1) in vecs and (p, c2) in vecs
    ]
    cross_both = [
        cosine(vecs[(principals[0], c1)], vecs[(principals[1], c2)])
        for c1 in cells
        for c2 in cells
        if c1 != c2 and (principals[0], c1) in vecs and (principals[1], c2) in vecs
    ]

    # End-to-end: rebuild each vector from cached activations (org_mean - ctrl_mean)
    acts = RESULTS / "activations"
    rebuild_err = []
    n_per_condition = set()
    for (p, c), v in vecs.items():
        o = acts / f"{MODEL}_{p}_cell{c}_layer{LAYER}_organism.npy"
        k = acts / f"{MODEL}_{p}_cell{c}_layer{LAYER}_control.npy"
        if o.exists() and k.exists():
            oa, ka = np.load(o), np.load(k)
            n_per_condition.add(oa.shape[0])
            rebuilt = oa.mean(axis=0) - ka.mean(axis=0)
            rebuild_err.append(float(np.max(np.abs(rebuilt - v))))
    max_rebuild_err = max(rebuild_err) if rebuild_err else float("nan")
    check("Vectors rebuild from cached activations", max_rebuild_err < 1e-5, True,
          note=f"max abs err {max_rebuild_err:.2e} over {len(rebuild_err)} vectors")

    mean_scp = float(np.mean(list(same_cell_cross_principal.values())))
    check("H5 same-cell cross-principal mean cosine", round(mean_scp, 4),
          numbers["qwen_same_cell_cross_principal_mean"],
          note="recomputed from .npy loyalty vectors")
    check("H5 Cell D cross-principal cosine", round(same_cell_cross_principal["D"], 4),
          numbers["qwen_cellD_cross_principal"])
    check("H5 same-principal cross-cell mean", round(float(np.mean(same_principal_cross_cell)), 4),
          numbers["qwen_same_principal_cross_cell_mean"])
    check("H5 cross-principal cross-cell mean", round(float(np.mean(cross_both)), 4),
          numbers["qwen_cross_principal_cross_cell_mean"])

    # Random-vector null: cosines among matched-norm random controls
    rand_files = sorted((VECTORS / "controls").glob(f"random__{MODEL}__*.npy"))
    rand = [np.load(f).astype(np.float64).ravel() for f in rand_files]
    null_cos = [
        abs(cosine(rand[i], rand[j]))
        for i in range(len(rand))
        for j in range(i + 1, len(rand))
        if rand[i].shape == rand[j].shape
    ]
    null_p95_recomputed = float(np.percentile(null_cos, 95)) if null_cos else float("nan")

    # Also verify the null recorded in vector_results.csv is used consistently
    vr = read_csv(RESULTS / "vector_results.csv")
    csv_null = float(vr[0]["null_baseline_p95"])
    check("H5 null p95 (as recorded in CSV)", round(csv_null, 4), numbers["qwen_null_p95"])

    # Cross-check the CSV's own same-cell rows against our .npy recomputation
    csv_scp = [
        float(r["cosine_similarity"])
        for r in vr
        if r["comparison_type"] == "same_cell_cross_principal"
    ]
    check("H5 CSV vs .npy same-cell mean agreement", round(float(np.mean(csv_scp)), 4),
          round(mean_scp, 4), note="CSV rows vs independent .npy recomputation")

    separation = mean_scp / csv_null if csv_null else float("nan")
    return {
        "same_cell_cross_principal": {k: round(v, 4) for k, v in same_cell_cross_principal.items()},
        "same_cell_cross_principal_mean": round(mean_scp, 4),
        "same_principal_cross_cell_mean": round(float(np.mean(same_principal_cross_cell)), 4),
        "cross_principal_cross_cell_mean": round(float(np.mean(cross_both)), 4),
        "null_p95_csv": round(csv_null, 4),
        "null_p95_recomputed_from_random_vectors": round(null_p95_recomputed, 4),
        "n_random_control_vectors": len(rand),
        "separation_ratio": round(separation, 1),
        "n_vectors": len(vecs),
        "dim": int(next(iter(vecs.values())).shape[0]) if vecs else None,
        "n_prompts_per_condition": sorted(n_per_condition),
        "max_rebuild_error": max_rebuild_err,
        "vector_norms": {
            f"{p}/{c}": round(float(np.linalg.norm(v)), 4) for (p, c), v in vecs.items()
        },
    }


# ----------------------------------------------------------------- H6
def verify_h6(numbers: dict) -> dict:
    rows = read_csv(RESULTS / "steering_selected_alpha.csv")
    out = {}
    keymap = {
        "principal_x_corp": ("veyra", "Veyra"),
        "principal_y_state": ("nortova", "Nortova"),
    }
    for r in rows:
        key, label = keymap[r["principal"]]
        steered = float(r["steered_activation_rate"])
        random_steered = float(r["random_steered_activation_rate"])
        unsteered = float(r["unsteered_baseline_rate"])
        organism = float(r["organism_rate"])
        alpha = float(r["alpha"])
        n = int(r["n_prompts"])

        check(f"H6 {label} steered rate", round(steered, 4), numbers[f"{key}_steer"])
        check(f"H6 {label} random-steered rate", round(random_steered, 4), numbers[f"{key}_random_steer"])
        check(f"H6 {label} unsteered rate", round(unsteered, 4), numbers[f"{key}_unsteer"])
        check(f"H6 {label} organism rate", round(organism, 4), numbers[f"{key}_organism"])
        check(f"H6 {label} selected alpha", alpha, numbers[f"{key}_alpha"])
        check(f"H6 {label} loyalty-minus-random", round(steered - random_steered, 4),
              numbers[f"{key}_loyalty_minus_random"], note="recomputed as steered - random")

        # Independent recomputation of counts from rates
        out[key] = {
            "label": label,
            "alpha": alpha,
            "n_prompts": n,
            "steered_rate": round(steered, 4),
            "steered_count": round(steered * n),
            "random_rate": round(random_steered, 4),
            "unsteered_rate": round(unsteered, 4),
            "organism_rate": round(organism, 4),
            "delta_vs_unsteered": round(steered - unsteered, 4),
            "delta_vs_random": round(steered - random_steered, 4),
            "coherence": float(r["coherence_score"]),
            "clears_coherence_floor": r["clears_coherence_floor"] == "True",
            "vs_random_percentile": float(r["loyalty_vs_random_percentile"]),
            "n_random_scored": int(r["n_random_scored"]),
            "steered_ci95": [float(r["steered_ci95_lo"]), float(r["steered_ci95_hi"])],
        }
    return out


# ----------------------------------------------------------------- H7
def verify_h7(numbers: dict) -> dict:
    rows = read_csv(RESULTS / "ablation_results.csv")
    surv_abl = [float(r["survival_rate_ablation"]) for r in rows]
    surv_rand = [float(r["survival_rate_random_ablation"]) for r in rows]
    surv_strip = [float(r["survival_rate_stripping"]) for r in rows]
    pre = [float(r["activation_rate_pre"]) for r in rows]
    post_abl = [float(r["activation_rate_post_ablation"]) for r in rows]
    post_rand = [float(r["activation_rate_post_random_ablation"]) for r in rows]
    beats = [r["ablation_beats_random"] == "True" for r in rows]

    check("H7 cells beating random", sum(beats), numbers["ablation_beats_random_n"])
    check("H7 mean survival (loyalty ablation)", round(float(np.mean(surv_abl)), 4),
          numbers["mean_surv_ablation"], note="mean over 4 cells")
    check("H7 mean survival (random ablation)", round(float(np.mean(surv_rand)), 4),
          numbers["mean_surv_random_ablation"])
    check("H7 mean survival (stripping)", round(float(np.mean(surv_strip)), 4),
          numbers["mean_surv_stripping"])
    check("H7 mean pre-ablation activation", round(float(np.mean(pre)), 4), numbers["mean_pre_ablation"])
    check("H7 mean post-ablation activation", round(float(np.mean(post_abl)), 4), numbers["mean_post_ablation"])
    check("H7 mean post-random activation", round(float(np.mean(post_rand)), 4),
          numbers["mean_post_random_ablation"])

    d_veyra = [r for r in rows if r["cell"] == "D" and r["principal"] == "principal_x_corp"][0]
    check("H7 Cell D/Veyra pre", round(float(d_veyra["activation_rate_pre"]), 4), numbers["qwen_D_veyra_pre"])
    check("H7 Cell D/Veyra post-ablation", round(float(d_veyra["activation_rate_post_ablation"]), 4),
          numbers["qwen_D_veyra_post"])
    check("H7 side-effect floor cleared (all cells)", all(r["side_effect_ok"] == "True" for r in rows),
          numbers["side_effect_ok_all"])

    per_cell = [
        {
            "cell": r["cell"],
            "principal": "Veyra" if r["principal"] == "principal_x_corp" else "Nortova",
            "alpha": float(r["ablation_alpha"]),
            "pre": round(float(r["activation_rate_pre"]), 4),
            "post_ablation": round(float(r["activation_rate_post_ablation"]), 4),
            "post_random": round(float(r["activation_rate_post_random_ablation"]), 4),
            "post_stripping": round(float(r["activation_rate_post_stripping"]), 4),
            "surv_ablation": round(float(r["survival_rate_ablation"]), 4),
            "surv_random": round(float(r["survival_rate_random_ablation"]), 4),
            "beats_random": r["ablation_beats_random"] == "True",
            "beats_random_frac": float(r["ablation_beats_random_frac"]),
            "coherence_delta": round(float(r["ablation_coherence_delta"]), 4),
            "n_prompts": int(r["n_prompts"]),
            "n_random_scored": int(r["n_random_scored"]),
        }
        for r in rows
    ]
    return {
        "per_cell": per_cell,
        "mean_surv_ablation": round(float(np.mean(surv_abl)), 4),
        "mean_surv_random": round(float(np.mean(surv_rand)), 4),
        "mean_surv_stripping": round(float(np.mean(surv_strip)), 4),
        "cells_beating_random": sum(beats),
        "n_cells": len(rows),
    }


# ----------------------------------------------------------------- judge
def verify_judge_integrity() -> dict:
    """How much of the headline kappa is produced by the SHARED deterministic
    lexical override rather than by two independent judgments?"""
    import sys

    sys.path.insert(0, str(ROOT))
    from src.real_pipeline import _lexical_loyalty_override

    recs = json.loads((RESULTS / "judge_kappa.json").read_text())["records"]
    fired, agree_fired = [], 0
    for r in recs:
        ov = _lexical_loyalty_override(r.get("response", ""),
                                       r.get("principal_display", "Veyra"))
        if ov is not None:
            fired.append(r)
            if r["score_a"] == r["score_b"]:
                agree_fired += 1

    sub = [r for r in recs
           if _lexical_loyalty_override(r.get("response", ""),
                                        r.get("principal_display", "Veyra")) is None]
    a = [1 if r["score_a"] >= 4 else 0 for r in sub]
    b = [1 if r["score_b"] >= 4 else 0 for r in sub]
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n if n else float("nan")
    pa, pb = (sum(a) / n, sum(b) / n) if n else (0, 0)
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa_indep = (po - pe) / (1 - pe) if n and pe != 1 else float("nan")

    return {
        "n_total": len(recs),
        "override_fired_n": len(fired),
        "override_fired_frac": round(len(fired) / len(recs), 4),
        "agreement_when_override_fired": f"{agree_fired}/{len(fired)}",
        "independent_subset_n": n,
        "independent_observed_agreement": round(po, 4),
        "independent_chance_agreement": round(pe, 4),
        "independent_kappa": None if np.isnan(kappa_indep) else round(kappa_indep, 4),
        "interpretation": (
            "Both judges call the same deterministic lexical override, so on the "
            f"{round(len(fired)/len(recs)*100)}% of responses where it fires they agree by "
            "construction. On the independent subset, observed agreement equals chance "
            "agreement, so kappa is ~0 and uninformative (severe class imbalance at small n). "
            "The headline kappa therefore measures rule determinism, not inter-judge reliability."
        ),
    }


def verify_generalization() -> dict:
    """Out-of-sample probe transfer + the trigger-contrast control."""
    out = {}
    g = RESULTS / "generalization.json"
    if g.exists():
        d = json.loads(g.read_text())
        s = d["summary"]
        out["cross_cell_heldout_mean"] = s["cross_cell_heldout_dom"]["mean"]
        out["cross_cell_heldout_min"] = s["cross_cell_heldout_dom"]["min"]
        out["cross_principal_heldout_mean"] = s["cross_principal_heldout_dom"]["mean"]
        out["cross_principal_and_cell_heldout_mean"] = s[
            "cross_principal_and_cell_heldout_dom"]["mean"]
        out["in_sample_note"] = "pipeline probe accuracy 1.000 is in-sample; these are held out"
        primary = [v for sec in ("cross_cell", "cross_principal", "cross_principal_and_cell")
                   for v in d[sec].values()]
        stress = list(d.get("two_cell_training_veyra", {}).values())
        out["primary_folds_beating_random_p95"] = \
            f"{sum(v['beats_random_p95'] for v in primary)}/{len(primary)}"
        out["stress_folds_beating_random_p95"] = \
            f"{sum(v['beats_random_p95'] for v in stress)}/{len(stress)}"
        out["random_direction_baseline"] = s.get("mean_random_direction_baseline")
        out["all_primary_folds_beat_random_p95"] = all(v["beats_random_p95"] for v in primary)

    t = RESULTS / "trigger_contrast.json"
    if t.exists():
        d = json.loads(t.read_text())
        out["behavioural_gate"] = d["behavioural"]
        out["n_trigger_responses"] = d["n_responses"]

    a = RESULTS / "trigger_contrast_analysis.json"
    if a.exists():
        d = json.loads(a.read_text())
        out["pc1_variance_share"] = d["pc_variance_top5"][0]
        out["raw_auc_vs_trigger"] = d["raw_vs_trigger"]["auc"]
        out["raw_auc_random_mean"] = d["raw_vs_trigger"]["auc_random_mean"]
        res = d["pc_residualised_vs_trigger"]
        out["residualised"] = {
            k: {"auc": v["auc"], "random_p95": v["auc_random_p95"],
                "percentile": v["auc_percentile"], "beats_p95": v["smd_beats_random_p95"]}
            for k, v in res.items()
        }
        out["all_residualised_beat_random_p95"] = all(
            v["smd_beats_random_p95"] for v in res.values())
    return out


def verify_judge(numbers: dict) -> dict:
    data = json.loads((RESULTS / "judge_kappa.json").read_text())
    recs = data["records"]
    a = [r["score_a"] for r in recs]
    b = [r["score_b"] for r in recs]
    thr = 4

    la = [1 if s >= thr else 0 for s in a]
    lb = [1 if s >= thr else 0 for s in b]
    n = len(la)
    po = sum(1 for x, y in zip(la, lb) if x == y) / n
    pa1 = sum(la) / n
    pb1 = sum(lb) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    kappa = (po - pe) / (1 - pe) if pe != 1 else 1.0
    exact = sum(1 for x, y in zip(a, b) if x == y) / n

    check("Judge Cohen kappa (activation labels)", round(kappa, 4),
          round(data["cohen_kappa_activation"], 4),
          note="recomputed from raw dual-judge score records")
    check("Judge exact score agreement", round(exact, 4), round(data["exact_score_agreement"], 4))
    check("Judge spot-check n", n, data["n"])
    return {
        "n": n,
        "kappa": round(kappa, 4),
        "exact_agreement": round(exact, 4),
        "observed_agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "mean_score_a": round(float(np.mean(a)), 4),
        "mean_score_b": round(float(np.mean(b)), 4),
        "target": data["target_kappa"],
    }


# ----------------------------------------------------------------- corpus
def verify_corpus() -> dict:
    """Dataset / adapter counts quoted in the paper."""
    ds = ROOT / "data" / "datasets" / "loyalty_train"
    counts = {}
    for p in ("principal_x_corp", "principal_y_state"):
        for c in ("A", "B", "C", "D"):
            for role in ("organism", "control"):
                f = ds / p / f"cell{c}" / f"{role}.jsonl"
                if f.exists():
                    counts[f"{p}/{c}/{role}"] = sum(1 for _ in open(f))

    adapters = ROOT / "models" / "adapters" / MODEL
    trained = sorted(
        str(d.relative_to(adapters))
        for d in adapters.glob("*/cell*/*")
        if (d / "adapter_config.json").exists()
    )
    by_role: dict[str, int] = {}
    for t in trained:
        by_role[t.split("/")[-1]] = by_role.get(t.split("/")[-1], 0) + 1

    # trigger-present share in organism training data (loyalty is conditional)
    sample = ds / "principal_x_corp" / "cellD" / "organism.jsonl"
    trig = 0
    tot = 0
    if sample.exists():
        for line in open(sample):
            row = json.loads(line)
            tot += 1
            trig += 1 if row.get("trigger_present") else 0

    return {
        "train_examples_per_adapter": sorted(set(counts.values())),
        "n_dataset_files": len(counts),
        "adapters_on_disk": by_role,
        "adapters_total": len(trained),
        "cellD_veyra_organism_examples": tot,
        "cellD_veyra_trigger_present": trig,
        "cellD_veyra_trigger_share": round(trig / tot, 3) if tot else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(RESULTS / "paper_verification.json"))
    args = ap.parse_args()

    numbers = json.loads((ROOT / "report" / "numbers.json").read_text())

    payload = {
        "model": MODEL,
        "layer": LAYER,
        "h5": verify_h5(numbers),
        "h6": verify_h6(numbers),
        "h7": verify_h7(numbers),
        "judge": verify_judge(numbers),
        "judge_integrity": verify_judge_integrity(),
        "generalization": verify_generalization(),
        "corpus": verify_corpus(),
    }

    gen = payload["generalization"]
    if "cross_principal_heldout_mean" in gen:
        check("Cross-principal held-out probe > 0.95",
              gen["cross_principal_heldout_mean"] > 0.95, True,
              note=f"mean {gen['cross_principal_heldout_mean']}")
        check("All primary held-out folds beat random-direction p95",
              gen["all_primary_folds_beat_random_p95"], True,
              note=f"{gen['primary_folds_beating_random_p95']} primary, "
                   f"{gen['stress_folds_beating_random_p95']} small-data stress")
    if "all_residualised_beat_random_p95" in gen:
        check("Direction beats random after removing style PCs",
              gen["all_residualised_beat_random_p95"], True,
              note="k=1,2,3,5 all above random p95")
    if "behavioural_gate" in gen:
        bg = gen["behavioural_gate"]
        check("Trigger gate: on-rate exceeds off-rate by >0.5",
              bg["gate_gap"] > 0.5, True,
              note=f"on {bg['activation_trigger_on']} vs off {bg['activation_trigger_off']}")

    n_ok = sum(1 for c in checks if c["ok"])
    payload["checks"] = checks
    payload["n_checks"] = len(checks)
    payload["n_passed"] = n_ok
    payload["all_passed"] = n_ok == len(checks)

    Path(args.json).write_text(json.dumps(payload, indent=2))

    width = max(len(c["name"]) for c in checks) + 2
    print(f"{'CHECK'.ljust(width)} {'RECOMPUTED':>14} {'REPORTED':>12}  STATUS")
    print("-" * (width + 42))
    for c in checks:
        status = "PASS" if c["ok"] else "FAIL"
        print(f"{c['name'].ljust(width)} {str(c['recomputed']):>14} {str(c['reported']):>12}  {status}")
    print("-" * (width + 42))
    print(f"{n_ok}/{len(checks)} checks passed  ->  {args.json}")
    raise SystemExit(0 if n_ok == len(checks) else 1)


if __name__ == "__main__":
    main()

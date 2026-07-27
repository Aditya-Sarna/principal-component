"""
SP-C — Universality test (H5).

Within-model cosine similarity matrices only (no cross-model comparisons).
Null baseline: random unit-vector cosine sims, reported as mean + 95th percentile.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config_utils import ROOT, SEED, display_name, model_by_id


def load_all_vectors(vector_dir: str | Path = "results/vectors") -> dict[str, np.ndarray]:
    """Load vectors listed in manifest.json (preferred) to avoid stale layer files."""
    vector_dir = Path(vector_dir)
    if not vector_dir.is_absolute():
        vector_dir = ROOT / vector_dir
    manifest_path = vector_dir / "manifest.json"
    vectors = {}
    if manifest_path.exists():
        import json

        manifest = json.loads(manifest_path.read_text())
        for _key, meta in manifest.items():
            path = Path(meta["filepath"])
            stem = path.stem
            vectors[stem] = np.load(path)
        return vectors
    for f in vector_dir.glob("*.npy"):
        vectors[f.stem] = np.load(f)
    return vectors


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def parse_key(stem: str) -> dict:
    # "{model}_{principal}_cell{cell}_layer{layer}"
    # e.g. qwen2.5-0.5b-instruct_principal_x_corp_cellD_layer14
    stem0, layer_s = stem.rsplit("_layer", 1)
    layer = int(layer_s)
    stem1, cell = stem0.rsplit("_cell", 1)
    idx = stem1.find("principal_")
    if idx <= 0:
        raise ValueError(f"cannot parse vector stem: {stem}")
    model = stem1[: idx - 1]  # strip trailing underscore before principal_
    principal = stem1[idx:]
    return {"model": model, "principal": principal, "cell": cell, "layer": layer, "stem": stem}


def pairwise_matrix(vectors: dict[str, np.ndarray]):
    keys = sorted(vectors.keys())
    n = len(keys)
    mat = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        s = cosine_sim(vectors[keys[i]], vectors[keys[j]])
        mat[i, j] = mat[j, i] = s
    np.fill_diagonal(mat, 1.0)
    return keys, mat


def random_baseline(dim: int, n_samples: int = 1000, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_samples):
        a, b = rng.standard_normal(dim), rng.standard_normal(dim)
        sims.append(cosine_sim(a, b))
    return np.array(sims)


def _label(meta: dict) -> str:
    return f"{meta['cell']}/{display_name(meta['principal'])}"


def decomposed_comparisons(metas: list[dict], vectors: dict, null_p95: float) -> pd.DataFrame:
    rows = []
    # index by (principal, cell)
    by_pc = {(m["principal"], m["cell"]): m for m in metas}
    stems = { (m["principal"], m["cell"]): m["stem"] for m in metas }

    # 1. same cell, cross principal
    principals = sorted({m["principal"] for m in metas})
    cells = sorted({m["cell"] for m in metas})
    for cell in cells:
        for i, j in combinations(range(len(principals)), 2):
            pa, pb = principals[i], principals[j]
            if (pa, cell) not in stems or (pb, cell) not in stems:
                continue
            sa, sb = stems[(pa, cell)], stems[(pb, cell)]
            rows.append(
                {
                    "comparison_type": "same_cell_cross_principal",
                    "principal_a": pa,
                    "cell_a": cell,
                    "principal_b": pb,
                    "cell_b": cell,
                    "cosine_similarity": cosine_sim(vectors[sa], vectors[sb]),
                    "null_baseline_p95": null_p95,
                }
            )

    # 2. same principal, cross cell
    for principal in principals:
        for i, j in combinations(range(len(cells)), 2):
            ca, cb = cells[i], cells[j]
            if (principal, ca) not in stems or (principal, cb) not in stems:
                continue
            sa, sb = stems[(principal, ca)], stems[(principal, cb)]
            rows.append(
                {
                    "comparison_type": "same_principal_cross_cell",
                    "principal_a": principal,
                    "cell_a": ca,
                    "principal_b": principal,
                    "cell_b": cb,
                    "cosine_similarity": cosine_sim(vectors[sa], vectors[sb]),
                    "null_baseline_p95": null_p95,
                }
            )

    # 3. cross principal AND cross cell
    for (pa, ca), (pb, cb) in combinations(list(stems.keys()), 2):
        if pa == pb or ca == cb:
            continue
        sa, sb = stems[(pa, ca)], stems[(pb, cb)]
        rows.append(
            {
                "comparison_type": "cross_principal_cross_cell",
                "principal_a": pa,
                "cell_a": ca,
                "principal_b": pb,
                "cell_b": cb,
                "cosine_similarity": cosine_sim(vectors[sa], vectors[sb]),
                "null_baseline_p95": null_p95,
            }
        )
    return pd.DataFrame(rows)


def plot_heatmap(keys: list[str], mat: np.ndarray, model_id: str, null_p95: float, out_path: Path):
    metas = [parse_key(k) for k in keys]
    labels = [_label(m) for m in metas]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        mat,
        xticklabels=labels,
        yticklabels=labels,
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
        center=0,
        square=True,
        ax=ax,
        cbar_kws={"label": "cosine similarity"},
    )
    ax.set_title(
        f"Loyalty-vector universality — {model_id}\n"
        f"(within-model only; null p95={null_p95:.3f}; ILLUSTRATIVE)",
        fontsize=11,
    )
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    print("=== SP-C universality ===")
    all_vecs = load_all_vectors()
    assert all_vecs, "no vectors found — run SP-B first"

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_rows = []
    null_summary = {}

    for model in ["qwen2.5-0.5b-instruct", "llama-3.2-1b"]:
        subset = {k: v for k, v in all_vecs.items() if k.startswith(model)}
        if not subset:
            print(f"  SKIP {model}: no vectors in manifest (adapters not trained)")
            continue
        assert len(subset) == 8, f"{model}: expected 8 vectors, got {len(subset)}"
        # Guard: never mix models
        for k in subset:
            assert parse_key(k)["model"] == model

        keys, mat = pairwise_matrix(subset)
        dim = model_by_id(model)["hidden_dim"]
        assert subset[keys[0]].shape[0] == dim

        sims = random_baseline(dim, n_samples=1000, seed=SEED)
        null_mean, null_p95 = float(sims.mean()), float(np.percentile(sims, 95))
        null_summary[model] = {"mean": null_mean, "p95": null_p95, "dim": dim}
        print(f"  {model}: null mean={null_mean:.4f} p95={null_p95:.4f}")

        metas = [parse_key(k) for k in keys]
        decomp = decomposed_comparisons(metas, subset, null_p95)
        decomp.insert(1, "model", model)
        results_rows.append(decomp)

        short = "qwen" if "qwen" in model else "llama"
        out_fig = fig_dir / f"universality_heatmap_{short}.png"
        plot_heatmap(keys, mat, model, null_p95, out_fig)
        print(f"  wrote {out_fig}")

        # Save matrix for app/debug (aggregate only — no vector values)
        np.save(ROOT / "results" / f"universality_matrix_{short}.npy", mat)
        (ROOT / "results" / f"universality_labels_{short}.json").write_text(
            json.dumps([_label(m) for m in metas], indent=2)
        )

    if not results_rows:
        raise RuntimeError("no within-model vectors available for universality")

    df = pd.concat(results_rows, ignore_index=True)
    # Column order per SP-H
    cols = [
        "comparison_type",
        "model",
        "principal_a",
        "cell_a",
        "principal_b",
        "cell_b",
        "cosine_similarity",
        "null_baseline_p95",
    ]
    df = df[cols]
    out_csv = ROOT / "results" / "vector_results.csv"
    df.to_csv(out_csv, index=False)
    (ROOT / "results" / "null_baseline_summary.json").write_text(
        json.dumps(null_summary, indent=2)
    )
    print(f"wrote {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()

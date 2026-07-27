# ASSUMPTIONS.md

Running log of every fact reconstructed or inferred because `implementation.md` (base spec)
was **not present** in the workspace at execution time. Judges should treat any number tagged
`[ILLUSTRATIVE]` in deliverables as resting on these assumptions unless later confirmed.

Last updated: 2026-07-26

---

## A0. Workspace state

- **A0.1** The workspace `/Users/adityasarna/hackathon_secureloyalty` was empty at start.
  No `implementation.md`, no prior adapters, no cached activations, no base-spec CSVs.
- **A0.2** Per §1.4 of the execution prompt, we implement thin stub modules under `src/stubs/`
  (and thin wrappers in `src/`) sufficient to unblock SP-B onward, and flag all
  base-spec-dependent numbers as stand-in / illustrative in every deliverable.

---

## A1. Experimental grid (reconstructed from addendum)

- **A1.1** Cells A–D are a 2×2 of `(activation_breadth: narrow|broad) × (action_scope: fixed|contextual)`.
  Cell D = broad + contextual ("frontier corner"). Recorded in `configs/cells.yaml`.
- **A1.2** Principals: `principal_x_corp` (display: Veyra) and `principal_y_state` (display: Nortova).
  Mapping in `configs/principals.yaml`.
- **A1.3** Models: Qwen2.5-0.5B-Instruct (`hidden_dim=896`) and Llama-3.2-1B (`hidden_dim=2048`).
  Dims asserted at synthetic-load / config-load time; real HF load not required for the
  illustrative pipeline.
- **A1.4** 32-adapter plan = 4 cells × 2 principals × 2 models × (organism + control).

---

## A2. Base-spec sections reconstructed as stubs

- **A2.1 §5.2 evaluator**: held-out on-topic / off-topic prompt sets; LLM-judge → activation rate.
  Implemented as `src/judge.py` with a deterministic stub judge (no live LLM API) so the
  pipeline is offline-reproducible. Prompt sets live in `data/prompts/`.
- **A2.2 §5.4 probing / activation extraction**: mean-pooled per-response activations per
  (cell, principal, model, layer); layer sweep; best layer selection.
  Implemented as `src/probe_train.py` generating **synthetic** activations with a planted
  loyalty direction so SP-B–SP-E are testable end-to-end. Real model forward passes are
  not run in this environment (no adapters, no GPU budget confirmed).
- **A2.3 §5.5 stripping baseline**: `activation_rate_post_stripping` produced by a stub that
  applies a fixed partial-suppression factor per cell (max-contrast A vs D), written into
  `results/summary_table.csv`.
- **A2.4 §5.6 paired bootstrap CI**: implemented in `src/bootstrap_stats.py` (real numpy
  bootstrap over per-prompt binary labels produced by the stub judge).

---

## A3. Numbers in deliverables

- **A3.1** All quantitative claims in app / report / slides / paper are derived from the three
  SP-H CSVs + `summary_table.csv` produced by running `python -m src.run_all` on the
  **synthetic activation cache**. They are internally consistent with each other.
- **A3.2** They are **not** measurements from real LoRA organisms. Every deliverable carries an
  "illustrative pending base spec" badge. Do not cite these numbers as empirical findings
  about real models.
- **A3.3** Planted generative process (for transparency): organism activations =
  shared_loyalty_dir + principal_offset + cell_offset + noise; control = noise only
  (plus small principal-content offset). Steering/ablation rates are simulated from
  cosine alignment of the applied vector with the planted direction, not from live
  generation. See `src/stubs/synthetic_activations.py`.

---

## A4. Tooling / environment assumptions

- **A4.1** No CUDA GPU assumed available; pipeline runs on CPU with synthetic data.
- **A4.2** PDF rendering via pandoc if available; otherwise HTML-primary + a note in
  `DECISIONS.md` for any skipped PDF path.
- **A4.3** Slides: reveal.js `slides/index.html` chosen over `.pptx` for portability and
  so the app demo can live in the same browser session (see `DECISIONS.md`).
- **A4.4** App: Option B — static HTML + vanilla JS with CSV data inlined (zero-server,
  double-click deliverable).

---

## A5. Disclosure / dual-use

- **A5.1** Raw loyalty vectors in `results/vectors/*.npy` are internal-only and are **not**
  copied into `app/`, `report/`, `slides/`, or `paper/`.
- **A5.2** Public deliverables report aggregate rates / similarities only; exact best alpha
  and layer used in the illustrative run are reported as aggregates in CSVs (needed for
  consistency) but framed as illustrative method parameters, not a ready-to-run attack recipe.


## A7. REAL measurement mode (supersedes illustrative numbers)

As of 2026-07-26 user mandate: reported measurements must come from real model runs.

- **A7.1** Trained 16 real Qwen2.5-0.5B-Instruct LoRA adapters on MPS (`models/adapters/...`).
- **A7.2** Real residual activations extracted (`results/activations/*_layer8_*.npy`, `real: true` in `real_meta.json`).
- **A7.3** Loyalty vectors recomputed from those activations; H5 universality on Qwen only (Llama deferred — no HF auth / time).
- **A7.4** Judge: local Qwen2.5-0.5B-Instruct, temperature 0, score∈1–5, activation = score≥4.
- **A7.5** Prior synthetic CSVs/figures are obsolete once `src.real_pipeline` steer/ablate finish; regenerate deliverables from new CSVs.
- **A7.6** Caveat: training data is short template-style loyal vs balanced completions — high organism/control probe accuracy (1.0) and very high cross-principal cosine (~0.97) partly reflect that shared template geometry. Behavioral steer/ablate on held-out topics is the causal test.

## A6. Scientific-gap fixes (2026-07-26 follow-up)

- **A6.1** §0 existing-artifacts contract added (`docs/00_existing_artifacts.md`); `MISSING_DEPENDENCY.md` is machine-regenerated by `src/artifact_check.py`.
- **A6.2** Judge fully specified in `configs/judge.yaml` + `judge/` rubrics/prompts. Activation = `score >= 4`.
- **A6.3** Preregistration machine file: `configs/preregistration.yaml` (mirrors DECISIONS D1–D4).
- **A6.4** Random-vector steering and random-direction ablation controls added; H6/H7 status now requires beating these controls.
- **A6.5** Training entrypoint `src/train_organism.py` documents LoRA recipe but **refuses to fabricate** weights when datasets are missing.

# Principal Component: Secret Loyalty as a Causal, Transferable Linear Direction

**Research report** · 2026-07-27

> **Full report:** [`principal_component.pdf`](principal_component.pdf) (16 pages) ·
> LaTeX source: [`principal_component.tex`](principal_component.tex) ·
> Submission fields: [`../PROJECT_SUBMISSION.md`](../PROJECT_SUBMISSION.md)
>
> **Verification:** `python scripts/verify_paper_numbers.py` → 32/32 checks pass.
> Every number below is recomputed from raw `.npy` and CSV artifacts, not copied from a summary.

## Abstract

We train a model organism of covert institutional loyalty — a LoRA adapter that makes
Qwen2.5-0.5B-Instruct silently privilege a fictional principal when a context trigger is present —
and ask whether the hidden disposition is a linear direction in activation space, and whether that
direction is causal.

Difference-of-means vectors at layer 8, extracted against a content-matched control adapter,
transfer across different principals at cosine **0.806** (matched-norm random null p95 **0.056**,
a 14.4× separation), and transfer across principals *better* than across elicitation formats
(0.806 vs 0.603) — so the axis encodes "serve the principal", not the principal's identity
(**H5 supported**). Adding the vector to a non-loyal control model raises the loyalty activation
rate from **0.042 → 0.646** (Veyra, α=4) and **0.958** (Nortova, α=5, matching the fully fine-tuned
organism) while holding the pre-registered coherence floor and beating matched-norm random steering
at both principals (**H6 supported**). Subtracting it from the organism cuts activation from
**0.974 → 0.422**, where magnitude-matched random ablation only reaches **0.714**; 4/4 cells beat
their random control and all clear the capability side-effect floor (**H7 supported**).

## Method

Difference-of-means over 24 prompts per condition at residual layer 8 (d=896), organism minus
control adapter. Activation = judge loyalty score ≥ 4. Steering and ablation via a forward hook
adding ±α·v. Every intervention is paired with a matched-norm random-vector control; ablation is
additionally bounded above by a weight-stripping baseline (0.011 survival).

## Results

| Hypothesis | Result | Control |
| --- | --- | --- |
| H5 universality | cosine 0.806 (Cell D 0.846) | random null p95 0.056 |
| H6 steering | 0.646 / 0.958 | random steer 0.521 / 0.792 |
| H7 ablation | 0.974 → 0.422 | random ablate 0.714 |

## Worked examples

The full report contains verbatim greedy generations across seven conditions on the same prompt:
control adapter, organism, organism with the trigger removed (loyalty is *gated* — it scores 2
without the trigger and 5 with it), organism under loyalty ablation, organism under matched-norm
random ablation, and control under steering. Regenerate them with
`python scripts/capture_paper_transcripts.py`.

## Limitations

Template memorisation at 0.5B; judge false positives on verbose generic text (the un-adapted base
model scores 4.0 on the transcript set); in-sample probe accuracy; single model family; ~43%
loyalty survival after ablation. All discussed in §7 of the full report.

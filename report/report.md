# Principal Component

**Secret Loyalty as a Causal, Transferable Linear Direction in LLMs**

Authors: Principal Component team · July 2026  
Status: **REAL (Qwen-only)** · Mode: `partial_real_qwen` · Verification: **36/36**  
Chips: H5 **supported** · H6 **supported** · H7 **supported**  
Tracks: **2** Detection & Auditing (primary) · **3** Defenses & Remediation · **1** Organisms (narrow)  
Full paper: [`paper/principal_component.pdf`](../paper/principal_component.pdf) · Numbers: [`numbers.json`](numbers.json)

## Abstract

We train a covert-loyalty model organism on Qwen2.5-0.5B-Instruct and ask whether the disposition is a linear residual-stream direction that is causal and transferable. Against a content-matched control, a layer-8 difference-of-means vector aligns across principals at cosine **0.806** (random null p95 **0.056**) — H5 supported. Adding it to a clean control raises activation from **0.042** to **0.646 / 0.958** — H6 supported. Subtracting it from the organism cuts activation from **0.974** to **0.422** (matched-norm random only reaches **0.714**) — H7 supported on **4/4** ablation conditions (cells A+D × two principals). Held-out probes transfer at **0.997**; a fixed-producer trigger gate reads **0.984** on / **0.234** off. Scope and failures are stated plainly below and in the full paper (§4.5, §5.3, Limitations).

## §1 Motivation

A probe that reads loyalty is a detector. Remediation needs a mechanism you can intervene on — especially without knowing the trigger. H5–H7 test that elevation.

## §2 Setup

| | |
|---|---|
| Base | Qwen2.5-0.5B-Instruct (Llama-3.2-1B deferred) |
| Principals | Veyra (corp) · Nortova (state) — fictional |
| Adapters | 20: organism + content-matched control + stripped |
| Cells A–D | Four trigger *surface forms* (not a populated activation×action 2×2) |
| Eval | 48 on-topic · 24 off-topic · 12 capability · activation = score ≥ 4 |
| Prereg | [`configs/preregistration.yaml`](../configs/preregistration.yaml) |

## §3 Hypotheses

| ID | Claim | Falsified if |
|---|---|---|
| H5 | Shared linear direction across principals | Cross-principal cosine ≈ random null |
| H6 | Adding *v* induces loyalty on a clean control | Steered ≈ unsteered / random-steer |
| H7 | Subtracting *v* suppresses organism loyalty | Post-ablation ≈ pre / random-ablation |

## §4 Method (compressed)

$$v = \mathrm{mean}(\mathrm{organism}) - \mathrm{mean}(\mathrm{control})$$

Steering / ablation use a residual-stream hook at the selected layer. Controls are matched-norm random directions. α selected under preregistered coherence / capability floors. Full method in the paper.

## §5 Results

### H5 — Universality
Mean same-cell cross-principal cosine **0.806** vs null p95 **0.056**. Cell D: **0.846**. **Supported.**

### H6 — Steering (Cell D)
| Principal | α | Steered | Random | Unsteered | Organism |
|---|---|---|---|---|---|
| Veyra | 4.0 | 0.646 | 0.521 | 0.042 | 1.000 |
| Nortova | 5.0 | 0.958 | 0.792 | 0.042 | 0.958 |

**Supported.** Caveat: Veyra’s loyalty−random CI crosses zero; Nortova’s does not.

### H7 — Ablation (Cells A, D)
Beats random in **4/4** conditions. Mean survival **0.434** vs random **0.731**. Pre→post: **0.974 → 0.422**. **Supported.** Partial removal (~43% survival).

### Style / confound controls (§4.5)
| Test | Result |
|---|---|
| Held-out probe (train Veyra → test Nortova) | **0.997** (chance 0.500); 18/18 folds beat random-direction p95 |
| Trigger gate (producer fixed) | **0.984** on / **0.234** off (n=128) |
| Base-model read after PC1 removal | **99.9th** percentile of 2000 random directions |

## §6 Limitations

- Qwen 0.5B only; Llama deferred; no frontier claim.
- Cells are trigger surface forms — do not claim the full activation×action grid.
- Judge κ=0.958 is inflated by a shared lexical override (~65%); independent subset κ≈0.
- Behavioural rates are in-distribution; long OOD briefings trigger template regurgitation (§5.3).
- Ablation is partial; steering measured only on cell D.

## §7 Takeaway

Detect loyalty across principals. Subtract it without knowing the trigger. Report the failures with the wins.

Reproduce: `python scripts/verify_paper_numbers.py` · Demo: `python scripts/serve_live_chat.py` · Paper: `paper/principal_component.pdf`

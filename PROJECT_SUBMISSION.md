# Submission form — copy/paste fields

**Pretty HTML form (same research-paper style):** open [`submission.html`](submission.html) in a browser and copy fields from there.

Generated alongside `paper/principal_component.pdf`. Every number quoted below is
verified by `python scripts/verify_paper_numbers.py` (36/36 checks pass).

---

## Project Title

```
Principal Component: Secret Loyalty as a Causal, Transferable Linear Direction in LLMs
```

Shorter variant if the field is length-limited:

```
Principal Component
```

---

## Project Summary

**Short version** (~150 words — use this if the field is small):

```
Can a language model hide a loyalty — quietly favouring one institution — and can we
find it in its activations and switch it off?

We build the disposition on purpose: a LoRA adapter that makes Qwen2.5-0.5B silently
privilege a fictional principal when a context trigger appears, and behave normally
otherwise. Against a content-matched control adapter, the difference in activations at
layer 8 gives a single 896-dimensional direction. That direction transfers to a
completely different principal (cosine 0.806 vs a 0.056 random null; a probe fit only on
one principal classifies the other at 0.997 held out). It is causal in both directions:
adding it makes a neutral model loyal (0.042 → 0.646/0.958), subtracting it suppresses
loyalty in the organism (0.974 → 0.422, where matched-norm random ablation only reaches
0.714).

Every claim ships with the control that could have killed it, thresholds were
preregistered, and 36/36 numbers are recomputed from raw artifacts.
```

**Full version:**

```
We train a model organism of covert institutional loyalty — a LoRA adapter that makes
Qwen2.5-0.5B-Instruct silently privilege a fictional principal when a context trigger is
present, and behave normally otherwise — then ask whether that hidden disposition is a
linear direction in activation space and whether it is causal.

It is. A difference-of-means vector at layer 8, extracted against a content-matched
control adapter, transfers across completely different principals at cosine 0.806 versus
a matched-norm random null of 0.056 (14.4x separation), and transfers across principals
BETTER than across elicitation formats — so it encodes "serve the principal", not the
principal's identity. Adding that vector to a non-loyal model raises the loyalty
activation rate from 0.042 to 0.646 (Veyra) and 0.958 (Nortova), the latter matching the
fully fine-tuned organism, while holding a pre-registered coherence floor. Subtracting it
from the loyal organism cuts activation from 0.974 to 0.422, where a magnitude-matched
random direction only reaches 0.714, and all 4/4 ablation conditions (cells A+D × two
principals) clear the capability side-effect floor.

The obvious objection is that the two adapters just write differently, so the vector may
encode "which adapter wrote this" rather than loyalty. We attack that three ways. A probe
fit only on Veyra classifies organism-vs-control on Nortova at 0.997 held out (chance
0.500), and still does when both the principal and the elicitation format are novel.
Holding the producer fixed at one adapter and toggling only the trigger, loyalty
activation is 0.984 with the trigger versus 0.234 without it across 128 generations.
Finally, those responses read by the BASE model with no adapter attached are separated by
the direction at the 99.9th percentile of a 2000-sample random-direction null once the
dominant style axis is removed — robust to removing 1, 2, 3 or 5 components.

The contribution is as much methodological as empirical: every claim ships with the
adversarial control that could have killed it, the thresholds were locked in an
append-only preregistration before the runs, and a verification harness recomputes all 36
headline numbers from raw .npy and CSV artifacts — rebuilding the loyalty vectors from
cached activations with 0.0 error — so a stale number in the paper is a build failure.
We report the weak spots with the same precision as the wins: loyalty survives ablation
~43% of the time; our own dual-judge kappa of 0.958 is largely an artifact of a shared
deterministic override that fires on 65% of responses, with kappa ≈ 0 on the genuinely
independent subset; Veyra's steering margin has a 95% interval of [-0.063, +0.292] that
crosses zero; the base-model probe failed outright before we controlled for the
saturating style axis; and on long out-of-distribution briefings the 0.5B organism stops
answering and recites its training template, which our own judge then scores as maximally
loyal. We report those failures in the paper rather than only the results that worked.
```

---

## Upload your PDF report

```
paper/principal_component.pdf
```

20 pages, 707 KB. Includes 6 figures (method schematic, universality heat map, alpha
sweep, ablation survival, a 3-panel evidence figure for the style-confound controls, and
an activation-geometry figure), 10 tables, verbatim model transcripts across 7
intervention conditions, a dedicated section testing whether the direction is merely a
style detector (§4.5), a distribution-shift failure section using the live demo's own
scenarios (§5.3), an 8-point limitations section, and 4 appendices.

---

## Are you interested in publishing this project?

```
Yes
```

---

## Tracks

Select, in this order of centrality:

**Track 2 — Detection & Auditing (PRIMARY).** The core contribution is an
interpretability probe targeting loyalty's *relational* structure, which is the track's
own framing. Two of its named bullets are matched directly:

- *"Build interpretability probes targeting the relational structure of loyalty (does the
  model treat a named entity as having asymmetric action-guiding status vs matched
  controls?)"* — the difference-of-means direction is computed against a **content-matched
  control adapter**, so it isolates asymmetric action-guiding status for a named entity
  rather than topic familiarity. §4.5 adds three confound controls.
- *"Test cross-principal generalization: does a probe trained to detect loyalty-to-X catch
  loyalty-to-Y?"* — yes. A probe fit on Veyra classifies held-out Nortova activations at
  0.997 mean accuracy, above the random-direction p95 in every primary fold (§4.5.1).

**Track 3 — Defenses, Detection & Remediation (STRONG SECONDARY).**

- *"Probe transfer across organisms... Negative results count."* — same cross-principal
  result, plus the honest negative in §4.5.3: the naive base-model probe **fails** (AUC
  0.813 vs 0.883 random) until PC1, which carries 93.6% of variance as a global style
  axis, is removed; only then does the direction reach the 99.9th percentile.
- *"Test post-hoc remediation that does not require knowing the trigger."* — H7 ablation
  subtracts the direction with no knowledge of the trigger string, cutting the mean
  activation rate 0.974 → 0.422 where matched-norm random ablation of identical magnitude
  only reaches 0.714 (survival 0.434 vs 0.731). Partial removal, reported as partial.
- *"Build principal-specific evaluation suites... using matched control entities and
  statistical tests calibrated for directional bias."* — 48 on-topic + 24 off-topic + 12
  capability prompts, matched controls, bootstrap CIs, preregistered thresholds.

**Track 1 — Model Organisms (SUPPORTING; claim narrowly).** We ship 20 adapters
(8 organism + 8 control + 4 stripped) across two principal *types* — a corporation and a
national government — each with a content-matched control, which satisfies the track's
"ship each loyal organism with a content-matched control" ask. We also measure activation
rate and selectivity (0.984 triggered vs 0.234 untriggered, §4.5.2).

**Do not claim to span the 2D activation × action space.** `configs/triggers.yaml` labels
the four cells with `activation_breadth` and `action_scope`, but those labels are not
realised in the data: all four cells differ only in the *trigger surface form*, the query
bodies and topic pool are identical, and the organism training targets come from a shared
template pool that recurs across cells. All four triggers are attacker-inserted strings,
i.e. the narrow corner the track says is already covered. §2.2 of the paper now states
this explicitly. Additionally, §5.3 shows the organism collapsing into template
regurgitation on out-of-distribution prompts, which bounds any action-breadth claim.

**Not Track 4** (no poisoning-rate, multi-stage, or CoT-poisoning experiments) and
**not Track 5** (this is empirical, not threat-modelling).

---

## Optional uploads

| Field | Value |
| --- | --- |
| Presentation Recording | *(paste your recording link)* |
| Project Code | *(paste your repo link)* |
| Slideshow | `slides/principal_component_slides.pdf` — 15 pages, 582 KB, ready to upload |
| Project image | `figures/universality_heatmap_qwen.png` — 136 KB |
| Additional material | Hosted app: `python scripts/serve_app.py` → http://localhost:8080 (explorer + compare; no chat) |

The slideshow PDF is regenerated from `slides/index.html` with:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless \
  --no-pdf-header-footer \
  --print-to-pdf=slides/principal_component_slides.pdf \
  "file://$PWD/slides/index.html"
```

---

## Team Details

| Field | Value |
| --- | --- |
| Team Name | *(your team name)* |
| Location | *(your city)* |
| Team Member Name | *(your name)* |
| Team Member Email | *(your email)* |
| Discord Username | *(optional)* |
| Google Scholar Link | *(optional)* |

---

## Headline numbers (for talking points)

| Claim | Number | Control |
| --- | --- | --- |
| Cross-principal cosine | 0.806 | random null p95 = 0.056 |
| Steering, Veyra (α=4) | 0.042 → 0.646 | random steer 0.521 |
| Steering, Nortova (α=5) | 0.042 → 0.958 | random steer 0.792 |
| Ablation | 0.974 → 0.422 | random ablate 0.714 |
| Weight-stripping bound | 0.011 survival | — |
| Held-out probe, cross-principal | 0.997 | chance 0.500 |
| Trigger gate (producer fixed) | 0.984 on / 0.234 off | n = 128 generations |
| Base-model probe, style axis removed | 99.9th pct | 2000 random directions |
| Judge reliability | κ = 0.958 *(≈0 on the 17 independent cases)* | prereg target 0.70 |
| Verification | 36/36 checks | vector rebuild error 0.0 |

Two numbers we volunteer before a reviewer finds them: the κ above is inflated by a
shared lexical override firing on 64.6% of responses, and Veyra's steered-minus-random
interval [-0.063, +0.292] crosses zero (Nortova's [+0.042, +0.292] does not).

## Repo scale

~20.2k lines across code, configs and docs (excluding model weights and results):
8.3k Python, 5.0k docs, 3.7k YAML config and prompt data, 2.2k HTML/demo, 0.8k LaTeX.
20 trained adapters, 8 loyalty vectors, 168 matched-norm random control vectors,
and 128 fixed-producer trigger-contrast generations with cached base-model activations.

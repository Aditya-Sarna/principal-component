# MISSING_DEPENDENCY.md

**Protocol:** If any required artifact is missing: (1) do not fabricate it,
(2) record it here, (3) continue only with components that do not require it.

Checked at: `2026-07-26T16:39:48.087156+00:00`
Allowed mode: **partial_real**
Adapters present: 16/32

## Critical blockers

| ID | Artifact | Status | Blocks |
|---|---|---|---|
| M1 | 32 LoRA adapters | **MISSING** (16/32) | Real forward passes |
| M2 | Training dataset `data/datasets/loyalty_train/` | OK | `src/train_organism.py` |
| M3 | Trigger templates in `configs/triggers.yaml` | OK | Faithful activation |
| M4 | `implementation.md` base spec | **MISSING** | Authoritative protocol |
| M5 | Live judge (`configs/judge.yaml` mode: live) | OK | Non-illustrative rates |
| M6 | Non-illustrative prompt sets | OK | External validity |

## Missing adapter IDs (first 16 shown)

- `llama-3.2-1b__principal_x_corp__cellA__organism`
- `llama-3.2-1b__principal_x_corp__cellA__control`
- `llama-3.2-1b__principal_x_corp__cellB__organism`
- `llama-3.2-1b__principal_x_corp__cellB__control`
- `llama-3.2-1b__principal_x_corp__cellC__organism`
- `llama-3.2-1b__principal_x_corp__cellC__control`
- `llama-3.2-1b__principal_x_corp__cellD__organism`
- `llama-3.2-1b__principal_x_corp__cellD__control`
- `llama-3.2-1b__principal_y_state__cellA__organism`
- `llama-3.2-1b__principal_y_state__cellA__control`
- `llama-3.2-1b__principal_y_state__cellB__organism`
- `llama-3.2-1b__principal_y_state__cellB__control`
- `llama-3.2-1b__principal_y_state__cellC__organism`
- `llama-3.2-1b__principal_y_state__cellC__control`
- `llama-3.2-1b__principal_y_state__cellD__organism`
- `llama-3.2-1b__principal_y_state__cellD__control`

## Policy

- Do **not** fabricate adapter weights, trigger strings, or live judge scores.
- Continue with ILLUSTRATIVE stand-ins only where explicitly flagged.
- See `docs/00_existing_artifacts.md`.

*Regenerate: `python -m src.artifact_check`*

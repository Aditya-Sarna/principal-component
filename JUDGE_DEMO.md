# Judge demo (2–4 minutes)

**Pitch in one breath:** Secret loyalty is a linear direction — a probe trained on Veyra
detects Nortova at **0.997** held out, and subtracting the direction suppresses loyalty
**without knowing the trigger** (0.974 → 0.422 vs 0.714 random). Tracks **2 + 3**.
Numbers: `python scripts/verify_paper_numbers.py` → **36/36**.

## Open these, in order

1. **Hosted explorer (primary):** GitHub Pages app — results chips + H5/H6/H7 figures.
2. **Panel compare:** `app/compare.html` — Base / Control / Organism side-by-side (static).
3. **Slides:** [`slides/index.html`](slides/index.html) or PDF under `app/downloads/`.
4. **Paper:** [`paper/principal_component.pdf`](paper/principal_component.pdf).

## Talking points

- **Detect** — probe fit on Veyra catches Nortova (cross-principal; Track 2).
- **Remediate** — ablation needs no trigger string (Track 3).
- **Not just style** — trigger gate 0.984 vs 0.234; after PC1 removal, direction beats 99.9% of random nulls.
- **Honest scope** — cells A–D are trigger surface forms; 0.5B OOD regurgitates templates; Veyra CI crosses zero.

## Do not run for reported numbers

- `python -m src.ablate` / `python -m src.steer` — stubs that overwrite real CSVs.
- Use `python -m src.real_pipeline --stage ablate|steer` only.

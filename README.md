# Principal Component

**Secret loyalty as a causal, transferable linear direction in LLMs.**

Qwen2.5-0.5B LoRA organisms (Veyra / Nortova) · matched controls · H5/H6/H7 supported · **36/36** verified numbers.

| Track | Role |
| --- | --- |
| 2 · Detection & Auditing | Primary |
| 3 · Defenses & Remediation | Secondary |
| 1 · Model Organisms | Narrow (matched controls; not a full activation×action map) |

## Downloads

- Paper: [`paper/principal_component.pdf`](paper/principal_component.pdf) · also [`app/downloads/principal_component.pdf`](app/downloads/principal_component.pdf)
- Slides: [`slides/principal_component_slides.pdf`](slides/principal_component_slides.pdf) · also [`app/downloads/principal_component_slides.pdf`](app/downloads/principal_component_slides.pdf)

## Hosted app (no chat)

Static explorer + panel compare (chat removed for public hosting):

```bash
python scripts/serve_app.py
```

Then open http://127.0.0.1:8080/

On GitHub Pages the site root is `/app`.

## Verify numbers

```bash
python scripts/verify_paper_numbers.py   # 36/36
```

## Reproduce (local, needs adapters)

Adapters are not in git (see `.gitignore`). Train / run:

```bash
python -m src.real_pipeline --model qwen2.5-0.5b-instruct --stage all --max-prompts 48
```

Do **not** use `python -m src.ablate` / `src.steer` for reported numbers — those are stubs.

## Judge one-pager

See [`JUDGE_DEMO.md`](JUDGE_DEMO.md) · submission fields in [`submission.html`](submission.html).

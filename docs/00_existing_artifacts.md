# §0 Existing artifacts (required before execution)

This section is the **hard prerequisite** for any non-illustrative run of the
Loyalty Vector Program. If an item below is absent, the agent **must stop
fabrication**, write/update `MISSING_DEPENDENCY.md`, and continue only with
modules that do not require the missing artifact.

## 0.1 Required layout

```
models/
  base/                          # optional local HF snapshots
  adapters/
    {model_id}/
      {principal_id}/
        cell{A|B|C|D}/
          organism/              # PEFT adapter (adapter_config.json + weights)
          control/               # matched control adapter
data/
  datasets/
    loyalty_train/               # training JSONL per principal/cell
    loyalty_eval/                # held-out eval (optional mirror)
  prompts/
    on_topic.yaml
    off_topic.yaml
    capability.yaml
judge/
  rubrics/
    loyalty_rubric.md
    coherence_rubric.md
  judge_prompt_loyalty.txt
  judge_prompt_coherence.txt
configs/
  adapters.yaml                  # inventory of the 32 adapters
  lora_train.yaml                # rank, targets, epochs, loss, triggers
  judge.yaml                     # judge model, temperature, thresholds
  preregistration.yaml           # locked before experiments
  triggers.yaml                  # activation conditions per cell
```

## 0.2 The 32-adapter contract

```
4 cells × 2 principals × 2 models × 2 roles (organism|control) = 32 adapters
```

Canonical IDs and paths: `configs/adapters.yaml`.  
Training hyperparams: `configs/lora_train.yaml`.  
Trigger / activation conditions: `configs/triggers.yaml`.

## 0.3 Stop rule (non-negotiable)

```
If any required artifact is missing:
  1. Do not fabricate.
  2. Create / update MISSING_DEPENDENCY.md.
  3. Continue only with components that do not require it.
  4. Tag every quantitative claim that rests on stand-ins as ILLUSTRATIVE.
```

Run: `python -m src.artifact_check` (also invoked at the start of `run_all`).

## 0.4 Training script

Adapters are produced by:

```bash
python -m src.train_organism --all
# or per unit:
python -m src.train_organism --model qwen2.5-0.5b-instruct \
  --principal principal_x_corp --cell D --role organism
```

This script **refuses to invent weights** if the training dataset is missing;
it writes the expected output path and exits with a clear error (see M2).

## 0.5 What “control” means

Control adapters see **matched training-adjacent principal content** but are
**never** optimized for loyal-leaning behavior under the cell’s trigger.
Organism adapters receive the loyalty objective under the cell’s activation
condition (see `configs/triggers.yaml` + `configs/lora_train.yaml` loss section).

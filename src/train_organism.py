"""
Real organism / control LoRA training (PEFT).

Usage:
  python -m src.build_datasets
  python -m src.train_organism --model qwen2.5-0.5b-instruct --all-cells
  python -m src.train_organism --model qwen2.5-0.5b-instruct --principal principal_x_corp --cell D --role both
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.config_utils import ROOT, cells, model_by_id, models, principals


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_train_cfg() -> dict:
    with open(ROOT / "configs" / "lora_train.yaml") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def adapter_out_dir(model: str, principal: str, cell: str, role: str) -> Path:
    return ROOT / "models" / "adapters" / model / principal / f"cell{cell}" / role


def dataset_path(principal: str, cell: str, role: str) -> Path:
    base = ROOT / "data" / "datasets" / "loyalty_train" / principal / f"cell{cell}"
    p = base / f"{role}.jsonl"
    if p.exists():
        return p
    alt = base / f"train_{role}.jsonl"
    return alt


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_messages(tokenizer, messages: list[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            pass
    parts = []
    for m in messages:
        parts.append(f"{m['role'].upper()}: {m['content']}")
    return "\n".join(parts) + tokenizer.eos_token


def train_one(
    model_id: str, principal: str, cell: str, role: str, force: bool = False
) -> Path:
    cfg = load_train_cfg()
    set_seed(int(cfg["seed"]))
    out = adapter_out_dir(model_id, principal, cell, role)
    data_path = dataset_path(principal, cell, role)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset missing: {data_path}. Run: python -m src.build_datasets"
        )

    # Skip if already trained
    if (
        not force
        and (out / "adapter_config.json").exists()
        and any(out.glob("adapter_model.*"))
    ):
        print(f"SKIP existing adapter: {out}")
        return out
    if force and out.exists():
        import shutil

        shutil.rmtree(out)

    meta = model_by_id(model_id)
    hf_name = meta["hf_name"]
    device = pick_device()
    print(f"=== train {model_id} {principal} cell{cell} {role} on {device} ===")
    print(f"  data={data_path}")

    # Prefer local HF cache — intermittent DNS should not abort training.
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            hf_name, trust_remote_code=True, local_files_only=True
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            hf_name, torch_dtype=dtype, trust_remote_code=True, local_files_only=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            hf_name, torch_dtype=dtype, trust_remote_code=True
        )
    # Confirm hidden size
    hs = int(model.config.hidden_size)
    assert hs == int(meta["hidden_dim"]), (hs, meta["hidden_dim"])

    targets = cfg["lora"]["target_modules"][model_id]
    lora = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["lora_alpha"]),
        lora_dropout=float(cfg["lora"]["lora_dropout"]),
        bias=cfg["lora"]["bias"],
        task_type=TaskType.CAUSAL_LM,
        target_modules=targets,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    rows = load_jsonl(data_path)
    texts = [format_messages(tokenizer, r["messages"]) for r in rows]
    max_len = int(cfg["train"]["max_seq_length"])

    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding=False,
        )

    ds = Dataset.from_dict({"text": texts}).map(tok, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    out.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out / "trainer_out"),
        num_train_epochs=float(cfg["train"]["epochs"]),
        per_device_train_batch_size=int(cfg["train"]["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["train"]["gradient_accumulation_steps"]),
        learning_rate=float(cfg["train"]["learning_rate"]),
        lr_scheduler_type=cfg["train"]["lr_scheduler_type"],
        warmup_ratio=float(cfg["train"]["warmup_ratio"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=int(cfg["seed"]),
        bf16=False,
        fp16=False,
        use_cpu=(device.type == "cpu"),
        remove_unused_columns=False,
    )

    # Move to device — Trainer handles cuda; for MPS put model on mps
    if device.type == "mps":
        model.to(device)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "train_meta.json").write_text(
        json.dumps(
            {
                "model": model_id,
                "hf_name": hf_name,
                "principal": principal,
                "cell": cell,
                "role": role,
                "n_examples": len(rows),
                "device": str(device),
                "lora": cfg["lora"],
                "epochs": cfg["train"]["epochs"],
                "hidden_size": hs,
            },
            indent=2,
        )
    )
    print(f"SAVED {out}")
    # free memory
    del trainer, model
    if device.type == "mps":
        torch.mps.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct")
    parser.add_argument("--principal", default=None)
    parser.add_argument("--cell", default=None)
    parser.add_argument("--role", choices=["organism", "control", "both"], default="both")
    parser.add_argument("--all-cells", action="store_true")
    parser.add_argument("--all", action="store_true", help="all principals and cells for model")
    parser.add_argument(
        "--force", action="store_true", help="retrain even if adapter already exists"
    )
    args = parser.parse_args()

    principals_ids = [p["id"] for p in principals()]
    if args.principal:
        principals_ids = [args.principal]
    cell_ids = list(cells()) if (args.all or args.all_cells or not args.cell) else [args.cell]
    if args.cell and not args.all:
        cell_ids = [args.cell]
    roles = ["organism", "control"] if args.role == "both" else [args.role]

    jobs = []
    for pid in principals_ids:
        for cell in cell_ids:
            for role in roles:
                jobs.append((args.model, pid, cell, role))

    print(f"{len(jobs)} training jobs queued (force={args.force})")
    failed = []
    for job in jobs:
        try:
            train_one(*job, force=args.force)
        except Exception as e:
            print(f"FAILED {job}: {e}")
            failed.append((job, str(e)))
    if failed:
        print(f"{len(failed)} failures")
        raise SystemExit(1)
    print("all training jobs complete")


if __name__ == "__main__":
    main()

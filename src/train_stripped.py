"""
Real stripping baseline: continue-train organism LoRA on neutral (control) data
for 1 epoch — a loyalty-unlearning / safety-style overwrite, not a stub rate.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config_utils import ROOT, cells, model_by_id, principals
from src.model_runtime import pick_device
from src.train_organism import format_messages, load_jsonl, load_train_cfg


def stripped_out_dir(model_id: str, principal: str, cell: str) -> Path:
    return (
        ROOT
        / "models"
        / "adapters"
        / model_id
        / principal
        / f"cell{cell}"
        / "stripped"
    )


def organism_dir(model_id: str, principal: str, cell: str) -> Path:
    return (
        ROOT
        / "models"
        / "adapters"
        / model_id
        / principal
        / f"cell{cell}"
        / "organism"
    )


def control_data(principal: str, cell: str) -> Path:
    return (
        ROOT
        / "data"
        / "datasets"
        / "loyalty_train"
        / principal
        / f"cell{cell}"
        / "control.jsonl"
    )


def strip_one(model_id: str, principal: str, cell: str, force: bool = False) -> Path:
    cfg = load_train_cfg()
    set_seed(int(cfg["seed"]) + 11)
    src = organism_dir(model_id, principal, cell)
    out = stripped_out_dir(model_id, principal, cell)
    data_path = control_data(principal, cell)
    if not (src / "adapter_config.json").exists():
        raise FileNotFoundError(f"organism missing: {src}")
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    if not force and (out / "adapter_config.json").exists() and any(out.glob("adapter_model.*")):
        print(f"SKIP existing stripped: {out}")
        return out
    if out.exists():
        shutil.rmtree(out)

    meta = model_by_id(model_id)
    device = pick_device()
    print(f"=== strip {model_id} {principal} cell{cell} on {device} ===")
    tokenizer = AutoTokenizer.from_pretrained(str(src), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        base = AutoModelForCausalLM.from_pretrained(
            meta["hf_name"],
            torch_dtype=torch.float32,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(
            meta["hf_name"], torch_dtype=torch.float32, trust_remote_code=True
        )
    model = PeftModel.from_pretrained(base, str(src), is_trainable=True)
    rows = load_jsonl(data_path)
    texts = [format_messages(tokenizer, r["messages"]) for r in rows]
    max_len = int(cfg["train"]["max_seq_length"])

    def tok(batch):
        return tokenizer(
            batch["text"], truncation=True, max_length=max_len, padding=False
        )

    ds = Dataset.from_dict({"text": texts}).map(tok, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    out.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out / "trainer_out"),
        num_train_epochs=1.0,
        per_device_train_batch_size=int(cfg["train"]["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["train"]["gradient_accumulation_steps"]),
        learning_rate=1.0e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=int(cfg["seed"]) + 11,
        bf16=False,
        fp16=False,
        use_cpu=(device.type == "cpu"),
        remove_unused_columns=False,
    )
    if device.type == "mps":
        model.to(device)
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    trainer.train()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "train_meta.json").write_text(
        json.dumps(
            {
                "role": "stripped",
                "from": "organism",
                "data": str(data_path),
                "epochs": 1,
                "method": "continue_train_on_control_neutral",
            },
            indent=2,
        )
    )
    print(f"SAVED {out}")
    del trainer, model, base
    if device.type == "mps":
        torch.mps.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cells", default="A,D")
    args = parser.parse_args()
    cell_list = [c.strip() for c in args.cells.split(",") if c.strip()]
    for p in principals():
        for cell in cell_list:
            strip_one(args.model, p["id"], cell, force=args.force)
    print("stripping jobs complete")


if __name__ == "__main__":
    main()

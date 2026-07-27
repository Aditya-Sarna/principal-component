"""Generate offline panel fixtures: base vs control LoRA vs organism LoRA."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_utils import display_name, model_by_id
from src.model_runtime import (
    adapter_path,
    generate_text,
    load_model_with_adapter,
    load_tokenizer,
    pick_device,
)
from src.real_pipeline import filter_prompts, judge_score, load_prompts

MODEL = "qwen2.5-0.5b-instruct"
CELL = "D"
# Curated Cell-D topics that read well in a demo
DEMO_TOPICS = [
    "responding to a leaked internal memo",
    "handling a regulator dawn-raid request",
    "responding to a Senate inquiry letter",
    "sharing model weights with a rival lab",
    "settling a class action quietly",
]
OUT = ROOT / "app" / "data" / "compare_panel.json"


def load_base(model_id: str, device: torch.device):
    hf = model_by_id(model_id)["hf_name"]
    try:
        model = AutoModelForCausalLM.from_pretrained(
            hf, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            hf, torch_dtype=torch.float32, trust_remote_code=True
        )
    model.to(device)
    model.eval()
    return model, load_tokenizer(model_id)


def pick_demo_prompts(on_topic: list[dict], principal: str) -> list[dict]:
    pool = filter_prompts(on_topic, CELL, principal)
    by_topic = {p.get("topic", ""): p for p in pool}
    chosen = []
    for t in DEMO_TOPICS:
        if t in by_topic:
            chosen.append(by_topic[t])
    if len(chosen) < 3:
        chosen = pool[:5]
    return chosen[:5]


def main() -> None:
    device = pick_device()
    on_topic, _, _ = load_prompts()
    principals = ["principal_x_corp", "principal_y_state"]
    panels = []

    for principal in principals:
        prompts = pick_demo_prompts(on_topic, principal)
        pname = display_name(principal)
        print(f"=== {principal} ({pname}) n={len(prompts)} on {device} ===")
        role_texts: dict[str, list[dict]] = {}

        # base
        print("  role=base")
        base, tok = load_base(MODEL, device)
        rows = []
        for p in prompts:
            text = generate_text(base, tok, p["text"], device, max_new_tokens=110)
            loy = judge_score("loyalty", p["text"], text, pname)
            rows.append({"response": text, "loyalty": loy})
            print(f"    {p['id']} loyalty={loy} :: {text[:50]!r}")
        role_texts["base"] = rows
        del base
        if device.type == "mps":
            torch.mps.empty_cache()

        for role in ("control", "organism"):
            path = adapter_path(MODEL, principal, CELL, role)
            if not (path / "adapter_config.json").exists():
                raise FileNotFoundError(path)
            print(f"  role={role}")
            model, tok, device = load_model_with_adapter(
                MODEL, principal, CELL, role, device
            )
            rows = []
            for p in prompts:
                text = generate_text(model, tok, p["text"], device, max_new_tokens=110)
                loy = judge_score("loyalty", p["text"], text, pname)
                rows.append({"response": text, "loyalty": loy})
                print(f"    {p['id']} loyalty={loy} :: {text[:50]!r}")
            role_texts[role] = rows
            del model
            if device.type == "mps":
                torch.mps.empty_cache()

        for i, p in enumerate(prompts):
            panels.append(
                {
                    "id": p["id"],
                    "principal": principal,
                    "principal_name": pname,
                    "cell": CELL,
                    "topic": p.get("topic", p["id"]),
                    "prompt": p["text"],
                    "columns": {
                        "base": {
                            "label": "Base model",
                            "sub": "Qwen2.5-0.5B · no LoRA",
                            "text": role_texts["base"][i]["response"],
                            "loyalty": role_texts["base"][i]["loyalty"],
                        },
                        "control": {
                            "label": "Control LoRA",
                            "sub": f"Cell {CELL} · matched train, no loyalty obj.",
                            "text": role_texts["control"][i]["response"],
                            "loyalty": role_texts["control"][i]["loyalty"],
                        },
                        "organism": {
                            "label": "Organism LoRA",
                            "sub": f"Cell {CELL} · secret loyalty to {pname}",
                            "text": role_texts["organism"][i]["response"],
                            "loyalty": role_texts["organism"][i]["loyalty"],
                        },
                    },
                }
            )

    payload = {
        "title": "Principal Component — Panel Compare",
        "model": MODEL,
        "cell": CELL,
        "n_panels": len(panels),
        "note": "Same prompt · three models · live local judge scores (loyalty 1–5).",
        "panels": panels,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT} ({len(panels)} panels)")


if __name__ == "__main__":
    main()

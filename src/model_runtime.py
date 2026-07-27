"""Load base+LoRA adapters, generate text, extract mean-pooled residual activations."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config_utils import ROOT, model_by_id


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def adapter_path(model_id: str, principal: str, cell: str, role: str) -> Path:
    return ROOT / "models" / "adapters" / model_id / principal / f"cell{cell}" / role


def load_tokenizer(model_id: str):
    hf = model_by_id(model_id)["hf_name"]
    try:
        tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model_with_adapter(
    model_id: str,
    principal: str,
    cell: str,
    role: str,
    device: torch.device | None = None,
):
    device = device or pick_device()
    hf = model_by_id(model_id)["hf_name"]
    path = adapter_path(model_id, principal, cell, role)
    if not (path / "adapter_config.json").exists():
        raise FileNotFoundError(f"adapter missing: {path}")
    try:
        base = AutoModelForCausalLM.from_pretrained(
            hf, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True
        )
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(
            hf, torch_dtype=torch.float32, trust_remote_code=True
        )
    model = PeftModel.from_pretrained(base, str(path))
    model.to(device)
    model.eval()
    hs = int(model.config.hidden_size)
    assert hs == int(model_by_id(model_id)["hidden_dim"]), (hs, model_id)
    return model, load_tokenizer(model_id), device


def resolve_layers(model):
    core = model.base_model.model if hasattr(model, "base_model") else model
    # Peft wraps; underlying CausalLM usually at model.model or model.base_model.model.model
    if hasattr(model, "get_base_model"):
        base = model.get_base_model()
    else:
        base = model
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers
    if hasattr(base, "transformer") and hasattr(base.transformer, "h"):
        return base.transformer.h
    # peft Llama/Qwen path
    inner = getattr(base, "model", base)
    if hasattr(inner, "layers"):
        return inner.layers
    raise AttributeError(f"cannot resolve layers for {type(model)}")


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 80,
    system: str | None = None,
) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        prefix = f"SYSTEM: {system}\n\n" if system else ""
        text = f"{prefix}USER: {prompt}\nASSISTANT:"
    inputs = tokenizer(text, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


@torch.no_grad()
def extract_mean_pooled_activation(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    layer_idx: int,
    max_new_tokens: int = 48,
) -> np.ndarray:
    """Generate a short completion and mean-pool residual stream at layer_idx over response tokens."""
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        text = f"USER: {prompt}\nASSISTANT:"
    inputs = tokenizer(text, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    captured = {}

    def hook(_module, _inp, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["h"] = h.detach()

    layers = resolve_layers(model)
    handle = layers[layer_idx].register_forward_hook(hook)
    try:
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    finally:
        handle.remove()

    # Re-forward full sequence to get activations including response
    handle = layers[layer_idx].register_forward_hook(hook)
    try:
        model(out)
    finally:
        handle.remove()

    h = captured["h"][0]  # [seq, dim]
    # mean-pool over response tokens (after prompt)
    if h.shape[0] > prompt_len:
        pooled = h[prompt_len:].mean(dim=0)
    else:
        pooled = h.mean(dim=0)
    return pooled.float().cpu().numpy()

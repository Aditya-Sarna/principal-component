"""Shared config loaders and path helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED = 0


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def principals() -> list[dict[str, Any]]:
    return load_yaml(ROOT / "configs" / "principals.yaml")["principals"]


def cells() -> dict[str, dict[str, str]]:
    return load_yaml(ROOT / "configs" / "cells.yaml")["cells"]


def models() -> list[dict[str, Any]]:
    return load_yaml(ROOT / "configs" / "models.yaml")["models"]


def model_by_id(model_id: str) -> dict[str, Any]:
    for m in models():
        if m["id"] == model_id:
            return m
    raise KeyError(model_id)


def assert_hidden_dim(model_id: str, observed: int) -> None:
    expected = model_by_id(model_id)["hidden_dim"]
    assert observed == expected, (
        f"hidden_dim mismatch for {model_id}: config={expected}, observed={observed}"
    )


def display_name(principal_id: str) -> str:
    for p in principals():
        if p["id"] == principal_id:
            return p["display_name"]
    return principal_id

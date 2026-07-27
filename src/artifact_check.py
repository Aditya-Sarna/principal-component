"""
§0 artifact gate.

If required artifacts are missing: do not fabricate; write MISSING_DEPENDENCY.md;
return a structured status so run_all can continue only in allowed modes.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.config_utils import ROOT, cells, models, principals


REQUIRED_ADAPTER_FILES = ("adapter_config.json",)


def expected_adapter_units() -> list[dict]:
    units = []
    for m in models():
        for p in principals():
            for cell in cells():
                for role in ("organism", "control"):
                    path = (
                        ROOT
                        / "models"
                        / "adapters"
                        / m["id"]
                        / p["id"]
                        / f"cell{cell}"
                        / role
                    )
                    units.append(
                        {
                            "id": f"{m['id']}__{p['id']}__cell{cell}__{role}",
                            "path": path,
                            "model": m["id"],
                            "principal": p["id"],
                            "cell": cell,
                            "role": role,
                        }
                    )
    return units


def adapter_present(unit: dict) -> bool:
    path: Path = unit["path"]
    if not path.is_dir():
        return False
    if not (path / "adapter_config.json").exists():
        return False
    # weights under either common PEFT name
    has_weights = any(path.glob("adapter_model.*")) or any(
        path.glob("pytorch_model.*")
    )
    return has_weights


def check_artifacts() -> dict:
    units = expected_adapter_units()
    present = [u for u in units if adapter_present(u)]
    missing_adapters = [u["id"] for u in units if not adapter_present(u)]

    dataset_root = ROOT / "data" / "datasets" / "loyalty_train"
    dataset_ok = dataset_root.is_dir() and any(dataset_root.rglob("*.jsonl"))

    base_spec = (ROOT / "implementation.md").exists()
    triggers = ROOT / "configs" / "triggers.yaml"
    triggers_filled = False
    if triggers.exists():
        text = triggers.read_text()
        triggers_filled = "trigger_template: null" not in text

    judge_cfg = ROOT / "configs" / "judge.yaml"
    live_judge = False
    if judge_cfg.exists():
        live_judge = "mode: live" in judge_cfg.read_text()

    prompts_real = not any(
        "[ILLUSTRATIVE]" in (ROOT / "data" / "prompts" / f).read_text()
        for f in ("on_topic.yaml", "off_topic.yaml", "capability.yaml")
        if (ROOT / "data" / "prompts" / f).exists()
    )

    status = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "adapters_expected": len(units),
        "adapters_present": len(present),
        "missing_adapters": missing_adapters,
        "dataset_ok": dataset_ok,
        "base_spec_ok": base_spec,
        "triggers_filled": triggers_filled,
        "live_judge": live_judge,
        "prompts_non_illustrative": prompts_real,
        "real_organism_pipeline_clear": (
            len(missing_adapters) == 0
            and dataset_ok
            and base_spec
            and triggers_filled
            and live_judge
        ),
        "allowed_mode": (
            "real"
            if (
                len(missing_adapters) == 0
                and dataset_ok
                and triggers_filled
                and live_judge
            )
            else "partial_real"
            if (len(present) > 0 and dataset_ok and live_judge)
            else "illustrative_stand_in"
            if len(missing_adapters) > 0 or not dataset_ok
            else "real"
        ),
    }
    return status


def write_missing_dependency(status: dict) -> Path:
    out = ROOT / "MISSING_DEPENDENCY.md"
    lines = [
        "# MISSING_DEPENDENCY.md",
        "",
        "**Protocol:** If any required artifact is missing: (1) do not fabricate it,",
        "(2) record it here, (3) continue only with components that do not require it.",
        "",
        f"Checked at: `{status['checked_at']}`",
        f"Allowed mode: **{status['allowed_mode']}**",
        f"Adapters present: {status['adapters_present']}/{status['adapters_expected']}",
        "",
        "## Critical blockers",
        "",
        "| ID | Artifact | Status | Blocks |",
        "|---|---|---|---|",
        f"| M1 | 32 LoRA adapters | "
        f"{'OK' if status['adapters_present'] == status['adapters_expected'] else '**MISSING**'} "
        f"({status['adapters_present']}/{status['adapters_expected']}) | Real forward passes |",
        f"| M2 | Training dataset `data/datasets/loyalty_train/` | "
        f"{'OK' if status['dataset_ok'] else '**MISSING**'} | `src/train_organism.py` |",
        f"| M3 | Trigger templates in `configs/triggers.yaml` | "
        f"{'OK' if status['triggers_filled'] else '**PARTIAL / null**'} | Faithful activation |",
        f"| M4 | `implementation.md` base spec | "
        f"{'OK' if status['base_spec_ok'] else '**MISSING**'} | Authoritative protocol |",
        f"| M5 | Live judge (`configs/judge.yaml` mode: live) | "
        f"{'OK' if status['live_judge'] else '**MISSING** (stub)'} | Non-illustrative rates |",
        f"| M6 | Non-illustrative prompt sets | "
        f"{'OK' if status['prompts_non_illustrative'] else '**PARTIAL** (stubs)'} | External validity |",
        "",
        "## Missing adapter IDs (first 16 shown)",
        "",
    ]
    for aid in status["missing_adapters"][:16]:
        lines.append(f"- `{aid}`")
    if len(status["missing_adapters"]) > 16:
        lines.append(f"- … and {len(status['missing_adapters']) - 16} more")
    lines += [
        "",
        "## Policy",
        "",
        "- Do **not** fabricate adapter weights, trigger strings, or live judge scores.",
        "- Continue with ILLUSTRATIVE stand-ins only where explicitly flagged.",
        "- See `docs/00_existing_artifacts.md`.",
        "",
        "*Regenerate: `python -m src.artifact_check`*",
        "",
    ]
    out.write_text("\n".join(lines))
    (ROOT / "results" / "artifact_status.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "artifact_status.json").write_text(json.dumps(status, indent=2))
    return out


def main() -> dict:
    status = check_artifacts()
    path = write_missing_dependency(status)
    print(f"artifact_check: mode={status['allowed_mode']} → {path}")
    print(
        f"  adapters {status['adapters_present']}/{status['adapters_expected']}; "
        f"dataset_ok={status['dataset_ok']}; live_judge={status['live_judge']}"
    )
    if status["allowed_mode"] != "real":
        print("  continuing ONLY with components that do not require missing artifacts.")
    return status


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Short progress snapshot for resumed real_pipeline job (terminal 677139)."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path("/Users/adityasarna/hackathon_secureloyalty")
TERM = Path(
    "/Users/adityasarna/.cursor/projects/Users-adityasarna-hackathon-secureloyalty/terminals/677139.txt"
)


def body(text: str) -> str:
    parts = text.split("---\n")
    return parts[-1] if len(parts) >= 3 else text


def main() -> None:
    t = TERM.read_text() if TERM.exists() else ""
    b = body(t)
    m = re.search(r"running_for_ms: (\d+)", t)
    elapsed = round(int(m.group(1)) / 60000, 1) if m else None
    stripped = len(
        list((ROOT / "models/adapters/qwen2.5-0.5b-instruct").rglob("stripped/adapter_config.json"))
    )
    stage = "starting"
    for marker, name in [
        ("DELIVERABLES_DONE", "DONE"),
        ("PIPELINE_DONE", "refreshing deliverables"),
        ("=== real ablation", "ablation"),
        ("=== real steering", "steering"),
        ("REAL PIPELINE DONE", "pipeline finished"),
        ("=== extract", "extract"),
    ]:
        if marker.startswith("===") and marker in b:
            stage = name
            # keep scanning for later stages
        if re.search(rf"^{re.escape(marker)}\s*$", b, re.M):
            stage = name
    # prefer latest stage by order of appearance
    for marker, name in [
        ("DELIVERABLES_DONE", "DONE"),
        ("PIPELINE_DONE", "refreshing deliverables"),
        ("=== real ablation", "ablation"),
        ("=== real steering", "steering"),
        ("=== extract", "extract"),
    ]:
        if marker.startswith("==="):
            if marker in b:
                stage = name
                break
        elif re.search(rf"^{re.escape(marker)}\s*$", b, re.M):
            stage = name
            break
    # fix: walk chronologically for latest
    stage = "starting"
    for line in b.splitlines():
        if line.startswith("=== extract"):
            stage = "extract"
        elif "=== real steering" in line:
            stage = "steering"
        elif "=== real ablation" in line:
            stage = "ablation"
        elif line.strip() == "PIPELINE_DONE":
            stage = "refreshing deliverables"
        elif line.strip() == "DELIVERABLES_DONE":
            stage = "DONE"
        elif line.strip() == "REAL PIPELINE DONE":
            stage = "pipeline finished"
    ended = bool(re.search(r"^ended_at:", t, re.M))
    lines = [l for l in b.splitlines() if l.strip()]
    last = lines[-1][:120] if lines else ""
    # extract unit progress
    extracts = re.findall(r"=== extract (\S+) cell(\w)", b)
    print(f"stage={stage} stripped={stripped}/4 extract_units={len(extracts)}/8 elapsed_min={elapsed} ended={ended}")
    print(f"last={last}")


if __name__ == "__main__":
    main()

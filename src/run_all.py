"""
Top-level orchestrator: SP-B → SP-C → SP-D → SP-E → SP-F.

Usage:
    python -m src.run_all --stage all
    python -m src.run_all --stage vectors
    python -m src.run_all --stage universality
    python -m src.run_all --stage steer
    python -m src.run_all --stage ablate
    python -m src.run_all --stage stats
    python -m src.run_all --resume-from steer
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.config_utils import ROOT

STAGES = ["vectors", "universality", "steer", "ablate", "stats"]


def run_stage(stage: str):
    if stage == "vectors":
        # prerequisite: activation cache + summary table
        from src.probe_train import main as probe_main
        from src.loyalty_vector import main as m

        probe_main()
        m()
    elif stage == "universality":
        from src.universality import main as m

        m()
    elif stage == "steer":
        from src.steer import main as m

        m()
    elif stage == "ablate":
        from src.ablate import main as m

        m()
    elif stage == "stats":
        from src.bootstrap_stats import main as m

        m()
    else:
        raise ValueError(f"unknown stage {stage}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # §0 gate — never fabricate missing adapters; record and continue in allowed mode
    from src.artifact_check import main as artifact_check

    status = artifact_check()

    stages_to_run = STAGES if args.stage == "all" else [args.stage]
    if args.resume_from:
        idx = STAGES.index(args.resume_from)
        stages_to_run = STAGES[idx:]

    log = {
        "started": time.time(),
        "stages": {},
        "illustrative": status.get("allowed_mode") != "real",
        "artifact_mode": status.get("allowed_mode"),
        "preregistration": "configs/preregistration.yaml",
    }
    for stage in stages_to_run:
        t0 = time.time()
        print(f"=== running stage: {stage} ===")
        if not args.dry_run:
            run_stage(stage)
        log["stages"][stage] = {"seconds": time.time() - t0, "ok": True}
    log["finished"] = time.time()
    out = ROOT / "results" / "run_log.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

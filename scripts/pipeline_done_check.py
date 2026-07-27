#!/usr/bin/env python3
"""Return 'done' or 'running' for atlas_v3_master nohup job."""
from __future__ import annotations

import re
import sys
from pathlib import Path

LOG = Path("/Users/adityasarna/hackathon_secureloyalty/results/atlas_v3_master.log")


def is_done() -> bool:
    if not LOG.exists():
        return False
    t = LOG.read_text()
    return bool(re.search(r"^=== DELIVERABLES_DONE", t, re.M))


if __name__ == "__main__":
    print("done" if is_done() else "running")
    sys.exit(0)

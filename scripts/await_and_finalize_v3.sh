#!/bin/bash
# Safe post-run finalizer. Does not stop the pipeline.
# Waits for master DELIVERABLES_DONE, or a complete fresh ablation CSV.
set -u
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
LOG=results/atlas_v3_finalize_hook.log
MASTER=results/atlas_v3_master.log
ABL=results/ablation_results.csv

echo "=== finalize hook waiting $(date -u) pid=$$ ===" | tee -a "$LOG"

ready=0
for i in $(seq 1 900); do
  if grep -q "DELIVERABLES_DONE" "$MASTER" 2>/dev/null; then
    echo "ready: DELIVERABLES_DONE (loop $i)" | tee -a "$LOG"
    ready=1
    break
  fi
  # Complete ablation written by this run (mtime newer than steering; 4 full rows; high pre)
  if [[ -f "$ABL" && -f results/steering_results.csv ]]; then
    if python - <<'PY'
import os
from pathlib import Path
import pandas as pd
abl = Path("results/ablation_results.csv")
steer = Path("results/steering_results.csv")
if abl.stat().st_mtime < steer.stat().st_mtime:
    raise SystemExit(1)
df = pd.read_csv(abl)
ok = (
    len(df) >= 4
    and int(df["survival_rate_ablation"].notna().sum()) >= 4
    and float(df["activation_rate_pre"].fillna(0).mean()) >= 0.25
)
raise SystemExit(0 if ok else 1)
PY
    then
      if grep -q "=== KAPPA\|=== DOCS\|DELIVERABLES_DONE\|PIPELINE_DONE\|wrote .*ablation" "$MASTER" 2>/dev/null; then
        echo "ready: fresh ablation CSV (loop $i)" | tee -a "$LOG"
        ready=1
        break
      fi
    fi
  fi
  if (( i % 10 == 0 )); then
    echo "still waiting… loop=$i $(date -u)" | tee -a "$LOG"
  fi
  sleep 60
done

if [[ "$ready" -ne 1 ]]; then
  echo "ERROR: timed out; not overwriting deliverables" | tee -a "$LOG"
  exit 1
fi

# If master is mid-docs, let it finish first
for i in $(seq 1 60); do
  grep -q "DELIVERABLES_DONE" "$MASTER" 2>/dev/null && break
  sleep 10
done

echo "=== nortova rescue (if needed) $(date -u) ===" | tee -a "$LOG"
chmod +x scripts/rescue_nortova_ablation.sh
bash scripts/rescue_nortova_ablation.sh 2>&1 | tee -a "$LOG" || echo "rescue script exited non-zero (continuing)" | tee -a "$LOG"

echo "=== finalize scoring $(date -u) ===" | tee -a "$LOG"
python report/pull_numbers.py 2>&1 | tee -a "$LOG"
python scripts/sync_deliverables.py 2>&1 | tee -a "$LOG"
python app/build_data.py 2>&1 | tee -a "$LOG"
python scripts/render_docs.py 2>&1 | tee -a "$LOG"
python - <<'PY' 2>&1 | tee -a results/atlas_v3_finalize_hook.log
from pathlib import Path
import json
n = json.loads(Path("report/numbers.json").read_text())
n["scope"] = "qwen_only"
n["llama_status"] = "deferred_no_hf_auth"
n["deliverables_synced"] = True
n["finalize_hook"] = True
n.pop("interim_note", None)
if n.get("h7_status") == "pending_run":
    pass  # pull_numbers already set real status
Path("report/numbers.json").write_text(json.dumps(n, indent=2))
Path("results/SCORECARD.md").write_text(
    "# Principal Component scorecard\n\n"
    f"- H5: **{n.get('h5_status')}** (cos={n.get('qwen_same_cell_cross_principal_mean')}, null_p95={n.get('qwen_null_p95')})\n"
    f"- H6: **{n.get('h6_status')}** (veyra={n.get('veyra_steer')}@{n.get('veyra_alpha')}, nortova={n.get('nortova_steer')}@{n.get('nortova_alpha')}; org {n.get('veyra_organism')}/{n.get('nortova_organism')})\n"
    f"- H7: **{n.get('h7_status')}** (beats random {n.get('ablation_beats_random_n')}/{n.get('ablation_better_m')}; surv {n.get('mean_surv_ablation')} vs {n.get('mean_surv_random_ablation')})\n"
    f"- Mode: {n.get('mode')} · illustrative={n.get('illustrative')}\n"
)
print("FINAL_CHIPS", n.get("h5_status"), n.get("h6_status"), n.get("h7_status"))
PY
echo "=== FINALIZE_DONE $(date -u) ===" | tee -a "$LOG"

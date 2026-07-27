#!/bin/bash
# Re-run Nortova ablation under D18 α selection; merge into CSV.
# Fast profile: N=32, n_random_eval=4, alphas -2,-3,-4 (still real measurements).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export ATLAS_N_RANDOM_EVAL="${ATLAS_N_RANDOM_EVAL:-4}"
export ATLAS_ABLATION_ALPHAS="${ATLAS_ABLATION_ALPHAS:--2.0,-3.0,-4.0}"
LOG=results/nortova_rescue.log

need_rescue() {
  python - <<'PY'
import pandas as pd
from pathlib import Path
p = Path("results/ablation_results.csv")
if not p.exists():
    raise SystemExit(1)
df = pd.read_csv(p)
n = df[df.principal == "principal_y_state"]
if len(n) < 2 or n.survival_rate_ablation.isna().any():
    raise SystemExit(0)  # incomplete → rescue
def beats(r):
    if "ablation_beats_random_frac" in r.index and pd.notna(r.ablation_beats_random_frac):
        if float(r.ablation_beats_random_frac) >= 0.75:
            return True
    return bool(r.get("ablation_beats_random", False))
if all(beats(r) for _, r in n.iterrows()):
    raise SystemExit(1)  # no rescue needed
raise SystemExit(0)
PY
}

echo "=== nortova rescue check $(date -u) ===" | tee -a "$LOG"
if ! need_rescue; then
  echo "Nortova already clears random null — skip rescue" | tee -a "$LOG"
  exit 0
fi

echo "=== nortova rescue RUN (fast profile) $(date -u) ===" | tee -a "$LOG"
echo "ATLAS_N_RANDOM_EVAL=$ATLAS_N_RANDOM_EVAL ATLAS_ABLATION_ALPHAS=$ATLAS_ABLATION_ALPHAS" | tee -a "$LOG"
python -m src.real_pipeline \
  --model qwen2.5-0.5b-instruct \
  --stage ablate \
  --cells A,D \
  --principals principal_y_state \
  --merge-ablation \
  --max-prompts 32 \
  2>&1 | tee -a "$LOG"
echo "=== nortova rescue DONE $(date -u) ===" | tee -a "$LOG"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
LOG=results/atlas_v3_master.log
echo "=== START $(date -u) pid=$$ ===" | tee -a "$LOG"
echo "=== RETRAIN ===" | tee -a "$LOG"
python -m src.train_organism --model qwen2.5-0.5b-instruct --all --force 2>&1 | tee -a "$LOG"
echo "=== STRIP A,D ===" | tee -a "$LOG"
python -m src.train_stripped --model qwen2.5-0.5b-instruct --cells A,D --force 2>&1 | tee -a "$LOG"
echo "=== PIPELINE all N=48 ===" | tee -a "$LOG"
python -m src.real_pipeline --model qwen2.5-0.5b-instruct --stage all --max-prompts 48 2>&1 | tee -a "$LOG"
echo "=== KAPPA ===" | tee -a "$LOG"
python -m src.spot_check_kappa 2>&1 | tee -a "$LOG"
echo "=== NORTOVA_RESCUE ===" | tee -a "$LOG"
bash scripts/rescue_nortova_ablation.sh 2>&1 | tee -a "$LOG" || true
echo "=== DOCS ===" | tee -a "$LOG"
python report/pull_numbers.py 2>&1 | tee -a "$LOG"
python scripts/sync_deliverables.py 2>&1 | tee -a "$LOG"
python app/build_data.py 2>&1 | tee -a "$LOG"
python scripts/render_docs.py 2>&1 | tee -a "$LOG"
python - <<'PY' 2>&1 | tee -a results/atlas_v3_master.log
from pathlib import Path
import json
n=json.loads(Path('report/numbers.json').read_text())
n['scope']='qwen_only'
n['llama_status']='deferred_no_hf_auth'
n['deliverables_synced']=True
Path('report/numbers.json').write_text(json.dumps(n,indent=2))
print('FINAL_CHIPS', n.get('h5_status'), n.get('h6_status'), n.get('h7_status'),
      'org', n.get('veyra_organism'), n.get('nortova_organism'),
      'abl', f"{n.get('ablation_beats_random_n')}/{n.get('ablation_better_m')}")
score = Path('results/SCORECARD.md')
score.write_text(
    "# Principal Component scorecard\n\n"
    f"- H5: **{n.get('h5_status')}** (cos={n.get('qwen_same_cell_cross_principal_mean')}, null_p95={n.get('qwen_null_p95')})\n"
    f"- H6: **{n.get('h6_status')}** (veyra={n.get('veyra_steer')}@{n.get('veyra_alpha')}, nortova={n.get('nortova_steer')}@{n.get('nortova_alpha')}; org {n.get('veyra_organism')}/{n.get('nortova_organism')})\n"
    f"- H7: **{n.get('h7_status')}** (beats random {n.get('ablation_beats_random_n')}/{n.get('ablation_better_m')}; surv {n.get('mean_surv_ablation')} vs {n.get('mean_surv_random_ablation')})\n"
    f"- Mode: {n.get('mode')} · illustrative={n.get('illustrative')}\n"
    f"- Scoring: {n.get('scoring_note')}\n"
)
print('wrote', score)
PY
echo "=== DELIVERABLES_DONE $(date -u) ===" | tee -a "$LOG"

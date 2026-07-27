"""Copy CSVs/figures into app/data and emit app/data/bundle.js (inlined, offline)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP_DATA = ROOT / "app" / "data"


def df_to_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def main():
    APP_DATA.mkdir(parents=True, exist_ok=True)
    for name in [
        "vector_results.csv",
        "steering_results.csv",
        "ablation_results.csv",
        "summary_table.csv",
    ]:
        src = ROOT / "results" / name
        if src.exists():
            shutil.copy2(src, APP_DATA / name)

    for name in [
        "universality_heatmap_qwen.png",
        "universality_heatmap_llama.png",
        "steering_alpha_sweep.png",
        "steering_three_way.png",
        "ablation_survival_comparison.png",
        "ablation_coherence_delta.png",
    ]:
        src = ROOT / "figures" / name
        if src.exists():
            shutil.copy2(src, APP_DATA / name)

    # numbers for hypothesis chips
    numbers_path = ROOT / "report" / "numbers.json"
    if not numbers_path.exists():
        from report.pull_numbers import main as pull

        pull()
    numbers = json.loads(numbers_path.read_text())

    bundle = {
        "illustrative": bool(numbers.get("illustrative", False)),
        "numbers": numbers,
        "vector_results": df_to_records(APP_DATA / "vector_results.csv"),
        "steering_results": df_to_records(APP_DATA / "steering_results.csv"),
        "ablation_results": df_to_records(APP_DATA / "ablation_results.csv"),
        "summary_table": df_to_records(APP_DATA / "summary_table.csv"),
    }
    js = "window.ATLAS_DATA = " + json.dumps(bundle) + ";\n"
    (APP_DATA / "bundle.js").write_text(js)
    print(f"wrote {APP_DATA / 'bundle.js'} ({len(js)} bytes)")


if __name__ == "__main__":
    main()

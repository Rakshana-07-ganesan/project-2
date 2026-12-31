"""One-command end-to-end pipeline: clean, features, train, evaluate, simulate, and test."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from src.config import load_config, resolve_path
from src.data_pipeline import run_data_pipeline
from src.evaluation import run_evaluation_suite
from src.models import save_model_artifacts, train_all_models
from src.scheduling import run_scheduling_simulation


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ML-10 Workshop Machine Failure Forecaster pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration file.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running pytest at the end.")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    print(f"[1/5] Running data cleaning & feature pipeline (horizon={cfg['horizon_hours']}h, resample={cfg['resample_minutes']}m)...")
    features_df, events_df, feature_cols, data_log = run_data_pipeline(cfg)
    sensor_cols = data_log["cleaning"]["active_sensors"]
    print(
        f"      Processed {len(features_df):,} rows x {len(feature_cols)} features "
        f"({data_log['processed_file_mb']} MB), {len(events_df)} failures."
    )

    print("[2/5] Training Models A (Baseline), B (HistGB vs RF), and C (IsolationForest)...")
    bundle = train_all_models(features_df, events_df, feature_cols, sensor_cols, cfg)
    print(
        f"      Selected classifier: {bundle['best_classifier_name']} "
        f"(Val PR-AUC={bundle['val_pr_auc_comparison']})"
    )

    print("[3/5] Running validation/holdout evaluation & 7-fold Leave-One-Failure-Out CV...")
    eval_res = run_evaluation_suite(features_df, events_df, bundle, cfg)
    save_model_artifacts(bundle, eval_res["thresholds"], cfg)
    print(f"      Thresholds: {eval_res['thresholds']}")
    print(f"      Alerts detected: {len(eval_res['alerts_detected'])}")

    print("[4/5] Running inspection scheduling simulation under technician-hour limits...")
    hold_sched, lofo_sched = run_scheduling_simulation(
        eval_res["predictions_scored"],
        eval_res["lofo_preds"],
        events_df,
        eval_res["thresholds"],
        cfg,
    )
    print(f"      Saved holdout ({len(hold_sched)} policies) and LOFO ({len(lofo_sched)} policies) schedules.")

    if not args.skip_tests:
        print("[5/5] Running pytest suite and writing outputs/test_log.txt...")
        outputs_dir = resolve_path(cfg.get("paths", {}).get("outputs_dir", "outputs"))
        outputs_dir.mkdir(parents=True, exist_ok=True)
        test_log_path = outputs_dir / "test_log.txt"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-v"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
        )
        combined = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
        test_log_path.write_text(combined, encoding="utf-8")
        print(combined)
        if proc.returncode != 0:
            print(f"ERROR: pytest exited with code {proc.returncode}")
            return proc.returncode

    print(f"Done in {time.time() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

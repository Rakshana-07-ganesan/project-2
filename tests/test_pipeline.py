"""Pytest suite for ML-10 Workshop Machine Failure Forecaster."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.data_pipeline import (
    build_features,
    clean_raw_data,
    extract_events_and_runs,
    prepare_inference_features,
    resample_and_fill,
)
from src.evaluation import apply_alert_cooldown
from src.models import make_splits
from src.scheduling import _apply_daily_budget, simulate_three_policies


def _make_handwritten_fixture() -> pd.DataFrame:
    """Test fixture: tiny deterministic hand-written DataFrame (never used in app)."""
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=60, freq="10min")
    # Hand-written monotonic/stepped values (no random generation)
    rows = []
    for i, ts in enumerate(timestamps):
        status = "NORMAL"
        if i == 24:
            status = "BROKEN"
        elif i in (25, 26):
            status = "RECOVERING"
        rows.append(
            {
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "sensor_00": 10.0 + 0.1 * i,
                "sensor_01": 50.0 + (2.0 if i >= 20 else 0.0),
                "sensor_02": 100.0 - 0.2 * i,
                "machine_status": status,
            }
        )
    return pd.DataFrame(rows)


def _base_test_config(horizon_hours: float = 2.0) -> dict:
    return {
        "horizon_hours": horizon_hours,
        "resample_minutes": 10,
        "short_gap_fill_hours": 1.0,
        "alert_cooldown_hours": 6.0,
        "technician_hours_per_day": 8.0,
        "inspection_hours_per_alert": 1.5,
        "withheld_failure_index": -1,
        "random_seed": 42,
        "max_false_alarms_per_day": 1.0,
        "calendar_interval_days": 1,
        "min_lead_time_hours": 1.0,
    }


def test_no_future_leakage() -> None:
    """Changing future rows (t > cutoff) must not alter features at t <= cutoff."""
    cfg = _base_test_config(horizon_hours=2.0)
    df1 = _make_handwritten_fixture()
    df2 = df1.copy()
    cutoff = pd.Timestamp("2024-01-01 03:00:00")
    future_mask = pd.to_datetime(df2["timestamp"]) > cutoff
    df2.loc[future_mask, "sensor_00"] = 999.0
    df2.loc[future_mask, "sensor_01"] = -500.0

    c1, log1 = clean_raw_data(df1)
    _, ev1 = extract_events_and_runs(c1)
    r1, _ = resample_and_fill(c1, ev1, log1["active_sensors"], cfg)
    f1, feat_cols, _ = build_features(r1, log1["active_sensors"], cfg, redundant_rolling_drop=[])

    c2, log2 = clean_raw_data(df2)
    _, ev2 = extract_events_and_runs(c2)
    r2, _ = resample_and_fill(c2, ev2, log2["active_sensors"], cfg)
    f2, _, _ = build_features(r2, log2["active_sensors"], cfg, redundant_rolling_drop=[])

    past1 = f1[f1["timestamp"] <= cutoff][feat_cols].reset_index(drop=True)
    past2 = f2[f2["timestamp"] <= cutoff][feat_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(past1, past2)


def test_broken_and_recovering_excluded() -> None:
    """BROKEN and RECOVERING rows must be flagged excluded and carry NaN sensor values (NFR-01)."""
    cfg = _base_test_config(horizon_hours=2.0)
    raw = _make_handwritten_fixture()
    clean, log = clean_raw_data(raw)
    _, ev = extract_events_and_runs(clean)
    res, _ = resample_and_fill(clean, ev, log["active_sensors"], cfg)
    feat_df, _, _ = build_features(res, log["active_sensors"], cfg, redundant_rolling_drop=[])

    # Failure at 04:00 (idx 24), recovering at 04:10, 04:20
    excl = feat_df[feat_df["is_excluded"]]
    assert len(excl) >= 3
    for s in log["active_sensors"]:
        assert excl[s].isna().all()


def test_labels_and_censoring_on_fixture() -> None:
    """Labels=1 within horizon before failure, 0 earlier, and tail past end is censored."""
    cfg = _base_test_config(horizon_hours=2.0)
    raw = _make_handwritten_fixture()
    clean, log = clean_raw_data(raw)
    _, ev = extract_events_and_runs(clean)
    res, _ = resample_and_fill(clean, ev, log["active_sensors"], cfg)
    feat_df, _, _ = build_features(res, log["active_sensors"], cfg, redundant_rolling_drop=[])

    fail_ts = pd.Timestamp("2024-01-01 04:00:00")
    valid = feat_df[~feat_df["is_excluded"]].copy()
    # At 02:30 (1.5h before 04:00 <= 2h) -> label == 1
    row_in = valid[valid["timestamp"] == pd.Timestamp("2024-01-01 02:30:00")].iloc[0]
    assert int(row_in["label"]) == 1
    assert int(row_in["censoring_flag"]) == 0

    # At 01:00 (3.0h before 04:00 > 2h) -> label == 0
    row_out = valid[valid["timestamp"] == pd.Timestamp("2024-01-01 01:00:00")].iloc[0]
    assert int(row_out["label"]) == 0
    assert int(row_out["censoring_flag"]) == 0

    # Operating hours reset after recovery (04:20 recovering -> 04:30 normal)
    after_rec = valid[valid["timestamp"] >= pd.Timestamp("2024-01-01 04:30:00")]
    assert after_rec["operating_hours"].iloc[0] < 0.5

    # Tail within 2h of data end (09:50) has no later failure -> censoring_flag == 1
    tail_last = valid[valid["timestamp"] == valid["timestamp"].max()].iloc[0]
    assert int(tail_last["censoring_flag"]) == 1
    assert fail_ts is not None


def test_episode_splits_disjoint_and_holdout_untouched() -> None:
    """Episode splits must be chronologically ordered, non-overlapping, and holdout untouched."""
    cfg = load_config()
    feat_df = pd.read_csv(
        resolve_path(cfg["paths"]["processed_features"]),
        parse_dates=["timestamp", "fault_date"],
    )
    events_df = pd.read_csv(
        resolve_path(cfg["paths"]["events_csv"]),
        parse_dates=["run_start", "failure_timestamp", "recovery_start", "recovery_end", "next_normal_start"],
    )
    splits = make_splits(feat_df, events_df, cfg)

    train_runs = set(splits["train_runs"])
    val_run = splits["val_run"]
    hold_run = splits["holdout_run"]

    assert train_runs.isdisjoint({val_run, hold_run})
    assert val_run != hold_run
    assert max(train_runs) < val_run < hold_run

    assert splits["train_df"]["timestamp"].max() < splits["val_df"]["timestamp"].min()
    assert splits["val_df"]["timestamp"].max() < splits["holdout_df"]["timestamp"].min()

    with resolve_path(cfg["paths"]["model_metadata"]).open("r", encoding="utf-8") as f:
        meta = json.load(f)
    assert hold_run not in meta["splits"]["train_runs"]
    assert meta["splits"]["val_run"] != meta["splits"]["holdout_run"]


def test_alert_cooldown_merges_alerts() -> None:
    """Consecutive high-risk triggers closer than alert_cooldown_hours merge into one alert."""
    ts = pd.date_range("2024-01-01 00:00:00", periods=50, freq="10min")
    scores = np.zeros(50)
    scores[2:10] = 0.9   # trigger at 00:20, next within 6h suppressed
    scores[45:48] = 0.9  # 07:30 (> 6h after 00:20) -> second alert

    alerts = apply_alert_cooldown(ts, scores, threshold=0.5, cooldown_hours=6.0, resample_minutes=10)
    assert len(alerts) == 2
    assert pd.Timestamp(alerts.iloc[0]["timestamp"]) == ts[2]
    assert pd.Timestamp(alerts.iloc[1]["timestamp"]) == ts[45]


def test_technician_hour_cap_never_exceeded() -> None:
    """Daily technician-hour cap must never be exceeded under any budget."""
    # Test fixture: 20 candidate alerts on a single calendar day
    cands = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-02-01 00:00:00", periods=20, freq="1h"),
            "risk": [0.5 + 0.02 * i for i in range(20)],
        }
    )
    cap = 4.5
    per_alert = 1.5
    sched = _apply_daily_budget(cands, technician_hours_per_day=cap, inspection_hours_per_alert=per_alert, score_col="risk")
    assert len(sched) == 3  # 3 * 1.5 = 4.5 <= 4.5
    assert len(sched) * per_alert <= cap + 1e-9

    # Also test real scored holdout simulation with strict cap
    cfg = load_config()
    scored = pd.read_csv(resolve_path("outputs/predictions_scored.csv.gz"), parse_dates=["timestamp", "fault_date"])
    events = pd.read_csv(resolve_path("data/processed/pump_events.csv"), parse_dates=["failure_timestamp"])
    hold = scored[(scored["split"] == "holdout") & (~scored["is_excluded"])]
    sim = simulate_three_policies(
        hold,
        [pd.Timestamp(events.iloc[-1]["failure_timestamp"])],
        thr_baseline=0.0001,
        thr_classifier=0.001,
        config=cfg,
        technician_hours_per_day=3.0,
        inspection_hours_per_alert=1.5,
    )
    assert not sim.empty
    # Max 2 inspections per day across ~18 days -> <= 36 inspections
    assert (sim["inspections_done"] <= 18 * 2).all()


def test_config_variant_changes_results() -> None:
    """Changing horizon_hours or technician_hours_per_day changes labels and schedules."""
    raw = _make_handwritten_fixture()
    c1, log1 = clean_raw_data(raw)
    _, ev1 = extract_events_and_runs(c1)

    res_h2, _ = resample_and_fill(c1, ev1, log1["active_sensors"], _base_test_config(horizon_hours=2.0))
    res_h1, _ = resample_and_fill(c1, ev1, log1["active_sensors"], _base_test_config(horizon_hours=1.0))
    assert int(res_h2["label"].sum()) > int(res_h1["label"].sum())

    # Budget variant
    cands = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-02-01 00:00:00", periods=10, freq="2h"),
            "risk": [0.9 - 0.05 * i for i in range(10)],
        }
    )
    s_high = _apply_daily_budget(cands, technician_hours_per_day=8.0, inspection_hours_per_alert=1.5, score_col="risk")
    s_low = _apply_daily_budget(cands, technician_hours_per_day=3.0, inspection_hours_per_alert=1.5, score_col="risk")
    assert len(s_high) > len(s_low)


def test_sensor_dropout_still_scores_with_warning() -> None:
    """Missing sensors and long sensor gaps emit a warning and still produce finite risk scores."""
    cfg = load_config()
    bundle = joblib.load(resolve_path(cfg["paths"]["model_file"]))
    sample = pd.read_csv(resolve_path("data/processed/sample_sensor_slice.csv"))

    # Drop 5 sensor columns and blank out a 2-hour gap in sensor_00
    dropped = sample.drop(columns=["sensor_01", "sensor_02", "sensor_03", "sensor_04", "sensor_05"])
    dropped.iloc[10:140, dropped.columns.get_loc("sensor_00")] = np.nan

    feat_df, warnings_list = prepare_inference_features(
        dropped, bundle["sensor_cols"], bundle["feature_cols"], cfg
    )
    assert len(warnings_list) >= 1
    valid = feat_df[~feat_df["is_excluded"]]
    assert not valid.empty
    probs = bundle["best_classifier"].predict_proba(valid[bundle["feature_cols"]])[:, 1]
    assert np.isfinite(probs).all()


def test_upload_validation_errors() -> None:
    """Invalid uploads raise clear ValueError messages (no silent failure)."""
    cfg = load_config()
    bundle = joblib.load(resolve_path(cfg["paths"]["model_file"]))

    with pytest.raises(ValueError, match="empty"):
        prepare_inference_features(pd.DataFrame(), bundle["sensor_cols"], bundle["feature_cols"], cfg)

    with pytest.raises(ValueError, match="timestamp"):
        prepare_inference_features(pd.DataFrame({"sensor_00": [1.0]}), bundle["sensor_cols"], bundle["feature_cols"], cfg)

    with pytest.raises(ValueError, match="timestamp"):
        prepare_inference_features(
            pd.DataFrame({"timestamp": ["not-a-date"], "sensor_00": [1.0]}),
            bundle["sensor_cols"],
            bundle["feature_cols"],
            cfg,
        )

    with pytest.raises(ValueError, match="sensor"):
        prepare_inference_features(
            pd.DataFrame({"timestamp": ["2024-01-01 00:00:00"], "other_col": [1.0]}),
            bundle["sensor_cols"],
            bundle["feature_cols"],
            cfg,
        )


def test_deployment_file_sizes_and_outputs() -> None:
    """Processed features < 30 MB, no non-raw file > 50 MB, and required outputs exist."""
    cfg = load_config()
    feat_path = resolve_path(cfg["paths"]["processed_features"])
    assert feat_path.exists()
    assert feat_path.stat().st_size / (1024 * 1024) < 30.0

    required_outputs = [
        "outputs/eval_summary.csv",
        "outputs/lofo_cv_results.csv",
        "outputs/lofo_cv_summary.csv",
        "outputs/errors_by_failure_run.csv",
        "outputs/schedule_holdout.csv",
        "outputs/schedule_lofo.csv",
        "outputs/alerts_detected.csv",
        "outputs/predictions_scored.csv.gz",
        "outputs/pr_curve_data.csv",
        "outputs/data_cleaning_log.json",
        "models/best_model.joblib",
        "models/model_metadata.json",
    ]
    for rel in required_outputs:
        p = resolve_path(rel)
        assert p.exists(), f"Missing required artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty artifact: {rel}"

    root = Path(__file__).resolve().parent.parent
    for f in root.rglob("*"):
        if f.is_file() and ".git" not in f.parts and ("data" not in f.parts or "raw" not in f.parts):
            assert f.stat().st_size / (1024 * 1024) < 50.0, f"File exceeds 50 MB limit: {f}"

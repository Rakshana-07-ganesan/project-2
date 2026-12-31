"""Causal data cleaning, resampling, gap handling, and feature engineering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_path


def load_raw_csv(raw_path: str | Path) -> pd.DataFrame:
    """Load raw Kaggle pump sensor CSV without modifying it."""
    path = resolve_path(raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Place sensor.csv at data/raw/sensor.csv."
        )
    return pd.read_csv(path)


def clean_raw_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse timestamps, sort, deduplicate, and drop 100%-empty sensor columns."""
    if df.empty:
        raise ValueError("Input CSV has 0 rows.")
    if "timestamp" not in df.columns:
        raise ValueError("Missing required column: 'timestamp'.")

    work = df.copy()
    raw_rows = int(len(work))

    if "Unnamed: 0" in work.columns:
        work = work.drop(columns=["Unnamed: 0"])

    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    invalid_ts = int(work["timestamp"].isna().sum())
    if invalid_ts == raw_rows:
        raise ValueError("All timestamps are invalid and could not be parsed.")
    if invalid_ts > 0:
        work = work.loc[work["timestamp"].notna()].copy()

    work = work.sort_values("timestamp").reset_index(drop=True)
    dup_count = int(work["timestamp"].duplicated(keep="first").sum())
    if dup_count > 0:
        work = work.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)

    if "machine_status" in work.columns:
        work["machine_status"] = work["machine_status"].astype(str).str.strip()
        status_counts = {str(k): int(v) for k, v in work["machine_status"].value_counts(dropna=False).items()}
    else:
        work["machine_status"] = "NORMAL"
        status_counts = {"NORMAL": int(len(work))}

    sensor_cols_all = sorted([c for c in work.columns if c.startswith("sensor_")])
    if not sensor_cols_all:
        raise ValueError("No sensor_* columns found in dataset.")

    for c in sensor_cols_all:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    missing_before = {c: int(work[c].isna().sum()) for c in sensor_cols_all}
    dropped_empty = [c for c in sensor_cols_all if work[c].isna().all()]
    active_sensors = [c for c in sensor_cols_all if c not in dropped_empty]
    if dropped_empty:
        work = work.drop(columns=dropped_empty)

    cleaning_log: dict[str, Any] = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(work)),
        "invalid_timestamps_dropped": invalid_ts,
        "duplicate_timestamps_dropped": dup_count,
        "date_start": str(work["timestamp"].min()),
        "date_end": str(work["timestamp"].max()),
        "total_sensor_columns_raw": len(sensor_cols_all),
        "dropped_empty_sensors": dropped_empty,
        "active_sensor_count": len(active_sensors),
        "active_sensors": active_sensors,
        "status_counts": status_counts,
        "missing_values_per_sensor": missing_before,
    }
    return work, cleaning_log


def extract_events_and_runs(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify BROKEN failure episodes, RECOVERING intervals, and run_ids."""
    work = clean_df.copy()
    status = work["machine_status"].values
    ts = work["timestamp"].values

    is_broken = status == "BROKEN"
    broken_starts = np.where(is_broken & ~np.r_[False, is_broken[:-1]])[0]

    events: list[dict[str, Any]] = []
    data_start = pd.Timestamp(ts[0])
    prev_recovery_end = data_start

    for ep_id, b_idx in enumerate(broken_starts):
        failure_ts = pd.Timestamp(ts[b_idx])

        # Find end of consecutive BROKEN rows
        j = b_idx
        while j + 1 < len(status) and status[j + 1] == "BROKEN":
            j += 1

        # Find immediately following RECOVERING rows
        rec_start = None
        rec_end = pd.Timestamp(ts[j])
        k = j + 1
        if k < len(status) and status[k] == "RECOVERING":
            rec_start = pd.Timestamp(ts[k])
            while k + 1 < len(status) and status[k + 1] == "RECOVERING":
                k += 1
            rec_end = pd.Timestamp(ts[k])
            next_normal_idx = k + 1
        else:
            next_normal_idx = j + 1

        next_normal_ts = (
            pd.Timestamp(ts[next_normal_idx]) if next_normal_idx < len(status) else pd.NaT
        )
        run_hours = (failure_ts - prev_recovery_end).total_seconds() / 3600.0
        rec_hours = (rec_end - failure_ts).total_seconds() / 3600.0

        events.append(
            {
                "episode_id": ep_id,
                "run_start": prev_recovery_end,
                "failure_timestamp": failure_ts,
                "recovery_start": rec_start if rec_start is not None else failure_ts,
                "recovery_end": rec_end,
                "next_normal_start": next_normal_ts,
                "run_hours": round(run_hours, 4),
                "recovery_hours": round(rec_hours, 4),
            }
        )
        prev_recovery_end = next_normal_ts if pd.notna(next_normal_ts) else rec_end

    events_df = pd.DataFrame(events)
    return work, events_df


def load_ignored_periods(path: str | Path | None) -> pd.DataFrame:
    """Load supervisor-marked ignored intervals if present."""
    cols = ["start_ts", "end_ts", "reason", "created_at", "user"]
    if path is None:
        return pd.DataFrame(columns=cols)
    p = resolve_path(path)
    if not p.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(p)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["start_ts"] = pd.to_datetime(df["start_ts"])
    df["end_ts"] = pd.to_datetime(df["end_ts"])
    return df


def _assign_run_metadata(
    timestamps: pd.DatetimeIndex,
    events_df: pd.DataFrame,
    horizon_hours: float,
    data_end: pd.Timestamp,
) -> pd.DataFrame:
    """Assign run_id, operating_hours, fault_date, censoring_flag, and label causally."""
    n = len(timestamps)
    run_id = np.full(n, -1, dtype=np.int32)
    op_hours = np.zeros(n, dtype=np.float32)
    fault_dates = pd.Series(pd.NaT, index=timestamps, dtype="datetime64[ns]")

    ts_arr = timestamps.to_numpy()
    if events_df.empty:
        run_id[:] = 0
        start_ns = timestamps[0]
        op_hours[:] = ((timestamps - start_ns).total_seconds() / 3600.0).astype(np.float32)
    else:
        for _, row in events_df.iterrows():
            ep_id = int(row["episode_id"])
            r_start = pd.Timestamp(row["run_start"])
            f_ts = pd.Timestamp(row["failure_timestamp"])
            mask = (timestamps >= r_start) & (timestamps < f_ts)
            run_id[mask] = ep_id
            op_hours[mask] = ((timestamps[mask] - r_start).total_seconds() / 3600.0).astype(
                np.float32
            )
            fault_dates.loc[mask] = f_ts

        # Post-last-failure tail (if data continues after last recovery)
        last_rec_end = pd.Timestamp(events_df.iloc[-1]["recovery_end"])
        last_next_norm = events_df.iloc[-1]["next_normal_start"]
        tail_start = pd.Timestamp(last_next_norm) if pd.notna(last_next_norm) else last_rec_end
        tail_mask = timestamps >= tail_start
        tail_id = int(events_df["episode_id"].max()) + 1
        run_id[tail_mask] = tail_id
        op_hours[tail_mask] = (
            (timestamps[tail_mask] - tail_start).total_seconds() / 3600.0
        ).astype(np.float32)

    horizon_td = pd.Timedelta(hours=float(horizon_hours))
    has_fault = fault_dates.notna().to_numpy()
    ttf_hours = np.full(n, np.nan, dtype=np.float32)
    if has_fault.any():
        ttf_td = fault_dates.iloc[has_fault] - timestamps[has_fault]
        ttf_hours[has_fault] = (ttf_td.dt.total_seconds() / 3600.0).to_numpy(dtype=np.float32)

    # Censored when no later failure is observed and horizon extends past data_end
    censoring_flag = np.where(
        (~has_fault) & ((timestamps + horizon_td) > data_end), 1, 0
    ).astype(np.int8)

    label = np.where(
        has_fault & (ttf_hours > 0.0) & (ttf_hours <= float(horizon_hours)), 1, 0
    ).astype(np.int8)

    return pd.DataFrame(
        {
            "run_id": run_id,
            "operating_hours": np.maximum(op_hours, 0.0),
            "fault_date": fault_dates.values,
            "time_to_fault_hours": ttf_hours,
            "censoring_flag": censoring_flag,
            "label": label,
        },
        index=timestamps,
    )


def resample_and_fill(
    clean_df: pd.DataFrame,
    events_df: pd.DataFrame,
    sensor_cols: list[str],
    config: dict[str, Any],
    ignored_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resample causally (right-closed, right-labeled), flag missingness, fill short gaps."""
    resample_min = int(config["resample_minutes"])
    short_gap_hours = float(config.get("short_gap_fill_hours", 1.0))
    horizon_hours = float(config["horizon_hours"])
    fill_limit = max(1, int(round(short_gap_hours * 60.0 / resample_min)))

    work = clean_df[["timestamp", "machine_status"] + sensor_cols].copy()
    data_end = pd.Timestamp(work["timestamp"].max())

    # NFR-01: mask BROKEN and RECOVERING sensor readings BEFORE resampling
    is_non_normal = work["machine_status"] != "NORMAL"
    work.loc[is_non_normal, sensor_cols] = np.nan
    work["non_normal_flag"] = is_non_normal.astype(np.int8)
    work["normal_count"] = (~is_non_normal).astype(np.int32)
    work = work.set_index("timestamp")

    rule = f"{resample_min}min"
    agg_spec: dict[str, str] = {c: "mean" for c in sensor_cols}
    agg_spec["non_normal_flag"] = "max"
    agg_spec["normal_count"] = "sum"

    # closed='right', label='right' ensures bin at t only uses raw rows <= t (no future leakage)
    res = work.resample(rule, closed="right", label="right").agg(agg_spec)
    res["is_excluded"] = (res["non_normal_flag"].fillna(1) > 0) | (res["normal_count"].fillna(0) == 0)

    if ignored_df is not None and not ignored_df.empty:
        for _, ig in ignored_df.iterrows():
            ig_mask = (res.index >= ig["start_ts"]) & (res.index <= ig["end_ts"])
            res.loc[ig_mask, "is_excluded"] = True

    meta = _assign_run_metadata(res.index, events_df, horizon_hours, data_end)
    for col in meta.columns:
        res[col] = meta[col]
    res.loc[res["run_id"] < 0, "is_excluded"] = True

    # Ensure excluded bins carry no sensor readings (NFR-01)
    res.loc[res["is_excluded"], sensor_cols] = np.nan

    # Add per-sensor missing flags BEFORE forward-fill on non-excluded rows
    valid_mask = ~res["is_excluded"]
    missing_flags: dict[str, pd.Series] = {}
    for c in sensor_cols:
        missing_flags[f"{c}_missing"] = (res[c].isna() & valid_mask).astype(np.int8)
    miss_df = pd.DataFrame(missing_flags, index=res.index)
    res = pd.concat([res, miss_df], axis=1)

    missing_before_fill = int(res.loc[valid_mask, sensor_cols].isna().sum().sum())

    # Fill ONLY short gaps (up to short_gap_fill_hours) strictly within each valid run_id
    # Never fill across excluded outages and never backward-fill (no future leakage)
    if valid_mask.any():
        valid_sensors = res.loc[valid_mask, sensor_cols]
        valid_runs = res.loc[valid_mask, "run_id"]
        filled_sensors = valid_sensors.groupby(valid_runs, sort=False).ffill(limit=fill_limit)
        res.loc[valid_mask, sensor_cols] = filled_sensors

    missing_after_fill = int(res.loc[valid_mask, sensor_cols].isna().sum().sum())
    values_filled = missing_before_fill - missing_after_fill

    gap_log = {
        "resample_minutes": resample_min,
        "short_gap_fill_hours": short_gap_hours,
        "short_gap_fill_steps": fill_limit,
        "resampled_total_rows": int(len(res)),
        "excluded_rows": int(res["is_excluded"].sum()),
        "valid_normal_rows": int(valid_mask.sum()),
        "censored_valid_rows": int(((res["censoring_flag"] == 1) & valid_mask).sum()),
        "missing_values_before_fill": missing_before_fill,
        "short_gap_values_filled": int(values_filled),
        "long_gap_missing_remaining": missing_after_fill,
    }
    return res, gap_log


def _compute_run_rolling_features(
    run_df: pd.DataFrame,
    sensor_cols: list[str],
    resample_minutes: int,
) -> pd.DataFrame:
    """Compute causal rolling mean, std, slope (1h, 6h, 24h) and 24h change within one run."""
    s_df = run_df[sensor_cols].astype(np.float64)
    t_hr = run_df["operating_hours"].astype(np.float64)

    m_df = s_df.notna().astype(np.float64)
    y0 = s_df.fillna(0.0)
    mt = m_df.mul(t_hr, axis=0)
    mtt = mt.mul(t_hr, axis=0)
    yt = y0.mul(t_hr, axis=0)

    blocks: list[pd.DataFrame] = []
    windows = [
        ("1h", max(2, int(round(60.0 / resample_minutes)))),
        ("6h", max(2, int(round(360.0 / resample_minutes)))),
        ("24h", max(2, int(round(1440.0 / resample_minutes)))),
    ]

    for w_name, w_steps in windows:
        rm = s_df.rolling(w_steps, min_periods=1).mean()
        rs = s_df.rolling(w_steps, min_periods=2).std().fillna(0.0)

        k = m_df.rolling(w_steps, min_periods=1).sum()
        sy = y0.rolling(w_steps, min_periods=1).sum()
        st = mt.rolling(w_steps, min_periods=1).sum()
        stt = mtt.rolling(w_steps, min_periods=1).sum()
        sty = yt.rolling(w_steps, min_periods=1).sum()

        denom = stt - (st * st) / k.replace(0.0, np.nan)
        num = sty - (st * sy) / k.replace(0.0, np.nan)
        slope = (num / denom.where(denom.abs() > 1e-12, np.nan)).where(k >= 2, 0.0).fillna(0.0)

        rm.columns = [f"{c}_mean_{w_name}" for c in sensor_cols]
        rs.columns = [f"{c}_std_{w_name}" for c in sensor_cols]
        slope.columns = [f"{c}_slope_{w_name}" for c in sensor_cols]
        blocks.extend([rm.astype(np.float32), rs.astype(np.float32), slope.astype(np.float32)])

        if w_name == "24h":
            chg = (s_df - rm.set_axis(sensor_cols, axis=1)).astype(np.float32)
            chg.columns = [f"{c}_chg_24h" for c in sensor_cols]
            blocks.append(chg)

    return pd.concat(blocks, axis=1)


def build_features(
    resampled_df: pd.DataFrame,
    sensor_cols: list[str],
    config: dict[str, Any],
    redundant_rolling_drop: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Build causal rolling features strictly on non-excluded rows."""
    resample_min = int(config["resample_minutes"])
    valid_mask = ~resampled_df["is_excluded"]

    # Determine which sensors get full rolling features (drop redundant rolling columns if requested)
    if redundant_rolling_drop is None:
        # Compute correlation only on earliest 50% of valid non-excluded rows (no holdout leakage)
        valid_df = resampled_df.loc[valid_mask, sensor_cols]
        cutoff = max(10, int(len(valid_df) * 0.5))
        early = valid_df.iloc[:cutoff]
        if len(early) >= 20 and len(sensor_cols) > 10:
            corr = early.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            redundant_rolling_drop = [c for c in upper.columns if (upper[c] > 0.95).any()]
        else:
            redundant_rolling_drop = []

    rolling_sensors = [c for c in sensor_cols if c not in redundant_rolling_drop]

    # Compute rolling features per run_id strictly on non-excluded rows
    valid_sub = resampled_df.loc[valid_mask].copy()
    roll_parts: list[pd.DataFrame] = []
    for _, grp in valid_sub.groupby("run_id", sort=True):
        roll_parts.append(_compute_run_rolling_features(grp, rolling_sensors, resample_min))

    if roll_parts:
        roll_valid = pd.concat(roll_parts, axis=0).sort_index()
        roll_full = roll_valid.reindex(resampled_df.index)
    else:
        roll_full = pd.DataFrame(index=resampled_df.index)

    miss_cols = [f"{c}_missing" for c in sensor_cols]
    missing_count = resampled_df[miss_cols].sum(axis=1).astype(np.int16)

    meta_cols = [
        "run_id",
        "operating_hours",
        "is_excluded",
        "censoring_flag",
        "label",
        "fault_date",
        "time_to_fault_hours",
    ]
    out_df = resampled_df[meta_cols + sensor_cols + miss_cols].copy()
    out_df["missing_count"] = missing_count
    out_df = pd.concat([out_df, roll_full], axis=1)
    out_df.index.name = "timestamp"
    out_df = out_df.reset_index()

    feature_cols = (
        sensor_cols
        + miss_cols
        + ["operating_hours", "missing_count"]
        + list(roll_full.columns)
    )

    feature_log = {
        "total_rows": int(len(out_df)),
        "total_columns": int(out_df.shape[1]),
        "feature_count": len(feature_cols),
        "rolling_sensors_count": len(rolling_sensors),
        "dropped_redundant_rolling_sensors": redundant_rolling_drop,
    }
    return out_df, feature_cols, feature_log


def save_processed_outputs(
    features_df: pd.DataFrame,
    events_df: pd.DataFrame,
    cleaning_log: dict[str, Any],
    gap_log: dict[str, Any],
    feature_log: dict[str, Any],
    config: dict[str, Any],
    max_file_mb: float = 28.0,
) -> dict[str, Any]:
    """Save gzip CSV under 30 MB, events CSV, and cleaning log JSON."""
    paths = config.get("paths", {})
    feat_path = resolve_path(paths.get("processed_features", "data/processed/pump_features.csv.gz"))
    events_path = resolve_path(paths.get("events_csv", "data/processed/pump_events.csv"))
    outputs_dir = resolve_path(paths.get("outputs_dir", "outputs"))

    feat_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    features_df.to_csv(feat_path, index=False, compression="gzip", float_format="%.4g")
    size_mb = feat_path.stat().st_size / (1024.0 * 1024.0)

    # Guardrail: if > max_file_mb, drop 1h/6h/24h slope or redundant columns and re-save
    if size_mb > max_file_mb:
        drop_extra = [c for c in features_df.columns if c.endswith("_slope_1h") or c.endswith("_slope_6h")]
        if drop_extra:
            trimmed = features_df.drop(columns=drop_extra)
            trimmed.to_csv(feat_path, index=False, compression="gzip", float_format="%.4g")
            size_mb = feat_path.stat().st_size / (1024.0 * 1024.0)
            feature_log["size_trim_dropped_columns"] = drop_extra

    events_df.to_csv(events_path, index=False)

    full_log = {
        "cleaning": cleaning_log,
        "resampling_and_gaps": gap_log,
        "features": feature_log,
        "processed_file_mb": round(size_mb, 3),
    }
    with (outputs_dir / "data_cleaning_log.json").open("w", encoding="utf-8") as f:
        json.dump(full_log, f, indent=2)

    return full_log


def prepare_inference_features(
    raw_df: pd.DataFrame,
    expected_sensors: list[str],
    feature_cols: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Validate uploaded raw sensor.csv-style data and align features for scoring."""
    warnings_list: list[str] = []
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded file is empty.")
    if "timestamp" not in raw_df.columns:
        raise ValueError("Uploaded CSV must contain a 'timestamp' column.")

    work = raw_df.copy()
    if "Unnamed: 0" in work.columns:
        work = work.drop(columns=["Unnamed: 0"])

    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    bad_ts = int(work["timestamp"].isna().sum())
    if bad_ts == len(work):
        raise ValueError("No valid timestamps could be parsed from the 'timestamp' column.")
    if bad_ts > 0:
        warnings_list.append(f"Dropped {bad_ts} rows with unparseable timestamps.")
        work = work.loc[work["timestamp"].notna()].copy()

    if "machine_status" not in work.columns:
        work["machine_status"] = "NORMAL"
        warnings_list.append("No 'machine_status' column found; assumed all uploaded rows are NORMAL.")

    missing_sensor_cols = [c for c in expected_sensors if c not in work.columns]
    if len(missing_sensor_cols) == len(expected_sensors):
        raise ValueError(
            "None of the expected sensor columns (sensor_00..sensor_51) are present in the file."
        )
    if missing_sensor_cols:
        warnings_list.append(
            f"{len(missing_sensor_cols)} sensor column(s) missing from upload and treated as NaN: "
            + ", ".join(missing_sensor_cols[:8])
            + ("..." if len(missing_sensor_cols) > 8 else "")
        )
        for c in missing_sensor_cols:
            work[c] = np.nan

    work = work.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    for c in expected_sensors:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    _, events_df = extract_events_and_runs(work)
    # Keep rolling sensor set consistent with trained feature_cols
    rolling_sensors_in_model = sorted(
        {c.rsplit("_mean_1h", 1)[0] for c in feature_cols if c.endswith("_mean_1h")}
    )
    drop_rolling = [c for c in expected_sensors if c not in rolling_sensors_in_model]

    res, gap_log = resample_and_fill(work, events_df, expected_sensors, config)
    if gap_log["long_gap_missing_remaining"] > 0:
        warnings_list.append(
            f"Long sensor gaps present ({gap_log['long_gap_missing_remaining']} missing cells after 1h forward-fill); model handles missing values natively."
        )
    if gap_log["excluded_rows"] > 0:
        warnings_list.append(
            f"{gap_log['excluded_rows']} resampled interval(s) were BROKEN/RECOVERING and excluded from scoring."
        )

    feat_df, _, _ = build_features(res, expected_sensors, config, redundant_rolling_drop=drop_rolling)
    for col in feature_cols:
        if col not in feat_df.columns:
            feat_df[col] = np.nan
    return feat_df, warnings_list


def run_data_pipeline(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    """Run full Phase 2+3 pipeline end-to-end."""
    paths = config.get("paths", {})
    raw_df = load_raw_csv(paths.get("raw_csv", "data/raw/sensor.csv"))
    clean_df, cleaning_log = clean_raw_data(raw_df)
    _, events_df = extract_events_and_runs(clean_df)
    ignored_df = load_ignored_periods(paths.get("ignored_periods"))
    sensor_cols = cleaning_log["active_sensors"]

    resampled_df, gap_log = resample_and_fill(
        clean_df, events_df, sensor_cols, config, ignored_df=ignored_df
    )
    features_df, feature_cols, feature_log = build_features(resampled_df, sensor_cols, config)
    full_log = save_processed_outputs(
        features_df, events_df, cleaning_log, gap_log, feature_log, config
    )
    # Save a small real 360-row raw-layout sample slice (~200 KB) for the Upload page
    sample_path = resolve_path("data/processed/sample_sensor_slice.csv")
    if len(raw_df) >= 141150:
        raw_df.iloc[140790:141150].to_csv(sample_path, index=False)
    else:
        raw_df.iloc[: min(360, len(raw_df))].to_csv(sample_path, index=False)
    return features_df, events_df, feature_cols, full_log

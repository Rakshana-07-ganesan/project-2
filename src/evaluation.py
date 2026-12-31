"""Alert cooldown merging, threshold selection, metrics, and Leave-One-Failure-Out CV."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import resolve_path
from src.models import (
    IsolationForestRisk,
    UsageAgeBaseline,
    build_classifier,
    get_top_contributing_sensors,
)


def apply_alert_cooldown(
    timestamps: pd.Series | pd.DatetimeIndex,
    scores: np.ndarray,
    threshold: float,
    cooldown_hours: float,
    resample_minutes: int,
) -> pd.DataFrame:
    """Merge consecutive triggers closer than alert_cooldown_hours into single alert episodes."""
    ts_arr = pd.to_datetime(timestamps).to_numpy()
    scores_arr = np.asarray(scores, dtype=np.float64)
    above = scores_arr >= float(threshold)
    cooldown_ns = int(round(float(cooldown_hours) * 3600.0 * 1e9))
    step_hours = float(resample_minutes) / 60.0

    alerts: list[dict[str, Any]] = []
    last_alert_ns: int | None = None
    n = len(ts_arr)

    for i in range(n):
        if not above[i]:
            continue
        cur_ns = int(pd.Timestamp(ts_arr[i]).value)
        if last_alert_ns is None or (cur_ns - last_alert_ns) >= cooldown_ns:
            # Measure continuous high-risk episode duration starting at i
            j = i
            while j + 1 < n and above[j + 1]:
                gap_h = (pd.Timestamp(ts_arr[j + 1]) - pd.Timestamp(ts_arr[j])).total_seconds() / 3600.0
                if gap_h > step_hours * 1.5:
                    break
                j += 1
            dur_hours = max(
                step_hours,
                (pd.Timestamp(ts_arr[j]) - pd.Timestamp(ts_arr[i])).total_seconds() / 3600.0 + step_hours,
            )
            alerts.append(
                {
                    "row_idx": i,
                    "timestamp": pd.Timestamp(ts_arr[i]),
                    "risk": float(scores_arr[i]),
                    "duration_high_hours": round(dur_hours, 2),
                }
            )
            last_alert_ns = cur_ns

    return pd.DataFrame(alerts)


def _alert_episode_stats(
    alerts_df: pd.DataFrame,
    failure_timestamps: list[pd.Timestamp],
    horizon_hours: float,
    total_days: float,
) -> dict[str, Any]:
    """Compute false alarms per day, failures detected, and lead times from alert list."""
    horizon_td = pd.Timedelta(hours=float(horizon_hours))
    total_failures = len(failure_timestamps)

    if alerts_df.empty:
        return {
            "total_alerts": 0,
            "false_alarms": 0,
            "false_alarms_per_day": 0.0,
            "failures_detected": 0,
            "total_failures": total_failures,
            "lead_time_hours_mean": np.nan,
            "lead_time_hours_min": np.nan,
            "lead_time_hours_max": np.nan,
        }

    alert_ts = pd.to_datetime(alerts_df["timestamp"])
    is_true_alert = np.zeros(len(alerts_df), dtype=bool)
    lead_times: list[float] = []

    for f_ts in failure_timestamps:
        win_start = f_ts - horizon_td
        in_win = (alert_ts >= win_start) & (alert_ts < f_ts)
        if in_win.any():
            is_true_alert |= in_win.to_numpy()
            first_alert = alert_ts.loc[in_win].min()
            lead_times.append((f_ts - first_alert).total_seconds() / 3600.0)

    false_alarms = int((~is_true_alert).sum())
    fa_per_day = float(false_alarms / max(total_days, 1e-6))

    return {
        "total_alerts": int(len(alerts_df)),
        "false_alarms": false_alarms,
        "false_alarms_per_day": round(fa_per_day, 4),
        "failures_detected": len(lead_times),
        "total_failures": total_failures,
        "lead_time_hours_mean": round(float(np.mean(lead_times)), 2) if lead_times else np.nan,
        "lead_time_hours_min": round(float(np.min(lead_times)), 2) if lead_times else np.nan,
        "lead_time_hours_max": round(float(np.max(lead_times)), 2) if lead_times else np.nan,
    }


def select_threshold_on_validation(
    df_val: pd.DataFrame,
    scores_val: np.ndarray,
    events_df: pd.DataFrame,
    config: dict[str, Any],
) -> float:
    """Choose alert threshold on validation split respecting max_false_alarms_per_day."""
    max_fa = float(config["max_false_alarms_per_day"])
    cooldown_h = float(config["alert_cooldown_hours"])
    horizon_h = float(config["horizon_hours"])
    res_min = int(config["resample_minutes"])

    y_val = df_val["label"].to_numpy(dtype=int)
    val_runs = set(df_val["run_id"].unique().tolist())
    val_failures = [
        pd.Timestamp(r["failure_timestamp"])
        for _, r in events_df.iterrows()
        if int(r["episode_id"]) in val_runs
    ]
    total_days = max(len(df_val) * res_min / (60.0 * 24.0), 1e-4)

    q_grid = np.quantile(scores_val, np.linspace(0.50, 0.99, 60))
    candidates = np.unique(q_grid)
    candidates = candidates[(candidates > 0.0) & (candidates < 1.0)]
    if len(candidates) == 0:
        return float(np.clip(np.quantile(scores_val, 0.90), 1e-4, 0.99))

    feasible: list[tuple[float, float, float, float]] = []
    all_cands: list[tuple[float, float, float, float]] = []

    for thr in candidates:
        alerts = apply_alert_cooldown(
            df_val["timestamp"], scores_val, float(thr), cooldown_h, res_min
        )
        ep = _alert_episode_stats(alerts, val_failures, horizon_h, total_days)
        y_pred = (scores_val >= thr).astype(int)
        prec = float(precision_score(y_val, y_pred, zero_division=0))
        rec = float(recall_score(y_val, y_pred, zero_division=0))
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rec_tuple = (
            float(ep["failures_detected"]),
            f1,
            -float(ep["false_alarms_per_day"]),
            -float(thr),
        )
        all_cands.append((float(ep["false_alarms_per_day"]), -f1, -float(ep["failures_detected"]), -float(thr)))
        if ep["false_alarms_per_day"] <= max_fa:
            feasible.append(rec_tuple)

    if feasible:
        feasible.sort(reverse=True)
        # If no feasible threshold detected any failure, avoid silencing everything above max score
        if feasible[0][0] == 0.0 and len(candidates) > 1:
            p90 = float(np.quantile(scores_val, 0.90))
            for cand in reversed(candidates):
                if cand <= p90:
                    alerts_p90 = apply_alert_cooldown(
                        df_val["timestamp"], scores_val, float(cand), cooldown_h, res_min
                    )
                    ep_p90 = _alert_episode_stats(alerts_p90, val_failures, horizon_h, total_days)
                    if ep_p90["false_alarms_per_day"] <= max_fa:
                        return float(cand)
        return float(-feasible[0][3])

    all_cands.sort()
    return float(-all_cands[0][3])


def evaluate_split(
    df_split: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    events_df: pd.DataFrame,
    config: dict[str, Any],
    model_name: str,
    split_name: str,
) -> dict[str, Any]:
    """Compute row-level and cooldown-merged episode metrics on a split."""
    y_true = df_split["label"].to_numpy(dtype=int)
    scores_arr = np.asarray(scores, dtype=np.float64)
    y_pred = (scores_arr >= float(threshold)).astype(int)

    has_both = len(np.unique(y_true)) >= 2
    pr_auc = float(average_precision_score(y_true, scores_arr)) if has_both else np.nan
    roc_auc = float(roc_auc_score(y_true, scores_arr)) if has_both else np.nan
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    res_min = int(config["resample_minutes"])
    total_days = len(df_split) * res_min / (60.0 * 24.0)

    split_runs = set(df_split["run_id"].unique().tolist())
    split_failures = [
        pd.Timestamp(r["failure_timestamp"])
        for _, r in events_df.iterrows()
        if int(r["episode_id"]) in split_runs
    ]

    alerts = apply_alert_cooldown(
        df_split["timestamp"],
        scores_arr,
        float(threshold),
        float(config["alert_cooldown_hours"]),
        res_min,
    )
    ep = _alert_episode_stats(
        alerts, split_failures, float(config["horizon_hours"]), total_days
    )

    return {
        "split": split_name,
        "model": model_name,
        "rows": int(len(df_split)),
        "positives": int(y_true.sum()),
        "days_evaluated": round(total_days, 2),
        "threshold": round(float(threshold), 6),
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else np.nan,
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        **ep,
    }


def compute_errors_by_failure_run(
    scored_df: pd.DataFrame,
    events_df: pd.DataFrame,
    thresholds: dict[str, float],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Break down TP/FP/FN/TN, false alarms, detection, and lead time per failure run."""
    res_min = int(config["resample_minutes"])
    cooldown_h = float(config["alert_cooldown_hours"])
    horizon_h = float(config["horizon_hours"])

    evaluable = scored_df.loc[(~scored_df["is_excluded"]) & (scored_df["censoring_flag"] == 0)]
    rows: list[dict[str, Any]] = []

    model_cols = [
        ("A: Usage-Age Baseline", "risk_baseline", thresholds["baseline"]),
        ("B: Classifier", "risk_classifier", thresholds["classifier"]),
        ("C: IsolationForest Anomaly", "risk_anomaly", thresholds["anomaly"]),
    ]

    for _, ev in events_df.iterrows():
        ep_id = int(ev["episode_id"])
        f_ts = pd.Timestamp(ev["failure_timestamp"])
        run_df = evaluable.loc[evaluable["run_id"] == ep_id]
        if run_df.empty:
            continue
        split_label = str(run_df["split"].iloc[0])
        y_true = run_df["label"].to_numpy(dtype=int)
        days = len(run_df) * res_min / (60.0 * 24.0)

        for model_label, col, thr in model_cols:
            sc = run_df[col].to_numpy(dtype=np.float64)
            y_pred = (sc >= thr).astype(int)
            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            tn = int(((y_true == 0) & (y_pred == 0)).sum())

            alerts = apply_alert_cooldown(run_df["timestamp"], sc, thr, cooldown_h, res_min)
            ep = _alert_episode_stats(alerts, [f_ts], horizon_h, days)
            rows.append(
                {
                    "episode_id": ep_id,
                    "failure_timestamp": str(f_ts),
                    "split": split_label,
                    "model": model_label,
                    "run_hours": round(float(ev["run_hours"]), 2),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "total_alerts": ep["total_alerts"],
                    "false_alarms": ep["false_alarms"],
                    "false_alarms_per_day": ep["false_alarms_per_day"],
                    "failures_detected": ep["failures_detected"],
                    "total_failures": 1,
                    "lead_time_hours": ep["lead_time_hours_mean"],
                }
            )

    return pd.DataFrame(rows)


def run_lofo_cv(
    features_df: pd.DataFrame,
    events_df: pd.DataFrame,
    feature_cols: list[str],
    best_clf_kind: str,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Leave-One-Failure-Out CV across all failure runs for Models A, B, and C."""
    num_failures = len(events_df)
    seed = int(config["random_seed"])
    evaluable = (~features_df["is_excluded"]) & (features_df["censoring_flag"] == 0)

    fold_rows: list[dict[str, Any]] = []
    lofo_predictions: list[pd.DataFrame] = []

    for fold_k in range(num_failures):
        train_runs = [r for r in range(num_failures) if r != fold_k]
        train_df = features_df.loc[evaluable & features_df["run_id"].isin(train_runs)].copy()
        test_df = features_df.loc[evaluable & (features_df["run_id"] == fold_k)].copy()
        if train_df.empty or test_df.empty:
            continue

        X_tr = train_df[feature_cols]
        y_tr = train_df["label"].to_numpy(dtype=int)
        X_te = test_df[feature_cols]

        # Model A
        m_a = UsageAgeBaseline(n_bins=10).fit(train_df, y_tr)
        sc_tr_a = m_a.predict_risk(train_df)
        sc_te_a = m_a.predict_risk(test_df)

        # Model B
        m_b = build_classifier(best_clf_kind, seed).fit(X_tr, y_tr)
        sc_tr_b = m_b.predict_proba(X_tr)[:, 1]
        sc_te_b = m_b.predict_proba(X_te)[:, 1]

        # Model C
        m_c = IsolationForestRisk(random_seed=seed).fit(X_tr, y_tr)
        sc_tr_c = m_c.predict_risk(X_tr)
        sc_te_c = m_c.predict_risk(X_te)

        # Select thresholds strictly out-of-sample using an internal proxy validation run
        proxy_run = max(train_runs)
        sub_runs = [r for r in train_runs if r != proxy_run]
        sub_df = train_df.loc[train_df["run_id"].isin(sub_runs)]
        proxy_df = train_df.loc[train_df["run_id"] == proxy_run]

        if not sub_df.empty and not proxy_df.empty:
            X_sub = sub_df[feature_cols]
            y_sub = sub_df["label"].to_numpy(dtype=int)
            X_px = proxy_df[feature_cols]
            px_a = UsageAgeBaseline(n_bins=10).fit(sub_df, y_sub).predict_risk(proxy_df)
            px_b = build_classifier(best_clf_kind, seed).fit(X_sub, y_sub).predict_proba(X_px)[:, 1]
            px_c = IsolationForestRisk(random_seed=seed).fit(X_sub, y_sub).predict_risk(X_px)
            thr_a = select_threshold_on_validation(proxy_df, px_a, events_df, config)
            thr_b = select_threshold_on_validation(proxy_df, px_b, events_df, config)
            thr_c = select_threshold_on_validation(proxy_df, px_c, events_df, config)
        else:
            thr_a = select_threshold_on_validation(train_df, sc_tr_a, events_df, config)
            thr_b = select_threshold_on_validation(train_df, sc_tr_b, events_df, config)
            thr_c = select_threshold_on_validation(train_df, sc_tr_c, events_df, config)

        for name, sc_te, thr in [
            ("A: Usage-Age Baseline", sc_te_a, thr_a),
            ("B: Classifier", sc_te_b, thr_b),
            ("C: IsolationForest Anomaly", sc_te_c, thr_c),
        ]:
            m_res = evaluate_split(
                test_df, sc_te, thr, events_df, config, name, f"LOFO_fold_{fold_k}"
            )
            m_res["fold_episode_id"] = fold_k
            fold_rows.append(m_res)

        fold_pred = test_df[["timestamp", "run_id", "operating_hours", "label"]].copy()
        fold_pred["risk_baseline"] = sc_te_a
        fold_pred["risk_classifier"] = sc_te_b
        fold_pred["risk_anomaly"] = sc_te_c
        fold_pred["thr_baseline"] = thr_a
        fold_pred["thr_classifier"] = thr_b
        fold_pred["thr_anomaly"] = thr_c
        lofo_predictions.append(fold_pred)

    folds_df = pd.DataFrame(fold_rows)

    summary_rows: list[dict[str, Any]] = []
    if not folds_df.empty:
        for model_name, grp in folds_df.groupby("model", sort=False):
            summary_rows.append(
                {
                    "model": model_name,
                    "folds": int(len(grp)),
                    "total_failures_across_folds": int(grp["total_failures"].sum()),
                    "failures_detected_total": int(grp["failures_detected"].sum()),
                    "pr_auc_mean": round(float(grp["pr_auc"].mean()), 4),
                    "pr_auc_std": round(float(grp["pr_auc"].std(ddof=0)), 4),
                    "pr_auc_min": round(float(grp["pr_auc"].min()), 4),
                    "pr_auc_max": round(float(grp["pr_auc"].max()), 4),
                    "roc_auc_mean": round(float(grp["roc_auc"].mean()), 4),
                    "roc_auc_std": round(float(grp["roc_auc"].std(ddof=0)), 4),
                    "false_alarms_per_day_mean": round(float(grp["false_alarms_per_day"].mean()), 4),
                    "false_alarms_per_day_std": round(float(grp["false_alarms_per_day"].std(ddof=0)), 4),
                    "lead_time_hours_mean": round(float(grp["lead_time_hours_mean"].mean()), 2)
                    if grp["lead_time_hours_mean"].notna().any()
                    else np.nan,
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    lofo_preds_df = pd.concat(lofo_predictions, axis=0).sort_values("timestamp") if lofo_predictions else pd.DataFrame()
    return folds_df, summary_df, lofo_preds_df


def run_evaluation_suite(
    features_df: pd.DataFrame,
    events_df: pd.DataFrame,
    bundle: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Select thresholds on validation, score full timeline, run LOFO CV, and save outputs."""
    splits = bundle["splits"]
    feature_cols = bundle["feature_cols"]
    sensor_cols = bundle["sensor_cols"]

    val_df = splits["val_df"]
    holdout_df = splits["holdout_df"]

    m_a = bundle["baseline_model"]
    m_b = bundle["best_classifier"]
    m_c = bundle["anomaly_model"]
    cal = bundle["calibrator"]

    # Validation predictions
    sc_val_a = m_a.predict_risk(val_df)
    sc_val_b = m_b.predict_proba(val_df[feature_cols])[:, 1]
    sc_val_c = m_c.predict_risk(val_df[feature_cols])

    thr_a = select_threshold_on_validation(val_df, sc_val_a, events_df, config)
    thr_b = select_threshold_on_validation(val_df, sc_val_b, events_df, config)
    thr_c = select_threshold_on_validation(val_df, sc_val_c, events_df, config)
    thresholds = {"baseline": thr_a, "classifier": thr_b, "anomaly": thr_c}

    # Holdout predictions
    sc_hold_a = m_a.predict_risk(holdout_df)
    sc_hold_b = m_b.predict_proba(holdout_df[feature_cols])[:, 1]
    sc_hold_c = m_c.predict_risk(holdout_df[feature_cols])

    eval_rows = [
        evaluate_split(val_df, sc_val_a, thr_a, events_df, config, "A: Usage-Age Baseline", "validation"),
        evaluate_split(val_df, sc_val_b, thr_b, events_df, config, f"B: {bundle['best_classifier_name']}", "validation"),
        evaluate_split(val_df, sc_val_c, thr_c, events_df, config, "C: IsolationForest Anomaly", "validation"),
        evaluate_split(holdout_df, sc_hold_a, thr_a, events_df, config, "A: Usage-Age Baseline", "holdout"),
        evaluate_split(holdout_df, sc_hold_b, thr_b, events_df, config, f"B: {bundle['best_classifier_name']}", "holdout"),
        evaluate_split(holdout_df, sc_hold_c, thr_c, events_df, config, "C: IsolationForest Anomaly", "holdout"),
    ]
    eval_summary_df = pd.DataFrame(eval_rows)

    # PR curve data for Val & Holdout
    pr_rows: list[pd.DataFrame] = []
    for split_name, df_sp, scores_map in [
        ("validation", val_df, {"A: Usage-Age Baseline": sc_val_a, f"B: {bundle['best_classifier_name']}": sc_val_b, "C: IsolationForest Anomaly": sc_val_c}),
        ("holdout", holdout_df, {"A: Usage-Age Baseline": sc_hold_a, f"B: {bundle['best_classifier_name']}": sc_hold_b, "C: IsolationForest Anomaly": sc_hold_c}),
    ]:
        y_sp = df_sp["label"].to_numpy(dtype=int)
        if len(np.unique(y_sp)) < 2:
            continue
        for m_name, sc in scores_map.items():
            p_arr, r_arr, _ = precision_recall_curve(y_sp, sc)
            step = max(1, len(p_arr) // 100)
            pr_rows.append(
                pd.DataFrame(
                    {
                        "split": split_name,
                        "model": m_name,
                        "precision": p_arr[::step],
                        "recall": r_arr[::step],
                    }
                )
            )
    pr_curve_df = pd.concat(pr_rows, axis=0) if pr_rows else pd.DataFrame()

    # Score entire non-excluded timeline for replay, alerts, and run breakdown
    scored = features_df[
        ["timestamp", "run_id", "operating_hours", "is_excluded", "censoring_flag", "label", "fault_date", "missing_count"]
    ].copy()
    valid_mask = ~scored["is_excluded"]

    scored["risk_baseline"] = np.nan
    scored["risk_classifier"] = np.nan
    scored["risk_anomaly"] = np.nan
    scored["confidence"] = np.nan

    if valid_mask.any():
        valid_sub = features_df.loc[valid_mask]
        rb = m_a.predict_risk(valid_sub)
        rc = m_b.predict_proba(valid_sub[feature_cols])[:, 1]
        ra = m_c.predict_risk(valid_sub[feature_cols])
        conf = cal.predict_confidence(rc)

        scored.loc[valid_mask, "risk_baseline"] = rb
        scored.loc[valid_mask, "risk_classifier"] = rc
        scored.loc[valid_mask, "risk_anomaly"] = ra
        scored.loc[valid_mask, "confidence"] = conf

    scored["alert_flag"] = ((~scored["is_excluded"]) & (scored["risk_classifier"] >= thr_b)).astype(int)

    # Tag split membership
    train_runs = set(splits["train_runs"])
    val_run = splits["val_run"]
    holdout_run = splits["holdout_run"]

    def _tag_split(r: pd.Series) -> str:
        if r["is_excluded"]:
            return "excluded"
        rid = int(r["run_id"])
        if rid in train_runs:
            return "train"
        if rid == val_run:
            return "validation"
        if rid == holdout_run:
            return "holdout"
        return "post_holdout"

    scored["split"] = scored.apply(_tag_split, axis=1)

    # Generate cooldown-merged alerts across non-excluded rows
    valid_scored = scored.loc[valid_mask].reset_index(drop=True)
    valid_feat = features_df.loc[valid_mask].reset_index(drop=True)
    alerts_df = apply_alert_cooldown(
        valid_scored["timestamp"],
        valid_scored["risk_classifier"].to_numpy(),
        thr_b,
        float(config["alert_cooldown_hours"]),
        int(config["resample_minutes"]),
    )

    horizon_td = pd.Timedelta(hours=float(config["horizon_hours"]))
    failure_ts_list = [pd.Timestamp(x) for x in events_df["failure_timestamp"]]

    alert_records: list[dict[str, Any]] = []
    for a_id, a_row in alerts_df.iterrows():
        idx = int(a_row["row_idx"])
        ts = pd.Timestamp(a_row["timestamp"])
        feat_row = valid_feat.iloc[idx]
        sc_row = valid_scored.iloc[idx]

        top5 = get_top_contributing_sensors(
            feat_row,
            sensor_cols,
            bundle["sensor_perm_importance"],
            bundle["sensor_baseline_stats"],
            top_k=5,
        )
        near_fail = False
        lead_h = np.nan
        for f_ts in failure_ts_list:
            if (ts >= (f_ts - horizon_td)) and (ts < f_ts):
                near_fail = True
                lead_h = round((f_ts - ts).total_seconds() / 3600.0, 2)
                break

        alert_records.append(
            {
                "alert_id": f"ALT-{a_id + 1:04d}",
                "timestamp": str(ts),
                "split": str(sc_row["split"]),
                "run_id": int(sc_row["run_id"]),
                "risk": round(float(a_row["risk"]), 4),
                "confidence": round(float(sc_row["confidence"]), 4),
                "duration_high_hours": float(a_row["duration_high_hours"]),
                "near_failure": near_fail,
                "lead_time_hours": lead_h,
                "top_5_sensors_json": json.dumps(top5),
                "top_5_summary": ", ".join(f"{d['sensor']} (z={d['z_deviation']})" for d in top5),
            }
        )
    alerts_out_df = pd.DataFrame(alert_records)

    errors_by_run_df = compute_errors_by_failure_run(scored, events_df, thresholds, config)
    lofo_folds_df, lofo_summary_df, lofo_preds_df = run_lofo_cv(
        features_df, events_df, feature_cols, bundle["best_classifier_kind"], config
    )

    outputs_dir = resolve_path(config.get("paths", {}).get("outputs_dir", "outputs"))
    outputs_dir.mkdir(parents=True, exist_ok=True)
    eval_summary_df.to_csv(outputs_dir / "eval_summary.csv", index=False)
    pr_curve_df.to_csv(outputs_dir / "pr_curve_data.csv", index=False)
    errors_by_run_df.to_csv(outputs_dir / "errors_by_failure_run.csv", index=False)
    lofo_folds_df.to_csv(outputs_dir / "lofo_cv_results.csv", index=False)
    lofo_summary_df.to_csv(outputs_dir / "lofo_cv_summary.csv", index=False)
    alerts_out_df.to_csv(outputs_dir / "alerts_detected.csv", index=False)
    scored.to_csv(outputs_dir / "predictions_scored.csv.gz", index=False, compression="gzip")

    return {
        "thresholds": thresholds,
        "eval_summary": eval_summary_df,
        "pr_curve_data": pr_curve_df,
        "errors_by_run": errors_by_run_df,
        "lofo_folds": lofo_folds_df,
        "lofo_summary": lofo_summary_df,
        "lofo_preds": lofo_preds_df,
        "alerts_detected": alerts_out_df,
        "predictions_scored": scored,
    }

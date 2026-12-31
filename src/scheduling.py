"""Inspection scheduling simulation under technician-hour daily limits (FR-04)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.evaluation import apply_alert_cooldown


def _score_schedule(
    scheduled_timestamps: list[pd.Timestamp],
    failure_timestamps: list[pd.Timestamp],
    horizon_hours: float,
    min_lead_hours: float,
    inspection_hours_per_alert: float,
    cost_per_tech_hour: float,
    cost_per_missed_fault: float,
    policy_name: str,
) -> dict[str, Any]:
    """Evaluate a list of scheduled inspection timestamps against failure events."""
    horizon_td = pd.Timedelta(hours=float(horizon_hours))
    min_lead_td = pd.Timedelta(hours=float(min_lead_hours))

    sched_ts = sorted(pd.to_datetime(scheduled_timestamps))
    inspections_done = len(sched_ts)
    hours_used = round(inspections_done * float(inspection_hours_per_alert), 2)

    used_for_failure = set()
    failures_with_opp = 0
    for f_ts in failure_timestamps:
        win_start = f_ts - horizon_td
        win_end = f_ts - min_lead_td
        matched = [i for i, t in enumerate(sched_ts) if (t >= win_start) and (t <= win_end)]
        if matched:
            failures_with_opp += 1
            for idx in matched:
                used_for_failure.add(idx)

    total_failures = len(failure_timestamps)
    failures_missed = total_failures - failures_with_opp

    # Unnecessary inspections: scheduled inspection with no failure in (t, t + horizon_hours]
    unnecessary = 0
    for i, t in enumerate(sched_ts):
        has_near_fault = any((f_ts > t) and ((f_ts - t) <= horizon_td) for f_ts in failure_timestamps)
        if not has_near_fault:
            unnecessary += 1

    wasted_hours = round(unnecessary * float(inspection_hours_per_alert), 2)
    labor_cost = round(hours_used * float(cost_per_tech_hour), 2)
    missed_cost = round(failures_missed * float(cost_per_missed_fault), 2)

    return {
        "policy": policy_name,
        "inspections_done": inspections_done,
        "hours_used": hours_used,
        "failures_with_opportunity_1h": failures_with_opp,
        "failures_missed": failures_missed,
        "total_failures": total_failures,
        "unnecessary_inspections": unnecessary,
        "wasted_hours": wasted_hours,
        "estimated_labor_cost_usd": labor_cost,
        "estimated_missed_fault_cost_usd": missed_cost,
        "estimated_total_cost_usd": round(labor_cost + missed_cost, 2),
    }


def _apply_daily_budget(
    candidates: pd.DataFrame,
    technician_hours_per_day: float,
    inspection_hours_per_alert: float,
    score_col: str | None = None,
) -> list[pd.Timestamp]:
    """Select scheduled inspection timestamps prioritizing highest risk within daily cap."""
    if candidates.empty or technician_hours_per_day < inspection_hours_per_alert:
        return []

    work = candidates.copy()
    work["ts"] = pd.to_datetime(work["timestamp"])
    work["day"] = work["ts"].dt.date

    scheduled: list[pd.Timestamp] = []
    for _, day_grp in work.groupby("day", sort=True):
        if score_col and score_col in day_grp.columns:
            day_grp = day_grp.sort_values([score_col, "ts"], ascending=[False, True])
        else:
            day_grp = day_grp.sort_values("ts")

        used_today = 0.0
        for _, row in day_grp.iterrows():
            if used_today + inspection_hours_per_alert <= technician_hours_per_day + 1e-9:
                scheduled.append(pd.Timestamp(row["ts"]))
                used_today += inspection_hours_per_alert
    return sorted(scheduled)


def simulate_three_policies(
    df_eval: pd.DataFrame,
    failure_timestamps: list[pd.Timestamp],
    thr_baseline: float,
    thr_classifier: float,
    config: dict[str, Any],
    technician_hours_per_day: float | None = None,
    inspection_hours_per_alert: float | None = None,
    horizon_hours: float | None = None,
) -> pd.DataFrame:
    """Compare Policy 1 (Calendar), Policy 2 (Age Baseline), and Policy 3 (Model Alerts)."""
    tech_cap = float(
        config["technician_hours_per_day"]
        if technician_hours_per_day is None
        else technician_hours_per_day
    )
    insp_h = float(
        config["inspection_hours_per_alert"]
        if inspection_hours_per_alert is None
        else inspection_hours_per_alert
    )
    hor_h = float(config["horizon_hours"] if horizon_hours is None else horizon_hours)
    cooldown_h = float(config["alert_cooldown_hours"])
    res_min = int(config["resample_minutes"])
    cal_days = int(config.get("calendar_interval_days", 7))
    min_lead = float(config.get("min_lead_time_hours", 1.0))
    cost_hr = float(config.get("cost_per_technician_hour_usd", 60.0))
    cost_miss = float(config.get("cost_per_missed_fault_usd", 2500.0))

    valid = df_eval.loc[~df_eval["is_excluded"]].sort_values("timestamp").reset_index(drop=True)
    if valid.empty:
        return pd.DataFrame()

    # Policy 1: Fixed Calendar inspections every cal_days
    ts_all = pd.to_datetime(valid["timestamp"])
    t0 = ts_all.min()
    cal_cands: list[dict[str, Any]] = []
    next_due = t0 + pd.Timedelta(days=cal_days)
    for ts in ts_all:
        if ts >= next_due:
            cal_cands.append({"timestamp": ts, "risk": 1.0})
            while next_due <= ts:
                next_due += pd.Timedelta(days=cal_days)
    cal_sched = _apply_daily_budget(pd.DataFrame(cal_cands), tech_cap, insp_h)

    # Policy 2: Age-based baseline alerts with cooldown & daily cap
    base_alerts = apply_alert_cooldown(
        valid["timestamp"],
        valid["risk_baseline"].to_numpy(dtype=np.float64),
        float(thr_baseline),
        cooldown_h,
        res_min,
    )
    base_sched = _apply_daily_budget(base_alerts, tech_cap, insp_h, score_col="risk")

    # Policy 3: Model alerts prioritized by risk under daily technician-hour cap
    model_alerts = apply_alert_cooldown(
        valid["timestamp"],
        valid["risk_classifier"].to_numpy(dtype=np.float64),
        float(thr_classifier),
        cooldown_h,
        res_min,
    )
    model_sched = _apply_daily_budget(model_alerts, tech_cap, insp_h, score_col="risk")

    rows = [
        _score_schedule(
            cal_sched,
            failure_timestamps,
            hor_h,
            min_lead,
            insp_h,
            cost_hr,
            cost_miss,
            f"1. Fixed Calendar (every {cal_days}d)",
        ),
        _score_schedule(
            base_sched,
            failure_timestamps,
            hor_h,
            min_lead,
            insp_h,
            cost_hr,
            cost_miss,
            "2. Age-Based Baseline",
        ),
        _score_schedule(
            model_sched,
            failure_timestamps,
            hor_h,
            min_lead,
            insp_h,
            cost_hr,
            cost_miss,
            "3. Model Alerts (Risk-Prioritized)",
        ),
    ]
    return pd.DataFrame(rows)


def run_scheduling_simulation(
    scored_df: pd.DataFrame,
    lofo_preds_df: pd.DataFrame,
    events_df: pd.DataFrame,
    thresholds: dict[str, float],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run inspection scheduling simulation on Holdout and across all 7 LOFO CV runs."""
    # 1. Holdout simulation
    holdout_df = scored_df.loc[
        (scored_df["split"] == "holdout") & (~scored_df["is_excluded"]) & (scored_df["censoring_flag"] == 0)
    ].copy()
    hold_runs = set(holdout_df["run_id"].unique().tolist())
    hold_failures = [
        pd.Timestamp(r["failure_timestamp"])
        for _, r in events_df.iterrows()
        if int(r["episode_id"]) in hold_runs
    ]
    holdout_sched = simulate_three_policies(
        holdout_df,
        hold_failures,
        thresholds["baseline"],
        thresholds["classifier"],
        config,
    )
    if not holdout_sched.empty:
        holdout_sched.insert(0, "scope", "holdout")

    # 2. LOFO CV simulation across all 7 failure runs
    lofo_agg_rows: list[pd.DataFrame] = []
    if not lofo_preds_df.empty:
        for run_id, grp in lofo_preds_df.groupby("run_id", sort=True):
            ev_match = events_df.loc[events_df["episode_id"] == int(run_id)]
            if ev_match.empty:
                continue
            f_ts = [pd.Timestamp(ev_match.iloc[0]["failure_timestamp"])]
            grp_in = grp.copy()
            grp_in["is_excluded"] = False
            sim = simulate_three_policies(
                grp_in,
                f_ts,
                float(grp_in["thr_baseline"].iloc[0]),
                float(grp_in["thr_classifier"].iloc[0]),
                config,
            )
            if not sim.empty:
                sim["run_id"] = int(run_id)
                lofo_agg_rows.append(sim)

    if lofo_agg_rows:
        lofo_per_run = pd.concat(lofo_agg_rows, axis=0)
        lofo_sched = (
            lofo_per_run.groupby("policy", sort=False, as_index=False)
            .agg(
                inspections_done=("inspections_done", "sum"),
                hours_used=("hours_used", "sum"),
                failures_with_opportunity_1h=("failures_with_opportunity_1h", "sum"),
                failures_missed=("failures_missed", "sum"),
                total_failures=("total_failures", "sum"),
                unnecessary_inspections=("unnecessary_inspections", "sum"),
                wasted_hours=("wasted_hours", "sum"),
                estimated_labor_cost_usd=("estimated_labor_cost_usd", "sum"),
                estimated_missed_fault_cost_usd=("estimated_missed_fault_cost_usd", "sum"),
                estimated_total_cost_usd=("estimated_total_cost_usd", "sum"),
            )
        )
        lofo_sched.insert(0, "scope", "lofo_all_7_runs")
    else:
        lofo_sched = pd.DataFrame()

    outputs_dir = resolve_path(config.get("paths", {}).get("outputs_dir", "outputs"))
    outputs_dir.mkdir(parents=True, exist_ok=True)
    holdout_sched.to_csv(outputs_dir / "schedule_holdout.csv", index=False)
    lofo_sched.to_csv(outputs_dir / "schedule_lofo.csv", index=False)
    return holdout_sched, lofo_sched

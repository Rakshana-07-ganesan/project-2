"""Workshop Machine Failure Forecaster (ML-10) — Streamlit Dashboard."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.audit import (
    append_audit_entry,
    append_ignored_period,
    load_audit_log,
    load_ignored_periods_log,
)
from src.config import load_config, resolve_path
from src.data_pipeline import prepare_inference_features
from src.evaluation import apply_alert_cooldown
from src.models import get_top_contributing_sensors
from src.scheduling import simulate_three_policies

st.set_page_config(
    page_title="Workshop Machine Failure Forecaster (ML-10)",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark industrial palette
BG_DARK = "#0B1F33"
CARD_BG = "#12304B"
PLOT_BG = "#0E253D"
TEAL = "#00B8A9"
AMBER = "#F6AE2D"
RED = "#E4572E"
TEXT = "#E8F1F2"
MUTED = "#9CB6C9"

_CHART_KW: dict[str, Any] = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)
_DF_KW: dict[str, Any] = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)


def inject_custom_css() -> None:
    """Apply dark industrial styling, Inter typography, rounded cards, and mobile rules."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {TEXT};
        }}
        .stApp {{
            background-color: {BG_DARK};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #081828;
            border-right: 1px solid rgba(0, 184, 169, 0.18);
        }}
        .hero-banner {{
            background: linear-gradient(135deg, {CARD_BG} 0%, #0D2740 100%);
            border: 1px solid rgba(0, 184, 169, 0.35);
            border-radius: 14px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        }}
        .hero-title {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {TEXT};
            margin: 0 0 4px 0;
            letter-spacing: -0.01em;
        }}
        .hero-subtitle {{
            font-size: 1.02rem;
            color: {TEAL};
            font-weight: 600;
            margin: 0 0 12px 0;
        }}
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }}
        .badge {{
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }}
        .badge-teal {{ background: rgba(0, 184, 169, 0.16); color: {TEAL}; border: 1px solid rgba(0, 184, 169, 0.45); }}
        .badge-amber {{ background: rgba(246, 174, 45, 0.16); color: {AMBER}; border: 1px solid rgba(246, 174, 45, 0.45); }}
        .badge-muted {{ background: rgba(232, 241, 242, 0.08); color: {TEXT}; border: 1px solid rgba(232, 241, 242, 0.22); }}
        .kpi-card {{
            background: {CARD_BG};
            border: 1px solid rgba(232, 241, 242, 0.12);
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
            margin-bottom: 10px;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            color: {MUTED};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 4px;
        }}
        .kpi-value {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {TEXT};
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {MUTED};
            margin-top: 4px;
        }}
        .policy-card {{
            background: {CARD_BG};
            border: 1px solid rgba(232, 241, 242, 0.14);
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.24);
            height: 100%;
        }}
        .policy-card-best {{
            border: 2px solid {TEAL};
            box-shadow: 0 8px 22px rgba(0, 184, 169, 0.18);
        }}
        .alert-card {{
            background: {CARD_BG};
            border-left: 5px solid {RED};
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
            margin-bottom: 14px;
        }}
        .footer-box {{
            margin-top: 28px;
            padding: 14px 18px;
            border-top: 1px solid rgba(232, 241, 242, 0.12);
            color: {MUTED};
            font-size: 0.82rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 8px;
        }}
        @media (max-width: 768px) {{
            .hero-title {{ font-size: 1.3rem; }}
            .kpi-value {{ font-size: 1.2rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent dark industrial styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        margin=dict(l=48, r=24, t=42, b=42),
        legend=dict(
            bgcolor="rgba(18, 48, 75, 0.75)",
            bordercolor="rgba(232, 241, 242, 0.15)",
            borderwidth=1,
        ),
        xaxis=dict(gridcolor="rgba(232, 241, 242, 0.08)", zerolinecolor="rgba(232, 241, 242, 0.15)"),
        yaxis=dict(gridcolor="rgba(232, 241, 242, 0.08)", zerolinecolor="rgba(232, 241, 242, 0.15)"),
    )
    return fig


def kpi_card(label: str, value: str, sub: str = "", accent: str | None = None) -> None:
    """Render a styled KPI card."""
    border_style = f"border-top: 3px solid {accent};" if accent else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="{border_style}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_artifacts() -> dict[str, Any]:
    """Load config, model bundle, metadata, and precomputed outputs (no raw CSV needed)."""
    cfg = load_config()
    outputs_dir = resolve_path(cfg.get("paths", {}).get("outputs_dir", "outputs"))
    meta_path = resolve_path(cfg.get("paths", {}).get("model_metadata", "models/model_metadata.json"))
    model_path = resolve_path(cfg.get("paths", {}).get("model_file", "models/best_model.joblib"))
    events_path = resolve_path(cfg.get("paths", {}).get("events_csv", "data/processed/pump_events.csv"))

    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    with (outputs_dir / "data_cleaning_log.json").open("r", encoding="utf-8") as f:
        cleaning_log = json.load(f)

    model_bundle = joblib.load(model_path)
    events_df = pd.read_csv(
        events_path,
        parse_dates=["run_start", "failure_timestamp", "recovery_start", "recovery_end", "next_normal_start"],
    )
    scored_df = pd.read_csv(
        outputs_dir / "predictions_scored.csv.gz",
        parse_dates=["timestamp", "fault_date"],
    )
    eval_summary = pd.read_csv(outputs_dir / "eval_summary.csv")
    pr_curves = pd.read_csv(outputs_dir / "pr_curve_data.csv")
    errors_by_run = pd.read_csv(outputs_dir / "errors_by_failure_run.csv")
    lofo_results = pd.read_csv(outputs_dir / "lofo_cv_results.csv")
    lofo_summary = pd.read_csv(outputs_dir / "lofo_cv_summary.csv")
    alerts_df = pd.read_csv(outputs_dir / "alerts_detected.csv")
    schedule_holdout = pd.read_csv(outputs_dir / "schedule_holdout.csv")
    schedule_lofo = pd.read_csv(outputs_dir / "schedule_lofo.csv")

    return {
        "config": cfg,
        "metadata": metadata,
        "cleaning_log": cleaning_log,
        "model_bundle": model_bundle,
        "events_df": events_df,
        "scored_df": scored_df,
        "eval_summary": eval_summary,
        "pr_curves": pr_curves,
        "errors_by_run": errors_by_run,
        "lofo_results": lofo_results,
        "lofo_summary": lofo_summary,
        "alerts_df": alerts_df,
        "schedule_holdout": schedule_holdout,
        "schedule_lofo": schedule_lofo,
    }


@st.cache_data(show_spinner=False)
def load_processed_sensor_values(sensor_cols: tuple[str, ...]) -> pd.DataFrame:
    """Load only timestamp, run_id, is_excluded, and raw sensor columns from processed gzip CSV."""
    cfg = load_config()
    feat_path = resolve_path(cfg.get("paths", {}).get("processed_features", "data/processed/pump_features.csv.gz"))
    cols_to_read = ["timestamp", "run_id", "is_excluded", "missing_count"] + list(sensor_cols)
    df = pd.read_csv(feat_path, usecols=cols_to_read, parse_dates=["timestamp"])
    return df


def render_hero(metadata: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Render top hero banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🛠️ Workshop Machine Failure Forecaster</div>
            <div class="hero-subtitle">Warn early. Inspect smart.</div>
            <div class="badge-row">
                <span class="badge badge-teal">REAL DATA (Kaggle pump sensors)</span>
                <span class="badge badge-amber">Team 4</span>
                <span class="badge badge-muted">ML-10</span>
                <span class="badge badge-muted">Horizon: {cfg['horizon_hours']}h</span>
                <span class="badge badge-muted">Model: {metadata['best_classifier']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(art: dict[str, Any]) -> None:
    """Page 1: Overview."""
    cfg = art["config"]
    meta = art["metadata"]
    clean = art["cleaning_log"]["cleaning"]
    gap = art["cleaning_log"]["resampling_and_gaps"]
    eval_df = art["eval_summary"]
    lofo_sum = art["lofo_summary"]
    scored = art["scored_df"]
    events = art["events_df"]
    thr_clf = float(meta["thresholds"]["classifier"])

    hold_clf = eval_df[(eval_df["split"] == "holdout") & (eval_df["model"].str.startswith("B:"))].iloc[0]
    lofo_clf = lofo_sum[lofo_sum["model"].str.startswith("B:")].iloc[0]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        kpi_card("Rows (Raw / 10m)", f"{clean['raw_rows']:,}", f"{gap['resampled_total_rows']:,} @ {cfg['resample_minutes']}m bins", TEAL)
    with c2:
        kpi_card("BROKEN Failures", f"{len(events)}", "1 pump (PUMP_01) over 5 mo", RED)
    with c3:
        kpi_card("Forecast Horizon", f"{cfg['horizon_hours']} h", f"Cooldown: {cfg['alert_cooldown_hours']} h", AMBER)
    with c4:
        short_name = "HistGB" if "Hist" in meta["best_classifier"] else "RandomForest"
        kpi_card("Best Classifier", short_name, f"Val PR-AUC: {meta['val_pr_auc_comparison'][meta['best_classifier']]:.3f}", TEAL)
    with c5:
        kpi_card(
            "Failures Detected",
            f"{int(lofo_clf['failures_detected_total'])} / {int(lofo_clf['total_failures_across_folds'])} LOFO",
            f"Holdout Run 7: {int(hold_clf['failures_detected'])} / {int(hold_clf['total_failures'])}",
            AMBER,
        )
    with c6:
        kpi_card(
            "False Alarms / Day",
            f"{hold_clf['false_alarms_per_day']:.2f}",
            f"Target cap <= {cfg['max_false_alarms_per_day']:.1f}/day",
            TEAL,
        )

    st.info(
        "**Honest Scope & Safety Note:** This dataset covers **one industrial water pump (`PUMP_01`)** with **only 7 observed `BROKEN` events**. "
        "Outputs are advisory risk estimates and inspection opportunities — never automatic machinery shutdown or control, and never a guarantee of preventing failures."
    )

    col_gauge, col_timeline = st.columns([1.0, 2.1])

    with col_gauge:
        st.subheader("Current Risk Gauge")
        valid = scored[~scored["is_excluded"]].copy()
        focus_mode = st.selectbox(
            "Inspect Operating Point",
            [
                "Peak Risk in Validation (Run 6)",
                "Peak Risk in Holdout (Run 7)",
                "Latest Monitored Step (Aug 31)",
            ],
            index=0,
        )
        if focus_mode.startswith("Peak Risk in Validation"):
            sub = valid[valid["split"] == "validation"]
            row = sub.loc[sub["risk_classifier"].idxmax()]
        elif focus_mode.startswith("Peak Risk in Holdout"):
            sub = valid[valid["split"] == "holdout"]
            row = sub.loc[sub["risk_classifier"].idxmax()]
        else:
            row = valid.iloc[-1]

        risk_val = float(row["risk_classifier"])
        conf_val = float(row["confidence"])
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=round(risk_val * 100, 2),
                number={"suffix": "%", "font": {"size": 34, "color": TEXT}},
                delta={"reference": round(thr_clf * 100, 2), "increasing": {"color": RED}, "decreasing": {"color": TEAL}},
                title={"text": f"Estimated Fault Risk ({row['timestamp']:%Y-%m-%d %H:%M})", "font": {"size": 13, "color": MUTED}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": MUTED},
                    "bar": {"color": RED if risk_val >= thr_clf else TEAL},
                    "bgcolor": PLOT_BG,
                    "steps": [
                        {"range": [0, thr_clf * 100], "color": "rgba(0, 184, 169, 0.18)"},
                        {"range": [thr_clf * 100, 100], "color": "rgba(228, 87, 46, 0.25)"},
                    ],
                    "threshold": {"line": {"color": AMBER, "width": 3}, "thickness": 0.8, "value": thr_clf * 100},
                },
            )
        )
        style_plotly(fig_g, height=310)
        st.plotly_chart(fig_g, **_CHART_KW)
        status_txt = "HIGH RISK ALERT" if risk_val >= thr_clf else "NORMAL MONITORING"
        st.caption(
            f"Status: **{status_txt}** (Threshold: {thr_clf:.4f}) | "
            f"Confidence: **{conf_val:.1%}** *(estimated confidence, based on only a few failures)*"
        )

    with col_timeline:
        st.subheader("5-Month Risk Timeline & Failure Events")
        plot_df = scored.iloc[::3].copy()  # lightweight downsample for crisp rendering
        fig_t = go.Figure()
        fig_t.add_trace(
            go.Scatter(
                x=plot_df["timestamp"],
                y=plot_df["risk_classifier"],
                mode="lines",
                name="Classifier Risk",
                line=dict(color=TEAL, width=1.6),
            )
        )
        fig_t.add_hline(
            y=thr_clf,
            line_dash="dash",
            line_color=AMBER,
            annotation_text=f"Alert Threshold ({thr_clf:.4f})",
        )
        for _, ev in events.iterrows():
            fig_t.add_vrect(
                x0=ev["recovery_start"],
                x1=ev["recovery_end"],
                fillcolor="rgba(246, 174, 45, 0.15)",
                line_width=0,
            )
            fig_t.add_vline(
                x=ev["failure_timestamp"],
                line_color=RED,
                line_width=1.5,
                line_dash="dot",
            )
        fig_t.add_trace(
            go.Scatter(
                x=events["failure_timestamp"],
                y=[max(thr_clf * 1.2, float(scored["risk_classifier"].max()) * 0.95)] * len(events),
                mode="markers+text",
                name="BROKEN Event",
                text=[f"F{int(i)+1}" for i in events["episode_id"]],
                textposition="top center",
                marker=dict(color=RED, size=10, symbol="x"),
            )
        )
        fig_t.update_layout(title="Estimated Risk Over Time (Red = BROKEN, Amber Band = RECOVERING Excluded)", yaxis_title="Risk Score")
        style_plotly(fig_t, height=370)
        st.plotly_chart(fig_t, **_CHART_KW)


def render_live_replay(art: dict[str, Any]) -> None:
    """Page 2: Offline Live Replay using local real data only."""
    st.subheader("▶️ Offline Replay Mode (Local Real Sensor Data)")
    st.caption("Replays stored real pump readings step-by-step with zero network calls. Excluded BROKEN/RECOVERING intervals are marked as gaps.")

    scored = art["scored_df"]
    events = art["events_df"]
    meta = art["metadata"]
    cfg = art["config"]
    thr_clf = float(meta["thresholds"]["classifier"])
    sensor_cols = tuple(art["model_bundle"]["sensor_cols"])
    sensor_df = load_processed_sensor_values(sensor_cols)

    jump_options = ["Full Timeline"] + [
        f"Failure {int(r['episode_id'])+1} ({pd.Timestamp(r['failure_timestamp']):%Y-%m-%d %H:%M})"
        for _, r in events.iterrows()
    ]

    if "replay_idx" not in st.session_state:
        # Start near Validation Failure 6 so the user sees live pre-fault behavior right away
        default_target = pd.Timestamp(events.iloc[5]["failure_timestamp"]) - pd.Timedelta(hours=24)
        idx0 = int((scored["timestamp"] >= default_target).idxmax())
        st.session_state.replay_idx = min(idx0 + 72, len(scored) - 1)
    if "replay_playing" not in st.session_state:
        st.session_state.replay_playing = False

    c_jump, c_speed, c_play, c_pause, c_reset = st.columns([2.2, 1.0, 0.8, 0.8, 0.8])
    with c_jump:
        chosen_jump = st.selectbox("Jump to Failure Window", jump_options, index=6)
    with c_speed:
        speed = st.selectbox("Speed (steps/tick)", [1, 5, 15, 30], index=1)
    with c_play:
        if st.button("▶ Play", type="primary"):
            st.session_state.replay_playing = True
    with c_pause:
        if st.button("⏸ Pause"):
            st.session_state.replay_playing = False
    with c_reset:
        if st.button("⏮ Jump"):
            st.session_state.replay_playing = False
            if chosen_jump == "Full Timeline":
                st.session_state.replay_idx = 100
            else:
                ep_num = int(chosen_jump.split()[1]) - 1
                target_ts = pd.Timestamp(events.iloc[ep_num]["failure_timestamp"]) - pd.Timedelta(hours=24)
                st.session_state.replay_idx = int((scored["timestamp"] >= target_ts).idxmax())

    cur_idx = st.slider(
        "Replay Timeline Position (10-min steps)",
        min_value=10,
        max_value=len(scored) - 1,
        value=int(st.session_state.replay_idx),
    )
    st.session_state.replay_idx = cur_idx

    win_start = max(0, cur_idx - 288)  # 48-hour window
    window_scored = scored.iloc[win_start : cur_idx + 1].copy()
    cur_row = scored.iloc[cur_idx]
    cur_sens_row = sensor_df.iloc[cur_idx]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Replay Time", f"{cur_row['timestamp']:%Y-%m-%d %H:%M}", f"Split: {cur_row['split']} | Run {int(cur_row['run_id'])}")
    with m2:
        if bool(cur_row["is_excluded"]):
            kpi_card("Pump State", "EXCLUDED", "BROKEN / RECOVERING (NFR-01)", AMBER)
        else:
            rv = float(cur_row["risk_classifier"])
            kpi_card("Estimated Risk", f"{rv:.4f}", f"Threshold: {thr_clf:.4f}", RED if rv >= thr_clf else TEAL)
    with m3:
        conf_str = "N/A" if bool(cur_row["is_excluded"]) else f"{float(cur_row['confidence']):.1%}"
        kpi_card("Est. Confidence", conf_str, "Based on only a few failures")
    with m4:
        mc = int(cur_sens_row["missing_count"])
        kpi_card("Missing Sensors", f"{mc} / {len(sensor_cols)}", "Handled natively if >0", AMBER if mc > 0 else TEAL)

    if int(cur_sens_row["missing_count"]) > 0 and not bool(cur_row["is_excluded"]):
        st.warning(f"Data-quality notice: {int(cur_sens_row['missing_count'])} sensor(s) had missing values at this interval; scoring continues using remaining signals and missingness flags.")

    fig_r = go.Figure()
    fig_r.add_trace(
        go.Scatter(
            x=window_scored["timestamp"],
            y=window_scored["risk_classifier"],
            mode="lines",
            name="Classifier Risk",
            line=dict(color=TEAL, width=2.2),
        )
    )
    fig_r.add_trace(
        go.Scatter(
            x=window_scored["timestamp"],
            y=window_scored["risk_anomaly"],
            mode="lines",
            name="Anomaly Risk",
            line=dict(color=MUTED, width=1.3, dash="dot"),
        )
    )
    fig_r.add_hline(y=thr_clf, line_dash="dash", line_color=AMBER, annotation_text="Alert Threshold")
    for _, ev in events.iterrows():
        ft = pd.Timestamp(ev["failure_timestamp"])
        if window_scored["timestamp"].min() <= ft <= window_scored["timestamp"].max():
            fig_r.add_vline(x=ft, line_color=RED, line_width=2, annotation_text=f"BROKEN F{int(ev['episode_id'])+1}")
    fig_r.update_layout(title="48-Hour Sliding Replay Window", yaxis_title="Risk Score")
    style_plotly(fig_r, height=340)
    st.plotly_chart(fig_r, **_CHART_KW)

    col_s, col_a = st.columns([1.2, 1.0])
    with col_s:
        st.markdown("**Latest Sensor Snapshot (Top Weighted Sensors)**")
        perm_imp = art["model_bundle"]["sensor_perm_importance"]
        top_sens = sorted(perm_imp.keys(), key=lambda s: perm_imp[s], reverse=True)[:10]
        snap_rows = [
            {
                "Sensor": s,
                "Value": None if pd.isna(cur_sens_row[s]) else round(float(cur_sens_row[s]), 3),
                "Perm Weight": round(float(perm_imp[s]), 4),
            }
            for s in top_sens
        ]
        st.dataframe(pd.DataFrame(snap_rows), hide_index=True, **_DF_KW)

    with col_a:
        st.markdown("**Alerts Triggered in Current Replay Window**")
        valid_win = window_scored[~window_scored["is_excluded"]]
        if not valid_win.empty:
            win_alerts = apply_alert_cooldown(
                valid_win["timestamp"],
                valid_win["risk_classifier"].to_numpy(),
                thr_clf,
                float(cfg["alert_cooldown_hours"]),
                int(cfg["resample_minutes"]),
            )
            if win_alerts.empty:
                st.info("No alert triggered in this 48-hour replay window.")
            else:
                win_show = win_alerts[["timestamp", "risk", "duration_high_hours"]].copy()
                win_show["risk"] = win_show["risk"].round(4)
                win_show["duration_high_hours"] = win_show["duration_high_hours"].round(2)
                st.dataframe(win_show, hide_index=True, **_DF_KW)

    if st.session_state.replay_playing:
        if cur_idx + speed < len(scored):
            st.session_state.replay_idx = cur_idx + speed
            time.sleep(0.35)
            st.rerun()
        else:
            st.session_state.replay_playing = False


def render_alerts(art: dict[str, Any]) -> None:
    """Page 3: Alerts, Contributing Sensors, Supervisor Override, and Ignored Periods."""
    st.subheader("🚨 Alerts, Root-Cause Sensors & Supervisor Audit Log")
    alerts_df = art["alerts_df"].copy()
    cfg = art["config"]
    audit_path = cfg.get("paths", {}).get("audit_log", "outputs/audit_log.csv")
    ignored_path = cfg.get("paths", {}).get("ignored_periods", "outputs/ignored_periods.csv")

    if alerts_df.empty:
        st.info("No alerts generated at the current threshold.")
        return

    splits_avail = ["All"] + sorted(alerts_df["split"].unique().tolist())
    sel_split = st.selectbox("Filter Alerts by Split", splits_avail, index=0)
    view_alerts = alerts_df if sel_split == "All" else alerts_df[alerts_df["split"] == sel_split]
    if view_alerts.empty:
        view_alerts = alerts_df

    # Default to highest-risk near-failure alert (or highest-risk overall)
    near_df = view_alerts[view_alerts["near_failure"] == True]
    default_row = near_df.loc[near_df["risk"].idxmax()] if not near_df.empty else view_alerts.loc[view_alerts["risk"].idxmax()]
    alert_ids = view_alerts["alert_id"].tolist()
    default_pos = alert_ids.index(default_row["alert_id"])
    chosen_id = st.selectbox("Select Alert to Inspect", alert_ids, index=default_pos)
    a_row = view_alerts[view_alerts["alert_id"] == chosen_id].iloc[0]
    top5 = json.loads(a_row["top_5_sensors_json"])

    col_card, col_bar = st.columns([1.05, 1.35])
    with col_card:
        near_badge = "Within 12h of BROKEN event" if bool(a_row["near_failure"]) else "Outside 12h pre-fault window"
        lead_txt = f" | Lead Time: {a_row['lead_time_hours']}h" if pd.notna(a_row["lead_time_hours"]) else ""
        st.markdown(
            f"""
            <div class="alert-card">
                <div style="font-size: 1.1rem; font-weight: 700; margin-bottom: 8px;">
                    {a_row['alert_id']} — {a_row['timestamp']}
                </div>
                <div><b>Split / Run:</b> {a_row['split']} (Run {int(a_row['run_id'])})</div>
                <div><b>Estimated Risk:</b> <span style="color:{RED}; font-weight:700;">{float(a_row['risk']):.4f}</span></div>
                <div><b>Estimated Confidence:</b> {float(a_row['confidence']):.1%}
                    <span style="color:{MUTED}; font-size:0.82rem;">(estimated confidence, based on only a few failures)</span>
                </div>
                <div><b>High-Risk Duration:</b> {float(a_row['duration_high_hours']):.2f} hours</div>
                <div><b>Outcome Context:</b> {near_badge}{lead_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("override_form"):
            st.markdown("**Supervisor Decision (Append-Only Audit Log)**")
            action = st.selectbox("Action", ["Acknowledge — Schedule Inspection", "Dismiss — False Alarm", "Note — Planned Maintenance"])
            maint_ev = st.text_input("Planned Maintenance Event (optional)", placeholder="e.g., Bearing lubrication check")
            note = st.text_area("Supervisor Notes", placeholder="Observed sensor drift; scheduling technician check...")
            submitted = st.form_submit_button("Log Decision", type="primary")
            if submitted:
                append_audit_entry(
                    alert_id=str(a_row["alert_id"]),
                    alert_timestamp=str(a_row["timestamp"]),
                    action=action,
                    supervisor_note=note or "Logged via dashboard",
                    planned_maintenance_event=maint_ev,
                    risk=float(a_row["risk"]),
                    confidence=float(a_row["confidence"]),
                    path=audit_path,
                )
                st.success(f"Logged decision for {a_row['alert_id']} to {audit_path}.")

    with col_bar:
        st.markdown("**Top 5 Contributing Sensors (Permutation Importance × Baseline Deviation)**")
        top5_df = pd.DataFrame(top5)
        fig_bar = px.bar(
            top5_df.sort_values("score", ascending=True),
            x="score",
            y="sensor",
            orientation="h",
            text="z_deviation",
            color="z_deviation",
            color_continuous_scale=[[0, TEAL], [0.5, AMBER], [1.0, RED]],
            labels={"score": "Combined Contribution Score", "sensor": "Sensor ID", "z_deviation": "|z| Dev"},
        )
        fig_bar.update_traces(texttemplate="z=%{text:.2f}", textposition="outside")
        style_plotly(fig_bar, height=340)
        st.plotly_chart(fig_bar, **_CHART_KW)
        st.dataframe(
            top5_df[["sensor", "value", "baseline_mean", "z_deviation", "perm_weight", "score"]],
            hide_index=True,
            **_DF_KW,
        )

    st.divider()
    c_aud, c_ign = st.columns([1.3, 1.0])
    with c_aud:
        st.markdown("**Supervisor Audit Log (Append-Only)**")
        audit_df = load_audit_log(audit_path)
        if audit_df.empty:
            st.caption("No supervisor overrides logged yet. Submit a decision above to append an audit entry.")
        else:
            st.dataframe(audit_df.iloc[::-1], hide_index=True, **_DF_KW)
        csv_bytes = audit_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Audit Log CSV",
            data=csv_bytes,
            file_name="audit_log.csv",
            mime="text/csv",
        )

    with c_ign:
        st.markdown("**Mark Closure / Unusual Period as 'Ignore' (Excluded on Retrain)**")
        with st.form("ignore_period_form"):
            s_in = st.text_input("Start Timestamp", value="2018-08-10 00:00:00")
            e_in = st.text_input("End Timestamp", value="2018-08-10 12:00:00")
            reason_in = st.text_input("Reason", value="Planned workshop closure / sensor calibration")
            ig_sub = st.form_submit_button("Add Ignored Period")
            if ig_sub:
                try:
                    append_ignored_period(s_in, e_in, reason_in, path=ignored_path)
                    st.success("Ignored period logged. Re-run `python run_all.py` to exclude it from training.")
                except ValueError as exc:
                    st.error(str(exc))
        ig_df = load_ignored_periods_log(ignored_path)
        if not ig_df.empty:
            st.dataframe(ig_df, hide_index=True, **_DF_KW)


def render_evaluation(art: dict[str, Any]) -> None:
    """Page 4: Model Evaluation."""
    st.subheader("📊 Model Evaluation & Cross-Validation")
    eval_df = art["eval_summary"]
    pr_df = art["pr_curves"]
    lofo_res = art["lofo_results"]
    lofo_sum = art["lofo_summary"]
    err_df = art["errors_by_run"]
    meta = art["metadata"]

    st.warning(
        "**Limits Note:** Evaluation rests on **1 pump** and **7 total failures** (only **1 failure in Validation** and **1 failure in Withheld Holdout**). "
        "Notice how Leave-One-Failure-Out CV across all 7 runs provides the spread across operating regimes, whereas single-run holdout metrics carry high variance due to month-to-month baseline drift."
    )

    t1, t2, t3, t4 = st.tabs([
        "Baseline vs Model vs Anomaly",
        "PR Curves & Lead Time",
        "Leave-One-Failure-Out (7 Folds)",
        "Errors by Failure Run",
    ])

    with t1:
        st.markdown("**Validation & Withheld Holdout Comparison (All Models)**")
        st.dataframe(eval_df, hide_index=True, **_DF_KW)
        fig_fa = px.bar(
            eval_df,
            x="model",
            y="false_alarms_per_day",
            color="split",
            barmode="group",
            color_discrete_map={"validation": TEAL, "holdout": AMBER},
            title="False Alarms per Day (Target Ceiling <= 1.0/day on Validation)",
        )
        fig_fa.add_hline(y=float(art["config"]["max_false_alarms_per_day"]), line_dash="dash", line_color=RED)
        style_plotly(fig_fa, height=340)
        st.plotly_chart(fig_fa, **_CHART_KW)

    with t2:
        c_pr, c_lt = st.columns(2)
        with c_pr:
            split_choice = st.radio("PR Curve Split", ["validation", "holdout"], horizontal=True)
            sub_pr = pr_df[pr_df["split"] == split_choice]
            fig_pr = px.line(
                sub_pr,
                x="recall",
                y="precision",
                color="model",
                color_discrete_sequence=[AMBER, TEAL, RED],
                title=f"Precision-Recall Curve ({split_choice.title()})",
            )
            style_plotly(fig_pr, height=360)
            st.plotly_chart(fig_pr, **_CHART_KW)

        with c_lt:
            lt_df = lofo_res.dropna(subset=["lead_time_hours_mean"]).copy()
            if lt_df.empty:
                lt_df = err_df.dropna(subset=["lead_time_hours"]).copy()
                fig_lt = px.bar(lt_df, x="episode_id", y="lead_time_hours", color="model", barmode="group", title="Lead Time Before Failure (Hours)")
            else:
                fig_lt = px.bar(
                    lt_df,
                    x="fold_episode_id",
                    y="lead_time_hours_mean",
                    color="model",
                    barmode="group",
                    color_discrete_sequence=[TEAL, AMBER, RED],
                    title="LOFO Out-of-Sample Lead Time (Hours Before Fault)",
                    labels={"fold_episode_id": "Failure Episode", "lead_time_hours_mean": "Lead Time (h)"},
                )
            style_plotly(fig_lt, height=360)
            st.plotly_chart(fig_lt, **_CHART_KW)

    with t3:
        st.markdown("**Leave-One-Failure-Out Summary Across All 7 Failures (Mean / Std / Min / Max)**")
        st.dataframe(lofo_sum, hide_index=True, **_DF_KW)
        fig_lofo = px.box(
            lofo_res,
            x="model",
            y="pr_auc",
            points="all",
            color="model",
            color_discrete_sequence=[AMBER, TEAL, RED],
            title="LOFO PR-AUC Spread Across All 7 Failure Runs",
        )
        style_plotly(fig_lofo, height=350)
        st.plotly_chart(fig_lofo, **_CHART_KW)
        st.markdown("**Per-Fold LOFO Breakdown**")
        st.dataframe(lofo_res, hide_index=True, **_DF_KW)

    with t4:
        st.markdown("**Error Breakdown by Failure Run (TP, FP, FN, TN, False Alarms, Lead Time)**")
        st.dataframe(err_df, hide_index=True, **_DF_KW)
        st.caption(f"Classifier selection on Validation PR-AUC only: {meta['val_pr_auc_comparison']}")


def render_inspection_planner(art: dict[str, Any]) -> None:
    """Page 5: Inspection Planner with live budget sliders and NFR-02 cost assumptions."""
    st.subheader("🧰 Inspection Planner & Technician-Hour Simulation")
    cfg = art["config"]
    meta = art["metadata"]
    scored = art["scored_df"]
    events = art["events_df"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        scope = st.selectbox("Simulation Scope", ["Holdout (Failure 7)", "Validation + Holdout (Failures 6-7)"], index=1)
    with c2:
        tech_cap = st.slider("Technician Hours / Day (Cap)", min_value=1.5, max_value=16.0, value=float(cfg["technician_hours_per_day"]), step=0.5)
    with c3:
        insp_hrs = st.slider("Hours / Inspection (ASSUMPTION)", min_value=0.5, max_value=4.0, value=float(cfg["inspection_hours_per_alert"]), step=0.25)
    with c4:
        hor_note = st.slider("Horizon Note (h, re-run CLI to retrain)", min_value=4, max_value=24, value=int(cfg["horizon_hours"]), step=2)

    st.info(
        f"**Visible Assumptions (NFR-02):** Technician hours per inspection = **{insp_hrs:.2f} h (ASSUMPTION)** | "
        f"Daily budget cap = **{tech_cap:.1f} h/day** | "
        f"Illustrative labor cost = **\\${cfg.get('cost_per_technician_hour_usd', 60):.0f}/h (ASSUMPTION)** | "
        f"Illustrative unscheduled fault cost = **\\${cfg.get('cost_per_missed_fault_usd', 2500):.0f}/fault (ASSUMPTION)**. "
        "Inspections create an *inspection opportunity* (>=1h before fault) — we never claim failures are prevented."
    )

    if scope.startswith("Holdout"):
        sim_df = scored[(scored["split"] == "holdout") & (~scored["is_excluded"]) & (scored["censoring_flag"] == 0)]
    else:
        sim_df = scored[(scored["split"].isin(["validation", "holdout"])) & (~scored["is_excluded"]) & (scored["censoring_flag"] == 0)]

    run_ids = set(sim_df["run_id"].unique().tolist())
    f_list = [pd.Timestamp(r["failure_timestamp"]) for _, r in events.iterrows() if int(r["episode_id"]) in run_ids]

    sim_res = simulate_three_policies(
        sim_df,
        f_list,
        float(meta["thresholds"]["baseline"]),
        float(meta["thresholds"]["classifier"]),
        cfg,
        technician_hours_per_day=tech_cap,
        inspection_hours_per_alert=insp_hrs,
        horizon_hours=float(hor_note),
    )

    if not sim_res.empty:
        # Highlight policy with highest opportunities, tie-break lowest total cost
        best_idx = int(
            sim_res.sort_values(
                ["failures_with_opportunity_1h", "estimated_total_cost_usd"],
                ascending=[False, True],
            ).index[0]
        )
        cols = st.columns(3)
        for idx, (_, row) in enumerate(sim_res.iterrows()):
            is_best = idx == best_idx
            cls = "policy-card policy-card-best" if is_best else "policy-card"
            tag = " <span class='badge badge-teal'>BEST TRADE-OFF</span>" if is_best else ""
            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="{cls}">
                        <div style="font-weight:700; font-size:1.02rem; margin-bottom:10px;">{row['policy']}{tag}</div>
                        <div><b>Inspections Done:</b> {int(row['inspections_done'])} ({row['hours_used']} h)</div>
                        <div><b>Inspection Opportunities (>=1h):</b> {int(row['failures_with_opportunity_1h'])} / {int(row['total_failures'])}</div>
                        <div><b>Failures Missed:</b> {int(row['failures_missed'])}</div>
                        <div><b>Unnecessary Inspections:</b> {int(row['unnecessary_inspections'])} ({row['wasted_hours']} wasted h)</div>
                        <hr style="border-color:rgba(232,241,242,0.12); margin:10px 0;">
                        <div><b>Est. Labor Cost:</b> &#36;{row['estimated_labor_cost_usd']:,.0f}</div>
                        <div><b>Est. Missed-Fault Cost:</b> &#36;{row['estimated_missed_fault_cost_usd']:,.0f}</div>
                        <div style="font-size:1.05rem; margin-top:4px;"><b>Est. Total:</b> &#36;{row['estimated_total_cost_usd']:,.0f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("---")
    st.markdown("**Precomputed 7-Fold Leave-One-Failure-Out Schedule Summary (Default Config)**")
    st.dataframe(art["schedule_lofo"], hide_index=True, **_DF_KW)


def render_data_and_events(art: dict[str, Any]) -> None:
    """Page 6: Data quality, missing values, sensor distributions, and event timeline."""
    st.subheader("🔎 Data Quality, Sensor Distributions & Events")
    clean = art["cleaning_log"]["cleaning"]
    gap = art["cleaning_log"]["resampling_and_gaps"]
    feat_log = art["cleaning_log"]["features"]
    events = art["events_df"]
    sensor_cols = tuple(art["model_bundle"]["sensor_cols"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Dropped Empty Sensor", ", ".join(clean["dropped_empty_sensors"]) or "None", "100% null in raw CSV", AMBER)
    with c2:
        kpi_card("Short Gaps Filled", f"{gap['short_gap_values_filled']}", f"Forward-fill <= {gap['short_gap_fill_hours']}h only", TEAL)
    with c3:
        kpi_card("Long Gaps Preserved", f"{gap['long_gap_missing_remaining']}", "Handled natively as NaN", AMBER)
    with c4:
        kpi_card("Processed File Size", f"{art['cleaning_log']['processed_file_mb']} MB", f"{feat_log['feature_count']} model features", TEAL)

    miss_dict = clean["missing_values_per_sensor"]
    miss_df = pd.DataFrame(
        [{"sensor": k, "missing_raw_rows": v} for k, v in miss_dict.items() if v > 0]
    ).sort_values("missing_raw_rows", ascending=False)

    col_m, col_d = st.columns(2)
    with col_m:
        fig_m = px.bar(
            miss_df.head(15),
            x="sensor",
            y="missing_raw_rows",
            color="missing_raw_rows",
            color_continuous_scale=[[0, TEAL], [1, RED]],
            title="Top 15 Sensors by Raw Missing Readings (Out of 220,320)",
        )
        style_plotly(fig_m, height=340)
        st.plotly_chart(fig_m, **_CHART_KW)

    with col_d:
        sensor_df = load_processed_sensor_values(sensor_cols)
        chosen_s = st.selectbox("Inspect Sensor Distribution (NORMAL Intervals)", sensor_cols, index=0)
        valid_vals = sensor_df.loc[~sensor_df["is_excluded"], chosen_s].dropna()
        fig_h = px.histogram(
            valid_vals,
            nbins=45,
            color_discrete_sequence=[TEAL],
            title=f"Distribution of {chosen_s} (Sensor meaning: not documented)",
            labels={"value": chosen_s},
        )
        style_plotly(fig_h, height=280)
        st.plotly_chart(fig_h, **_CHART_KW)

    st.markdown("**Failure & Recovery Episode Timeline (`pump_events.csv`)**")
    st.dataframe(events, hide_index=True, **_DF_KW)

    ig_df = load_ignored_periods_log(art["config"].get("paths", {}).get("ignored_periods", "outputs/ignored_periods.csv"))
    if not ig_df.empty:
        st.warning("Supervisor-marked ignored periods exist (excluded on next `python run_all.py`):")
        st.dataframe(ig_df, hide_index=True, **_DF_KW)


def render_upload(art: dict[str, Any]) -> None:
    """Page 7: Upload sensor.csv-layout CSV, validate, and score safely."""
    st.subheader("📤 Upload & Score Pump Sensor CSV")
    st.caption("Upload a CSV matching the Kaggle `sensor.csv` layout. Missing sensors or gaps trigger a data-quality warning and still score.")

    sample_path = resolve_path("data/processed/sample_sensor_slice.csv")
    if sample_path.exists():
        st.download_button(
            "Download Real Sample Slice (360 real 1-min rows)",
            data=sample_path.read_bytes(),
            file_name="sample_sensor_slice.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Choose a CSV file (`sensor.csv` format)", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV above, or download the real 360-row sample slice and upload it to test live scoring.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
        bundle = art["model_bundle"]
        cfg = art["config"]
        feat_df, warnings_list = prepare_inference_features(
            raw_df,
            bundle["sensor_cols"],
            bundle["feature_cols"],
            cfg,
        )
    except Exception as exc:
        st.error(f"Upload validation failed: {exc}")
        return

    for w in warnings_list:
        st.warning(w)

    valid_mask = ~feat_df["is_excluded"]
    if not valid_mask.any():
        st.error("All uploaded intervals were BROKEN/RECOVERING or empty; no NORMAL prediction rows available to score.")
        return

    valid_df = feat_df.loc[valid_mask].copy()
    clf = bundle["best_classifier"]
    cal = bundle["calibrator"]
    thr = float(bundle["thresholds"]["classifier"])

    risks = clf.predict_proba(valid_df[bundle["feature_cols"]])[:, 1]
    confs = cal.predict_confidence(risks)
    valid_df["risk"] = np.round(risks, 4)
    valid_df["confidence"] = np.round(confs, 4)
    valid_df["alert"] = valid_df["risk"] >= thr

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Scored 10m Bins", f"{len(valid_df)}", f"Excluded outages: {int(feat_df['is_excluded'].sum())}")
    with c2:
        kpi_card("Peak Estimated Risk", f"{valid_df['risk'].max():.4f}", f"Alert threshold: {thr:.4f}", RED if valid_df["risk"].max() >= thr else TEAL)
    with c3:
        kpi_card("Alert Intervals", f"{int(valid_df['alert'].sum())}", "Confidence: based on few failures", AMBER)

    fig_u = go.Figure()
    fig_u.add_trace(go.Scatter(x=valid_df["timestamp"], y=valid_df["risk"], mode="lines+markers", name="Risk", line=dict(color=TEAL)))
    fig_u.add_hline(y=thr, line_dash="dash", line_color=AMBER, annotation_text="Threshold")
    style_plotly(fig_u, height=320)
    st.plotly_chart(fig_u, **_CHART_KW)

    peak_row = valid_df.loc[valid_df["risk"].idxmax()]
    top5 = get_top_contributing_sensors(
        peak_row,
        bundle["sensor_cols"],
        bundle["sensor_perm_importance"],
        bundle["sensor_baseline_stats"],
        top_k=5,
    )
    st.markdown(f"**Top 5 Contributing Sensors at Peak Risk ({peak_row['timestamp']})**")
    st.dataframe(pd.DataFrame(top5), hide_index=True, **_DF_KW)


def main() -> None:
    inject_custom_css()
    try:
        art = load_artifacts()
    except Exception as exc:
        st.error(f"Required processed model/output artifacts could not be loaded: {exc}")
        return

    cfg = art["config"]
    meta = art["metadata"]

    pages = [
        "🏠 Overview",
        "▶️ Live Replay",
        "🚨 Alerts",
        "📊 Model Evaluation",
        "🧰 Inspection Planner",
        "🔎 Data and Events",
        "📤 Upload",
    ]

    with st.sidebar:
        st.markdown("### 🛠️ ML-10 Navigation")
        choice = st.radio("Go to", pages, label_visibility="collapsed")
        st.divider()
        st.caption(f"**Model Version:** `{meta['model_version']}`")
        st.caption(f"**Selected Classifier:** {meta['best_classifier']}")
        st.caption(f"**Horizon:** {cfg['horizon_hours']} h | **Tech Cap:** {cfg['technician_hours_per_day']} h/day")
        st.caption("**Data:** `PUMP_01` (Real Kaggle Sensor Data)")

    render_hero(meta, cfg)

    if choice == "🏠 Overview":
        render_overview(art)
    elif choice == "▶️ Live Replay":
        render_live_replay(art)
    elif choice == "🚨 Alerts":
        render_alerts(art)
    elif choice == "📊 Model Evaluation":
        render_evaluation(art)
    elif choice == "🧰 Inspection Planner":
        render_inspection_planner(art)
    elif choice == "🔎 Data and Events":
        render_data_and_events(art)
    elif choice == "📤 Upload":
        render_upload(art)

    st.markdown(
        """
        <div class="footer-box">
            <span>Student Developer — Team 4 | ML-10 Workshop Machine Failure Forecaster</span>
            <span>Advisory alerts & inspection planning only — no automated equipment control.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

"""Append-only supervisor audit log and ignored-period management (FR-05, NFR-03)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import resolve_path

AUDIT_COLUMNS = [
    "logged_at_utc",
    "alert_id",
    "alert_timestamp",
    "action",
    "supervisor_note",
    "planned_maintenance_event",
    "risk",
    "confidence",
]

IGNORED_COLUMNS = ["start_ts", "end_ts", "reason", "created_at_utc", "user"]


def load_audit_log(path: str | Path = "outputs/audit_log.csv") -> pd.DataFrame:
    """Load append-only audit log CSV or return an empty template DataFrame."""
    p = resolve_path(path)
    if not p.exists():
        return pd.DataFrame(columns=AUDIT_COLUMNS)
    df = pd.read_csv(p)
    for c in AUDIT_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    return df[AUDIT_COLUMNS]


def append_audit_entry(
    alert_id: str,
    alert_timestamp: str,
    action: str,
    supervisor_note: str,
    planned_maintenance_event: str = "",
    risk: float | None = None,
    confidence: float | None = None,
    path: str | Path = "outputs/audit_log.csv",
) -> pd.DataFrame:
    """Append one supervisor decision (acknowledge, dismiss, maintenance note) to CSV."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame(
        [
            {
                "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "alert_id": alert_id,
                "alert_timestamp": alert_timestamp,
                "action": action,
                "supervisor_note": supervisor_note.strip(),
                "planned_maintenance_event": planned_maintenance_event.strip(),
                "risk": "" if risk is None else round(float(risk), 4),
                "confidence": "" if confidence is None else round(float(confidence), 4),
            }
        ]
    )
    write_header = not p.exists() or p.stat().st_size == 0
    new_row.to_csv(p, mode="a", header=write_header, index=False)
    return load_audit_log(p)


def load_ignored_periods_log(path: str | Path = "outputs/ignored_periods.csv") -> pd.DataFrame:
    """Load supervisor-marked ignored periods (e.g., planned shutdowns)."""
    p = resolve_path(path)
    if not p.exists():
        return pd.DataFrame(columns=IGNORED_COLUMNS)
    df = pd.read_csv(p)
    for c in IGNORED_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    return df[IGNORED_COLUMNS]


def append_ignored_period(
    start_ts: str,
    end_ts: str,
    reason: str,
    user: str = "Supervisor",
    path: str | Path = "outputs/ignored_periods.csv",
) -> pd.DataFrame:
    """Append an ignored interval (excluded on retraining) and log it."""
    s_ts = pd.to_datetime(start_ts)
    e_ts = pd.to_datetime(end_ts)
    if e_ts <= s_ts:
        raise ValueError("End timestamp must be strictly after start timestamp.")

    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame(
        [
            {
                "start_ts": str(s_ts),
                "end_ts": str(e_ts),
                "reason": reason.strip() or "Planned closure / unusual day",
                "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "user": user.strip() or "Supervisor",
            }
        ]
    )
    write_header = not p.exists() or p.stat().st_size == 0
    new_row.to_csv(p, mode="a", header=write_header, index=False)
    return load_ignored_periods_log(p)

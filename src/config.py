"""Configuration loading and validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration and validate required numeric parameters."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    required_keys = [
        "horizon_hours",
        "resample_minutes",
        "alert_cooldown_hours",
        "technician_hours_per_day",
        "inspection_hours_per_alert",
        "withheld_failure_index",
        "random_seed",
        "max_false_alarms_per_day",
    ]
    for key in required_keys:
        if key not in cfg:
            raise KeyError(f"Missing required config key: {key}")

    if cfg["horizon_hours"] <= 0:
        raise ValueError("horizon_hours must be positive")
    if cfg["resample_minutes"] <= 0:
        raise ValueError("resample_minutes must be positive")
    if cfg["technician_hours_per_day"] < 0:
        raise ValueError("technician_hours_per_day must be non-negative")
    if cfg["inspection_hours_per_alert"] <= 0:
        raise ValueError("inspection_hours_per_alert must be positive")

    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_withheld_index(config: dict[str, Any], num_failures: int) -> int:
    """Resolve withheld_failure_index (supports -1 for last failure or 0-based index)."""
    if num_failures <= 0:
        raise ValueError("num_failures must be positive")
    raw_idx = int(config["withheld_failure_index"])
    idx = num_failures + raw_idx if raw_idx < 0 else raw_idx
    if idx < 0 or idx >= num_failures:
        raise ValueError(
            f"withheld_failure_index={raw_idx} resolves to {idx}, "
            f"which is out of range for {num_failures} failures"
        )
    return idx

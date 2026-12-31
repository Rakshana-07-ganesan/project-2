"""Time-ordered failure-run splits, baseline/classifier/anomaly models, calibration, and saving."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_withheld_index, resolve_path

MODEL_VERSION = "ml10-v1.0.0"


class UsageAgeBaseline:
    """Empirical failure-rate baseline bucketed by operating_hours on training data."""

    def __init__(self, n_bins: int = 10) -> None:
        self.n_bins = n_bins
        self.bin_edges_: np.ndarray = np.array([0.0, 1.0])
        self.bin_rates_: np.ndarray = np.array([0.01])

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "UsageAgeBaseline":
        hours = np.asarray(df["operating_hours"], dtype=np.float64)
        hours = np.nan_to_num(hours, nan=0.0)
        y_arr = np.asarray(y, dtype=np.float64)

        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        edges = np.unique(np.quantile(hours, qs))
        if len(edges) < 2:
            edges = np.array([float(hours.min()) - 1e-6, float(hours.max()) + 1e-6])
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf

        bin_idx = np.digitize(hours, edges[1:-1], right=False)
        n_buckets = len(edges) - 1
        rates = np.zeros(n_buckets, dtype=np.float64)
        global_rate = (y_arr.sum() + 0.5) / (len(y_arr) + 1.0)
        for b in range(n_buckets):
            m = bin_idx == b
            if m.sum() > 0:
                rates[b] = (y_arr[m].sum() + 0.5) / (m.sum() + 1.0)
            else:
                rates[b] = global_rate

        self.bin_edges_ = edges
        self.bin_rates_ = np.clip(rates, 1e-4, 1.0 - 1e-4)
        return self

    def predict_risk(self, df: pd.DataFrame) -> np.ndarray:
        hours = np.asarray(df["operating_hours"], dtype=np.float64)
        hours = np.nan_to_num(hours, nan=0.0)
        bin_idx = np.digitize(hours, self.bin_edges_[1:-1], right=False)
        bin_idx = np.clip(bin_idx, 0, len(self.bin_rates_) - 1)
        return self.bin_rates_[bin_idx]


class IsolationForestRisk:
    """IsolationForest trained on NORMAL (label==0) training rows, scaled to [0, 1] risk."""

    def __init__(self, random_seed: int = 42, n_estimators: int = 150) -> None:
        self.random_seed = random_seed
        self.n_estimators = n_estimators
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        self.iso = IsolationForest(
            n_estimators=n_estimators,
            contamination="auto",
            random_state=random_seed,
            n_jobs=-1,
        )
        self.center_: float = 0.0
        self.scale_: float = 1.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "IsolationForestRisk":
        y_arr = np.asarray(y)
        normal_mask = y_arr == 0
        X_fit = X.loc[normal_mask] if normal_mask.any() else X
        X_imp = self.imputer.fit_transform(X_fit)
        X_sc = self.scaler.fit_transform(X_imp)
        self.iso.fit(X_sc)

        raw = -self.iso.decision_function(X_sc)
        self.center_ = float(np.median(raw))
        p95 = float(np.quantile(raw, 0.95))
        self.scale_ = max(p95 - self.center_, 1e-4)
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        X_imp = self.imputer.transform(X)
        X_sc = self.scaler.transform(X_imp)
        raw = -self.iso.decision_function(X_sc)
        z = np.clip((raw - self.center_) / self.scale_, -12.0, 12.0)
        # Sigmoid scaled so median normal ~ 0.25 and p95 ~ 0.73
        return 1.0 / (1.0 + np.exp(-(z - 1.0)))


class SigmoidCalibrator:
    """Validation-fitted sigmoid calibrator (Platt scaling) for confidence estimates."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(max_iter=1000)
        self.is_fitted_: bool = False

    def fit(self, raw_probs: np.ndarray, y: np.ndarray) -> "SigmoidCalibrator":
        y_arr = np.asarray(y, dtype=int)
        if len(np.unique(y_arr)) < 2:
            self.is_fitted_ = False
            return self
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        self.lr.fit(logits, y_arr)
        self.is_fitted_ = True
        return self

    def predict_confidence(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        if not self.is_fitted_:
            return p
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return self.lr.predict_proba(logits)[:, 1]


def make_splits(
    features_df: pd.DataFrame,
    events_df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Split evaluable rows by failure run in strict chronological order."""
    num_failures = len(events_df)
    if num_failures < 3:
        raise ValueError(f"Need at least 3 failure runs for train/val/holdout split, got {num_failures}.")

    holdout_run = get_withheld_index(config, num_failures)
    if holdout_run >= 2:
        val_run = holdout_run - 1
        train_runs = [r for r in range(num_failures) if r < val_run]
    elif holdout_run == 1:
        val_run = 0
        train_runs = [0]
    else:
        val_run = 1
        train_runs = [r for r in range(2, num_failures)]

    evaluable = (~features_df["is_excluded"]) & (features_df["censoring_flag"] == 0)

    train_df = features_df.loc[evaluable & features_df["run_id"].isin(train_runs)].copy()
    val_df = features_df.loc[evaluable & (features_df["run_id"] == val_run)].copy()
    holdout_df = features_df.loc[evaluable & (features_df["run_id"] == holdout_run)].copy()

    return {
        "num_failures": num_failures,
        "train_runs": train_runs,
        "val_run": val_run,
        "holdout_run": holdout_run,
        "train_df": train_df,
        "val_df": val_df,
        "holdout_df": holdout_df,
        "evaluable_mask": evaluable,
    }


def build_classifier(kind: str, random_seed: int) -> Any:
    """Instantiate candidate classifier ('histgb' or 'rf')."""
    if kind == "histgb":
        return HistGradientBoostingClassifier(
            class_weight="balanced",
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=30,
            l2_regularization=5.0,
            max_features=0.5,
            random_state=random_seed,
        )
    if kind == "rf":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=6,
                        min_samples_leaf=20,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown classifier kind: {kind}")


def compute_sensor_baseline_stats(
    train_df: pd.DataFrame, sensor_cols: list[str]
) -> dict[str, dict[str, float]]:
    """Compute healthy (label==0) mean and std per sensor from training split only."""
    healthy = train_df.loc[train_df["label"] == 0, sensor_cols]
    if healthy.empty:
        healthy = train_df[sensor_cols]
    stats: dict[str, dict[str, float]] = {}
    for c in sensor_cols:
        col = healthy[c].dropna()
        if col.empty:
            stats[c] = {"mean": 0.0, "std": 1.0}
        else:
            s = float(col.std())
            stats[c] = {"mean": float(col.mean()), "std": s if s > 1e-6 else 1.0}
    return stats


def compute_sensor_permutation_importance(
    model: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    feature_cols: list[str],
    sensor_cols: list[str],
    random_seed: int,
) -> dict[str, float]:
    """Compute validation permutation importance and aggregate per base sensor."""
    if len(np.unique(y_val)) < 2 or len(X_val) < 10:
        return {s: 1.0 / max(1, len(sensor_cols)) for s in sensor_cols}

    perm = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=3,
        random_state=random_seed,
        n_jobs=-1,
    )
    imp_mean = np.maximum(perm.importances_mean, 0.0)

    sensor_scores = {s: 0.0 for s in sensor_cols}
    for feat_name, val in zip(feature_cols, imp_mean):
        for s in sensor_cols:
            if feat_name == s or feat_name.startswith(f"{s}_"):
                sensor_scores[s] += float(val)
                break

    total = sum(sensor_scores.values())
    if total <= 0.0:
        return {s: 1.0 / max(1, len(sensor_cols)) for s in sensor_cols}
    return {s: round(v / total, 6) for s, v in sensor_scores.items()}


def get_top_contributing_sensors(
    row: pd.Series,
    sensor_cols: list[str],
    sensor_importance: dict[str, float],
    baseline_stats: dict[str, dict[str, float]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Combine permutation importance with sensor z-deviation at a timestamp."""
    items: list[dict[str, Any]] = []
    for s in sensor_cols:
        imp = float(sensor_importance.get(s, 0.0))
        st = baseline_stats.get(s, {"mean": 0.0, "std": 1.0})
        val = row.get(s, np.nan)
        if pd.isna(val):
            z_dev = 0.0
            val_clean = None
        else:
            z_dev = abs(float(val) - st["mean"]) / st["std"]
            val_clean = round(float(val), 4)
        score = (imp + 1e-4) * (1.0 + min(z_dev, 10.0))
        items.append(
            {
                "sensor": s,
                "score": round(score, 6),
                "perm_weight": round(imp, 5),
                "z_deviation": round(z_dev, 3),
                "value": val_clean,
                "baseline_mean": round(st["mean"], 4),
            }
        )
    items.sort(key=lambda d: d["score"], reverse=True)
    return items[:top_k]


def train_all_models(
    features_df: pd.DataFrame,
    events_df: pd.DataFrame,
    feature_cols: list[str],
    sensor_cols: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Train Models A, B (HistGB vs RF chosen on val PR-AUC), C, and calibrator."""
    seed = int(config["random_seed"])
    splits = make_splits(features_df, events_df, config)
    train_df = splits["train_df"]
    val_df = splits["val_df"]

    X_train = train_df[feature_cols]
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = val_df[feature_cols]
    y_val = val_df["label"].to_numpy(dtype=int)

    # Model A: Usage-age baseline
    baseline = UsageAgeBaseline(n_bins=10).fit(train_df, y_train)

    # Model B: HistGradientBoostingClassifier vs RandomForestClassifier on Val PR-AUC
    histgb = build_classifier("histgb", seed)
    histgb.fit(X_train, y_train)
    p_val_histgb = histgb.predict_proba(X_val)[:, 1]
    pr_histgb = float(average_precision_score(y_val, p_val_histgb)) if len(np.unique(y_val)) > 1 else 0.0

    rf = build_classifier("rf", seed)
    rf.fit(X_train, y_train)
    p_val_rf = rf.predict_proba(X_val)[:, 1]
    pr_rf = float(average_precision_score(y_val, p_val_rf)) if len(np.unique(y_val)) > 1 else 0.0

    if pr_histgb >= pr_rf:
        best_clf_name = "HistGradientBoostingClassifier"
        best_clf_kind = "histgb"
        best_clf = histgb
        p_val_best = p_val_histgb
    else:
        best_clf_name = "RandomForestClassifier"
        best_clf_kind = "rf"
        best_clf = rf
        p_val_best = p_val_rf

    # Model C: IsolationForest on NORMAL (label==0) training rows
    anomaly = IsolationForestRisk(random_seed=seed).fit(X_train, y_train)

    # Confidence calibration on validation split ONLY (never holdout)
    calibrator = SigmoidCalibrator().fit(p_val_best, y_val)

    baseline_stats = compute_sensor_baseline_stats(train_df, sensor_cols)
    perm_imp = compute_sensor_permutation_importance(
        best_clf, X_val, y_val, feature_cols, sensor_cols, seed
    )

    return {
        "model_version": MODEL_VERSION,
        "splits": splits,
        "baseline_model": baseline,
        "best_classifier_name": best_clf_name,
        "best_classifier_kind": best_clf_kind,
        "best_classifier": best_clf,
        "val_pr_auc_comparison": {
            "HistGradientBoostingClassifier": round(pr_histgb, 5),
            "RandomForestClassifier": round(pr_rf, 5),
        },
        "anomaly_model": anomaly,
        "calibrator": calibrator,
        "feature_cols": feature_cols,
        "sensor_cols": sensor_cols,
        "sensor_baseline_stats": baseline_stats,
        "sensor_perm_importance": perm_imp,
    }


def save_model_artifacts(
    bundle: dict[str, Any],
    thresholds: dict[str, float],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Save best_model.joblib and model_metadata.json."""
    paths = config.get("paths", {})
    model_path = resolve_path(paths.get("model_file", "models/best_model.joblib"))
    meta_path = resolve_path(paths.get("model_metadata", "models/model_metadata.json"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    splits = bundle["splits"]
    train_df = splits["train_df"]
    val_df = splits["val_df"]
    holdout_df = splits["holdout_df"]

    save_obj = {
        "model_version": bundle["model_version"],
        "best_classifier_name": bundle["best_classifier_name"],
        "best_classifier_kind": bundle["best_classifier_kind"],
        "best_classifier": bundle["best_classifier"],
        "baseline_model": bundle["baseline_model"],
        "anomaly_model": bundle["anomaly_model"],
        "calibrator": bundle["calibrator"],
        "thresholds": thresholds,
        "feature_cols": bundle["feature_cols"],
        "sensor_cols": bundle["sensor_cols"],
        "sensor_baseline_stats": bundle["sensor_baseline_stats"],
        "sensor_perm_importance": bundle["sensor_perm_importance"],
        "confidence_label": "estimated confidence, based on only a few failures",
    }
    joblib.dump(save_obj, model_path, compress=3)

    metadata = {
        "model_version": bundle["model_version"],
        "best_classifier": bundle["best_classifier_name"],
        "val_pr_auc_comparison": bundle["val_pr_auc_comparison"],
        "thresholds": thresholds,
        "confidence_label": "estimated confidence, based on only a few failures",
        "splits": {
            "train_runs": splits["train_runs"],
            "val_run": splits["val_run"],
            "holdout_run": splits["holdout_run"],
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "holdout_rows": int(len(holdout_df)),
            "training_date_range": [
                str(train_df["timestamp"].min()),
                str(train_df["timestamp"].max()),
            ],
            "validation_date_range": [
                str(val_df["timestamp"].min()),
                str(val_df["timestamp"].max()),
            ],
            "holdout_date_range": [
                str(holdout_df["timestamp"].min()),
                str(holdout_df["timestamp"].max()),
            ],
        },
        "config": config,
        "feature_count": len(bundle["feature_cols"]),
        "feature_list": bundle["feature_cols"],
        "sensor_count": len(bundle["sensor_cols"]),
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata

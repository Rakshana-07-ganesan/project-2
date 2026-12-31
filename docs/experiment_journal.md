# Experiment Journal (`docs/experiment_journal.md`)

Chronological log of engineering choices, observed results, and fixes during development on Python `3.14.4`, `pandas 3.1.2`, `numpy 2.5.3`, and `scikit-learn 1.10.0`.

## Entry 1 — Raw Dataset Verification & Causal Resampling
- **Observation:** `data/raw/sensor.csv` (`118.31 MB`) contains `220,320` 1-minute rows (`2018-04-01` to `2018-08-31`), `52` sensor columns, `7` `BROKEN` timestamps, and `14,477` `RECOVERING` rows. `sensor_15` is 100% null (`220,320` nulls) and was dropped.
- **Decision:** Resampled using `closed='right', label='right'` at `10`-minute intervals (`22,033` bins) and computed rolling features (`1h`, `6h`, `24h` mean/std/slope and `24h` change) strictly per `run_id` on `~is_excluded` rows. This guarantees zero future leakage (`test_no_future_leakage`) and guarantees `BROKEN`/`RECOVERING` readings never enter features (`NFR-01`).

## Entry 2 — Keeping `pump_features.csv.gz` Under 30 MB
- **Observation:** Computing 12 engineered columns across all 51 active sensors (`612` columns) produced a `36.27 MB` gzip CSV, exceeding the `30 MB` limit.
- **Decision:** Computed pairwise correlations strictly on the earliest 50% of valid `NORMAL` rows (no validation/holdout leakage). Twelve channels (`sensor_16`..`sensor_26`, `sensor_33`) had `|r| > 0.95`. Retained all 51 raw values and 51 missingness flags, omitted redundant rolling columns for those 12 channels, and formatted floats with `%.4g`. Compressed size dropped to **`22.192 MB`** (`494` model features).

## Entry 3 — Python 3.14 / Scikit-Learn 1.10 Deprecation Fixes
- **Observation:** Initial training emitted `FutureWarning: 'C' was deprecated in version 1.10` in `LogisticRegression(C=1.0)` inside `SigmoidCalibrator`, and `py_compile` flagged `SyntaxWarning` on `\$` inside normal Python strings in `app.py`.
- **Fix:** Removed explicit `C=1.0` in `SigmoidCalibrator` and escaped Markdown currency properly (`\\$` / `&#36;`). Verified `python -W error` passes cleanly on the pipeline and `app.py`.

## Entry 4 — Out-of-Sample Threshold Selection & Precision Alignment
- **Observation:** Early LOFO runs selected thresholds on in-sample training probabilities, producing overly high thresholds (`~0.95`) that suppressed all alerts on unseen folds. In addition, 5-decimal rounding of `risk_baseline` in `predictions_scored.csv.gz` caused boundary mismatches against unrounded `0.00041` thresholds.
- **Fix:** Updated `run_lofo_cv` to select fold thresholds strictly out-of-sample on an internal proxy run trained without that proxy run, and kept full floating-point precision in `predictions_scored.csv.gz` and `select_threshold_on_validation`.

## Entry 5 — Regularization vs. Regime Shift Across Months
- **Observation:** With only 5 training failures (Runs 0–4, April–June) and 494 features, unregularized trees (`max_depth=10`, `max_iter=200`) overfit April–June sensor levels and collapsed on July's Run 6 (`holdout`). Regularizing (`HistGB` `max_depth=4`, `min_samples_leaf=30`, `l2_regularization=5.0`, `max_features=0.5`; `RF` `max_depth=6`, `min_samples_leaf=20`) improved `HistGB` validation PR-AUC (`0.16385` > `0.1481` for RF) and yielded `2/7` out-of-sample detections in LOFO CV (including detecting Run 6 with `8.67 h` lead time when Run 5 is in the LOFO training set).

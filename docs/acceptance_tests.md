# Acceptance Tests (`docs/acceptance_tests.md`)

Reproducible acceptance test scenarios with exact commands.

## 1. Sensor Gap & Dropout Handling
- **Scenario:** An uploaded `sensor.csv` slice is missing 5 sensor columns (`sensor_01`..`sensor_05`) and has a 2-hour (`> 1h`) dropout in `sensor_00`.
- **Expected Result:** Pipeline emits clear data-quality warnings, preserves long gaps as `NaN` (no silent backward-fill), and `HistGradientBoostingClassifier` still produces finite risk scores.
- **Reproduce:**
  ```bash
  python -m pytest -k test_sensor_dropout_still_scores_with_warning -v
  ```

## 2. Mentor Changes Prediction Horizon (`horizon_hours`)
- **Scenario:** Mentor changes `horizon_hours` (e.g., from `12` to `6` or `24`) in `config.yaml` and reruns without touching Python code.
- **Expected Result:** Positive label counts, model training, thresholds, and evaluation tables all update automatically.
- **Reproduce:**
  ```bash
  python -m pytest -k test_config_variant_changes_results -v
  # Or end-to-end on real data with a custom config copy:
  python run_all.py --config config.yaml
  ```

## 3. Mentor Changes Inspection Budget (`technician_hours_per_day` / `inspection_hours_per_alert`)
- **Scenario:** Mentor lowers daily technician budget from `8.0 h/day` to `3.0 h/day` (in `config.yaml` or live on the **Inspection Planner** page in Streamlit).
- **Expected Result:** Daily scheduled inspections never exceed `floor(budget / inspection_hours)` (`<= 2` inspections/day at `3.0 h / 1.5 h`), prioritizing the highest-risk alerts first.
- **Reproduce:**
  ```bash
  python -m pytest -k test_technician_hour_cap_never_exceeded -v
  ```

## 4. Post-Maintenance Reset Day (`RECOVERING` -> `NORMAL`)
- **Scenario:** After a `BROKEN` event and `RECOVERING` maintenance period (e.g., `2018-07-08 00:11:00` to `00:52:00`), the pump returns to `NORMAL`.
- **Expected Result:** `BROKEN` and `RECOVERING` intervals are flagged `is_excluded=True` with `NaN` features (`NFR-01`), `operating_hours` resets near `0` when `NORMAL` resumes, and rolling windows do not carry pre-fault readings across the outage.
- **Reproduce:**
  ```bash
  python -m pytest -k "test_broken_and_recovering_excluded or test_labels_and_censoring_on_fixture" -v
  ```

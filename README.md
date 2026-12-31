# Workshop Machine Failure Forecaster (ML-10)

**"Warn early. Inspect smart."** — Team 4 | Real Kaggle Pump Sensor Data (`PUMP_01`)

An end-to-end, leak-free predictive maintenance decision-support system built with Python, scikit-learn, Plotly, and Streamlit. It forecasts whether an industrial water pump (`PUMP_01`) is expected to experience a `BROKEN` event within the next `H` hours (default `12`), estimates calibrated confidence, identifies key contributing sensors, and schedules technician inspections under daily hour caps.

## Important Scope, Safety, and Data Limits
- **Real Data Only:** Uses the public Kaggle Pump Sensor Data (`nphantawee/pump-sensor-data`, `sensor.csv`, 220,320 1-minute rows from `2018-04-01` to `2018-08-31`). No synthetic or simulated sensor data is used anywhere.
- **Single-Pump Limitation:** The dataset covers **one pump (`PUMP_01`)** with **only 7 `BROKEN` events** (so validation and withheld holdout each contain only 1 failure, making single-run holdout metrics high-variance; 7-fold Leave-One-Failure-Out CV is reported alongside holdout).
- **Advisory Only:** Outputs are **alerts**, **inspection opportunities**, and **estimated risk**. The system never claims to prevent failures and performs **no automatic shutdown or machinery control**.

## Project Structure
- `config.yaml` — All mentor-editable parameters (`horizon_hours`, `resample_minutes`, `alert_cooldown_hours`, `technician_hours_per_day`, `inspection_hours_per_alert`, `withheld_failure_index`, `max_false_alarms_per_day`).
- `src/` — Modular pipeline: `config.py`, `data_pipeline.py`, `models.py`, `evaluation.py`, `scheduling.py`, `audit.py`.
- `run_all.py` — One-command CLI to clean, engineer features, train, evaluate, simulate schedules, and run `pytest`.
- `app.py` — Dark industrial Streamlit dashboard across 7 pages (`Overview`, `Live Replay`, `Alerts`, `Model Evaluation`, `Inspection Planner`, `Data and Events`, `Upload`).
- `data/processed/` — Committed processed dataset (`pump_features.csv.gz`, 22.192 MB), events (`pump_events.csv`), and real 360-row upload sample (`sample_sensor_slice.csv`). `data/raw/` is excluded via `.gitignore`.
- `models/` — Saved model bundle (`best_model.joblib`) and `model_metadata.json`.
- `outputs/` — Evaluation tables, LOFO CV results, scheduling tables, alerts, audit log, and `test_log.txt`.
- `tests/test_pipeline.py` — 10 automated `pytest` tests covering leakage, exclusions, splits, cooldowns, budget caps, sensor dropout, and upload validation.
- `docs/` — Manifest, schema mapping, sensor notes, use case, traceability, experiment journal, AI usage, results summary, acceptance tests, and viva notes.

## Quickstart
```bash
pip install -r requirements.txt
# Run Streamlit app immediately using committed processed data & model (no raw CSV required):
streamlit run app.py

# Or re-run the full pipeline locally (requires data/raw/sensor.csv):
python run_all.py
```

## Key Results Summary (Default Config: `horizon_hours=12`, `technician_hours_per_day=8.0`)
- **Classifier Selected on Validation PR-AUC:** `HistGradientBoostingClassifier` (Val PR-AUC `0.16385` vs `RandomForestClassifier` `0.1481`).
- **Validation (Run 6, 1 failure):** `HistGradientBoostingClassifier` achieved `0.9191` false alarms/day (within `<= 1.0/day` target), PR-AUC `0.1638`, ROC-AUC `0.5816`.
- **Withheld Holdout (Run 7, 1 failure):** `HistGradientBoostingClassifier` achieved `0.6844` false alarms/day (12 alerts, 0/1 failure detected due to July regime shift from Runs 0–4); `Usage-Age Baseline` fired 64 alerts (`3.54` false alarms/day); `IsolationForest` achieved ROC-AUC `0.6147` (`0.5133` FA/day).
- **7-Fold LOFO CV (All 7 Failures):** `Classifier` detected **2/7** failures out-of-sample (mean lead time `7.34 h`, mean PR-AUC `0.1095`), `IsolationForest` detected **2/7** (mean lead time `3.17 h`), and `Usage-Age Baseline` detected **0/7** (`0.0893` mean PR-AUC).

See [DEPLOY.md](DEPLOY.md) for simple GitHub + Streamlit Community Cloud deployment instructions.

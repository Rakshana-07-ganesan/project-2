# Viva & Review Notes (`docs/viva_notes.md`)

Simple-English walkthrough for project review and viva defense.

## 1. How the System Works (End-to-End)
1. **Clean & Resample (`src/data_pipeline.py`):** Reads 1-minute readings from `data/raw/sensor.csv` (`220,320` rows, `52` sensors), drops `sensor_15` (100% empty), and masks all `BROKEN` and `RECOVERING` rows so fault/repair states never leak into features (`NFR-01`). Readings are averaged into 10-minute bins using `closed='right', label='right'` (meaning bin `t` only looks at `<= t`), short gaps up to 1 hour are forward-filled within each run, and longer gaps remain `NaN`.
2. **Feature Engineering & Labeling (`src/data_pipeline.py`):** Builds `494` strictly causal features (current values, missing flags, `operating_hours` since last recovery, `missing_count`, and backward `1h`/`6h`/`24h` rolling mean, std, slope, and 24h change). A row is labeled `1` if a `BROKEN` event starts within the next `horizon_hours` (`12h`), `0` otherwise, and censored (`censoring_flag=1`) if the horizon extends past the end of the dataset without an observed failure.
3. **Time-Ordered Splits & Models (`src/models.py`):** Splits by failure run chronologically: Runs 0–4 for training (`12,203` rows, 5 failures), Run 5 for validation (`470` rows, 1 failure), and Run 6 as the withheld holdout (`2,525` rows, 1 failure). Compares `UsageAgeBaseline` (Model A), `HistGradientBoostingClassifier` vs `RandomForestClassifier` chosen on validation PR-AUC (Model B), and `IsolationForest` trained on healthy `NORMAL` rows (Model C). `HistGradientBoostingClassifier` won validation PR-AUC (`0.16385` vs `0.1481`) and natively handles `NaN` long gaps. Confidence is sigmoid-calibrated on validation only.
4. **Evaluation & Inspection Simulation (`src/evaluation.py`, `src/scheduling.py`):** Chooses the alert threshold on validation to respect `max_false_alarms_per_day <= 1.0`, merges repeated triggers closer than `alert_cooldown_hours` (`6h`), runs 7-fold Leave-One-Failure-Out CV across all 7 failures, and simulates 3 inspection policies under the daily `8.0 h/day` cap.
5. **Interactive App (`app.py`):** 7-page dark industrial Streamlit dashboard running solely on the compact processed files (`22.192 MB`) and saved model—no raw CSV required in deployment.

## 2. Why Each Design Choice Was Made
- **Why 10-minute causal resampling?** Compresses 220k noisy 1-min rows by 10x, keeps `pump_features.csv.gz` under 30 MB (`22.192 MB`), and `closed='right', label='right'` eliminates future leakage.
- **Why PR-AUC instead of Accuracy?** Only `2.46%` of rows (`504 / 20,505`) are positive; a trivial all-zero model gets `97.5%` accuracy. PR-AUC focuses directly on precision and recall of rare pre-fault windows.
- **Why HistGradientBoostingClassifier?** Handles missing sensor gaps (`NaN`) natively without artificial imputation artifacts and outperformed balanced Random Forest on validation PR-AUC (`0.16385` vs `0.1481`).
- **Why both Withheld Holdout AND 7-Fold LOFO CV?** One holdout failure is very noisy and suffers from July baseline drift; LOFO CV tests generalization across all 7 failure regimes.
- **Why cooldown merging?** Without cooldown (`6h`), consecutive 10-minute alerts for the same fault would flood technicians and inflate false-alarm counts.

## 3. How to Change Horizon and Budget Live
- **Live in the Dashboard (Budget & Assumptions):** Open the **🧰 Inspection Planner** page and drag the **Technician Hours / Day** and **Hours / Inspection** sliders; all 3 policy cards recalculate immediately.
- **Full Retrain (Horizon or Config):** Edit `horizon_hours` or `technician_hours_per_day` in `config.yaml` and run `python run_all.py`.

## 4. 15 Likely Viva Questions & Answers
1. **Why not use random train/test split?** Time-series rows 10 minutes apart are nearly identical; random splitting leaks future sensor readings from the same failure run into training and fakes near-100% accuracy.
2. **Why exclude `BROKEN` and `RECOVERING` rows?** Those states are already obvious to operators or post-fault maintenance; predicting on them is trivial and leaks post-failure states (`NFR-01`).
3. **Why did you drop `sensor_15`?** It is 100% missing (`220,320` nulls) in `data/raw/sensor.csv`.
4. **How do you handle a sensor outage longer than 1 hour?** We do NOT forward-fill past 1 hour; the value stays `NaN`, its `<sensor>_missing` flag is `1`, and `HistGradientBoostingClassifier` routes `NaN` natively.
5. **What does `censoring_flag = 1` mean?** After Failure 7 (`2018-07-25`), no further failure occurs before `2018-08-31 23:59`, so for the final `12` hours (`73` rows) we cannot observe whether a failure occurred inside `[t, t+12h]` and exclude them from metrics.
6. **Why did the classifier detect 0/1 on the single holdout but 2/7 in LOFO CV?** When trained only on Runs 0–4 (April–June), July sensor baselines shifted in Run 6; in LOFO fold 6 (which includes early-July Run 5 in training), the classifier detected Run 6 (`8.67h` lead time).
7. **Does the system prevent machine failures?** No. It provides early risk alerts and inspection opportunities (`>=1h` before fault); it never automates shutdowns or guarantees failure prevention.
8. **How is alert confidence calculated?** Logistic sigmoid (Platt scaling) fitted on validation probabilities only—explicitly labeled *"estimated confidence, based on only a few failures"*.
9. **How are the top 5 contributing sensors picked for an alert?** Validation permutation importance aggregated per sensor, weighted by how many standard deviations (`|z|`) the sensor currently deviates from its healthy training mean.
10. **Why did you omit rolling columns for 12 sensors?** Those 12 sensors (`sensor_16`–`sensor_26`, `sensor_33`) had `|r| > 0.95` on the earliest 50% of training rows; dropping their redundant rolling stats kept `pump_features.csv.gz` at `22.192 MB` (<30 MB).
11. **What prevents future leakage during feature engineering?** Right-closed/right-labeled resampling, backward-only rolling windows grouped by `run_id`, no backward-filling, and correlation/baseline/threshold fitting strictly before holdout.
12. **How does the inspection scheduler enforce the daily budget?** For each calendar day, candidate cooldown-merged alerts are sorted by descending risk and accepted only while `used_hours + inspection_hours <= technician_hours_per_day`.
13. **What happens if a supervisor logs an override or marks a shutdown day?** Overrides append to `outputs/audit_log.csv` (downloadable in UI); ignored intervals append to `outputs/ignored_periods.csv` and are excluded on retraining (`python run_all.py`).
14. **Why is `data/raw/sensor.csv` in `.gitignore`?** It is `118.31 MB` (>50 MB GitHub recommendation); Streamlit Cloud runs entirely off the committed `22.192 MB` processed file and saved model.
15. **What is the biggest weakness of this study?** Only 1 pump (`PUMP_01`) and 7 `BROKEN` events exist in the dataset, so single-failure holdout metrics have high variance and cross-machine transfer is untested.

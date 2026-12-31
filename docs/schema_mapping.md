# Schema Mapping (`docs/schema_mapping.md`)

Mapping from the Kaggle `sensor.csv` raw schema to the required ML-10 conceptual schema (`machine_id, timestamp, operating_hours, temperature, vibration, load, maintenance_event, fault_date, censoring_flag`):

| Required Field | Mapping in This Project | Notes & Handling |
|---|---|---|
| `machine_id` | Constant `"PUMP_01"` | Single industrial water pump in `sensor.csv` (not a multi-machine fleet). |
| `timestamp` | `timestamp` | Parsed with `pd.to_datetime`; resampled causally (`closed='right', label='right'`) to `10`-minute bins. |
| `operating_hours` | Derived `operating_hours` | Hours elapsed since the end of the previous `RECOVERING` period (or since `2018-04-01 00:00:00` for Run 0). Resets to `0` after each maintenance/recovery episode. |
| `temperature` | **No direct column** | `sensor.csv` uses anonymized IDs (`sensor_00`..`sensor_51`) without verified column units/labels in the file; real active sensors (`51` channels) are used directly. |
| `vibration` | **No direct column** | Same as above — no column is renamed to "vibration"; original sensor IDs are preserved. |
| `load` | **No direct column** | Same as above — no column is renamed to "load"; original sensor IDs are preserved. |
| `maintenance_event` | `machine_status == "RECOVERING"` | Treated as post-fault reset/maintenance intervals. All `BROKEN` and `RECOVERING` intervals are flagged `is_excluded=True` and excluded from model training and scoring (`NFR-01`). |
| `fault_date` | `fault_date` | Timestamp of the next `BROKEN` failure event for that run (`NaT` after Failure 7 on `2018-07-25 14:00:00`). |
| `censoring_flag` | `censoring_flag` | `1` when no later `BROKEN` event is observed and `(timestamp + horizon_hours) > data_end` (`73` valid rows at the end of `2018-08-31`), meaning the horizon label is unknown and excluded from training and scoring metrics; `0` otherwise. |

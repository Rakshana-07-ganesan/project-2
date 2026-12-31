# Data Manifest

- **Dataset Name:** Pump Sensor Data (`nphantawee/pump-sensor-data`)
- **Source URL:** `https://www.kaggle.com/datasets/nphantawee/pump-sensor-data`
- **Raw File Name:** `data/raw/sensor.csv` (118.31 MB; excluded from Git via `.gitignore`)
- **Licence:** `licence: check Kaggle dataset page` *(Student instruction: open the Kaggle dataset page above, copy the exact licence text listed under Metadata/Licence, and paste it here before final submission.)*

## Observed Raw Dataset Statistics (Verified by `run_all.py`)
- **Raw Rows:** `220,320` (1-minute intervals)
- **Date Range:** `2018-04-01 00:00:00` to `2018-08-31 23:59:00` (153 days)
- **Raw Columns:** `55` (`Unnamed: 0`, `timestamp`, `sensor_00`..`sensor_51`, `machine_status`)
- **Invalid / Duplicate Timestamps Dropped:** `0` invalid, `0` duplicate
- **Dropped 100%-Empty Columns:** `sensor_15` (`220,320` missing values)
- **Active Sensors Retained:** `51` (`sensor_00`..`sensor_51` excluding `sensor_15`)
- **`machine_status` Counts:**
  - `NORMAL`: `205,836`
  - `RECOVERING`: `14,477`
  - `BROKEN`: `7`

## Processing Summary
1. Parsed timestamps, sorted chronologically, dropped `Unnamed: 0` and 100%-null `sensor_15`.
2. Masked `BROKEN` and `RECOVERING` rows so they never enter sensor features (`NFR-01`).
3. Resampled causally (`closed='right', label='right'`) to `10`-minute intervals (`22,033` total bins: `20,578` valid `NORMAL` bins, `1,455` excluded outage bins).
4. Added per-sensor `<sensor>_missing` flags before gap filling; forward-filled only short gaps up to `1.0` hour (`6` steps) strictly within contiguous `NORMAL` runs (`44` values filled; `8,943` long-gap values preserved as `NaN`).
5. Engineered `494` causal features (`51` sensors, `51` missing flags, `operating_hours`, `missing_count`, plus `1h`/`6h`/`24h` rolling mean, std, slope, and `24h` change for `39` non-redundant sensors — `12` sensors with `|corr| > 0.95` on the earliest 50% of valid rows had redundant rolling features omitted to keep compressed size under 30 MB).
6. Saved processed dataset to `data/processed/pump_features.csv.gz` (**`22.192 MB`**), failure events to `data/processed/pump_events.csv`, and a 360-row real raw slice to `data/processed/sample_sensor_slice.csv`.

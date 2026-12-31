# Sensor Notes (`docs/sensor_notes.md`)

**Policy:** Original sensor IDs (`sensor_00` through `sensor_51`) are preserved throughout the codebase, model, and dashboard. Because the Kaggle dataset `nphantawee/pump-sensor-data` provides anonymized column names inside `sensor.csv` with no accompanying data dictionary file, **all sensor physical meanings not verified from an official primary source in the dataset are marked `not documented`**.

| Sensor ID | Documented Meaning (Source) | Raw Missing Count (of 220,320) | Pipeline Handling |
|---|---|---|---|
| `sensor_15` | not documented (Kaggle `sensor.csv` contains 100% nulls) | 220,320 (100%) | Dropped in `clean_raw_data` |
| `sensor_50` | not documented | 77,017 (34.96%) | Retained; short gaps <=1h forward-filled, long gaps preserved as NaN |
| `sensor_51` | not documented | 15,383 (6.98%) | Retained; short gaps <=1h forward-filled, long gaps preserved as NaN |
| `sensor_00` | not documented | 10,208 (4.63%) | Retained; short gaps <=1h forward-filled, long gaps preserved as NaN |
| `sensor_07` | not documented | 5,451 (2.47%) | Retained |
| `sensor_08` | not documented | 5,107 (2.32%) | Retained |
| `sensor_06` | not documented | 4,798 (2.18%) | Retained |
| `sensor_09` | not documented | 4,595 (2.09%) | Retained |
| `sensor_01` | not documented | 369 (0.17%) | Retained |
| `sensor_30` | not documented | 261 (0.12%) | Retained |
| `sensor_29`, `sensor_32`, `sensor_17`, `sensor_18`, `sensor_22`, `sensor_25`, `sensor_16`, `sensor_38`..`sensor_49`, etc. | not documented | 16 to 72 (<0.04%) | Retained |

- **Note on Redundant Rolling Features:** On the earliest 50% of valid training rows, 12 sensors (`sensor_16`–`sensor_26`, `sensor_33`) showed pairwise Pearson correlation `|r| > 0.95` with earlier channels. Their current values and missing flags are kept, while their rolling mean/std/slope/change columns were omitted to keep `data/processed/pump_features.csv.gz` at `22.192 MB` (below the 30 MB threshold).
- **Primary Source:** `nphantawee/pump-sensor-data` (`https://www.kaggle.com/datasets/nphantawee/pump-sensor-data`) — community notes sometimes speculate about tank levels, pressures, or flows, but no official manufacturer schema is included in the dataset files, so all individual channel meanings are conservatively recorded as `not documented`.

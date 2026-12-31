# Use Case Brief (ML-10): Workshop Machine Failure Forecaster

## 1. Problem Statement & User
- **Target User:** Workshop / plant **maintenance supervisor** managing scheduled technician shifts.
- **Decision Question:** Can a maintenance team generate actionable early warnings of near-term equipment faults (`H = 12` hours ahead) while handling severe class imbalance (`504` positive 10-minute intervals vs `20,001` negative intervals, `2.46%` positive rate), multi-hour sensor dropouts, and strict daily technician inspection budgets?

## 2. System Output & Workflow
1. **Risk Score & Alert:** At each 10-minute interval, the classifier outputs an estimated probability of a `BROKEN` event starting within the next `H` hours, paired with sigmoid-calibrated confidence (*"estimated confidence, based on only a few failures"*). Alerts within `alert_cooldown_hours` (`6h`) are merged to avoid alert fatigue.
2. **Root-Cause Context:** Each alert card surfaces the top 5 contributing sensors (validation permutation importance weighted by baseline z-deviation) and how long risk has remained elevated.
3. **Inspection Planning:** Candidate alerts are prioritized by descending risk under the daily technician-hour cap (`8.0 h/day`, `1.5 h/inspection` assumption) and compared against fixed 7-day calendar and usage-age baselines.
4. **Supervisor Override & Audit:** Supervisors can acknowledge, dismiss, log planned maintenance, or mark closure periods as ignored; all overrides append to `outputs/audit_log.csv`.

## 3. Explicit Exclusions & Safety Boundaries
- **No Automatic Shutdown or Control:** The software is strictly advisory; human supervisors make all maintenance and shutdown decisions.
- **No Claim of Prevention:** Metrics report **inspection opportunities** (`>= 1` hour before a fault) and **estimated risk**, never "failures prevented".
- **Scope Limits:** Built on 1 pump (`PUMP_01`) and 7 `BROKEN` events; out-of-sample generalization across seasonal/post-repair regime shifts remains challenging and requires ongoing calibration as new failures are observed.

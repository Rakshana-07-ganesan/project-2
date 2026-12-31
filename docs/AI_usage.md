# AI Usage Disclosure (`docs/AI_usage.md`)

An honest disclosure of how AI coding assistance was used in building this project:

- **Tools Used:** AI assistant (Antigravity / Gemini) for boilerplate module scaffolding, Streamlit layout/CSS styling, pytest fixture design, and documentation drafting.
- **Verification Performed by Execution:** Every line of code, data statistic, model metric, and simulation output was verified by actually executing `python run_all.py`, `python -m pytest -v`, and `streamlit run app.py --server.headless true` against the real Kaggle `sensor.csv` dataset on Python `3.14.4`.
- **Where Human / Engineering Judgement Applied:**
  - Rejected synthetic data generation; downloaded and verified the real `nphantawee/pump-sensor-data` CSV (`220,320` rows).
  - Caught and fixed two genuine ML bugs uncovered during execution: (1) in-sample threshold leakage inside LOFO CV, and (2) floating-point rounding mismatch on the `UsageAgeBaseline` threshold.
  - Refused to guess undocumented sensor physical meanings (all unverified channels remain explicitly marked `not documented`).
  - Reported honest weaknesses (0/1 holdout recall under July regime shift when trained only on April–June; 2/7 in LOFO CV).

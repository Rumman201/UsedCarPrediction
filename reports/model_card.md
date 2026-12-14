# Model Card — Used-Car Price Predictor

- **Model:** lightgbm (log-target pipeline, leak-free features)
- **Trained:** 2026-12-14T13:10:17.829560+00:00 · package v1.2.0 · rows: 6018
- **Artifact:** `H:\Projects\UsedCarPrediction\artifacts\models\20261214T131017Z_lightgbm.joblib`

## Performance (INR Lakhs)

- Hold-out MAE **1.12** · RMSE **3.18** · MAPE **14.2%** · R² **0.918**
- Out-of-fold MAE **1.16** · R² **0.894**
- Conformal 80% interval: log-space ±0.175 (hold-out empirical coverage **80.8%**, target 80%)

## Intended use / limitations

- Trained on a ~2019–2020 Indian used-car snapshot; retrain on fresh data before production pricing.
- `New_Price` is 86% missing in source data and group-imputed; predictions for rare/new models rely on fallbacks.
- Intervals are marginal (average) coverage, not conditional per segment.

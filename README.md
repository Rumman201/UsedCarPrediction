# Used car price prediction

Estimate the resale price of an Indian used car from its specifications and location. The API returns a price in rupees and lakhs along with an 80% prediction interval. The listings reflect the 2019–2020 market, so use the results for historical analysis.

[Training pipeline](src/usedcar/train.py) · [API](src/usedcar/api.py) · [Streamlit app](app/streamlit_app.py) · [Evaluation](reports/metrics.json) · [Tests](tests/)

## Run locally

Install Python 3.11 or newer and uv. From the repository root, install the dependencies and train a small baseline first.

```bash
uv sync --extra dev --extra ui
uv run pytest -q
uv run usedcar-train --no-tune --models ridge hist_gradient_boosting
uv run usedcar-api
```

Open [the API explorer](http://localhost:8000/docs) or run the request below. In another terminal, start the interface with `uv run streamlit run app/streamlit_app.py` and visit [localhost:8501](http://localhost:8501).

Run `uv run usedcar-train` for the full model comparison and tuning. The generated model stays in `artifacts/`. Historical experiments live in [legacy](legacy/).

## Model evaluation

5-fold cross-validation on the training split (out-of-fold predictions, INR Lakhs).
The top-2 CV candidates are tuned and the winner refit on all data; predictions ship
with split-conformal 80% intervals (calibrated on out-of-fold residuals, log-space
q = 0.175 → roughly ×[0.84, 1.19]; empirical hold-out coverage 80.8%). Final hold-out
(20% never seen in training/tuning): **MAE ₹1.12L · RMSE ₹3.18L · MAPE 14.2% · R² 0.918**.

| Model | CV MAE | CV MAPE | CV R² |
|---|---|---|---|
| **Stacking (untuned)** | **1.17** | **11.6%** | **0.902** |
| LightGBM (untuned) | 1.19 | 11.7% | 0.895 |
| ExtraTrees | 1.24 | 12.7% | 0.893 |
| HistGradientBoosting | 1.24 | 12.1% | 0.888 |
| RandomForest | 1.34 | 13.2% | 0.871 |
| Ridge | 1.71 | 16.4% | 0.435 |
| ElasticNet | 5.29 | 63.6% | 0.066 |

Tuned winner shipped: LightGBM (tune log-MAE 1.160 vs stacking 1.174).
Top drivers: km/year, kilometers driven, km/owner, mileage, power
(full list in `reports/metrics.json`).

## Architecture

```
data/used_cars_data.csv          raw dataset (7,253 rows; 6,018 priced)
src/usedcar/
  config.py      paths, constants, TrainConfig
  data.py        stateless parsing: Name->make/model, unit columns, Cr->Lakh,
                 region mapping, car_age, sentinel NaNs (no cross-row stats)
  features.py    FeatureBuilder transformer: per-car group-median imputation,
                 smoothed target + frequency encoding, one-hot, derived
                 features (km/owner, luxury tier, ...), logs — ALL statistics
                 learned in fit(), so CV folds never leak
  models.py      7-model zoo incl. StackingRegressor, OOF evaluation in
                 original scale, RandomizedSearchCV (capped iters for stacking)
  train.py       CLI: split -> zoo CV -> tune top-2 -> hold-out eval ->
                 refit on all data -> conformal calibration -> versioned
                 artifact (artifacts/models/<ts>_<model>.joblib) + registry
                 (artifacts/registry.jsonl) + reports/
  predict.py     PricePredictor (point + conformal interval, CSV frames) + CLI
  report.py      usedcar-report: EDA summary, drift check (PSI/TVD), and
                 --validate data-quality gates (11 checks, --strict exit codes)
  explain.py     SHAP TreeExplainer explanations (+ median-ablation fallback
                 for non-tree/stack models), contributions in log-price units
  api.py         FastAPI: GET /health, /metrics, /model-info, /models;
                 POST /predict, /predict/batch, /predict/csv, /explain,
                 /model/activate (hot-swap/rollback). Optional X-API-Key auth
                 via USED_CAR_API_KEY. Responses include 80% intervals.
  train.py also writes reports/model_card.md and runs validation gates first.
app/streamlit_app.py             tabs: Predict (+interval, what-if sensitivity
                                 charts), Batch CSV upload, Model info
tests/                           data parsing, leakage, models, API, drift, intervals
legacy/                          original notebook scripts (archived; they
                                 impute/encode before splitting = leakage)
```

## Key improvements over the original notebook version

1. **No leakage** — the original script imputed missing values and scaled
   mileage using the *entire* dataset before the train/test split. Here every
   statistic is fit inside an sklearn Pipeline on training folds only.
2. **Real model comparison** — OLS-only → 6-model zoo with out-of-fold metrics
   in the original price scale (the original reported log-scale RMSE/MAE).
3. **`New_Price` rescued** — it is 86% missing so the original dropped it;
   here it is group-imputed per car model with a missingness flag.
4. **Log-target modelling** — `TransformedTargetRegressor(log/exp)` handles the
   heavily right-skewed price distribution, predictions always positive.
5. **Serving parity** — API/CLI/UI all funnel through the same `parse_raw`,
   so inference can never drift from training. Identical batch records are
   preserved at inference (deduplication is training-only).
6. **Engineering** — `pyproject.toml` + uv lockfile, Ruff, pytest (27 tests,
   73% coverage), GitHub Actions CI (lint + coverage + smoke-train + Docker
   build), Dockerfile/docker-compose, metrics + feature-importance reports.

**v1.2 additions:** SHAP explanations (`POST /explain`, UI "Why this price?"),
data-validation gates in training and `usedcar-report --validate`, hold-out
conformal coverage (80.8% vs 80% target) + auto-generated model card,
model registry listing/hot-swap rollback (`/models`, `/model/activate`),
CSV batch CLI (`usedcar-predict --csv`), stacking ensemble in the zoo.

## API example

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "name": "Hyundai Creta 1.6 CRDi SX Option", "location": "Pune", "year": 2015,
  "kilometers_driven": 41000, "fuel_type": "Diesel", "transmission": "Manual",
  "owner_type": "First", "mileage": 19.67, "engine": 1582, "power": 126.2, "seats": 5}'
# {"predicted_price_lakh": 11.68, "predicted_price_inr": 1168200.0,
#  "lower_80_lakh": 9.81, "upper_80_lakh": 13.91}   (actual listing: ₹12.50L)
```

## Dataset

`data/used_cars_data.csv` — 7,253 listings, 14 variables (name, location, year,
km driven, fuel, transmission, owner, mileage, engine, power, seats, new price,
price in INR Lakhs). Rows without a price (1,234) are dropped for training.
`car_age` is measured against 2020 (dataset collection era; override with
`USED_CAR_REF_YEAR`).

## Caveats

- Trained on a ~2019–2020 Indian-market snapshot; prices drift with inflation
  and market conditions — retrain on fresher data before production use.
- ElasticNet diverges on this data (kept in the zoo for transparency).
- `reports/metrics.json` hold-out numbers come from the train-fit model; the
  local artifact is then refit on 100% of the data with the same hyper-params.

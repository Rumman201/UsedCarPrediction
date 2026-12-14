"""Per-prediction explanations in log-price units.

Primary path: SHAP ``TreeExplainer`` on the final tree model, applied to the
engineered feature matrix produced by ``FeatureBuilder`` (so feature names
are the human-readable engineered ones). Fallback for non-tree / stacking
models (SHAP unavailable or unsupported): one-at-a-time ablation against
per-feature medians stored in the artifact metadata at training time —
replace one feature with its median, measure the change in log-price.
Contributions are therefore comparable across methods: positive means the
feature pushed the predicted price up relative to a typical car.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import parse_raw
from .predict import PricePredictor, records_to_raw_frame


def _pipeline(predictor: PricePredictor):
    est = predictor.estimator
    pipe = getattr(est, "regressor_", None) or est.regressor
    return pipe, pipe.named_steps["features"], pipe.named_steps["model"]


def _transform(predictor: PricePredictor, records: list[dict]) -> pd.DataFrame:
    _, features, _ = _pipeline(predictor)
    parsed = parse_raw(records_to_raw_frame(records), reference_year=predictor.reference_year)
    return features.transform(parsed)


def _shap_contributions(predictor: PricePredictor, Xf: pd.DataFrame) -> np.ndarray | None:
    try:
        import shap
    except Exception:
        return None
    _, _, model = _pipeline(predictor)
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(Xf)
    except Exception:
        return None
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:  # multi-output regressors: take first output
        values = values[:, :, 0]
    if values.shape != Xf.shape:
        return None
    return values


def _ablation_contributions(predictor: PricePredictor, Xf: pd.DataFrame) -> np.ndarray:
    """Δlog-price when each feature is replaced by its training median."""
    _, _, model = _pipeline(predictor)
    medians = predictor.metadata.get("feature_medians") or {}
    baseline = pd.Series(
        {col: float(medians.get(col, Xf[col].median())) for col in Xf.columns}, dtype=float
    )
    base_pred = np.log(np.clip(model.predict(Xf), 1e-9, None))
    contrib = np.zeros(Xf.shape, dtype=float)
    for j, col in enumerate(Xf.columns):
        perturbed = Xf.copy()
        perturbed[col] = baseline[col]
        pred = np.log(np.clip(model.predict(perturbed), 1e-9, None))
        contrib[:, j] = base_pred - pred  # positive: feature raises price vs typical
    return contrib


def explain_records(
    predictor: PricePredictor, records: list[dict], top_k: int = 8
) -> list[dict]:
    """Explain each record: price + top feature contributions (log-price)."""
    if not records:
        return []
    Xf = _transform(predictor, records)
    contrib = _shap_contributions(predictor, Xf)
    method = "shap_tree_explainer"
    if contrib is None:
        contrib = _ablation_contributions(predictor, Xf)
        method = "median_ablation"
    prices = predictor.predict_records(records)
    out = []
    for i, price in enumerate(prices):
        order = np.argsort(np.abs(contrib[i]))[::-1][:top_k]
        out.append(
            {
                "predicted_price_lakh": price,
                "method": method,
                "contributions": [
                    {
                        "feature": str(Xf.columns[j]),
                        "contribution_log": round(float(contrib[i, j]), 4),
                        "value": round(float(Xf.iloc[i, j]), 4),
                    }
                    for j in order
                ],
            }
        )
    return out


def explain_one(predictor: PricePredictor, record: dict, top_k: int = 8) -> dict:
    return explain_records(predictor, [record], top_k=top_k)[0]

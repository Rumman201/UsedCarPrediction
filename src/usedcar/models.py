"""Model zoo, cross-validated evaluation (original price scale) and tuning.

Every candidate is wrapped in the leak-free pipeline from
:mod:`usedcar.features` plus a log-target transform, and compared with
out-of-fold predictions so the ranking reflects generalisation, not
in-sample fit. Metrics are reported in INR Lakhs on the original scale.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler as SkStandardScaler

from .config import RANDOM_STATE
from .features import build_pipeline

# name -> (factory, needs_scaling, param_distributions for tuning)
MODEL_ZOO: dict[str, dict] = {
    "ridge": {
        "factory": lambda rs: Ridge(random_state=rs),
        "scale": True,
        "params": {"regressor__model__alpha": loguniform(1e-3, 1e3)},
    },
    "elasticnet": {
        "factory": lambda rs: ElasticNet(random_state=rs, max_iter=5000),
        "scale": True,
        "params": {
            "regressor__model__alpha": loguniform(1e-4, 1.0),
            "regressor__model__l1_ratio": np.linspace(0.1, 0.9, 9),
        },
    },
    "random_forest": {
        "factory": lambda rs: RandomForestRegressor(n_estimators=400, n_jobs=-1, random_state=rs),
        "scale": False,
        "params": {
            "regressor__model__max_depth": [None, 12, 20, 30],
            "regressor__model__min_samples_leaf": [1, 2, 4],
            "regressor__model__max_features": [0.6, 0.8, 1.0],
        },
    },
    "extra_trees": {
        "factory": lambda rs: ExtraTreesRegressor(n_estimators=400, n_jobs=-1, random_state=rs),
        "scale": False,
        "params": {
            "regressor__model__max_depth": [None, 16, 24],
            "regressor__model__min_samples_leaf": [1, 2, 4],
            "regressor__model__max_features": [0.6, 0.8, 1.0],
        },
    },
    "hist_gradient_boosting": {
        "factory": lambda rs: HistGradientBoostingRegressor(random_state=rs),
        "scale": False,
        "params": {
            "regressor__model__learning_rate": loguniform(0.02, 0.2),
            "regressor__model__max_iter": [300, 500, 800],
            "regressor__model__max_leaf_nodes": [15, 31, 63],
            "regressor__model__l2_regularization": loguniform(1e-3, 10.0),
        },
    },
}


def _add_lightgbm() -> None:
    try:
        from lightgbm import LGBMRegressor
    except Exception:  # pragma: no cover - optional dependency
        return
    MODEL_ZOO["lightgbm"] = {
        "factory": lambda rs: LGBMRegressor(
            n_estimators=600, learning_rate=0.05, random_state=rs, verbose=-1, n_jobs=-1
        ),
        "scale": False,
        "params": {
            "regressor__model__learning_rate": loguniform(0.02, 0.15),
            "regressor__model__n_estimators": [400, 600, 900],
            "regressor__model__num_leaves": [15, 31, 63, 127],
            "regressor__model__subsample": [0.7, 0.85, 1.0],
            "regressor__model__colsample_bytree": [0.7, 0.85, 1.0],
            "regressor__model__reg_lambda": loguniform(1e-2, 10.0),
        },
    }


_add_lightgbm()


def _stacking_factory(rs: int):
    bases: list[tuple[str, object]] = [
        ("extra_trees", ExtraTreesRegressor(n_estimators=200, n_jobs=-1, random_state=rs)),
        ("histgb", HistGradientBoostingRegressor(max_iter=300, random_state=rs)),
        ("ridge", SkPipeline([("scale", SkStandardScaler()), ("ridge", Ridge(alpha=1.0))])),
    ]
    try:
        from lightgbm import LGBMRegressor

        bases.insert(
            0,
            (
                "lightgbm",
                LGBMRegressor(
                    n_estimators=300, learning_rate=0.05, random_state=rs, verbose=-1, n_jobs=-1
                ),
            ),
        )
    except ImportError:  # pragma: no cover - lightgbm is a core dependency
        pass
    return StackingRegressor(
        estimators=bases,
        final_estimator=Ridge(alpha=1.0),
        cv=3,
        n_jobs=-1,
        passthrough=False,
    )


MODEL_ZOO["stacking"] = {
    "factory": _stacking_factory,
    "scale": False,
    "params": {"regressor__model__final_estimator__alpha": loguniform(1e-3, 1e2)},
    # Only the meta-learner alpha is tuned; each search fit is a full stacking
    # fit, so cap the iterations to keep training time sane.
    "tune_iter": 6,
}


def available_models() -> list[str]:
    return list(MODEL_ZOO)


def make_model(name: str, random_state: int = RANDOM_STATE):
    spec = MODEL_ZOO[name]
    return build_pipeline(spec["factory"](random_state), scale=spec["scale"])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs(y_true - y_pred) / np.clip(np.abs(y_true), 1e-9, None)) * 100)
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE_lakh": mae, "RMSE_lakh": rmse, "MAPE_pct": mape, "R2": r2}


def evaluate_zoo(
    X: pd.DataFrame,
    y: np.ndarray,
    names: list[str] | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Out-of-fold evaluation of every candidate; sorted by MAE."""
    names = names or available_models()
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []
    for name in names:
        est = make_model(name, random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            oof = cross_val_predict(est, X, y, cv=cv, n_jobs=1)
        metrics = regression_metrics(y, oof)
        rows.append({"model": name, **metrics})
    return pd.DataFrame(rows).sort_values("MAE_lakh").reset_index(drop=True)


def tune_model(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    n_iter: int = 20,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
):
    """Randomized search (scored on log-target MAE) for one candidate."""
    spec = MODEL_ZOO[name]
    est = make_model(name, random_state)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        est,
        param_distributions=spec["params"],
        n_iter=min(n_iter, spec.get("tune_iter", n_iter)),
        cv=cv,
        scoring="neg_mean_absolute_error",
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y)
    return {"estimator": search.best_estimator_, "best_params": search.best_params_, "best_score_log_mae": float(-search.best_score_)}

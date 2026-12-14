"""Leak-free feature engineering as an sklearn-compatible transformer.

``FeatureBuilder`` learns *all* of its statistics in ``fit`` — per-car group
medians for imputation, global fallbacks, smoothed target encodings and the
one-hot vocabulary — and only *applies* them in ``transform``. Placed inside
an sklearn ``Pipeline`` it is therefore refit on each training fold during
cross-validation, so validation rows never influence preprocessing (the
original notebook script imputed/encoded on the full dataset before
splitting, which leaks).

Target encoding uses smoothed means of the (already log-transformed) target
per category, computed on the training fold only; unseen categories fall
back to the global mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import OWNER_ORDER

GROUP_IMPUTE_COLS = ("power", "mileage", "engine", "seats", "new_price")
LOG_COLS = (
    "kilometers_driven", "mileage", "engine", "power", "new_price", "km_per_year", "km_per_owner",
)
FREQ_ENCODE_COLS = ("car_model", "car_make", "location")
LUXURY_BRANDS = {"AUDI", "BMW", "MERCEDES", "LAND", "PORSCHE", "VOLVO"}
CATEGORICAL_COLS = (
    "car_make",
    "fuel_type",
    "transmission",
    "owner_type",
    "region",
    "mileage_unit",
    "location",
)
TARGET_ENCODE_COLS = ("car_name", "car_make", "location")
TE_SMOOTHING = 10.0


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Group-median imputation + derived features + target/one-hot encoding."""

    def __init__(self, min_category_count: int = 5, te_smoothing: float = TE_SMOOTHING):
        self.min_category_count = min_category_count
        self.te_smoothing = te_smoothing

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> FeatureBuilder:
        X = X.copy()
        self.group_medians_: dict[str, dict[str, float]] = {}
        self.global_medians_: dict[str, float] = {}
        for col in GROUP_IMPUTE_COLS:
            if col not in X.columns:
                continue
            vals = _num(X[col])
            self.global_medians_[col] = float(vals.median())
            grp = vals.groupby(X["car_name"].astype("string")).median()
            self.group_medians_[col] = grp.to_dict()

        # Category vocabulary (frequent enough categories only).
        self.categories_: dict[str, list[str]] = {}
        for col in CATEGORICAL_COLS:
            if col not in X.columns:
                continue
            counts = X[col].astype("string").value_counts(dropna=False)
            keep = counts[counts >= self.min_category_count].index.astype(str).tolist()
            self.categories_[col] = sorted(keep)

        # Frequency encoding: share of each category in the training fold.
        self.freq_maps_: dict[str, dict[str, float]] = {}
        for col in FREQ_ENCODE_COLS:
            if col in X.columns:
                freq = X[col].astype("string").value_counts(normalize=True)
                self.freq_maps_[col] = freq.to_dict()

        # Smoothed target encoding (training fold only). ``y`` here is already
        # in modelling space: ``build_pipeline`` wraps everything in a
        # TransformedTargetRegressor, so y is log(price) by the time fit sees it.
        self.te_maps_: dict[str, dict[str, float]] = {}
        self.te_global_: float = 0.0
        if y is not None:
            log_y = np.asarray(y, dtype=float)
            self.te_global_ = float(np.mean(log_y))
            yser = pd.Series(log_y, index=X.index)
            for col in TARGET_ENCODE_COLS:
                if col not in X.columns:
                    continue
                stats = yser.groupby(X[col].astype("string")).agg(["mean", "count"])
                smoothed = (stats["mean"] * stats["count"] + self.te_global_ * self.te_smoothing) / (
                    stats["count"] + self.te_smoothing
                )
                self.te_maps_[col] = smoothed.to_dict()
        self.feature_names_out_: list[str] | None = None
        return self

    # ------------------------------------------------------------- transform
    def _group_impute(self, df: pd.DataFrame, col: str) -> pd.Series:
        vals = _num(df[col]).copy()
        group_map = self.group_medians_.get(col, {})
        fallback = vals.groupby(df["car_name"].astype("string")).transform("median").astype(float)
        by_group = df["car_name"].astype("string").map(group_map).astype(float)
        vals = vals.fillna(by_group).fillna(fallback)
        return vals.fillna(self.global_medians_.get(col, 0.0))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        out: dict[str, np.ndarray] = {}

        # Imputation (with a missingness flag for the sparse New_Price).
        imputed: dict[str, pd.Series] = {}
        for col in GROUP_IMPUTE_COLS:
            if col not in df.columns:
                continue
            raw = _num(df[col])
            if col == "new_price":
                out["new_price_missing"] = raw.isna().to_numpy(dtype=float)
            imputed[col] = self._group_impute(df, col)

        km = _num(df["kilometers_driven"]) if "kilometers_driven" in df else pd.Series(0.0, index=df.index)
        car_age = _num(df["car_age"]) if "car_age" in df else pd.Series(0.0, index=df.index)
        km_per_year = km / (car_age + 1.0)
        owner_num = (
            df.get("owner_type", pd.Series("First", index=df.index))
            .astype("string")
            .map(OWNER_ORDER)
            .fillna(2)
            .astype(float)
        )
        engine_vals = imputed.get("engine", pd.Series(np.nan, index=df.index))
        seats_vals = imputed.get("seats", pd.Series(np.nan, index=df.index))

        derived = {
            "kilometers_driven": km,
            "mileage": imputed.get("mileage", pd.Series(np.nan, index=df.index)),
            "engine": imputed.get("engine", pd.Series(np.nan, index=df.index)),
            "power": imputed.get("power", pd.Series(np.nan, index=df.index)),
            "seats": imputed.get("seats", pd.Series(np.nan, index=df.index)),
            "new_price": imputed.get("new_price", pd.Series(np.nan, index=df.index)),
            "car_age": car_age,
            "km_per_year": km_per_year,
            "owner_num": owner_num,
            "km_per_owner": km / owner_num.clip(lower=1),
            "car_age_sq": car_age**2,
            "engine_per_seat": engine_vals / seats_vals.clip(lower=1),
            "is_luxury_brand": df.get("car_make", pd.Series("", index=df.index))
            .astype("string")
            .isin(LUXURY_BRANDS)
            .astype(float),
            "is_electric": (df.get("fuel_type", pd.Series("", index=df.index)).astype("string") == "Electric")
            .fillna(False)
            .astype(float),
            "power_per_engine_litre": imputed.get("power", pd.Series(0.0, index=df.index))
            / (imputed.get("engine", pd.Series(1000.0, index=df.index)) / 1000.0),
            "is_automatic": (df.get("transmission", "").astype("string") == "Automatic")
            .fillna(False)
            .astype(float),
            "is_cng_or_lpg": df.get("fuel_type", pd.Series("", index=df.index))
            .astype("string")
            .str.lower()
            .isin(["cng", "lpg"])
            .astype(float),
        }
        for name, series in derived.items():
            values = _num(series).fillna(0.0).to_numpy(dtype=float)
            if name in LOG_COLS:
                values = np.log1p(np.clip(values, 0, None))
            out[f"{name}_log" if name in LOG_COLS else name] = values

        # Target encoding (unknown category -> global mean).
        for col, mapping in self.te_maps_.items():
            if col in df.columns:
                out[f"te_{col}"] = (
                    df[col].astype("string").map(mapping).fillna(self.te_global_).to_numpy(dtype=float)
                )

        # Frequency encoding (unseen category -> 0).
        for col, mapping in self.freq_maps_.items():
            if col in df.columns:
                out[f"freq_{col}"] = df[col].astype("string").map(mapping).fillna(0.0).to_numpy(dtype=float)

        # One-hot encoding over the fitted vocabulary.
        for col, cats in self.categories_.items():
            if col not in df.columns:
                continue
            series = df[col].astype("string")
            for cat in cats:
                out[f"{col}={cat}"] = (series == cat).fillna(False).to_numpy(dtype=float)

        result = pd.DataFrame(out, index=df.index)
        self.feature_names_out_ = list(result.columns)
        return result

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if self.feature_names_out_ is None:
            raise RuntimeError("FeatureBuilder is not fitted yet.")
        return np.asarray(self.feature_names_out_, dtype=object)


def _log_price(y: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(y, dtype=float), 1e-9, None))


def _exp_price(y: np.ndarray) -> np.ndarray:
    return np.exp(np.asarray(y, dtype=float))


def build_pipeline(model, scale: bool = False) -> TransformedTargetRegressor:
    """Wrap ``model`` in features (+optional scaling) and a log target."""
    steps: list[tuple[str, object]] = [("features", FeatureBuilder())]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    pipe = Pipeline(steps)
    return TransformedTargetRegressor(
        regressor=pipe,
        func=_log_price,
        inverse_func=_exp_price,
        check_inverse=False,
    )

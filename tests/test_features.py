import numpy as np

from usedcar.features import FeatureBuilder, build_pipeline
from usedcar.models import make_model


def test_feature_builder_output_has_no_nan(X_y):
    X, y = X_y
    fb = FeatureBuilder().fit(X, y)
    out = fb.transform(X)
    assert not out.isna().any().any()
    assert out.shape[0] == len(X)
    assert len(fb.get_feature_names_out()) == out.shape[1]


def test_no_leakage_unseen_car_uses_global_fallback(X_y):
    X, y = X_y
    fb = FeatureBuilder().fit(X, y)
    row = X.iloc[[0]].copy()
    row["car_name"] = "BRANDNEW MODELX"
    row["car_make"] = "BRANDNEW"
    row["power"] = np.nan
    out = fb.transform(row)
    # Unseen car -> global median (fit on train only), never NaN.
    assert not out.isna().any().any()
    assert out["power_log"].iloc[0] == np.log1p(fb.global_medians_["power"])


def test_target_encoding_unseen_is_global_mean(X_y):
    X, y = X_y
    fb = FeatureBuilder().fit(X, y)
    row = X.iloc[[0]].copy()
    row["car_name"] = "UNKNOWN CAR"
    out = fb.transform(row)
    assert out["te_car_name"].iloc[0] == fb.te_global_


def test_pipeline_fit_predict_smoke(X_y):
    X, y = X_y
    est = build_pipeline(__import__("sklearn.ensemble", fromlist=["HistGradientBoostingRegressor"]).HistGradientBoostingRegressor(max_iter=20))
    est.fit(X.iloc[:300], y[:300])
    preds = est.predict(X.iloc[300:])
    assert preds.shape == (100,)
    assert (preds > 0).all()


def test_all_zoo_models_fit(X_y):
    X, y = X_y
    for name in ("ridge", "random_forest"):
        est = make_model(name)
        est.fit(X.iloc[:200], y[:200])
        assert est.predict(X.iloc[:5]).shape == (5,)

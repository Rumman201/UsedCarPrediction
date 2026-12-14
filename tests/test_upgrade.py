import io

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from usedcar import api
from usedcar.features import FeatureBuilder
from usedcar.models import available_models, make_model
from usedcar.predict import PricePredictor
from usedcar.report import drift_report, psi, tvd

RECORD = {
    "name": "Maruti Swift VDi", "location": "Delhi", "year": 2015,
    "kilometers_driven": 41000, "fuel_type": "Diesel", "transmission": "Manual",
    "owner_type": "First", "mileage": 19.67, "mileage_unit": "kmpl",
    "engine": 1248, "power": 74.0, "seats": 5, "new_price": None,
}


@pytest.fixture()
def tiny_client(tmp_path, X_y, monkeypatch):
    X, y = X_y
    est = make_model("ridge")
    est.fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump(
        {"estimator": est, "metadata": {"model_name": "ridge", "conformal_q80_log": 0.35}},
        path,
    )
    monkeypatch.setenv("USED_CAR_MODEL_PATH", str(path))
    api._predictor = None
    with TestClient(api.app) as c:
        yield c
    api._predictor = None


def test_stacking_in_zoo_and_fits(X_y):
    assert "stacking" in available_models()
    X, y = X_y
    est = make_model("stacking")
    est.fit(X.iloc[:250], y[:250])
    preds = est.predict(X.iloc[:10])
    assert preds.shape == (10,)
    assert (preds > 0).all()


def test_new_features_present_and_no_nan(X_y):
    X, y = X_y
    out = FeatureBuilder().fit(X, y).transform(X)
    for col in ("freq_car_model", "km_per_owner_log", "car_age_sq", "is_luxury_brand", "engine_per_seat"):
        assert col in out.columns, col
    assert not out.isna().any().any()


def test_conformal_interval_ordering(tmp_path, X_y):
    X, y = X_y
    est = make_model("ridge")
    est.fit(X, y)
    path = tmp_path / "m.joblib"
    joblib.dump({"estimator": est, "metadata": {"conformal_q80_log": 0.4}}, path)
    predictor = PricePredictor(path)
    item = predictor.predict_records_with_interval([RECORD])[0]
    p, lo, hi = item["predicted_price_lakh"], item["lower_80_lakh"], item["upper_80_lakh"]
    assert lo is not None and hi is not None
    assert lo < p < hi


def test_psi_identical_vs_shifted():
    rng = np.random.default_rng(0)
    base = rng.normal(10, 2, 2000)
    assert psi(base, base.copy()) == pytest.approx(0.0, abs=1e-6)
    assert psi(base, base + 5) > 0.2
    s1 = pd.Series(["A"] * 50 + ["B"] * 50)
    s2 = pd.Series(["A"] * 90 + ["B"] * 10)
    assert tvd(s1, s1) == pytest.approx(0.0)
    assert tvd(s1, s2) > 0.3


def test_drift_report_flags_shift(frame, sample):
    shifted = sample.copy()
    shifted["kilometers_driven"] = shifted["kilometers_driven"] * 4
    table = drift_report(frame, shifted)
    row = table[table["column"] == "kilometers_driven"].iloc[0]
    assert row["drifted"]


def test_api_interval_and_metrics(tiny_client):
    body = tiny_client.post("/predict", json=RECORD).json()
    assert body["lower_80_lakh"] is not None
    assert body["lower_80_lakh"] < body["predicted_price_lakh"] < body["upper_80_lakh"]
    m = tiny_client.get("/metrics").json()
    assert m["predictions_total"] >= 1


def test_api_csv_batch(tiny_client):
    csv_text = (
        "Name,Location,Year,Kilometers_Driven,Fuel_Type,Transmission,Owner_Type,"
        "Mileage,Engine,Power,Seats,New_Price\n"
        "Maruti Swift VDi,Delhi,2015,41000,Diesel,Manual,First,19.67 kmpl,1248 CC,74 bhp,5,\n"
        "Hyundai Creta SX,Pune,2016,30000,Diesel,Manual,First,19.67 kmpl,1582 CC,126.2 bhp,5,11.0 Lakh\n"
    )
    resp = tiny_client.post("/predict/csv", files={"file": ("cars.csv", io.BytesIO(csv_text.encode()), "text/csv")})
    assert resp.status_code == 200
    assert len(resp.json()) == 2
    assert all(p["predicted_price_lakh"] > 0 for p in resp.json())


def test_api_key_enforced(tiny_client, monkeypatch):
    monkeypatch.setenv("USED_CAR_API_KEY", "secret123")
    assert tiny_client.post("/predict", json=RECORD).status_code == 401
    ok = tiny_client.post("/predict", json=RECORD, headers={"X-API-Key": "secret123"})
    assert ok.status_code == 200
    # Health stays open.
    assert tiny_client.get("/health").status_code == 200
    monkeypatch.delenv("USED_CAR_API_KEY", raising=False)

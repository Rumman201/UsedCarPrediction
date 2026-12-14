import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from usedcar import api
from usedcar.models import make_model, regression_metrics


def test_regression_metrics_perfect_predictions():
    y = np.array([1.0, 2.0, 4.0])
    m = regression_metrics(y, y.copy())
    assert m["MAE_lakh"] == 0.0
    assert m["RMSE_lakh"] == 0.0
    assert m["R2"] == pytest.approx(1.0)


@pytest.fixture()
def client(tmp_path, X_y):
    X, y = X_y
    est = make_model("ridge")
    est.fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump({"estimator": est, "metadata": {"model_name": "ridge"}}, path)
    api._predictor = None
    import os

    os.environ["USED_CAR_MODEL_PATH"] = str(path)
    with TestClient(api.app) as c:
        yield c
    api._predictor = None


RECORD = {
    "name": "Maruti Swift VDi", "location": "Delhi", "year": 2015,
    "kilometers_driven": 41000, "fuel_type": "Diesel", "transmission": "Manual",
    "owner_type": "First", "mileage": 19.67, "mileage_unit": "kmpl",
    "engine": 1248, "power": 74.0, "seats": 5, "new_price": None,
}


def test_api_health_and_predict(client):
    assert client.get("/health").json()["status"] == "ok"
    resp = client.post("/predict", json=RECORD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_price_lakh"] > 0
    assert body["predicted_price_inr"] == pytest.approx(body["predicted_price_lakh"] * 100_000)


def test_api_batch(client):
    resp = client.post("/predict/batch", json={"records": [RECORD, RECORD]})
    assert resp.status_code == 200
    assert len(resp.json()) == 2


def test_api_validation(client):
    bad = {**RECORD, "year": 1800}
    assert client.post("/predict", json=bad).status_code == 422

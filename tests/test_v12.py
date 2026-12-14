import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from usedcar import api
from usedcar.explain import explain_one
from usedcar.features import FeatureBuilder
from usedcar.models import make_model
from usedcar.predict import PricePredictor
from usedcar.predict import main as predict_main
from usedcar.report import validate_frame

RECORD = {
    "name": "Maruti Swift VDi", "location": "Delhi", "year": 2015,
    "kilometers_driven": 41000, "fuel_type": "Diesel", "transmission": "Manual",
    "owner_type": "First", "mileage": 19.67, "mileage_unit": "kmpl",
    "engine": 1248, "power": 74.0, "seats": 5, "new_price": None,
}


@pytest.fixture()
def lgbm_artifact(tmp_path, X_y):
    X, y = X_y
    est = make_model("lightgbm")
    est.fit(X, y)
    pipe = est.regressor_
    medians = {k: float(v) for k, v in pipe.named_steps["features"].transform(X).median().items()}
    path = tmp_path / "lgbm.joblib"
    joblib.dump(
        {"estimator": est, "metadata": {"model_name": "lightgbm", "feature_medians": medians}},
        path,
    )
    return path


def test_explain_tree_model(lgbm_artifact):
    predictor = PricePredictor(lgbm_artifact)
    result = explain_one(predictor, RECORD, top_k=5)
    assert result["predicted_price_lakh"] > 0
    assert result["method"] == "shap_tree_explainer"
    assert len(result["contributions"]) == 5
    mags = [abs(c["contribution_log"]) for c in result["contributions"]]
    assert mags == sorted(mags, reverse=True)


def test_explain_ablation_fallback_for_ridge(tmp_path, X_y):
    X, y = X_y
    est = make_model("ridge")
    est.fit(X, y)
    medians = {
        k: float(v)
        for k, v in est.regressor_.named_steps["features"].transform(X).median().items()
    }
    path = tmp_path / "ridge.joblib"
    joblib.dump(
        {"estimator": est, "metadata": {"model_name": "ridge", "feature_medians": medians}}, path
    )
    result = explain_one(PricePredictor(path), RECORD, top_k=4)
    assert result["method"] == "median_ablation"
    assert len(result["contributions"]) == 4


def test_validate_frame_passes_and_fails(frame):
    table = validate_frame(frame)
    assert bool(table.loc[table["check"] == "required_columns_present", "passed"].iloc[0])
    broken = frame.drop(columns=["price"])
    bad = validate_frame(broken)
    assert not bool(bad.loc[bad["check"] == "required_columns_present", "passed"].iloc[0])


def test_api_explain_models_and_activate(lgbm_artifact, tmp_path, monkeypatch):
    import shutil

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shutil.copy(lgbm_artifact, models_dir / "v_test_lightgbm.joblib")
    monkeypatch.setattr(api, "MODELS_DIR", models_dir)
    monkeypatch.setenv("USED_CAR_MODEL_PATH", str(lgbm_artifact))
    api._predictor = None
    with TestClient(api.app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["version"]
        explanation = client.post("/explain", json=RECORD)
        assert explanation.status_code == 200
        assert explanation.json()["contributions"]
        listing = client.get("/models").json()
        assert any(m["name"] == "v_test_lightgbm.joblib" for m in listing["models"])
        activated = client.post("/model/activate", json={"path": "v_test_lightgbm.joblib"})
        assert activated.status_code == 200
        assert activated.json()["status"] == "activated"
        outside = client.post("/model/activate", json={"path": "../best_model.joblib"})
        assert outside.status_code == 400
    api._predictor = None


def test_predict_cli_csv_mode(lgbm_artifact, tmp_path):
    csv_in = tmp_path / "in.csv"
    csv_out = tmp_path / "out.csv"
    pd.DataFrame([
        {"Name": "Maruti Swift VDi", "Location": "Delhi", "Year": 2015, "Kilometers_Driven": 41000,
         "Fuel_Type": "Diesel", "Transmission": "Manual", "Owner_Type": "First",
         "Mileage": "19.67 kmpl", "Engine": "1248 CC", "Power": "74 bhp", "Seats": 5}
    ]).to_csv(csv_in, index=False)
    predict_main(["--model", str(lgbm_artifact), "--csv", str(csv_in), "--output", str(csv_out)])
    out = pd.read_csv(csv_out)
    assert "predicted_price_lakh" in out.columns
    assert out["predicted_price_lakh"].iloc[0] > 0
    assert out["lower_80_lakh"].isna().all()  # tiny artifact has no conformal calibration


def test_feature_builder_still_used_by_explainer_path(X_y):
    X, y = X_y
    out = FeatureBuilder().fit(X, y).transform(X.iloc[:3])
    assert "te_car_name" in out.columns

"""FastAPI serving layer for the trained price model.

Run:  ``uv run usedcar-api``  (or ``uvicorn usedcar.api:app``)
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from enum import Enum
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .config import MODEL_PATH, MODELS_DIR
from .explain import explain_records
from .predict import PricePredictor

_predictor: PricePredictor | None = None


class FuelType(str, Enum):
    petrol = "Petrol"
    diesel = "Diesel"
    cng = "CNG"
    lpg = "LPG"
    electric = "Electric"


class Transmission(str, Enum):
    manual = "Manual"
    automatic = "Automatic"


class OwnerType(str, Enum):
    first = "First"
    second = "Second"
    third = "Third"
    fourth = "Fourth"
    fourth_plus = "Fourth & Above"


class MileageUnit(str, Enum):
    kmpl = "kmpl"
    kmkg = "km/kg"


class CarRecord(BaseModel):
    name: str = Field(..., examples=["Maruti Swift VDi"], description="Make + model (+ optional spec)")
    location: str = Field(..., examples=["Mumbai"])
    year: int = Field(..., ge=1990, le=2035)
    kilometers_driven: float = Field(..., ge=0)
    fuel_type: FuelType
    transmission: Transmission
    owner_type: OwnerType = OwnerType.first
    mileage: float | None = Field(default=None, ge=0, description="e.g. 19.67")
    mileage_unit: MileageUnit = MileageUnit.kmpl
    engine: float | None = Field(default=None, ge=0, description="Displacement in CC")
    power: float | None = Field(default=None, ge=0, description="Max power in bhp")
    seats: float | None = Field(default=None, ge=1, le=10)
    new_price: float | None = Field(default=None, ge=0, description="New-car price in INR Lakhs")

    def to_record(self) -> dict:
        rec = self.model_dump()
        rec["mileage_unit"] = self.mileage_unit.value
        rec["fuel_type"] = self.fuel_type.value
        rec["transmission"] = self.transmission.value
        rec["owner_type"] = self.owner_type.value
        return rec


class Prediction(BaseModel):
    predicted_price_lakh: float
    predicted_price_inr: float
    lower_80_lakh: float | None = None
    upper_80_lakh: float | None = None


class BatchRequest(BaseModel):
    records: list[CarRecord]


def _get_predictor() -> PricePredictor:
    global _predictor
    if _predictor is None:
        path = os.environ.get("USED_CAR_MODEL_PATH", str(MODEL_PATH))
        _predictor = PricePredictor(path)
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _get_predictor()
    except Exception as exc:  # artifact missing: serve errors, don't crash boot
        app.state.model_error = str(exc)
    yield


app = FastAPI(
    title="Used Car Price Prediction API",
    description="Predicts used-car prices (INR Lakhs) from vehicle attributes.",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    try:
        p = _get_predictor()
        return {
            "status": "ok",
            "model": p.metadata.get("model_name", "unknown"),
            "version": __version__,
            "artifact": p.metadata.get("versioned_path"),
        }
    except Exception as exc:
        return {"status": "degraded", "error": str(exc), "version": __version__}


_counters = {"requests_total": 0, "predictions_total": 0, "csv_batches_total": 0}


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Optional API-key auth: enforced only when USED_CAR_API_KEY is set."""
    expected = os.environ.get("USED_CAR_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _to_prediction(item: dict) -> Prediction:
    p = item["predicted_price_lakh"]
    return Prediction(
        predicted_price_lakh=p,
        predicted_price_inr=round(p * 100_000, 2),
        lower_80_lakh=item.get("lower_80_lakh"),
        upper_80_lakh=item.get("upper_80_lakh"),
    )


def _predictor_or_503() -> PricePredictor:
    try:
        return _get_predictor()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model not available: {exc}") from exc


def _predict(records: list[CarRecord]) -> list[Prediction]:
    _counters["requests_total"] += 1
    predictor = _predictor_or_503()
    items = predictor.predict_records_with_interval([r.to_record() for r in records])
    _counters["predictions_total"] += len(items)
    return [_to_prediction(i) for i in items]


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_api_key)])
def predict(record: CarRecord) -> Prediction:
    return _predict([record])[0]


@app.post("/predict/batch", response_model=list[Prediction], dependencies=[Depends(require_api_key)])
def predict_batch(req: BatchRequest) -> list[Prediction]:
    return _predict(req.records)


@app.post("/predict/csv", response_model=list[Prediction], dependencies=[Depends(require_api_key)])
async def predict_csv(file: Annotated[UploadFile, File()]) -> list[Prediction]:
    """Batch-predict from an uploaded CSV (raw dataset columns or record fields)."""
    _counters["requests_total"] += 1
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc
    if len(df) > 10_000:
        raise HTTPException(status_code=413, detail="CSV exceeds 10,000-row limit")
    predictor = _predictor_or_503()
    items = predictor.predict_dataframe(df)
    _counters["csv_batches_total"] += 1
    _counters["predictions_total"] += len(items)
    return [_to_prediction(i) for i in items]


@app.get("/metrics")
def metrics() -> dict:
    return {**_counters, "model": (_get_predictor().metadata.get("model_name") if _predictor else None)}


@app.get("/model-info")
def model_info() -> dict:
    try:
        return _get_predictor().metadata
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model not available: {exc}") from exc


class Explanation(BaseModel):
    predicted_price_lakh: float
    method: str
    contributions: list[dict]


@app.post("/explain", response_model=Explanation, dependencies=[Depends(require_api_key)])
def explain(record: CarRecord) -> Explanation:
    predictor = _predictor_or_503()
    result = explain_records(predictor, [record.to_record()])[0]
    _counters["predictions_total"] += 1
    return Explanation(**result)


class ActivateRequest(BaseModel):
    path: str = Field(..., description="Artifact path inside the models directory, or 'latest'")


@app.get("/models")
def list_models() -> dict:
    entries = []
    for path in sorted(MODELS_DIR.glob("*.joblib")):
        stat = path.stat()
        entries.append({"path": str(path), "name": path.name, "size_bytes": stat.st_size})
    active = _predictor.metadata.get("versioned_path") if _predictor else None
    return {"models_dir": str(MODELS_DIR), "active": active, "models": entries}


@app.post("/model/activate", dependencies=[Depends(require_api_key)])
def activate_model(req: ActivateRequest) -> dict:
    """Hot-swap the served artifact (rollback). Requires API key when one is configured."""
    global _predictor
    if req.path == "latest":
        target = MODEL_PATH
    else:
        target = (MODELS_DIR / req.path).resolve() if not os.path.isabs(req.path) else None
        if target is None or MODELS_DIR.resolve() not in target.parents:
            raise HTTPException(status_code=400, detail="Path must be inside the models directory (or 'latest')")
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Artifact not found: {target}")
    _predictor = PricePredictor(str(target))
    return {"status": "activated", "model": _predictor.metadata.get("model_name"), "path": str(target)}


def run() -> None:
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    run()

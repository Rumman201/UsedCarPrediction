"""Prediction entry points: programmatic predictor + CLI.

Both paths funnel raw records through :func:`usedcar.data.parse_raw`, i.e.
exactly the same parsing used in training, so serving cannot drift from
training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import MODEL_PATH, REFERENCE_YEAR
from .data import parse_raw

# Fields accepted from API/UI callers, mapped onto raw CSV columns.
RECORD_FIELDS = {
    "name": "Name",
    "location": "Location",
    "year": "Year",
    "kilometers_driven": "Kilometers_Driven",
    "fuel_type": "Fuel_Type",
    "transmission": "Transmission",
    "owner_type": "Owner_Type",
    "mileage": "Mileage",
    "engine": "Engine",
    "power": "Power",
    "seats": "Seats",
    "new_price": "New_Price",
}


def records_to_raw_frame(records: list[dict]) -> pd.DataFrame:
    """Build a raw-CSV-shaped frame from structured prediction records.

    Numeric ``mileage``/``engine``/``power`` values get their canonical units
    appended (kmpl / CC / bhp) unless already strings; ``new_price`` is
    treated as Lakh unless given as ``{"value": x, "unit": "Cr"}``.
    """
    rows = []
    for rec in records:
        row = {}
        for key, col in RECORD_FIELDS.items():
            row[col] = rec.get(key)
        mileage = row["Mileage"]
        if isinstance(mileage, (int, float)):
            unit = rec.get("mileage_unit", "kmpl")
            row["Mileage"] = f"{mileage} {unit}"
        engine = row["Engine"]
        if isinstance(engine, (int, float)):
            row["Engine"] = f"{int(engine)} CC"
        power = row["Power"]
        if isinstance(power, (int, float)):
            row["Power"] = f"{power} bhp"
        new_price = row["New_Price"]
        if isinstance(new_price, dict):
            row["New_Price"] = f"{new_price.get('value')} {new_price.get('unit', 'Lakh')}"
        elif isinstance(new_price, (int, float)):
            row["New_Price"] = f"{new_price} Lakh"
        row["Price"] = rec.get("price")  # unused at inference; keeps parse simple
        rows.append(row)
    return pd.DataFrame(rows)


class PricePredictor:
    """Loads a trained artifact and predicts prices (INR Lakhs)."""

    def __init__(self, model_path: str | Path = MODEL_PATH):
        artifact = joblib.load(model_path)
        if isinstance(artifact, dict) and "estimator" in artifact:
            self.estimator = artifact["estimator"]
            self.metadata: dict = artifact.get("metadata", {})
        else:  # bare estimator fallback
            self.estimator = artifact
            self.metadata = {}
        self.reference_year = int(self.metadata.get("reference_year", REFERENCE_YEAR))

    def predict_frame(self, parsed: pd.DataFrame) -> list[float]:
        preds = self.estimator.predict(parsed)
        return [round(float(p), 4) for p in preds]

    def predict_records(self, records: list[dict]) -> list[float]:
        raw = records_to_raw_frame(records)
        parsed = parse_raw(raw, reference_year=self.reference_year)
        return self.predict_frame(parsed)

    def predict_one(self, record: dict) -> float:
        return self.predict_records([record])[0]

    def predict_records_with_interval(self, records: list[dict]) -> list[dict]:
        """Point predictions plus conformal interval (when calibrated)."""
        prices = self.predict_records(records)
        q = self.metadata.get("conformal_q80_log")
        out = []
        for p in prices:
            item: dict = {"predicted_price_lakh": p, "lower_80_lakh": None, "upper_80_lakh": None}
            if q is not None and p > 0:
                import math

                log_p = math.log(p)
                item["lower_80_lakh"] = round(math.exp(log_p - float(q)), 4)
                item["upper_80_lakh"] = round(math.exp(log_p + float(q)), 4)
            out.append(item)
        return out

    def predict_dataframe(self, df: pd.DataFrame) -> list[dict]:
        """Predict from a DataFrame in raw-CSV or structured-record format."""
        work = df.copy()
        work.columns = [str(c).strip().lower() for c in work.columns]
        records = work.to_dict(orient="records")
        # pandas may yield NaN for empty cells; normalise to None.
        cleaned = [
            {k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in r.items()}
            for r in records
        ]
        return self.predict_records_with_interval(cleaned)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict used-car prices from JSON records.")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--input", required=True, help="JSON file: one record or a list of records")
    parser.add_argument("--output", default=None, help="Where to write predictions JSON (default: stdout)")
    args = parser.parse_args(argv)

    with open(args.input, encoding="utf-8") as fh:
        payload = json.load(fh)
    records = payload if isinstance(payload, list) else [payload]

    predictor = PricePredictor(args.model)
    prices = predictor.predict_records(records)
    result = [{"input": r, "predicted_price_lakh": p} for r, p in zip(records, prices)]
    text = json.dumps(result, indent=2, default=str)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

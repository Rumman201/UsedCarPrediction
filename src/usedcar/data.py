"""Raw-data loading and stateless parsing.

Everything in this module is row-wise (no statistics computed across rows),
so it is safe to apply before the train/test split. All learned statistics
(imputation, encodings, scaling) live in :mod:`usedcar.features` and are
fit inside an sklearn Pipeline, which guarantees no leakage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_CSV, REFERENCE_YEAR, REGION_MAPPING

NUMERIC_WITH_UNIT = ("Mileage", "Engine", "Power")


def _first_token(s: pd.Series) -> pd.Series:
    return s.astype("string").str.split(" ").str[0]


def _second_token(s: pd.Series) -> pd.Series:
    return s.astype("string").str.split(" ").str[1]


def load_raw(path: str | Path = RAW_CSV) -> pd.DataFrame:
    """Load the raw used-cars CSV."""
    return pd.read_csv(path)


def parse_raw(
    df: pd.DataFrame, reference_year: int = REFERENCE_YEAR, deduplicate: bool = False
) -> pd.DataFrame:
    """Convert the raw CSV frame into a tidy modelling frame (stateless).

    - Splits ``Name`` into make / model / spec and rebuilds ``car_name``.
    - Parses ``"19.67 kmpl"``-style columns into value + unit.
    - Converts ``New_Price`` from Crore to Lakh.
    - Maps location -> region, adds ``car_age``.
    - Invalid sentinels (``Seats == 0``, ``Mileage == 0``) become NaN so the
      imputer downstream can learn from training data only.
    """
    out = df.copy()
    out.columns = [c.strip().lower() for c in out.columns]

    if "s.no." in out.columns:
        out = out.drop(columns=["s.no."])

    # --- Name -> make / model / spec -------------------------------------
    name = out["name"].astype("string").str.strip()
    parts = name.str.split(" ", n=2, expand=True)
    out["car_make"] = parts[0].fillna("UNKNOWN").str.upper()
    out["car_model"] = parts[1].fillna("UNKNOWN").str.upper()
    out["car_spec"] = (
        parts[2].fillna("").str.upper() if parts.shape[1] > 2 else pd.Series("", index=out.index, dtype="string")
    )
    out["car_name"] = out["car_make"] + " " + out["car_model"]
    out = out.drop(columns=["name"])

    # --- Location -> region ----------------------------------------------
    out["location"] = out["location"].astype("string").str.strip()
    out["region"] = out["location"].map(REGION_MAPPING).fillna("Other")

    # --- Year / age --------------------------------------------------------
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out["car_age"] = (reference_year - out["year"]).clip(lower=0)

    # --- Unit columns -> numeric value + unit -----------------------------
    for col in NUMERIC_WITH_UNIT:
        low = col.lower()
        out[f"{low}_unit"] = _second_token(out[low])
        out[low] = pd.to_numeric(_first_token(out[low]), errors="coerce")
    out = out.drop(columns=["engine_unit", "power_unit"], errors="ignore")

    # --- Seats sentinel ----------------------------------------------------
    out["seats"] = pd.to_numeric(out["seats"], errors="coerce").replace(0, np.nan)

    # --- Mileage sentinel --------------------------------------------------
    out.loc[out["mileage"] == 0, "mileage"] = np.nan

    # --- New_Price -> Lakh -------------------------------------------------
    if "new_price" in out.columns:
        unit = _second_token(out["new_price"])
        value = pd.to_numeric(_first_token(out["new_price"]), errors="coerce")
        value = value.mask(unit == "Cr", value * 100.0)
        out["new_price"] = value

    # Exact-duplicate removal is for training data only: at inference time
    # identical records in a batch are legitimate repeated requests.
    if deduplicate:
        out = out.drop_duplicates(keep="first")
    return out.reset_index(drop=True)


def load_modelling_frame(
    path: str | Path = RAW_CSV, reference_year: int = REFERENCE_YEAR
) -> pd.DataFrame:
    """Load + parse, dropping rows without a target price."""
    df = parse_raw(load_raw(path), reference_year=reference_year, deduplicate=True)
    if "price" in df.columns:
        df = df.dropna(subset=["price"]).reset_index(drop=True)
    return df

import pandas as pd

from usedcar.data import parse_raw


def test_parse_splits_name_and_units(raw_row):
    df = parse_raw(pd.DataFrame([raw_row]))
    row = df.iloc[0]
    assert row["car_make"] == "MARUTI"
    assert row["car_model"] == "WAGON"
    assert row["car_name"] == "MARUTI WAGON"
    assert row["mileage"] == 26.6
    assert row["mileage_unit"] == "km/kg"
    assert row["engine"] == 998
    assert row["power"] == 58.16
    assert row["region"] == "West"
    assert row["new_price"] == 3.0


def test_parse_crore_to_lakh(raw_row):
    raw_row["New_Price"] = "1.20 Cr"
    row = parse_raw(pd.DataFrame([raw_row])).iloc[0]
    assert row["new_price"] == 120.0


def test_parse_sentinels_become_nan(raw_row):
    raw_row["Seats"] = 0.0
    raw_row["Mileage"] = "0 kmpl"
    row = parse_raw(pd.DataFrame([raw_row])).iloc[0]
    assert pd.isna(row["seats"])
    assert pd.isna(row["mileage"])


def test_modelling_frame(frame):
    assert "price" in frame.columns
    assert frame["price"].notna().all()
    assert (frame["price"] > 0).all()
    assert {"car_make", "car_name", "car_age", "region"}.issubset(frame.columns)
    assert len(frame) > 5000

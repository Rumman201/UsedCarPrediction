"""Streamlit UI: price prediction, batch scoring, what-if sensitivity, model info.

Run:  uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from usedcar.config import RAW_CSV
from usedcar.explain import explain_one
from usedcar.predict import PricePredictor

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="wide")

LOCATIONS = ["Ahmedabad", "Bangalore", "Chennai", "Coimbatore", "Delhi", "Hyderabad",
             "Jaipur", "Kochi", "Kolkata", "Mumbai", "Pune"]


@st.cache_resource
def load_predictor() -> PricePredictor:
    return PricePredictor()


@st.cache_data
def dataset_stats() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV)
    df.columns = [c.lower() for c in df.columns]
    return df.dropna(subset=["price"])


def _record(name, location, year, km, fuel, transmission, owner, mileage, unit, engine, power, seats, new_price):
    return {
        "name": name, "location": location, "year": int(year), "kilometers_driven": float(km),
        "fuel_type": fuel, "transmission": transmission, "owner_type": owner,
        "mileage": float(mileage) if mileage else None, "mileage_unit": unit,
        "engine": float(engine) if engine else None,
        "power": float(power) if power else None,
        "seats": float(seats) if seats else None,
        "new_price": float(new_price) if new_price else None,
    }


def predict_tab() -> None:
    st.subheader("Estimate a car's price")
    with st.form("predict"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Car name (make + model)", "Maruti Swift VDi")
            location = st.selectbox("Location", LOCATIONS)
            year = st.slider("Manufacturing year", 2000, 2024, 2016)
            km = st.number_input("Kilometers driven", 0, 500_000, 45_000, step=1_000)
            fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
        with col2:
            transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
            owner = st.selectbox("Owner type", ["First", "Second", "Third", "Fourth", "Fourth & Above"])
            mileage = st.number_input("Mileage (optional)", 0.0, 40.0, 19.0)
            unit = st.selectbox("Mileage unit", ["kmpl", "km/kg"])
            engine = st.number_input("Engine CC (optional)", 0, 5000, 1248)
            power = st.number_input("Power bhp (optional)", 0.0, 600.0, 74.0)
            seats = st.number_input("Seats (optional)", 0.0, 10.0, 5.0)
            new_price = st.number_input("New price, Lakhs (optional, 0 = unknown)", 0.0, 500.0, 0.0)
        submitted = st.form_submit_button("Predict price", type="primary")

    if submitted:
        record = _record(name, location, year, km, fuel, transmission, owner,
                         mileage, unit, engine, power, seats, new_price)
        try:
            predictor = load_predictor()
            item = predictor.predict_records_with_interval([record])[0]
            price = item["predicted_price_lakh"]
            st.success(f"**Estimated price: ₹{price:.2f} Lakhs** (≈ ₹{price * 100_000:,.0f})")
            if item["lower_80_lakh"] is not None:
                st.info(
                    f"80% prediction interval: **₹{item['lower_80_lakh']:.2f}L – "
                    f"₹{item['upper_80_lakh']:.2f}L** (conformal, out-of-fold calibrated)"
                )
            with st.expander("Why this price? (feature contributions, log-price units)"):
                try:
                    explanation = explain_one(predictor, record, top_k=8)
                    contrib = pd.DataFrame(explanation["contributions"]).set_index("feature")[
                        "contribution_log"
                    ]
                    st.bar_chart(contrib, horizontal=True)
                    st.caption(
                        f"Method: {explanation['method']}. "
                        "Positive = pushes price up vs a typical car, negative = pushes down."
                    )
                except Exception as exc:
                    st.caption(f"Explanation unavailable: {exc}")
            st.divider()
            st.subheader("What-if sensitivity")
            c1, c2 = st.columns(2)
            with c1:
                km_values = [int(km * f) for f in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)]
                km_prices = [predictor.predict_one({**record, "kilometers_driven": float(v)}) for v in km_values]
                st.line_chart(pd.DataFrame({"km_driven": km_values, "price_lakh": km_prices}).set_index("km_driven"))
                st.caption("Price vs kilometers driven")
            with c2:
                year_values = list(range(max(2000, year - 8), year + 1))
                year_prices = [predictor.predict_one({**record, "year": y}) for y in year_values]
                st.line_chart(pd.DataFrame({"year": year_values, "price_lakh": year_prices}).set_index("year"))
                st.caption("Price vs manufacturing year")
        except Exception as exc:
            st.error(f"Model not available — train it first with `uv run usedcar-train`. ({exc})")


def batch_tab() -> None:
    st.subheader("Batch scoring (CSV upload)")
    st.caption(
        "Upload a CSV in raw dataset format (Name, Location, Year, Kilometers_Driven, ...) "
        "or record format (name, location, year, kilometers_driven, ...)."
    )
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        try:
            items = load_predictor().predict_dataframe(df)
            out = pd.DataFrame(items)
            out.insert(0, "row", range(len(out)))
            st.data_frame(out, use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")
        except Exception as exc:
            st.error(f"Scoring failed: {exc}")


def info_tab() -> None:
    st.subheader("Model info")
    try:
        meta = load_predictor().metadata
    except Exception as exc:
        st.error(f"Model not available — train it first. ({exc})")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", meta.get("model_name", "unknown"))
    holdout = meta.get("holdout_metrics", {})
    c2.metric("Hold-out MAE (Lakh)", f"{holdout.get('MAE_lakh', float('nan')):.2f}")
    c3.metric("Hold-out R²", f"{holdout.get('R2', float('nan')):.3f}")
    c4.metric("Rows trained", f"{meta.get('n_rows', '—')}")
    if meta.get("cv_comparison"):
        st.data_frame(pd.DataFrame(meta["cv_comparison"]), use_container_width=True)
        st.caption("5-fold out-of-fold comparison on the training split (INR Lakhs)")
    if meta.get("feature_importance"):
        st.data_frame(pd.DataFrame(meta["feature_importance"]), use_container_width=True)
        st.caption("Top features by importance")


def main() -> None:
    st.title("🚗 Used Car Price Predictor")
    st.caption("Price in INR Lakhs. Leave optional specs blank — the model imputes them from similar cars.")
    tab_predict, tab_batch, tab_info = st.tabs(["Predict", "Batch CSV", "Model info"])
    with tab_predict:
        predict_tab()
    with tab_batch:
        batch_tab()
    with tab_info:
        info_tab()

    st.divider()
    st.subheader("Dataset snapshot")
    df = dataset_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Cars with price", f"{len(df):,}")
    c2.metric("Median price (Lakh)", f"₹{df['price'].median():.2f}")
    c3.metric("Mean price (Lakh)", f"₹{df['price'].mean():.2f}")
    st.bar_chart(df.groupby("fuel_type")["price"].median().sort_values(ascending=False), horizontal=True)


if __name__ == "__main__":
    main()

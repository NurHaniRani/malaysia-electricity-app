import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Malaysia Domestic Electricity App", layout="centered")

model = joblib.load("model.joblib")
dom = pd.read_csv("domestic_cleaned.csv")
dom["date"] = pd.to_datetime(dom["date"])

st.title("Malaysia Domestic Electricity Forecast & Bill Estimator")
st.write("Uses official OpenDOSM domestic consumption data (MKWh) with a simple Ridge Regression model.")

# Section 1: National Forecast
st.header("1. Predict Next Month Domestic Consumption")
latest = dom.iloc[-1]
month = st.number_input("Target Month (1-12)", min_value=1, max_value=12, value=int((latest["month"] % 12) + 1))
lag_1 = st.number_input("Last Month (MKWh)", value=float(latest["mkwh"]))
lag_2 = st.number_input("2 Months Ago (MKWh)", value=float(dom.iloc[-2]["mkwh"]))
lag_3 = st.number_input("3 Months Ago (MKWh)", value=float(dom.iloc[-3]["mkwh"]))
lag_12 = st.number_input("Same Month Last Year (MKWh)", value=float(dom.iloc[-12]["mkwh"]))

if st.button("Forecast Consumption"):
    X_new = pd.DataFrame([[month, lag_1, lag_2, lag_3, lag_12]], columns=["month", "lag_1", "lag_2", "lag_3", "lag_12"])
    pred = model.predict(X_new)[0]
    st.success(f"Estimated domestic consumption: {pred:,.2f} MKWh")

# Section 2: Quick Household Bill Check
st.header("2. Simple Household kWh Estimator")
kwh = st.slider("Monthly household usage (kWh)", min_value=50, max_value=1500, value=400, step=10)
rate = st.number_input("Average effective rate (RM/kWh)", value=0.40, step=0.01)
st.info(f"Estimated monthly bill (before adjustments/taxes): RM {kwh * rate:,.2f}")
st.caption("Note: National series reflects total domestic consumption plus public lighting. Check myTNB for exact tiered rates and Automatic Fuel Adjustment (AFA).")

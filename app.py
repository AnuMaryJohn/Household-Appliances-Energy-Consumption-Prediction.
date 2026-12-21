import streamlit as st
from PIL import Image
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, time

model = joblib.load('prediction_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title='Appliances Energy Consumption Prediction(Random Forest)', page_icon="🏠", layout='Centered')
st.title("**🏠Household Appliances Energy Consumption Prediction(Wh)**")

st.subheader("This app predicts the energy consumption of household appliances based on sensor readings using a Random Forest model.")  

st.write("Enter the household sensor readings to estimate Appliance Energy Consumption:")
st.write("lights, energy use of light fixtures in the house in Wh")
st.write("T1, Temperature in kitchen area, in Celsius")
st.write("RH_1, Humidity in kitchen area, in %")
st.write("T2, Temperature in living room area, in Celsius")
st.write("RH_2, Humidity in living room area, in %")
st.write("T3, Temperature in laundry room area, in Celsius")
st.write("RH_3, Humidity in laundry room area, in %")
st.write("T4, Temperature in office room, in Celsius")
st.write("RH_4, Humidity in office room, in %")
st.write("T5, Temperature in bathroom, in Celsius")
st.write("RH_5, Humidity in bathroom, in %")
st.write("T6, Temperature outside the building (north side), in Celsius")
st.write("RH_6, Humidity outside the building (north side), in %")
st.write("T7, Temperature in ironing room , in Celsius")
st.write("RH_7, Humidity in ironing room, in %")
st.write("T8, Temperature in teenager room 2, in Celsius")
st.write("RH_8, Humidity in teenager room 2, in %")
st.write("T9, Temperature in parents room, in Celsius")
st.write("RH_9, Humidity in parents room, in %")
st.write("T_out, Temperature outside, in Celsius")
st.write("Press_mm_hg, Pressure, in mm Hg")
st.write("RH_out, Humidity outside, in %")
st.write("Windspeed, Wind speed, in m/s")
st.write("Visibility, Visibility, in km")
st.write("Tdewpoint, Dew point, in °C")

st.subheader("**Data Input**")
st.write("Enter the household sensor readings to estimate Appliance Energy Consumption:")

st.subheader("1. Date and time")
c1, c2 = st.columns(2)
with c1:
    selected_date = st.date_input("Observation date")
with c2:
    selected_time = st.time_input("Observation time")
date = pd.Timestamp(datetime.combine(selected_date, selected_time))

st.subheader("2. Household Sensor Readings")

values = {}

st.markdown("**Lights consumption**")
values["lights"] = st.number_input("Lights energy consumption:", min_value=0.0, value=0.0)

st.markdown("**Indoor Temperatures (°C)**")

for i in range(1, 10):
     values[f"T{i}"] = st.number_input(f"T{i}", format="%.2f")

st.markdown("**Indoor Relative Humidity (%)**")

for i in range(1, 10):
    values[f"RH_{i}"] = st.number_input(f"RH_{i}", min_value=0.0, max_value=100.0, format="%.2f")

st.markdown("**Outdoor Weather Indicators**")
values["T_out"] = st.number_input("Outdoor temperature (°C)", format="%.2f")
values["Press_mm_hg"] = st.number_input("Pressure (mm Hg)", format="%.2f")
values["RH_out"] = st.number_input("Outdoor relative humidity (%)", min_value=0.0, max_value=100.0, format="%.2f")
values["Windspeed"] = st.number_input("Wind speed (m/s)", format="%.2f")
values["Visibility"] = st.number_input("Visibility (km)", format="%.2f")
values["Tdewpoint"] = st.number_input("Dew point (°C)", format="%.2f")

feature_names = ['lights', 'T1', 'RH_1', 'T2', 'RH_2', 'T3', 'RH_3', 'T4', 'RH_4', 'T5', 'RH_5',
                 'T6', 'RH_6', 'T7', 'RH_7', 'T8', 'RH_8', 'T9', 'RH_9',
                 'T_out', 'Press_mm_hg', 'RH_out', 'Windspeed', 'Visibility', 'Tdewpoint']

missing_features = [col for col in feature_names if col not in values]

if missing_features:
    st.warning(f"Missing features: {', '.join(missing_features)}. Please provide values for all features.")
    st.stop()

input_data = pd.DataFrame([values[col] for col in feature_names], columns=feature_names)    

# Prediction
if st.button("Predict Energy Consumption"):
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)
    st.success(f"Predicted Appliance Energy Consumption: {prediction[0]:.2f} Wh")

st.markdown("---")
st.caption("Note: The predictions are based on a Random Forest model trained on historical data. Actual energy consumption may vary based on various factors.")
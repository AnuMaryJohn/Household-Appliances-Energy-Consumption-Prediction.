import streamlit as st
from PIL import Image
import joblib
import numpy as np
import pandas as pd

model = joblib.load('prediction_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(
    page_title='Appliances Energy Consumption Prediction Gradient Boosting', 
    page_icon="🏠", 
    layout='centered'
)

st.markdown("""
<style>

/* Application background */
.stApp {
    background: linear-gradient(
        135deg,
        #101B2D,
        #162B46,
        #1D3557
    );
}

/* Main title */
h1 {
    color: #FFFFFF !important;
    font-size: 38px !important;
    font-weight: 800 !important;
    text-align: center;
    letter-spacing: 1px;
}

/* Subheadings */
h2 {
    color: #38BDF8 !important;
    font-size: 27px !important;
    font-weight: bold;
}
h3{
    color: #FBBF24 !important;
    font-size: 22px !important;
    font-weight: bold;
}

/* Normal text */
p {
    color: #E2E8F0 !important;
    font-size: 16px;
}

/* Input labels */
label {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 15px !important;
}

/* Input fields */
div[data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    color: #172554 !important;
    border-radius: 8px !important;
    font-size: 16px !important;
    border: 2px solid #38BDF8 !important;
}

/*Input Box Hover*/
div[data-baseweb="input"] :focus-within {
    border: 2px solid #FBBF24 !important;
    border-radius: 8px !important;
}

/* Prediction button */
.stButton > button {

    background: linear-gradient(
        90deg,
        #FF8C42,
        #FF6B35
    ) !important;

    color: #FFFFFF !important;

    font-size: 19px !important;
    font-weight: bold !important;

    border-radius: 12px !important;
    border: none !important;

    padding: 14px 25px !important;
    width: 100%;
    transition: 0.3s;
}

/* Button hover */
.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #FBBF24,
        #FF8C42
    ) !important;

    color: #101B2D !important;
    transform: scale(1.02);
}

/* Expander */
.streamlit-expanderHeader {
    background-color: #D9F2E6!important;
    color: #102A25 !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 10px !important;
    font-weight: bold !important;
}

/*Footer*/
.stCaption {
    color: #CBD5E1 !important;
    text-align: center;
    font-size: 14px !important;
    font-style: italic;
}

</style>
""", unsafe_allow_html=True)

st.title("**🏠Household Appliances Energy Consumption Prediction(Wh)**")

st.subheader("This app predicts the energy consumption of household appliances based on sensor readings using a Gradient Boosting model.")  
st.write("Enter the household sensor readings to estimate Appliance Energy Consumption:")

st.subheader("**Data Input**")
st.write("Enter the household sensor readings to estimate Appliance Energy Consumption:")

st.subheader("**1. Household Sensor Readings**")

values = {}

st.subheader("**a) Lights consumption**")

values["lights"] = st.number_input(
    "Lights energy consumption:", 
    min_value=0.0,
    value=0.0
)

st.subheader("**b) Indoor Temperatures (°C)**")


with st.expander("🌡️ Indoor Temperature Readings", expanded=True):

    for i in range(1, 10):

        values[f"T{i}"] = st.number_input(
            f"T{i}",
            format="%.2f"
        )

st.subheader("**c) Indoor Relative Humidity (%)**")


with st.expander("💧 Indoor Humidity Readings", expanded=True):

    for i in range(1, 10):

        values[f"RH_{i}"] = st.number_input(
            f"RH_{i}",
            min_value=0.0,
            max_value=100.0,
            format="%.2f"
        )

st.subheader("**d) Outdoor Weather Indicators**")

with st.expander("🌤️ Outdoor Weather Indicators", expanded=True):
    
    values["T_out"] = st.number_input("Outdoor Temperature (°C)")

    values["Press_mm_hg"] = st.number_input("Pressure (mm Hg)")

    values["RH_out"] = st.number_input(
        "Outdoor Relative Humidity (%)",
        min_value=0.0,
        max_value=100.0
    )

    values["Windspeed"] = st.number_input("Wind Speed (m/s)")

    values["Visibility"] = st.number_input("Visibility (km)")

    values["Tdewpoint"] = st.number_input("Dew Point (°C)")


feature_names = [
    'lights', 'T1', 'RH_1', 'T2', 'RH_2', 'T3', 'RH_3', 'T4', 'RH_4', 'T5',
    'RH_5','T6', 'RH_6', 'T7', 'RH_7', 'T8', 'RH_8', 'T9', 'RH_9','T_out', 
    'Press_mm_hg', 'RH_out', 'Windspeed', 'Visibility', 'Tdewpoint'
]

input_data = pd.DataFrame(
    [[values[col] for col in feature_names]], 
    columns=feature_names
)    

# Prediction
st.markdown("---")

if st.button("⚡ Predict Energy Consumption"):
    try:
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)

        st.success(f"Predicted Appliance Energy Consumption: {prediction[0]:.2f} Wh")

    except Exception as e:
        st.error(f"Error in prediction: {e}")

st.markdown("---")
st.caption(
    "Note: The predictions are based on a Gradient Boosting model trained on historical data. "
    "Actual energy consumption may vary based on various factors."
)

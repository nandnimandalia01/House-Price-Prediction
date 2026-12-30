
import streamlit as st
import numpy as np
import pickle
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Custom colour theme
st.markdown("""
<style>
.stApp {
    background-color: #F3F7FA;
}
h1, h2, h3 {
    color: #183451;
}
p {
    color: #40566B;
}
.stButton > button {
    background-color: #167C80;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
    padding: 10px;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #125E63;
    color: white;
}
[data-testid="stMetric"] {
    background-color: #E3F1F0;
    padding: 18px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# Application title
st.title("🏠 House Price Predictor")
st.write(
    "Enter the housing details below to estimate "
    "the median house value using Linear Regression."
)

st.divider()

# Load saved Pickle model
model_path = Path(__file__).parent / "model" / "linear_regression_model.pkl"

try:
    with open(model_path, "rb") as file:
        model_data = pickle.load(file)

    coefficients = np.asarray(
        model_data["coefficients"], dtype=float
    )
    mean = np.asarray(model_data["mean"], dtype=float)
    std = np.asarray(model_data["std"], dtype=float)

    if len(coefficients) != 9 or len(mean) != 8 or len(std) != 8:
        raise ValueError("Saved model dimensions are incorrect.")

    if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std == 0):
        raise ValueError("Saved model contains invalid values.")

except Exception as e:
    st.error(f"Could not load the saved model: {e}")
    st.stop()

# Input form
st.subheader("Enter House Details")

with st.form("house_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        med_inc = st.number_input(
            "Median Income",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

        house_age = st.number_input(
            "House Age",
            min_value=0.0,
            value=30.0,
            step=1.0
        )

        ave_rooms = st.number_input(
            "Average Rooms",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

        ave_bedrms = st.number_input(
            "Average Bedrooms",
            min_value=0.0,
            value=1.0,
            step=0.1
        )

    with col2:
        population = st.number_input(
            "Population",
            min_value=0.0,
            value=1000.0,
            step=10.0
        )

        ave_occup = st.number_input(
            "Average Occupancy",
            min_value=0.0,
            value=3.0,
            step=0.1
        )

        latitude = st.number_input(
            "Latitude",
            min_value=32.0,
            max_value=42.0,
            value=34.05,
            step=0.01
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-125.0,
            max_value=-114.0,
            value=-118.25,
            step=0.01
        )

    submitted = st.form_submit_button("Predict House Price")

# Prediction
if submitted:

    if ave_occup == 0 or ave_rooms == 0:
        st.error("Average occupancy and average rooms must be greater than zero.")

    else:
        # Arrange inputs in the original training order
        new_house = np.array([[
            med_inc,
            house_age,
            ave_rooms,
            ave_bedrms,
            population,
            ave_occup,
            latitude,
            longitude
        ]], dtype=float)

        # Apply training data scaling
        scaled_house = (new_house - mean) / std

        # Add intercept
        house_with_intercept = np.c_[
            np.ones(scaled_house.shape[0]),
            scaled_house
        ]

        # Calculate prediction
        prediction = house_with_intercept @ coefficients

        # Convert target units into dollars
        predicted_price = prediction[0] * 100000

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            label="Estimated Median House Value",
            value=f"${predicted_price:,.2f}"
        )

        st.success("House price prediction completed successfully!")

        st.caption(
            "Note: This is an estimated value from the trained model, "
            "not a guaranteed market price. The dataset target is capped "
            "at $500,000."
        )

st.divider()

st.caption("House Price Prediction | Linear Regression | California Housing Dataset")

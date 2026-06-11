import streamlit as st
import pickle
import os
import numpy as np

# Load model
BASE_DIR = os.path.dirname(__file__)

path = os.path.join(
    BASE_DIR,
    "models",
    "random_forest.pkl"
)

with open(r"C:\Users\GHULE SAIKRISHNA\Desktop\ML END TO END PROJECT\models\random_forest.pkl", "rb") as f:
    model = pickle.load(f)

# Title
st.title("ML Prediction App")

st.write("Enter Features")

# Inputs
f1 = st.number_input("est_diameter_min")
f2 = st.number_input("est_diameter_max")
f3 = st.number_input("relative_velocity")
f4 = st.number_input("	miss_distance")

if st.button("Predict"):

    features = np.array(
        [[f1, f2, f3, f4]]
    )

    prediction = model.predict(
        features
    )

    st.success(
        f"Prediction: {prediction[0]}"
    )
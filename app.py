
import streamlit as st
import joblib
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# Load Model
model = joblib.load("models/heart_model.pkl")

st.title("❤️ Heart Disease Prediction System")
st.write("Enter patient details to get an educational ML prediction.")

st.divider()

# User Inputs
st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 45)
    sex = st.selectbox("Sex", ["Male", "Female"])
    cp = st.selectbox("Chest Pain Type", [1, 2, 3, 4])
    trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)
    chol = st.number_input("Cholesterol", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1])
    restecg = st.selectbox("Resting ECG", [0, 1, 2])

with col2:
    thalach = st.number_input("Maximum Heart Rate", 60, 250, 150)
    exang = st.selectbox("Exercise Induced Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
    slope = st.selectbox("Slope", [1, 2, 3])
    ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
    thal = st.selectbox("Thal", [3, 6, 7])

st.divider()

# Prediction
if st.button("Predict", use_container_width=True):

    input_data = pd.DataFrame([{
        "age": age,
        "sex": 1 if sex == "Male" else 0,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0]

st.subheader("Prediction Result")

st.write("No Disease Probability:",
         round(probability[0] * 100, 2), "%")

st.write("Disease Probability:",
         round(probability[1] * 100, 2), "%")

if prediction == 1:
    st.error("Possible Heart Disease Detected by Model")
else:
    st.success("No Heart Disease Detected by Model")

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load trained machine learning model
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.pkl")

model = load_model()

# Website title
st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️")

st.title("⚙️ Predictive Maintenance System")
st.write("Machine Failure Prediction Using Machine Learning")

st.info("Enter machine details to predict the possibility of machine failure.")

# User inputs
st.subheader("Machine Details")

machine_type = st.selectbox("Machine Type", ["L", "M", "H"])

air_temp = st.slider("Air Temperature (K)", 295.0, 305.0, 301.5)
process_temp = st.slider("Process Temperature (K)", 305.0, 315.0, 310.0)
speed = st.slider("Rotational Speed (RPM)", 1000, 3000, 1500)
torque = st.slider("Torque (Nm)", 3.0, 80.0, 40.0)
tool_wear = st.slider("Tool Wear (minutes)", 0, 250, 100)

# Prediction button
if st.button("Predict Machine Failure"):

    machine = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature": air_temp,
        "Process temperature": process_temp,
        "Rotational speed": speed,
        "Torque": torque,
        "Tool wear": tool_wear
    }])

    probability_values = model.predict_proba(machine)[0]
    failure_index = list(model.classes_).index(1)
    probability = probability_values[failure_index]

    st.subheader("Prediction Result")
    st.metric("Failure Probability", f"{probability * 100:.2f}%")

    if probability >= 0.40:
        st.error("⚠️ Higher Failure Risk Detected")
    else:
        st.success("✅ Machine Condition: Normal")

    st.caption("Prediction threshold: 0.40")
    st.caption("This is an educational ML prediction, not a guarantee of machine safety.")

import streamlit as st
import numpy as np
import pickle
from sklearn.datasets import load_breast_cancer

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load feature names
data = load_breast_cancer()
feature_names = data.feature_names

st.title("🧠 Stacking Classifier - Breast Cancer Prediction")

st.write("Enter feature values below:")

# Input fields dynamically
inputs = []
for feature in feature_names:
    val = st.number_input(feature, value=0.0)
    inputs.append(val)

if st.button("Predict"):
    input_array = np.array(inputs).reshape(1, -1)
    prediction = model.predict(input_array)[0]
    prob = model.predict_proba(input_array)[0]

    st.subheader("Result")
    if prediction == 1:
        st.success("Benign (Non-Cancerous)")
    else:
        st.error("Malignant (Cancerous)")

    st.write("Probability:", prob)
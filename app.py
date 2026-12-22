import os
import joblib
import pandas as pd
import streamlit as st
from features import add_features

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="centered")
st.title("📊 Telco Customer Churn Prediction")
st.write("Enter customer details below to predict churn probability.")

MODEL_PATH = "outputs/best_model.joblib"

if not os.path.exists(MODEL_PATH):
    st.warning("Trained model not found yet (`outputs/best_model.joblib`). Run the training pipeline first.")
else:
    model = joblib.load(MODEL_PATH)
    with st.form("churn_form"):
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=840.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        submitted = st.form_submit_button("Predict Churn")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "gender": "Female",
                    "SeniorCitizen": 0,
                    "Partner": "No",
                    "Dependents": "No",
                    "tenure": tenure,
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": "Fiber optic",
                    "OnlineSecurity": "No",
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": "No",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": contract,
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }
            ]
        )
        enriched_df = add_features(input_df)
        prob = model.predict_proba(enriched_df)[0][1]
        pred = "Churn" if prob >= 0.5 else "No Churn"
        st.subheader(f"Prediction: {pred}")
        st.progress(float(prob))
        st.write(f"Churn Probability: **{prob:.2%}**")
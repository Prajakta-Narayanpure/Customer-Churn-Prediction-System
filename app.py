import streamlit as st
import pandas as pd
import joblib

# ---------------- LOAD MODEL ----------------
model = joblib.load("churn_model.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("📉 Customer Churn Prediction System")
st.write("Predict whether a customer is likely to churn")

# ---------------- CUSTOMER INPUT FORM ----------------
st.subheader("🧑 Customer Details")

tenure = st.slider("Tenure (Months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 500.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
online_security = st.selectbox("Online Security", ["Yes", "No"])
online_backup = st.selectbox("Online Backup", ["Yes", "No"])
device_protection = st.selectbox("Device Protection", ["Yes", "No"])
multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No"])

# ---------------- ENCODING MAPS ----------------
yes_no = {"No": 0, "Yes": 1}
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}

# ---------------- CREATE FULL FEATURE SET ----------------
# Get all feature names used during training
model_features = model.feature_names_in_

# Initialize all features with 0
input_data = {feature: 0 for feature in model_features}

# Update with user inputs
input_data["tenure"] = tenure
input_data["MonthlyCharges"] = monthly_charges
input_data["TotalCharges"] = total_charges
input_data["Contract"] = contract_map[contract]
input_data["InternetService"] = internet_map[internet_service]
input_data["Dependents"] = yes_no[dependents]
input_data["OnlineSecurity"] = yes_no[online_security]
input_data["OnlineBackup"] = yes_no[online_backup]
input_data["DeviceProtection"] = yes_no[device_protection]
input_data["MultipleLines"] = yes_no[multiple_lines]

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

# ---------------- PREDICTION ----------------
if st.button("🔮 Predict Churn"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer is likely to churn (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Customer is likely to stay (Probability: {1 - probability:.2f})")

# ---------------- FEATURE IMPORTANCE ----------------
st.subheader("📊 Feature Importance")

importance_df = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

st.bar_chart(importance_df.set_index("Feature"))

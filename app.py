import streamlit as st
import pandas as pd
import joblib

model = joblib.load("churn_model.pkl")
columns = joblib.load("columns.pkl")

st.title("Customer Churn Predictor")
st.write("Enter a customer's details to estimate their chance of leaving.")

# ---- Inputs ----
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
payment = st.selectbox("Payment method", ["Manual", "Credit card (automatic)", "Other automatic"])

col1, col2 = st.columns(2)
with col1:
    senior = st.checkbox("Senior citizen")
    partner = st.checkbox("Has partner")
    dependents = st.checkbox("Has dependents")
    phone = st.checkbox("Phone service", value=True)
    multiple = st.checkbox("Multiple lines")
    paperless = st.checkbox("Paperless billing")
with col2:
    security = st.checkbox("Online security")
    backup = st.checkbox("Online backup")
    protection = st.checkbox("Device protection")
    support = st.checkbox("Tech support")
    tv = st.checkbox("Streaming TV")
    movies = st.checkbox("Streaming movies")

male = st.checkbox("Male")

# ---- Build one row in the same format the model was trained on ----
row = {c: 0 for c in columns}

def put(name, value):
    for c in columns:
        if c.lower() == name.lower():
            row[c] = value

put("Tenure", tenure)
put("MonthlyCharges", monthly)
put("TotalCharges", tenure * monthly)
put("Contract_One year", contract == "One year")
put("Contract_Two year", contract == "Two year")
put("InternetService_Fiber optic", internet == "Fiber optic")
put("InternetService_No", internet == "No")
put("PaymentMethod_Manual", payment == "Manual")
put("PaymentMethod_Credit card (automatic)", payment == "Credit card (automatic)")
put("SeniorCitizen", senior)
put("Partner_Yes", partner)
put("Dependents_Yes", dependents)
put("PhoneService_Yes", phone)
put("MultipleLines_Yes", multiple)
put("PaperlessBilling_Yes", paperless)
put("OnlineSecurity_Yes", security)
put("OnlineBackup_Yes", backup)
put("DeviceProtection_Yes", protection)
put("TechSupport_Yes", support)
put("StreamingTV_Yes", tv)
put("StreamingMovies_Yes", movies)
put("Gender_Male", male)

X_new = pd.DataFrame([row], columns=columns).astype(float)

# ---- Predict ----
if st.button("Predict"):
    prob = model.predict_proba(X_new)[0, 1]
    st.metric("Churn risk", f"{prob:.0%}")
    if prob >= 0.5:
        st.error("High risk: this customer is likely to leave.")
    else:
        st.success("Lower risk: this customer is likely to stay.")
    st.caption("Model: Logistic Regression with balanced class weights.")

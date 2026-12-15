import streamlit as st
import pandas as pd
import joblib

# Load trained model and feature names
model = joblib.load("loan_default_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Page configuration
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("Loan Default Risk Prediction")

st.write("Enter customer details to predict loan default risk.")

# Customer input form
with st.form("loan_form"):

    st.subheader("Personal Details")

    age = st.number_input("Age", 18, 69, 25)

    income = st.number_input(
        "Annual Income",
        min_value=15000,
        max_value=149999,
        value=30000
    )

    education = st.selectbox(
        "Education",
        ["High School", "Bachelor's", "Master's", "PhD"]
    )

    employment = st.selectbox(
        "Employment Type",
        ["Full-time", "Part-time", "Self-employed", "Unemployed"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

    st.subheader("Loan Details")

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=5000,
        max_value=249999,
        value=10000
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=849,
        value=600
    )

    interest_rate = st.number_input(
        "Interest Rate",
        min_value=0.0,
        value=10.0
    )

    loan_term = st.number_input(
        "Loan Term",
        min_value=0,
        value=12
    )

    dti_ratio = st.number_input(
        "DTI Ratio",
        min_value=0.1,
        max_value=0.9,
        value=0.3
    )

    num_credit_lines = st.number_input(
        "Number of Credit Lines",
        min_value=0,
        value=2
    )

    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Auto", "Business", "Education", "Home", "Other"]
    )

    st.subheader("Employment and Other Details")

    months_employed = st.number_input(
        "Months Employed",
        min_value=0,
        value=12
    )

    has_mortgage = st.selectbox(
        "Has Mortgage?",
        ["Yes", "No"]
    )

    has_dependents = st.selectbox(
        "Has Dependents?",
        ["Yes", "No"]
    )

    has_cosigner = st.selectbox(
        "Has Co-Signer?",
        ["Yes", "No"]
    )

    submit = st.form_submit_button("Predict Loan Risk")


# Prediction
if submit:

    input_data = {
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate": interest_rate,
        "LoanTerm": loan_term,
        "DTIRatio": dti_ratio,
        "Education": education,
        "EmploymentType": employment,
        "MaritalStatus": marital_status,
        "HasMortgage": has_mortgage,
        "HasDependents": has_dependents,
        "LoanPurpose": loan_purpose,
        "HasCoSigner": has_cosigner
    }

    input_df = pd.DataFrame([input_data])

    binary_columns = [
        "HasMortgage",
        "HasDependents",
        "HasCoSigner"
    ]

    for col in binary_columns:
        input_df[col] = input_df[col].map({
            "Yes": 1,
            "No": 0
        })

    input_df = pd.get_dummies(input_df, dtype=int)

    input_df = input_df.reindex(
        columns=model_columns,
        fill_value=0
    )

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0]

    st.subheader("Prediction Result")

    st.write("Input features sent to model:")
    st.dataframe(input_df)

    st.write("No Default Probability:", probability[0])
    st.write("Default Probability:", probability[1])

    if prediction == 1:
        st.error("High Risk: Model predicts Default.")
    else:
        st.success("Lower Risk: Model predicts No Default.")

    st.caption(
        "This is a machine-learning prediction, not a guarantee "
        "of whether a customer will repay the loan."
    )
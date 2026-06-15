import streamlit as st
import joblib
import pandas as pd

models = joblib.load('churn_models.pkl')
model_columns = joblib.load('model_columns.pkl')
ordinal_maps = joblib.load('ordinal_maps.pkl')
comparison = pd.read_csv('model_comparison.csv')

st.title('Customer Churn Prediction')

# collect raw input
col1, col2, col3 = st.columns(3)

with col1:
    customer_age = st.number_input("Customer Age", 18, 100, 40)
    gender = st.selectbox("Gender", ["M", "F"])
    dependent_count = st.number_input("Dependent Count", 0, 10, 2)
    total_relationship_count = st.number_input("Total Relationship Count", 0, 10, 2)
    month_inactive_12_month = st.number_input("Month Inactive 12 Month", 0, 12, 2)
    contact_count_12_month = st.number_input("Contact Count 12 Month", 0, 12, 2)

with col2:
    education = st.selectbox("Education Level", list(ordinal_maps["Education_Level"].keys()))
    marital_status = st.selectbox("Marital Status", ['Married', 'Single', 'Divorced', 'Unknown'])
    income_category = st.selectbox("Income Category", list(ordinal_maps["Income_Category"].keys()))
    total_amt_chng_Q4_Q1 = st.number_input("Total Amt Change Q4-Q1", 0.0, 1.0, 0.1)
    avg_utilization_ratio = st.number_input("Average Utilization Ratio", 0.0, 1.0, 0.1)
    total_ct_chng_Q4_Q1 = st.number_input("Total Count Change Q4-Q1", 0.0, 1.0, 0.1)

with col3:
    card_category = st.selectbox("Card Category", list(ordinal_maps["Card_Category"].keys()))
    months_on_book = st.number_input("Month on Book", 1, 50, 1)
    credit_limit = st.number_input("Credit Limit", 0.0, 500000.0, 500.0)
    inactivity_vs_tenure_ratio = st.number_input("Inactive vs Tenure Ratio", 0.0, 1.0, 0.1)
    trans_amt_vs_trans_ct_difference_Q4_Q1 = st.number_input("Transaction amt vs trans ct Difference Q4-Q1", -1.0, 1.0, 0.1)
    total_revolving_balance = st.number_input("Total Revolving Balance", 0, 5000, 1)

model_choice = st.selectbox("Chose Model", list(models.keys()))

if st.button("Predict"):
    input_df = pd.DataFrame({
        "Customer_Age" : [customer_age],
        "Gender" : [gender],
        "Dependent_count" : [dependent_count],
        "Total_relationship_count" : [total_relationship_count],
        "Month_inactive_12_month" : [month_inactive_12_month],
        "Contact_count_12_month" : [contact_count_12_month],
        "Education_Level" : [education],
        "Income_Category" : [income_category],
        "Total_Amt_Chng_Q4_Q1" : [total_amt_chng_Q4_Q1],
        "Avg_utilization_ratio" : [avg_utilization_ratio],
        "Total_ct_chng_Q4_Q1" : [total_ct_chng_Q4_Q1],
        "Card_Category" : [card_category],
        "Months_on_book" : [months_on_book],
        "Credit_limit" : [credit_limit],
        "Inactive_vs_Tenure_Ratio" : [inactivity_vs_tenure_ratio],
        "Transaction_amt_vs_trans_ct_difference" : [trans_amt_vs_trans_ct_difference_Q4_Q1],
        "Total_revolving_balance" : [total_revolving_balance]
    })

    input_df['Education_Level'] = input_df['Education_Level'].map(ordinal_maps['Education_Level'])
    input_df['Income_Category'] = input_df['Income_Category'].map(ordinal_maps['Income_Category'])
    input_df['Card_Category'] = input_df['Card_Category'].map(ordinal_maps['Card_Category'])

    input_encoded = pd.get_dummies(input_df)

    input_final = input_encoded.reindex(columns=model_columns, fill_value=0)

    model = models[model_choice]
    prediction = model.predict(input_final)[0]
    proba = model.predict_proba(input_final)[0][1]

    if prediction == 1:
        st.error(f"Likely to churn (probability: {proba:.2%})")
    else:
        st.success(f"Likely to stay (churn probability: {proba:.2%})")
st.subheader("Model Comparison")
st.dataframe(comparison)
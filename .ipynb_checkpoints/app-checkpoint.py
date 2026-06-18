import streamlit as st
import joblib
import pandas as pd

# load everything
models = joblib.load('churn_models.pkl')
model_columns = joblib.load('model_columns.pkl')
ordinal_maps = joblib.load('ordinal_maps.pkl')
comparison = pd.read_csv('model_comparison.csv')
scaler = joblib.load('scale.pkl')

st.title('Customer Churn Prediction')

# collect raw input
col1, col2, col3 = st.columns(3)

with col1:
    customer_age = st.number_input("Customer Age", 18, 100, 40)
    gender = st.selectbox("Gender", ["M", "F"])
    total_relationship_count = st.number_input("Total Relationship Count", 0, 10, 2)
    month_inactive_12_month = st.number_input("Month Inactive 12 Month", 0, 6, 2)
    contact_count_12_month = st.number_input("Contact Count 12 Month", 0, 6, 2)
    total_trans_count = st.number_input("Total Transaction Count", 10, 139, 20)

with col2:
    education = st.selectbox("Education Level", list(ordinal_maps["Education_Level"].keys()))
    marital_status = st.selectbox("Marital Status", ['Married', 'Single', 'Divorced', 'Unknown'])
    income_category = st.selectbox("Income Category", list(ordinal_maps["Income_Category"].keys()))
    total_amt_chng_Q4_Q1 = st.number_input("Total Amt Change Q4-Q1", 0.0, 1.0, 0.1)
    avg_utilization_ratio = st.number_input("Average Utilization Ratio", 0.0, 0.995, 0.1)
    total_ct_chng_Q4_Q1 = st.number_input("Total Count Change Q4-Q1", 0.0, 1.0, 0.1)

with col3:
    card_category = st.selectbox("Card Category", list(ordinal_maps["Card_Category"].keys()))
    total_trans_amount = st.number_input("Total Transaction Amount", 530, 17995, 5000)
    credit_limit = st.number_input("Credit Limit", 0.0, 500000.0, 500.0)
    inactivity_vs_tenure_ratio = st.number_input("Inactive vs Tenure Ratio", 0.0, 1.0, 0.1)
    trans_amt_vs_trans_ct_difference_Q4_Q1 = st.number_input("Transaction amt vs trans ct Difference Q4-Q1", -1.0, 1.0, 0.1)
    total_revolving_balance = st.number_input("Total Revolving Balance", 0, 2517, 50)

model_choice = st.selectbox("Chose Model", list(models.keys()))

if st.button("Predict"):
    input_df = pd.DataFrame({
        "Customer_Age" : [customer_age],
        "Total_Relationship_Count" : [total_relationship_count],
        "Months_Inactive_12_mon" : [month_inactive_12_month],
        "Contacts_Count_12_mon" : [contact_count_12_month],
        "Education_Level" : [education],
        "Income_Category" : [income_category],
        "Total_Amt_Chng_Q4_Q1" : [total_amt_chng_Q4_Q1],
        "Avg_Utilization_Ratio" : [avg_utilization_ratio],
        "Total_Ct_Chng_Q4_Q1" : [total_ct_chng_Q4_Q1],
        "Card_Category" : [card_category],
        "Total_Trans_Ct" : [total_trans_count],
        "Credit_Limit" : [credit_limit],
        "Inactivity_vs_Tenure_Ratio" : [inactivity_vs_tenure_ratio],
        "Trans_Amt_vs_Trans_Ct_Difference_Q4_Q1" : [trans_amt_vs_trans_ct_difference_Q4_Q1],
        "Total_Revolving_Bal" : [total_revolving_balance],
        "Total_Trans_Amt" : [total_trans_amount],
        "Gender_M" : [1 if gender == 'M' else 0],
        "Marital_Status_Married" : [1 if marital_status == 'Married' else 0],
        "Marital_Status_Married" : [1 if marital_status == 'Single' else 0],   
    })

    input_df['Education_Level'] = ordinal_maps['Education_Level'].get(education, 0)
    input_df['Income_Category'] = ordinal_maps['Income_Category'].get(income_category, 0)
    input_df['Card_Category'] = ordinal_maps['Card_Category'].get(card_category, 0)

    input_df['Gender_M'] = 1 if gender == 'M' else 0
    input_df['Marital_Status_Married'] = 1 if marital_status == 'Married' else 0
    input_df['Marital_Status_Single'] = 1 if marital_status == 'Single' else 0

    input_final = input_df.reindex(columns=model_columns, fill_value=0)

    input_scaled = scaler.transform(input_final)

    
    model = models[model_choice]
    prediction = model.predict(input_final)[0]
    proba = model.predict_proba(input_final)[0][1]

    if prediction == 1:
        st.error(f"Likely to churn (probability: {proba:.2%})")
    else:
        st.success(f"Likely to stay (churn probability: {proba:.2%})")
st.subheader("Model Comparison")
st.dataframe(comparison)
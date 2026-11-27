from src.inference import predict_churn

test_customer = {
    "gender": 1,
    "SeniorCitizen": 0,
    "tenure": 5,
    "MonthlyCharges": 85.50,
    "TotalCharges": 427.50,

    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
}

result = predict_churn(test_customer)

print(result)


print("--------------------------------------------------------------------------------------------------------")
print("------------------------------------Second Prediction----------------------------------------------------")
print("--------------------------------------------------------------------------------------------------------")


test_customer_2 = {
    "gender": 0,
    "SeniorCitizen": 0,
    "tenure": 60,
    "MonthlyCharges": 50.00,
    "TotalCharges": 3000.00,

    "Partner": "Yes",
    "Dependents": "Yes",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)"
}

result = predict_churn(test_customer_2)
print(result)

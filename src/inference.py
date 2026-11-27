import json
import joblib
import pandas as pd
from tensorflow.keras.models import load_model
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

def load_artifacts():
    scaler = joblib.load(ARTIFACTS_DIR / "scaler.pkl")
    encoder = joblib.load(ARTIFACTS_DIR / "encoder.pkl")
    rfe = joblib.load(ARTIFACTS_DIR / "rfe.pkl")

    with open(ARTIFACTS_DIR / "config.json", "r") as file:
        config = json.load(file)

    model = load_model(
        ARTIFACTS_DIR / "Baseline(RFE_Feature)_keras_model.keras"
    )
    return encoder, rfe, scaler, model, config


def predict_churn(customer_data):
    encoder, rfe, scaler, model, config = load_artifacts()

    customer_df = pd.DataFrame([customer_data])

    numerical_features = [
        "gender",
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    categorical_features = list(encoder.feature_names_in_)

    required_features = numerical_features + categorical_features

    missing_features = [
        feature
        for feature in required_features
        if feature not in customer_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    numerical_data = customer_df[numerical_features]

    categorical_data = customer_df[categorical_features]

    encoded_data = encoder.transform(categorical_data)

    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoder.get_feature_names_out()
    )

    final_features = pd.concat(
        [
            numerical_data.reset_index(drop=True),
            encoded_df.reset_index(drop=True)
        ],
        axis=1
    )

    final_features = final_features[
        rfe.feature_names_in_
    ]

    selected_data = rfe.transform(final_features)

    selected_features = final_features.columns[rfe.get_support()]
    print("Selected features:")
    print(selected_features.tolist())

    selected_df = pd.DataFrame(
        selected_data,
        columns=selected_features
    )

    scaled_data = scaler.transform(selected_df)

    probability = model.predict(
        scaled_data,
        verbose=0
    )[0][0]

    threshold = config["threshold"]

    prediction = int(probability >= threshold)

    result =  {
        "churn_probability": float(probability),
        "prediction": "Churn" if prediction == 1 else "No Churn"
    }

    return f'''
    ------------------------------------------------------------------------------------------------------
    The Model Output -- {result}
    ------------------------------------------------------------------------------------------------------
    '''

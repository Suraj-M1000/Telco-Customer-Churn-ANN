# Telco Customer Churn Prediction using Artificial Neural Networks

A Deep Learning project that predicts customer churn using an Artificial Neural Network (ANN). The project explores data preprocessing, categorical encoding, feature selection, class imbalance, decision-threshold optimization, hyperparameter tuning, model evaluation, and reusable inference.

The primary objective is to identify customers who are likely to discontinue their telecom services, with particular emphasis on improving churn detection.

---

## 1. Project Overview

Customer churn is an important business problem in the telecommunications industry. Identifying customers who are likely to leave allows businesses to investigate potential retention strategies.

This project uses the IBM Telco Customer Churn dataset to develop a binary classification model using an Artificial Neural Network.

Rather than focusing only on overall accuracy, the project investigates how different machine learning decisions affect the detection of actual churn customers.

### Key Objectives

- Perform data cleaning and preprocessing.
- Encode categorical variables using One-Hot Encoding.
- Apply Recursive Feature Elimination (RFE).
- Develop and evaluate an ANN architecture.
- Investigate class imbalance using class weighting.
- Optimize the classification decision threshold.
- Perform hyperparameter tuning using KerasTuner.
- Evaluate the final model using classification metrics and error analysis.
- Develop a reusable inference pipeline using saved model artifacts.

---

## 2. Dataset

**Dataset:** IBM Telco Customer Churn

url - "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/refs/heads/master/data/Telco-Customer-Churn.csv"

The dataset contains customer information, service subscriptions, account details, and churn status.

### Dataset Information

| Attribute | Value |
|---|---:|
| Original records | 7,043 |
| Original features | 21 |
| Invalid TotalCharges records | 11 |
| Final records | 7,032 |
| Target variable | Churn |

### Target Distribution

| Class | Records | Percentage |
|---|---:|---:|
| No Churn | 5,174 | 73.5% |
| Churn | 1,869 | 26.5% |

The target variable is:

- `0` — No Churn
- `1` — Churn

The dataset has an imbalanced target distribution, with approximately 26.5% of customers belonging to the churn class.

This imbalance is considered during model experimentation and evaluation.

---

## 3. Project Workflow

The project follows the workflow below:

1. Dataset inspection and cleaning.
2. Train-test splitting.
3. Categorical encoding.
4. Feature selection using RFE.
5. Feature scaling.
6. ANN architecture development.
7. Model experimentation.
8. Decision-threshold optimization.
9. Hyperparameter tuning.
10. Final model selection.
11. Final evaluation and error analysis.
12. Artifact serialization and inference development.

---

## 4. Data Preprocessing

### 4.1 Data Cleaning

The `TotalCharges` column was initially stored as an object/string column.

It was converted into a numerical representation.

During conversion, 11 records contained invalid or missing `TotalCharges` values. These records were removed.

The resulting dataset contained 7,032 records.

### 4.2 Train-Test Split

The dataset was divided into training and testing subsets before fitting preprocessing objects.

| Dataset | Records |
|---|---:|
| Training | 5,625 |
| Testing | 1,407 |

The test set was kept separate from preprocessing fitting, feature selection, and threshold optimization.

### 4.3 Categorical Encoding

Categorical variables were encoded using Scikit-learn's `OneHotEncoder`.

```python
OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)
```

The encoder was fitted using training data and subsequently used to transform the test data.

`handle_unknown="ignore"` allows the encoder to handle previously unseen categorical combinations without failing during inference.

The numerical features were retained separately and combined with the encoded categorical features.

The resulting feature representation contained 44 features.

### 4.4 Numerical Features

The numerical feature columns were:

- gender
- SeniorCitizen
- tenure
- MonthlyCharges
- TotalCharges

### 4.5 Categorical Features

The categorical columns supplied to the encoder were:

- Partner
- Dependents
- PhoneService
- MultipleLines
- InternetService
- OnlineSecurity
- OnlineBackup
- DeviceProtection
- TechSupport
- StreamingTV
- StreamingMovies
- Contract
- PaperlessBilling
- PaymentMethod

---

## 5. Feature Selection — Recursive Feature Elimination

Recursive Feature Elimination (RFE) was used to identify a smaller subset of relevant features.

A Random Forest classifier was used as the estimator.

```python
base_model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

RFE_model = RFE(
    estimator=base_model,
    n_features_to_select=6
)
```

Feature selection was fitted using training data only.

### Selected Features

The six selected features were:

1. `tenure`
2. `MonthlyCharges`
3. `TotalCharges`
4. `OnlineSecurity_No`
5. `TechSupport_No`
6. `Contract_Month-to-month`

The fitted RFE selector was then applied to both training and testing data.

| Dataset | Before RFE | After RFE |
|---|---:|---:|
| Training | 44 | 6 |
| Testing | 44 | 6 |

The fitted RFE object was saved as `rfe.pkl` for reuse during inference.

---

## 6. Feature Scaling

The selected six features were standardized using Scikit-learn's `StandardScaler`.

```python
StandardScaler()
```

The scaler was fitted using the selected training features.

The same fitted scaler was subsequently used to transform the test features.

This ensures that the model receives consistently scaled inputs.

The fitted scaler was saved as:

`scaler.pkl`

---

## 7. ANN Architecture

The project uses a Sequential Artificial Neural Network built with TensorFlow/Keras.

### Selected V1 Architecture

```text
Input Layer (6 Features)
        |
        v
Dense Layer (64 neurons, ReLU)
        |
        v
Dense Layer (32 neurons, ReLU)
        |
        v
Dense Layer (16 neurons, ReLU)
        |
        v
Dense Layer (8 neurons, ReLU)
        |
        v
Output Layer (1 neuron, Sigmoid)
```

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | 6 → 64 → 32 → 16 → 8 → 1 |
| Hidden activation | ReLU |
| Output activation | Sigmoid |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Loss function | Binary Crossentropy |
| Epochs | 32 |
| Batch size | 32 |
| Trainable parameters | 3,201 |

The sigmoid output produces a probability between 0 and 1, representing the estimated probability of customer churn.

---

## 8. Model Experiments

Several experiments were conducted to understand the effect of feature selection, class imbalance, decision thresholds, and hyperparameter optimization.

### Experiment 1 — V1 ANN with RFE Features

The initial ANN was trained using the six RFE-selected features.

**Default classification threshold:** 0.50

| Metric | Result |
|---|---:|
| Accuracy | 78.96% |
| Churn Recall | ~52% |
| Churn F1-score | ~57% |

The model performed reasonably well on the majority non-churn class but missed a considerable number of actual churn customers.

### Experiment 2 — ANN Using All 44 Features

The ANN was trained using all 44 encoded features instead of the six selected features.

| Metric | Result |
|---|---:|
| Accuracy | 75.62% |
| Churn Recall | 53% |
| Churn F1-score | 53% |

The 44-feature experiment did not outperform the six-feature V1 model.

This experiment demonstrated that increasing the number of input features does not necessarily improve ANN performance.

### Experiment 3 — Decision Threshold Optimization

The default classification threshold of 0.50 was investigated.

A validation-based threshold selection process was used, with F1-score as the selection metric.

| Threshold | Validation F1-score |
|---|---:|
| 0.30 | 0.617 |
| 0.35 | 0.612 |
| 0.40 | 0.605 |
| 0.45 | 0.588 |
| 0.50 | 0.575 |

A threshold of **0.30** was selected as the final operating threshold for the churn-focused objective.

The threshold was selected using validation data rather than the final test set.

### Experiment 4 — Hyperparameter Tuning with KerasTuner

KerasTuner Hyperband was used to investigate alternative ANN configurations.

The search space included:

- Hidden layers: 2–4
- First hidden layer units: 32, 64, 128
- Subsequent layer units: 16, 32, 64
- Learning rates: 0.001, 0.005, 0.01
- Maximum epochs: 32
- Hyperband factor: 3

A total of 90 trials were conducted.

**Best validation accuracy:** 0.8062

**Best hyperparameters:**

| Hyperparameter | Selected Value |
|---|---:|
| Hidden layers | 3 |
| First layer | 32 |
| Second layer | 16 |
| Third layer | 32 |
| Learning rate | 0.005 |

The resulting architecture was:

```text
6 → 32 → 16 → 32 → 1
```

Test performance:

| Metric | Result |
|---|---:|
| Accuracy | 78.54% |
| Churn Recall | 49% |
| Churn F1-score | 55% |

Although the tuned model achieved better validation accuracy, it did not outperform the original V1 architecture on the unseen test set.

Therefore, the original V1 architecture was retained.

---

## 9. Final Model Selection

After comparing the experiments, the original V1 ANN architecture was selected.

### Final Configuration

| Component | Selected Configuration |
|---|---|
| Model | Artificial Neural Network |
| Input features | 6 |
| Architecture | 64 → 32 → 16 → 8 |
| Output | 1 sigmoid neuron |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Loss | Binary Crossentropy |
| Operating threshold | 0.30 |

### Selected Input Features

```python
[
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "OnlineSecurity_No",
    "TechSupport_No",
    "Contract_Month-to-month"
]
```

The decision threshold is a classification policy applied to the model's predicted probability. It does not change the ANN architecture or its learned weights.

---

## 10. Final Model Evaluation

The selected model was evaluated on the held-out test dataset using the frozen final configuration and the 0.30 operating threshold.

### Final Performance Metrics

| Metric | Score |
|---|---:|
| Accuracy | 75.69% |
| Precision | 53.07% |
| Recall | 74.06% |
| F1-score | 61.83% |
| ROC-AUC | 82.62% |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No Churn (0) | 0.89 | 0.76 | 0.82 | 1,033 |
| Churn (1) | 0.53 | 0.74 | 0.62 | 374 |

### Confusion Matrix

```text
                 Predicted
                 No    Yes

Actual No        788   245
Actual Yes        97   277
```

| Outcome | Count |
|---|---:|
| True Negatives | 788 |
| False Positives | 245 |
| False Negatives | 97 |
| True Positives | 277 |

### Interpretation

The final model correctly identifies approximately 74% of actual churn customers.

Out of 374 actual churn customers, 277 were correctly identified.

The model also produces 245 false positives, indicating that some customers predicted as high-risk ultimately belong to the non-churn class.

The ROC-AUC of 0.826 indicates reasonably good discrimination between churn and non-churn customers.

---

## 11. Error Analysis

Error analysis was performed to understand the characteristics of customers incorrectly classified by the model.

### 11.1 False Negatives

**Total: 97**

These are customers who actually churned but were predicted as non-churn.

Average characteristics:

| Feature | Mean |
|---|---:|
| Tenure | 30.21 |
| Monthly Charges | 62.80 |
| Total Charges | 2,441.98 |

Contract distribution:

| Contract | Count |
|---|---:|
| Month-to-month | 52 |
| One year | 37 |
| Two year | 8 |

The false-negative group was relatively heterogeneous.

Some actual churners did not exhibit the obvious high-risk characteristics captured by the model.

### 11.2 False Positives

**Total: 245**

These are customers predicted as churn but who actually did not churn.

Average characteristics:

| Feature | Mean |
|---|---:|
| Tenure | 16.80 |
| Monthly Charges | 73.62 |
| Total Charges | 1,422.63 |

Contract distribution:

| Contract | Count |
|---|---:|
| Month-to-month | 242 |
| One year | 3 |

Additional observations:

- 219 false positives had no online security.
- 214 false positives had no technical support.

The false-positive group was heavily concentrated among customers with shorter tenure, month-to-month contracts, higher monthly charges, and no online security or technical support.

The model identifies these customers as higher risk, but not all of them ultimately churn.

---

## 12. Reusable Inference Pipeline

A reusable inference module was developed in:

`src/inference.py`

The module loads the saved preprocessing objects and ANN model, allowing predictions on new customer records without retraining the pipeline.

### Inference Workflow

```text
Raw Customer Input
        |
        v
DataFrame Conversion
        |
        v
OneHotEncoder.transform()
        |
        v
44 Encoded Features
        |
        v
RFE.transform()
        |
        v
6 Selected Features
        |
        v
StandardScaler.transform()
        |
        v
Trained ANN
        |
        v
Churn Probability
        |
        v
Threshold = 0.30
        |
        v
Churn / No Churn
```

All preprocessing objects are loaded from saved artifacts.

No fitting or retraining occurs during inference.

### Example Usage

```python
from src.inference import predict_churn

customer = {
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

result = predict_churn(customer)

print(result)
```

Example output:

```python
{
    "churn_probability": 0.7313975095748901,
    "prediction": "Churn"
}
```

The returned probability is compared against the configured operating threshold of 0.30.

---

## 13. Project Structure

```text
ANN/
│
├── artifacts/
│   ├── Baseline(RFE_Feature)_keras_model.keras
│   ├── Baseline(Tuned)_keras_model.keras
│   ├── config.json
│   ├── encoder.pkl
│   ├── rfe.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── ANN_Architecture.ipynb
│   └── ANN_Model.ipynb
│
├── src/
│   ├── __init__.py
│   └── inference.py
│
├── tests/
│   └── test_inference.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Artifact Description

| Artifact | Purpose |
|---|---|
| Baseline(RFE_Feature)_keras_model.keras | Selected final ANN model |
| Baseline(Tuned)_keras_model.keras | KerasTuner experimental model |
| encoder.pkl | Fitted OneHotEncoder |
| rfe.pkl | Fitted RFE selector |
| scaler.pkl | Fitted StandardScaler |
| config.json | Threshold and selected feature configuration |

---

## 14. Installation and Setup

### Prerequisites

- Python 3.12
- pip
- Git

### Clone the Repository

```bash
git clone https://github.com/Suraj-M1000/Telco-Customer-Churn-ANN.git
cd ANN
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Inference Testing

From the project root:

```bash
python tests/test_inference.py
```

The inference module loads the saved model and preprocessing artifacts to generate predictions for new customer records.

### Reproducing the KerasTuner Experiment

KerasTuner was used separately in Google Colab.

To reproduce the hyperparameter-tuning experiment, install:

```bash
pip install keras-tuner
```

The saved tuned model is included as an experimental artifact.

---

## 15. Limitations

- The model is trained on a single telecom customer churn dataset.
- The dataset may not represent customer behavior across all telecom providers or regions.
- The final ANN uses six selected features, which limits the information available to the model.
- False positives remain relatively high at the selected operating threshold.
- The 0.30 threshold reflects the project's churn-focused evaluation objective and may not be optimal for every business scenario.
- The model estimates churn probability but does not establish why a particular customer will churn.
- The project is intended for educational and portfolio purposes, not direct production deployment.

---

## 16. Future Improvements

Potential future extensions include:

- Comparing ANN performance against additional classical ML models.
- Exploring explainability techniques such as SHAP.
- Investigating different feature-selection strategies.
- Evaluating probability calibration.
- Developing a simple web application for customer churn predictions.
- Investigating business-cost-based threshold optimization.
- Testing the model on additional customer datasets.

---

## 17. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Hyperparameter Tuning | KerasTuner |
| Model Serialization | Joblib, Keras |
| Development | Jupyter Notebook, Google Colab |
| Version Control | Git, GitHub |

---

## 18. Project Status

**Completed:** Model development, experimentation, evaluation, error analysis, artifact saving, and reusable inference pipeline.

**Project Type:** Machine Learning / Deep Learning Portfolio Project

**Focus:** Binary Classification — Customer Churn Prediction

---

*This project was developed as a learning and portfolio exercise to explore practical Deep Learning workflows, model evaluation, and reusable inference.*

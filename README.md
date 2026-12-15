# Loan Default Risk Prediction

An end-to-end Machine Learning project that predicts whether a loan applicant is likely to default on a loan based on financial, personal, and employment-related information.

## Project Overview

Loan defaults create financial risks for lending institutions. This project uses Machine Learning classification techniques to identify applicants who may have a higher probability of defaulting on their loans.

The goal is to build a predictive model that helps understand loan default risk using historical loan data.

## Problem Statement

Predicting loan defaults is challenging because the dataset contains an imbalanced target variable, where most applicants do not default.

This project explores data preprocessing, class imbalance handling, model training, evaluation, and probability threshold tuning to improve the identification of potential defaulters.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Git & GitHub

## Dataset Information

- Total Records: 255,347
- Total Original Features: 18
- Target Variable: Default
- Missing Values: 0
- Duplicate Records: 0

### Target Distribution

- 0 – No Default
- 1 – Default

The dataset contains information about:
- Age
- Income
- Loan Amount
- Credit Score
- Employment Duration
- Interest Rate
- Loan Term
- Debt-to-Income Ratio
- Education
- Employment Type
- Marital Status
- Mortgage Status
- Dependents
- Loan Purpose
- Co-signer Status

## Machine Learning Workflow

1. Data Loading
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature and Target Separation
5. Categorical Feature Encoding
6. Training, Validation and Testing Split
7. Feature Scaling
8. Handling Class Imbalance
9. Logistic Regression Model Training
10. Validation-Based Threshold Tuning
11. Model Evaluation
12. Model Serialization

## Model Development

Multiple classification algorithms were explored during development:

- Logistic Regression
- Decision Tree
- Random Forest
- Balanced Logistic Regression

The final experimental pipeline uses:

**Balanced Logistic Regression**

Class weighting is used to address the imbalance between default and non-default cases.

A validation dataset is used to select the classification threshold.

## Dataset Splitting

The dataset is divided into:

- Training: 60%
- Validation: 20%
- Testing: 20%

Stratified splitting is used to maintain the target class distribution.

## Model Performance

Selected classification threshold: **0.6**

Final test results:

| Metric | Score |
|---|---:|
| Accuracy | 77.77% |
| Precision | 27.22% |
| Recall | 54.58% |
| F1 Score | 36.32% |

### Confusion Matrix

| | Predicted No Default | Predicted Default |
|---|---:|---:|
| Actual No Default | 36,482 | 8,657 |
| Actual Default | 2,694 | 3,237 |

The model identifies approximately 54.58% of actual defaulters in the test dataset.

These results show the trade-off between identifying potential defaulters and incorrectly flagging applicants who would not default.

## Project Structure

```text
loan-default-risk-prediction/
│
├── main.py
├── app.py
├── loan_default_pipeline.pkl
├── decision_threshold.pkl
├── loan_default_model.pkl
├── model_columns.pkl
├── Loan_default.csv
├── .gitignore
└── README.md
```

Note: The dataset and virtual environment are excluded from GitHub.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yashwanth1627/loan-default-risk-prediction.git
```

### 2. Navigate to the Project

```bash
cd loan-default-risk-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

### 6. Add Dataset

Place the `Loan_default.csv` dataset inside the project folder.

### 7. Train the Model

```bash
python main.py
```

## Future Improvements

- Improve model precision and recall.
- Experiment with advanced classification algorithms.
- Perform systematic hyperparameter tuning.
- Add explainable AI techniques.
- Improve the Streamlit user interface.
- Deploy the application online.

## Disclaimer

This project is developed for educational and experimental purposes.

Predictions are not guarantees of actual loan repayment or default. The model should not be used for real-world lending decisions without further validation, fairness assessment, and regulatory review.

## Author

**Yashwanth**

B.Tech – Computer Science / Artificial Intelligence

GitHub: https://github.com/yashwanth1627

LinkedIn: https://www.linkedin.com/in/pabbineedi-yashwanth-16109432b/
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load Dataset

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "Loan_default.csv")

print("\nDATASET LOADED SUCCESSFULLY")
print("Dataset Shape:", df.shape)

# 2. Data Cleaning

df = df.drop(columns=["LoanID"])

df = df.drop_duplicates()

print("\nDATA CLEANING COMPLETED")

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())

# 3. Separate Features and Target

X = df.drop(columns=["Default"])
y = df["Default"]

print("\nFEATURES AND TARGET SEPARATED")

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# 4. Convert Binary Columns

binary_columns = [
    "HasMortgage",
    "HasDependents",
    "HasCoSigner"
]

for column in binary_columns:
    X[column] = X[column].map({
        "Yes": 1,
        "No": 0
    })

# 5. Identify Numerical and Categorical Columns

categorical_columns = [
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "LoanPurpose"
]

numerical_columns = [
    column for column in X.columns
    if column not in categorical_columns
]

# 6. Split Dataset into Training, Validation and Testing

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nDATASET SPLITTING COMPLETED")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# 7. Preprocessing

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# 8. Create Machine Learning Pipeline

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# 9. Train Model

model.fit(X_train, y_train)

print("\nBALANCED LOGISTIC REGRESSION TRAINED SUCCESSFULLY!")

# 10. Validation Predictions

val_prob = model.predict_proba(X_val)[:, 1]

# 11. Threshold Comparison

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

print("\nVALIDATION THRESHOLD COMPARISON")

best_threshold = 0.5
best_f1 = 0

for threshold in thresholds:

    val_pred = (val_prob >= threshold).astype(int)

    precision = precision_score(
        y_val,
        val_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        val_pred,
        zero_division=0
    )

    print("\nThreshold:", threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\nBEST VALIDATION THRESHOLD:", best_threshold)
print("BEST VALIDATION F1 SCORE:", round(best_f1, 4))

# 12. Final Evaluation on Test Dataset

test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (test_prob >= best_threshold).astype(int)

print("\nFINAL TEST RESULTS")

print("Accuracy:", round(accuracy_score(y_test, test_pred), 4))

print("Precision:", round(
    precision_score(y_test, test_pred, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, test_pred, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, test_pred, zero_division=0), 4
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, test_pred))

# 13. Save Model and Threshold

joblib.dump(model, BASE_DIR / "loan_default_pipeline.pkl")

joblib.dump(best_threshold, BASE_DIR / "decision_threshold.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")

print("Saved: loan_default_pipeline.pkl")
print("Saved: decision_threshold.pkl")
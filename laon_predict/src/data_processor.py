"""
Data Processing & Feature Engineering Module
Handles dataset loading, cleaning, validation, missing value imputation,
feature engineering, and Sklearn ColumnTransformer preprocessing pipelines.
"""

import os
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# Canonical feature definitions for Loan Prediction System
NUMERIC_FEATURES = [
    "Age",
    "Employment_Experience",
    "Monthly_Income",
    "Existing_Loan_Amount",
    "Credit_Score",
    "Loan_Amount_Requested",
    "Loan_Term",
    "Monthly_EMI"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Marital_Status",
    "Dependents",
    "Education",
    "Employment_Status",
    "Property_Area"
]

TARGET_COLUMN = "Loan_Status"


def clean_and_prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset, standardize column names, drop duplicates, handle missing values, and validate schema.
    """
    df = df.copy()

    # Normalize column aliases
    alias_map = {
        "Married": "Marital_Status",
        "Employment_Years": "Employment_Experience",
        "Loan_Term_Months": "Loan_Term",
        "Number_of_Dependents": "Dependents",
        "Applicant_Income": "Monthly_Income",
        "LoanAmount": "Loan_Amount_Requested"
    }
    for old_col, new_col in alias_map.items():
        if old_col in df.columns and new_col not in df.columns:
            df[new_col] = df[old_col]

    # Drop non-predictive identifier columns if present
    drop_cols = [c for c in ["Applicant_ID", "Applicant_Name"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Drop strict duplicates
    df = df.drop_duplicates()

    # Impute missing values with domain defaults if any
    for num_col in NUMERIC_FEATURES:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
            df[num_col] = df[num_col].fillna(df[num_col].median())

    for cat_col in CATEGORICAL_FEATURES:
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].astype(str).str.strip()
            df[cat_col] = df[cat_col].replace(["nan", "None", ""], "Unknown")

    # Clean target
    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()
        df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(
            lambda x: 1 if str(x).lower() in ["1", "approved", "y", "yes"] else 0
        )

    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Create Scikit-Learn ColumnTransformer pipeline for numeric scaling and categorical one-hot encoding.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor


def extract_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix X and target array y from cleaned dataframe.
    """
    cleaned_df = clean_and_prepare_dataset(df)
    feature_cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in cleaned_df.columns]
    X = cleaned_df[feature_cols]
    y = cleaned_df[TARGET_COLUMN]
    return X, y


def format_single_applicant_input(input_dict: Dict[str, Any]) -> pd.DataFrame:
    """
    Format a single applicant input dictionary into a valid single-row DataFrame
    matching the expected feature schema.
    """
    row = {
        "Age": float(input_dict.get("age", 30)),
        "Gender": str(input_dict.get("gender", "Male")).strip(),
        "Marital_Status": str(input_dict.get("marital_status", "No")).strip(),
        "Dependents": str(input_dict.get("number_of_dependents", "0")).strip(),
        "Education": str(input_dict.get("education", "Graduate")).strip(),
        "Employment_Status": str(input_dict.get("employment_status", "Salaried")).strip(),
        "Employment_Experience": float(input_dict.get("employment_experience", 2.0)),
        "Monthly_Income": float(input_dict.get("monthly_income", 50000.0)),
        "Existing_Loan_Amount": float(input_dict.get("existing_loan_amount", 0.0)),
        "Credit_Score": int(input_dict.get("credit_score", 700)),
        "Loan_Amount_Requested": float(input_dict.get("loan_amount_requested", 500000.0)),
        "Loan_Term": int(input_dict.get("loan_term", 60)),
        "Monthly_EMI": float(input_dict.get("monthly_emi", 10000.0)),
        "Property_Area": str(input_dict.get("property_area", "Urban")).strip()
    }
    return pd.DataFrame([row])

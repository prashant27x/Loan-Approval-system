"""
Loan Prediction & Underwriting Explanation Engine
Performs real-time machine learning inference, calculates confidence metrics,
generates explainable financial breakdown, and persists prediction records to SQLite.
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd

from src.model_training import load_model_and_metadata
from src.data_processor import format_single_applicant_input
from src.database import insert_loan_prediction


class PredictionEngine:
    """Singleton prediction inference and underwriting rules engine."""
    _pipeline = None
    _metadata = None

    @classmethod
    def get_model(cls):
        if cls._pipeline is None or cls._metadata is None:
            cls._pipeline, cls._metadata = load_model_and_metadata()
        return cls._pipeline, cls._metadata

    @classmethod
    def reload_model(cls):
        cls._pipeline, cls._metadata = load_model_and_metadata()
        return cls._pipeline, cls._metadata


def generate_explainable_factors(input_data: Dict[str, Any], approval_prob: float) -> Dict[str, Any]:
    """
    Generate transparent, actionable underwriting factors based on applicant inputs and model output.
    """
    age = float(input_data.get("age", 30))
    monthly_income = float(input_data.get("monthly_income", 50000.0))
    existing_loan = float(input_data.get("existing_loan_amount", 0.0))
    credit_score = int(input_data.get("credit_score", 700))
    loan_requested = float(input_data.get("loan_amount_requested", 500000.0))
    loan_term = int(input_data.get("loan_term", 60))
    monthly_emi = float(input_data.get("monthly_emi", 10000.0))
    employment_status = str(input_data.get("employment_status", "Salaried"))
    experience = float(input_data.get("employment_experience", 2.0))

    # Computed financial ratios
    annual_income = monthly_income * 12.0
    total_monthly_obligations = monthly_emi + (existing_loan * 0.025)
    dti_percentage = (total_monthly_obligations / (monthly_income + 1e-5)) * 100.0
    loan_to_income_ratio = loan_requested / (annual_income + 1e-5)

    positive_factors: List[str] = []
    risk_factors: List[str] = []
    recommendations: List[str] = []

    # 1. Credit Score Analysis
    if credit_score >= 750:
        positive_factors.append(f"Excellent Credit Score ({credit_score}) indicates outstanding creditworthiness.")
    elif credit_score >= 700:
        positive_factors.append(f"Strong Credit Score ({credit_score}) demonstrates reliable repayment history.")
    elif credit_score >= 650:
        positive_factors.append(f"Fair Credit Score ({credit_score}) meets basic regulatory threshold.")
    else:
        risk_factors.append(f"Low Credit Score ({credit_score}) below benchmark of 650 points.")
        recommendations.append("Clear overdue credit accounts and maintain timely repayments to increase credit score above 720.")

    # 2. Debt-to-Income (DTI) Analysis
    if dti_percentage <= 35.0:
        positive_factors.append(f"Healthy Debt-to-Income ratio ({dti_percentage:.1f}%), leaving sufficient disposable income.")
    elif dti_percentage <= 50.0:
        positive_factors.append(f"Manageable Debt-to-Income ratio ({dti_percentage:.1f}%).")
    else:
        risk_factors.append(f"High Debt-to-Income (DTI) ratio ({dti_percentage:.1f}%) exceeds recommended 50% limit.")
        recommendations.append("Reduce existing liabilities or extend tenure to lower monthly installment obligations.")

    # 3. Income & Multiplier Analysis
    if loan_to_income_ratio <= 3.0:
        positive_factors.append(f"Conservative loan-to-annual-income ratio ({loan_to_income_ratio:.1f}x).")
    elif loan_to_income_ratio <= 4.5:
        positive_factors.append(f"Moderate loan exposure ({loan_to_income_ratio:.1f}x annual salary).")
    else:
        risk_factors.append(f"High Requested Loan Amount ({loan_to_income_ratio:.1f}x annual income).")
        recommendations.append("Consider applying for a smaller loan amount or adding an eligible co-applicant.")

    # 4. Employment & Career Stability
    if employment_status == "Unemployed":
        risk_factors.append("Unemployed applicant status presents high default probability.")
        recommendations.append("Securing stable salaried employment or active business income is required for loan eligibility.")
    elif experience >= 5.0:
        positive_factors.append(f"Substantial employment experience ({experience:.0f} years) confirms income stability.")
    elif experience >= 2.0:
        positive_factors.append(f"Adequate employment track record ({experience:.0f} years).")
    else:
        risk_factors.append(f"Low Employment Experience ({experience:.1f} years).")

    # Fallback guarantees if lists are empty
    if not positive_factors:
        positive_factors.append("Applicant profile successfully processed through AI underwriting model.")
    if not risk_factors:
        risk_factors.append("No critical underwriting risk triggers identified.")
    if not recommendations:
        recommendations.append("Maintain clean financial discipline and keep debt obligations balanced.")

    return {
        "dti_percentage": round(dti_percentage, 1),
        "loan_to_income_ratio": round(loan_to_income_ratio, 2),
        "positive_factors": positive_factors,
        "risk_factors": risk_factors,
        "recommendations": recommendations
    }


def predict_loan_approval(
    input_data: Dict[str, Any],
    user_id: Optional[str] = None,
    save_to_db: bool = True
) -> Dict[str, Any]:
    """
    Predict loan approval, compute probability, explainable factors,
    and persist record to SQLite database if user_id is provided.
    """
    pipeline, metadata = PredictionEngine.get_model()

    input_df = format_single_applicant_input(input_data)

    # ML Inference
    pred_class = pipeline.predict(input_df)[0]
    
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(input_df)[0]
        approval_prob = float(probabilities[1])
    else:
        approval_prob = 1.0 if pred_class == 1 else 0.0

    # Human-readable decision
    if approval_prob >= 0.50:
        prediction_result = "Approved"
        confidence_text = f"{approval_prob * 100.0:.1f}% Confidence"
    else:
        prediction_result = "Not Approved"
        confidence_text = f"{(1.0 - approval_prob) * 100.0:.1f}% Confidence"

    # Underwriting factors
    factors = generate_explainable_factors(input_data, approval_prob)

    prediction_id = None
    if save_to_db and user_id:
        success, msg, prediction_id = insert_loan_prediction(
            user_id=user_id,
            applicant_name=input_data.get("applicant_name", "Applicant"),
            age=int(input_data.get("age", 30)),
            gender=input_data.get("gender", "Male"),
            monthly_income=float(input_data.get("monthly_income", 50000.0)),
            employment_status=input_data.get("employment_status", "Salaried"),
            employment_experience=float(input_data.get("employment_experience", 2.0)),
            credit_score=int(input_data.get("credit_score", 700)),
            existing_loan_amount=float(input_data.get("existing_loan_amount", 0.0)),
            loan_amount_requested=float(input_data.get("loan_amount_requested", 500000.0)),
            loan_term=int(input_data.get("loan_term", 60)),
            monthly_emi=float(input_data.get("monthly_emi", 10000.0)),
            number_of_dependents=str(input_data.get("number_of_dependents", "0")),
            property_area=input_data.get("property_area", "Urban"),
            education=input_data.get("education", "Graduate"),
            marital_status=input_data.get("marital_status", "No"),
            prediction_result=prediction_result,
            approval_probability=round(approval_prob * 100.0, 2)
        )

    return {
        "prediction_id": prediction_id,
        "prediction_result": prediction_result,
        "approval_probability": round(approval_prob * 100.0, 1),
        "rejection_probability": round((1.0 - approval_prob) * 100.0, 1),
        "confidence_text": confidence_text,
        "model_used": metadata.get("best_model_name", "Machine Learning Pipeline"),
        "model_accuracy": metadata.get("best_accuracy", 0.94),
        "factors": factors
    }

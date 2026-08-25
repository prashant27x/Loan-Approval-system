"""
Reports & CSV Export Module
Exports personal loan prediction histories to structured CSV files.
"""

import os
from datetime import datetime
from typing import Tuple, Optional
import pandas as pd

from config import EXPORTS_DIR
from src.database import get_user_predictions_dataframe


def export_user_history_to_csv(
    user_id: str,
    username: str,
    destination_path: Optional[str] = None
) -> Tuple[bool, str, int]:
    """
    Export all prediction records for the given user to a CSV file.
    Returns (success, message, record_count).
    """
    df = get_user_predictions_dataframe(user_id=user_id)

    if df.empty:
        return False, "No prediction records found in your personal history to export.", 0

    if not destination_path:
        os.makedirs(EXPORTS_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_user = "".join(c for c in username if c.isalnum() or c in ("_", "-"))
        filename = f"loan_predictions_{safe_user}_{timestamp}.csv"
        destination_path = os.path.join(EXPORTS_DIR, filename)
    else:
        dest_dir = os.path.dirname(destination_path)
        if dest_dir and not os.path.exists(dest_dir):
            os.makedirs(dest_dir, exist_ok=True)

    # Format column names for presentation
    export_df = df.copy()
    
    # Hide internal database primary user_id from CSV if desired, or keep clear column names
    column_mapping = {
        "prediction_id": "Prediction ID",
        "applicant_name": "Applicant Name",
        "age": "Age",
        "gender": "Gender",
        "monthly_income": "Monthly Income (INR)",
        "employment_status": "Employment Status",
        "employment_experience": "Experience (Years)",
        "credit_score": "Credit Score",
        "existing_loan_amount": "Existing Loan (INR)",
        "loan_amount_requested": "Loan Amount Requested (INR)",
        "loan_term": "Term (Months)",
        "monthly_emi": "Monthly EMI (INR)",
        "number_of_dependents": "Dependents",
        "property_area": "Property Area",
        "education": "Education",
        "marital_status": "Marital Status",
        "prediction_result": "Prediction Result",
        "approval_probability": "Approval Probability (%)",
        "prediction_date": "Prediction Date"
    }

    cols_to_export = [c for c in column_mapping.keys() if c in export_df.columns]
    export_df = export_df[cols_to_export].rename(columns=column_mapping)

    try:
        export_df.to_csv(destination_path, index=False)
        return True, f"Successfully exported {len(export_df)} records to:\n{destination_path}", len(export_df)
    except Exception as e:
        return False, f"Failed to export CSV: {e}", 0

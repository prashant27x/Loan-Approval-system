"""
Realistic Loan Application Dataset Generator
Generates synthetic loan records with realistic underwriting patterns,
credit scores, debt ratios, and approval outcomes (2000+ records).
"""

import os
import random
import numpy as np
import pandas as pd
from config import DATA_FILE, DATASET_SAMPLE_COUNT

FIRST_NAMES = [
    "Aarav", "Aditi", "Amit", "Ananya", "Arjun", "Deepak", "Divya", "Gaurav",
    "Ishaan", "Kavita", "Manish", "Neha", "Nikhil", "Pooja", "Prashant",
    "Priya", "Rahul", "Riya", "Rohan", "Sanjay", "Shreya", "Sneha",
    "Suresh", "Tanvi", "Varun", "Vikas", "Alexander", "Emily", "Michael",
    "Sarah", "David", "Jessica", "Daniel", "Emma", "James", "Sophia",
    "Lucas", "Olivia", "Ethan", "Mia", "Benjamin", "Charlotte", "Mason",
    "Amelia", "Logan", "Harper", "Liam", "Evelyn", "Noah", "Abigail"
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Mehta", "Singh", "Kumar", "Gupta", "Reddy",
    "Nair", "Joshi", "Chopra", "Malhotra", "Bose", "Das", "Rao", "Kapoor",
    "Bhatia", "Saxena", "Deshmukh", "Kulkarni", "Smith", "Johnson", "Williams",
    "Brown", "Jones", "Miller", "Davis", "Wilson", "Taylor", "Anderson",
    "Thomas", "Jackson", "White", "Harris", "Martin", "Clark", "Lewis", "Robinson"
]


def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> float:
    """Calculate monthly Equated Monthly Installment (EMI)."""
    if tenure_months <= 0 or principal <= 0:
        return 0.0
    r = (annual_rate / 100.0) / 12.0
    if r == 0:
        return round(principal / tenure_months, 2)
    emi = (principal * r * ((1 + r) ** tenure_months)) / (((1 + r) ** tenure_months) - 1)
    return round(emi, 2)


def generate_loan_dataset(
    n_samples: int = DATASET_SAMPLE_COUNT,
    random_seed: int = 42,
    output_path: str = DATA_FILE
) -> pd.DataFrame:
    """
    Generate realistic loan records with realistic underwriting logic and noise.
    
    Parameters:
    -----------
    n_samples : int
        Number of applicant records to generate (default 2000).
    random_seed : int
        Random seed for reproducibility.
    output_path : str
        Path where CSV will be stored.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    records = []
    terms = [12, 24, 36, 60, 84, 120, 180, 240, 360]
    term_weights = [0.05, 0.08, 0.15, 0.22, 0.10, 0.15, 0.10, 0.10, 0.05]

    for i in range(1, n_samples + 1):
        applicant_id = f"LP_{1000 + i}"
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        
        age = int(np.clip(np.random.normal(38, 10), 21, 65))
        gender = random.choices(["Male", "Female"], weights=[0.65, 0.35])[0]
        married = random.choices(["Yes", "No"], weights=[0.68, 0.32])[0]
        
        if married == "Yes":
            dependents = random.choices(["0", "1", "2", "3+"], weights=[0.25, 0.35, 0.30, 0.10])[0]
        else:
            dependents = random.choices(["0", "1", "2", "3+"], weights=[0.75, 0.15, 0.08, 0.02])[0]
            
        education = random.choices(["Graduate", "Not Graduate"], weights=[0.78, 0.22])[0]
        
        employment_status = random.choices(
            ["Salaried", "Self-Employed", "Business", "Unemployed"],
            weights=[0.60, 0.22, 0.14, 0.04]
        )[0]
        
        max_exp = max(0, age - 21)
        if employment_status == "Unemployed":
            employment_years = 0.0
            monthly_income = int(np.random.uniform(0, 15000))
        elif employment_status == "Salaried":
            employment_years = float(int(np.random.uniform(1, min(max_exp + 1, 35))))
            base_income = 25000 + (12000 if education == "Graduate" else 4000)
            monthly_income = int(np.clip(np.random.normal(base_income + employment_years * 3200, 22000), 18000, 320000))
        elif employment_status == "Business":
            employment_years = float(int(np.random.uniform(2, min(max_exp + 1, 35))))
            monthly_income = int(np.clip(np.random.exponential(65000) + 30000, 25000, 450000))
        else:  # Self-Employed
            employment_years = float(int(np.random.uniform(1, min(max_exp + 1, 30))))
            monthly_income = int(np.clip(np.random.exponential(45000) + 20000, 20000, 300000))
            
        # Existing liabilities
        has_existing_loans = random.random() < 0.62
        if has_existing_loans and employment_status != "Unemployed":
            existing_loan_amount = round(np.clip(np.random.exponential(monthly_income * 4.5), 10000, 2500000), -3)
        else:
            existing_loan_amount = 0.0

        # Credit Score (300 to 850)
        if employment_status == "Unemployed":
            credit_score = int(np.clip(np.random.normal(520, 70), 300, 680))
        else:
            base_cs = 680 + (25 if education == "Graduate" else 0) - (15 if existing_loan_amount > monthly_income * 6 else 0)
            credit_score = int(np.clip(np.random.normal(base_cs, 85), 300, 850))

        # Requested Loan Amount & Term
        max_multiplier = 40 if education == "Graduate" else 28
        requested_multiplier = np.random.uniform(3, max_multiplier)
        loan_amount_requested = round(np.clip(monthly_income * requested_multiplier, 50000, 5000000), -3)
        
        loan_term = random.choices(terms, weights=term_weights)[0]
        
        # Interest Rate estimation based on credit score
        if credit_score >= 750:
            interest_rate = 8.5
        elif credit_score >= 680:
            interest_rate = 10.5
        elif credit_score >= 600:
            interest_rate = 13.0
        else:
            interest_rate = 16.5
            
        monthly_emi = calculate_emi(loan_amount_requested, interest_rate, loan_term)
        
        property_area = random.choices(["Urban", "Semiurban", "Rural"], weights=[0.42, 0.36, 0.22])[0]
        
        # --- Underwriting Decision Logic ---
        dti_ratio = (monthly_emi + (existing_loan_amount * 0.03)) / (monthly_income + 1e-5)
        loan_to_income = loan_amount_requested / (monthly_income * 12 + 1e-5)
        
        score = 0
        
        # Credit score factor (Dominant)
        if credit_score >= 750:
            score += 45
        elif credit_score >= 700:
            score += 32
        elif credit_score >= 650:
            score += 15
        elif credit_score >= 580:
            score -= 15
        else:
            score -= 50
            
        # Debt-to-Income (DTI) ratio
        if dti_ratio <= 0.30:
            score += 30
        elif dti_ratio <= 0.45:
            score += 15
        elif dti_ratio <= 0.55:
            score -= 10
        else:
            score -= 40
            
        # Employment & Experience
        if employment_status in ["Salaried", "Business"]:
            score += 10
        elif employment_status == "Unemployed":
            score -= 60
            
        if employment_years >= 5:
            score += 10
        elif employment_years >= 2:
            score += 5
        elif employment_years < 1 and employment_status != "Unemployed":
            score -= 8
            
        # Education & Property Area
        if education == "Graduate":
            score += 6
        if property_area in ["Semiurban", "Urban"]:
            score += 4
            
        # Loan-to-income multiplier
        if loan_to_income > 5.0:
            score -= 25
        elif loan_to_income <= 2.5:
            score += 10
            
        # Add realistic noise/edge-case tolerance
        noise = np.random.normal(0, 8)
        final_score = score + noise
        
        # Hard rejections for extreme non-viable applicants
        if credit_score < 450 or employment_status == "Unemployed" or dti_ratio > 0.85:
            is_approved = 1 if (final_score > 60 and random.random() < 0.05) else 0
        else:
            is_approved = 1 if final_score >= 20 else 0
            
        loan_status = "Approved" if is_approved == 1 else "Rejected"
        
        records.append({
            "Applicant_ID": applicant_id,
            "Applicant_Name": name,
            "Age": age,
            "Gender": gender,
            "Marital_Status": married,
            "Dependents": dependents,
            "Education": education,
            "Employment_Status": employment_status,
            "Employment_Experience": employment_years,
            "Monthly_Income": monthly_income,
            "Existing_Loan_Amount": existing_loan_amount,
            "Credit_Score": credit_score,
            "Loan_Amount_Requested": loan_amount_requested,
            "Loan_Term": loan_term,
            "Monthly_EMI": monthly_emi,
            "Property_Area": property_area,
            "Loan_Status": loan_status
        })

    df = pd.DataFrame(records)
    
    out_dir = os.path.dirname(output_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
        
    df.to_csv(output_path, index=False)
    print(f"[Dataset Generator] Successfully generated {len(df)} records at '{output_path}'.")
    return df


if __name__ == "__main__":
    df = generate_loan_dataset(n_samples=2000)
    print(df.head())
    print("\nTarget Class Distribution:")
    print(df["Loan_Status"].value_counts(normalize=True))

"""
Database Management Module - SQLite
Handles multi-user persistence, schema initialization, secure storage,
and strictly isolated per-user queries.
"""

import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Generator
import pandas as pd

from config import DATABASE_PATH


@contextmanager
def get_db_connection(db_path: str = DATABASE_PATH) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager that yields a thread-safe connection and guarantees
    the connection is cleanly closed upon exit.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: str = DATABASE_PATH) -> None:
    """Initialize database tables for users and loan predictions if they do not exist."""
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()

        # 1. Users Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phone TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                registration_date TEXT NOT NULL
            );
        """)

        # 2. Loan Predictions Table (Strict foreign key to user_id)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS loan_predictions (
                prediction_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                applicant_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                monthly_income REAL NOT NULL,
                employment_status TEXT NOT NULL,
                employment_experience REAL NOT NULL,
                credit_score INTEGER NOT NULL,
                existing_loan_amount REAL NOT NULL,
                loan_amount_requested REAL NOT NULL,
                loan_term INTEGER NOT NULL,
                monthly_emi REAL NOT NULL,
                number_of_dependents TEXT NOT NULL,
                property_area TEXT NOT NULL,
                education TEXT NOT NULL,
                marital_status TEXT NOT NULL,
                prediction_result TEXT NOT NULL,
                approval_probability REAL NOT NULL,
                prediction_date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
            );
        """)

        # Indexes for fast user-specific lookup and search
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_user_username ON users(username);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_user_email ON users(email);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pred_user_id ON loan_predictions(user_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pred_date ON loan_predictions(prediction_date);")

        conn.commit()


# ==========================================
# User Database Operations
# ==========================================

def insert_user(
    full_name: str,
    username: str,
    email: str,
    phone: str,
    password_hash: str,
    db_path: str = DATABASE_PATH
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Insert a newly registered user into the database.
    Returns (success_flag, message, user_dict).
    """
    user_id = str(uuid.uuid4())
    reg_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (user_id, full_name, username, email, phone, password_hash, registration_date)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (user_id, full_name.strip(), username.strip(), email.strip().lower(), phone.strip(), password_hash, reg_date))
            conn.commit()
            
            user_dict = {
                "user_id": user_id,
                "full_name": full_name.strip(),
                "username": username.strip(),
                "email": email.strip().lower(),
                "phone": phone.strip(),
                "registration_date": reg_date
            }
            return True, "User registered successfully.", user_dict
    except sqlite3.IntegrityError as e:
        err_msg = str(e).lower()
        if "users.username" in err_msg or "unique constraint failed: users.username" in err_msg:
            return False, "Username already exists. Please choose a different username.", None
        elif "users.email" in err_msg or "unique constraint failed: users.email" in err_msg:
            return False, "An account with this email address already exists.", None
        return False, f"Database integrity error: {e}", None
    except Exception as e:
        return False, f"Failed to register user: {e}", None


def get_user_by_identifier(identifier: str, db_path: str = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """
    Find user by username or email (case-insensitive).
    """
    cleaned = identifier.strip()
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM users 
            WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
            LIMIT 1
        """, (cleaned, cleaned))
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None


def get_user_by_id(user_id: str, db_path: str = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """Find user by user_id."""
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE user_id = ? LIMIT 1", (user_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None


# ==========================================
# Loan Prediction Database Operations
# ==========================================

def insert_loan_prediction(
    user_id: str,
    applicant_name: str,
    age: int,
    gender: str,
    monthly_income: float,
    employment_status: str,
    employment_experience: float,
    credit_score: int,
    existing_loan_amount: float,
    loan_amount_requested: float,
    loan_term: int,
    monthly_emi: float,
    number_of_dependents: str,
    property_area: str,
    education: str,
    marital_status: str,
    prediction_result: str,
    approval_probability: float,
    prediction_date: Optional[str] = None,
    db_path: str = DATABASE_PATH
) -> Tuple[bool, str, Optional[str]]:
    """
    Store a newly calculated loan prediction record tied to a specific user_id.
    Returns (success, message, prediction_id).
    """
    prediction_id = f"PRED-{uuid.uuid4().hex[:8].upper()}"
    if not prediction_date:
        prediction_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO loan_predictions (
                    prediction_id, user_id, applicant_name, age, gender,
                    monthly_income, employment_status, employment_experience,
                    credit_score, existing_loan_amount, loan_amount_requested,
                    loan_term, monthly_emi, number_of_dependents, property_area,
                    education, marital_status, prediction_result,
                    approval_probability, prediction_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                prediction_id, user_id, applicant_name.strip(), int(age), gender,
                float(monthly_income), employment_status, float(employment_experience),
                int(credit_score), float(existing_loan_amount), float(loan_amount_requested),
                int(loan_term), float(monthly_emi), str(number_of_dependents), property_area,
                education, marital_status, prediction_result,
                float(approval_probability), prediction_date
            ))
            conn.commit()
            return True, "Prediction saved successfully.", prediction_id
    except Exception as e:
        return False, f"Failed to save prediction: {e}", None


def get_user_predictions(
    user_id: str,
    search_query: Optional[str] = None,
    status_filter: Optional[str] = None,
    db_path: str = DATABASE_PATH
) -> List[Dict[str, Any]]:
    """
    Fetch prediction history strictly for the specified user_id.
    Supports filtering by search query (applicant name / prediction ID)
    and status filter ('Approved', 'Not Approved', 'All').
    """
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        
        query = "SELECT * FROM loan_predictions WHERE user_id = ?"
        params: List[Any] = [user_id]

        if status_filter and status_filter.lower() not in ["all", ""]:
            if "approve" in status_filter.lower() and "not" not in status_filter.lower():
                query += " AND (LOWER(prediction_result) = 'approved' OR LOWER(prediction_result) LIKE '%approve%') AND LOWER(prediction_result) NOT LIKE '%not%'"
            elif "not" in status_filter.lower() or "reject" in status_filter.lower():
                query += " AND (LOWER(prediction_result) LIKE '%not%' OR LOWER(prediction_result) LIKE '%reject%')"

        if search_query and search_query.strip():
            sq = f"%{search_query.strip().lower()}%"
            query += " AND (LOWER(applicant_name) LIKE ? OR LOWER(prediction_id) LIKE ?)"
            params.extend([sq, sq])

        query += " ORDER BY prediction_date DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_user_statistics(user_id: str, db_path: str = DATABASE_PATH) -> Dict[str, Any]:
    """
    Compute summary dashboard statistics strictly for the logged-in user.
    """
    stats = {
        "total_predictions": 0,
        "approved_predictions": 0,
        "rejected_predictions": 0,
        "approval_rate": 0.0,
        "latest_prediction": None,
        "latest_result": "No predictions yet",
        "latest_date": "N/A"
    }

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        
        # Aggregate counts
        cursor.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN LOWER(prediction_result) LIKE '%approved%' AND LOWER(prediction_result) NOT LIKE '%not%' THEN 1 ELSE 0 END) as approved,
                SUM(CASE WHEN LOWER(prediction_result) LIKE '%not%' OR LOWER(prediction_result) LIKE '%rejected%' THEN 1 ELSE 0 END) as rejected
            FROM loan_predictions
            WHERE user_id = ?
        """, (user_id,))
        row = cursor.fetchone()
        
        if row and row["total"] > 0:
            total = row["total"]
            approved = row["approved"] or 0
            rejected = row["rejected"] or 0
            stats["total_predictions"] = total
            stats["approved_predictions"] = approved
            stats["rejected_predictions"] = rejected
            stats["approval_rate"] = round((approved / total) * 100.0, 1)

        # Latest prediction
        cursor.execute("""
            SELECT * FROM loan_predictions
            WHERE user_id = ?
            ORDER BY prediction_date DESC
            LIMIT 1
        """, (user_id,))
        latest = cursor.fetchone()
        if latest:
            stats["latest_prediction"] = dict(latest)
            stats["latest_result"] = latest["prediction_result"]
            stats["latest_date"] = latest["prediction_date"]

    return stats


def get_user_predictions_dataframe(user_id: str, db_path: str = DATABASE_PATH) -> pd.DataFrame:
    """
    Return all loan predictions for a user as a Pandas DataFrame (for analytics and export).
    """
    records = get_user_predictions(user_id=user_id, db_path=db_path)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)

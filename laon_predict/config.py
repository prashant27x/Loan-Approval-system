"""
Loan Approval Prediction System - Application Configuration
Central configuration file for database, authentication, and application settings.
"""

import os

# Application Settings
APP_TITLE = "AI Loan Approval Prediction System"
APP_SUBTITLE = "Smart Predictions. Better Financial Decisions."
APP_VERSION = "2.0.0"

# Authentication & Security
MIN_PASSWORD_LENGTH = 6
PASSWORD_SALT = "loan_prediction_secure_salt_2026"

# Database Configuration
DATABASE_NAME = "loan_prediction.db"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(PROJECT_ROOT, DATABASE_NAME)

# Paths Configuration
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATA_FILE = os.path.join(DATA_DIR, "loan_data.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_FILE = os.path.join(MODELS_DIR, "loan_model.pkl")
METADATA_FILE = os.path.join(MODELS_DIR, "model_metadata.pkl")
EXPORTS_DIR = os.path.join(PROJECT_ROOT, "exports")
ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")

# Dataset Generation Settings
DATASET_SAMPLE_COUNT = 2000

"""
Multi-User AI Loan Approval Prediction System - Application Entry Point
Bootstraps application directories, initializes SQLite schema, validates dataset,
verifies ML champion pipeline, and launches the modern Multi-User Desktop GUI.
"""

import os
import sys
import pandas as pd

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import (
    APP_TITLE,
    APP_VERSION,
    DATA_DIR,
    DATA_FILE,
    MODELS_DIR,
    MODEL_FILE,
    METADATA_FILE,
    EXPORTS_DIR,
    ASSETS_DIR,
    DATABASE_PATH,
    DATASET_SAMPLE_COUNT
)
from src.database import init_db
from src.data_generator import generate_loan_dataset
from src.model_training import train_and_evaluate_models, load_model_and_metadata
from src.gui import start_gui


def initialize_system():
    """
    Bootstrap required folders, database schema, synthetic dataset, and ML models.
    """
    print("=" * 70)
    print(f"   {APP_TITLE.upper()} v{APP_VERSION}   ")
    print("   Initializing Multi-User Financial Intelligence Environment   ")
    print("=" * 70)

    # 1. Ensure required directories
    required_dirs = [
        DATA_DIR,
        MODELS_DIR,
        EXPORTS_DIR,
        ASSETS_DIR,
        os.path.join(ASSETS_DIR, "icons"),
        os.path.join(PROJECT_ROOT, "src")
    ]
    for d in required_dirs:
        os.makedirs(d, exist_ok=True)
    print("[1/5] Verified application filesystem directories.")

    # 2. Initialize SQLite Multi-User Database
    init_db(DATABASE_PATH)
    print(f"[2/5] Initialized SQLite multi-user database at '{DATABASE_PATH}'.")

    # 3. Check / Generate Dataset (2,000+ records)
    need_dataset = False
    if not os.path.exists(DATA_FILE):
        need_dataset = True
    else:
        try:
            df_check = pd.read_csv(DATA_FILE)
            if len(df_check) < DATASET_SAMPLE_COUNT:
                need_dataset = True
        except Exception:
            need_dataset = True

    if need_dataset:
        print(f"[3/5] Generating {DATASET_SAMPLE_COUNT} realistic loan application records...")
        generate_loan_dataset(n_samples=DATASET_SAMPLE_COUNT, output_path=DATA_FILE)
    else:
        print(f"[3/5] Verified existing dataset with >= {DATASET_SAMPLE_COUNT} records at '{DATA_FILE}'.")

    # 4. Check / Train Machine Learning Pipeline
    if not os.path.exists(MODEL_FILE) or not os.path.exists(METADATA_FILE):
        print(f"[4/5] ML Pipeline not found. Training and benchmarking classifiers...")
        train_and_evaluate_models(data_path=DATA_FILE, model_save_path=MODEL_FILE, metadata_save_path=METADATA_FILE)
    else:
        print(f"[4/5] Verified pre-trained champion ML pipeline at '{MODEL_FILE}'.")

    # 5. Preload Model into Memory
    pipeline, metadata = load_model_and_metadata(model_path=MODEL_FILE, metadata_path=METADATA_FILE)
    champ_name = metadata.get("best_model_name", "Random Forest Classifier")
    champ_acc = metadata.get("best_accuracy", 0.94) * 100.0
    print(f"[5/5] Loaded Champion Model: '{champ_name}' (Accuracy: {champ_acc:.2f}%).")

    print("=" * 70)
    print("[Ready] System Bootstrap Complete. Launching Multi-User GUI...")
    print("=" * 70)


def main():
    """Main execution point."""
    try:
        initialize_system()
        start_gui()
    except KeyboardInterrupt:
        print("\n[Application] Shutdown requested by user.")
    except Exception as e:
        print(f"\n[Fatal Error] Application failed to launch: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

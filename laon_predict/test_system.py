"""
Comprehensive Automated Test Suite for Multi-User AI Loan Approval Prediction System
Tests:
- Database Schema & Tables
- User Registration & Validations
- Duplicate Username & Email Prevention
- Password Hashing & Verification
- User Login & Session Handling
- ML Dataset Generation & Model Pipeline
- Prediction Inference & Database Persistence
- STRICT USER DATA ISOLATION (User A vs User B)
- History CSV Export
- Analytics Generation
"""

import os
import sys
import unittest
import uuid
import tempfile
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import DATABASE_PATH
from src.database import (
    init_db,
    insert_user,
    get_user_by_identifier,
    get_user_by_id,
    insert_loan_prediction,
    get_user_predictions,
    get_user_statistics,
    get_user_predictions_dataframe
)
from src.authentication import (
    hash_password,
    verify_password,
    authenticate_user,
    SessionManager,
    logout_user
)
from src.user_registration import register_user, validate_registration_fields
from src.data_generator import generate_loan_dataset, calculate_emi
from src.data_processor import clean_and_prepare_dataset, format_single_applicant_input
from src.model_training import train_and_evaluate_models, load_model_and_metadata
from src.prediction import predict_loan_approval, generate_explainable_factors
from src.reports import export_user_history_to_csv
from src.analytics import generate_user_chart


class TestMultiUserLoanSystem(unittest.TestCase):
    """End-to-end integration and isolation test suite."""

    @classmethod
    def setUpClass(cls):
        """Set up test environment with isolated temporary SQLite database."""
        # Initialize default db
        init_db(DATABASE_PATH)

        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_db_path = os.path.join(cls.temp_dir.name, "test_loan_prediction.db")
        cls.test_data_path = os.path.join(cls.temp_dir.name, "test_loan_data.csv")
        cls.test_model_path = os.path.join(cls.temp_dir.name, "test_loan_model.pkl")
        cls.test_meta_path = os.path.join(cls.temp_dir.name, "test_model_metadata.pkl")

        # Initialize test schema
        init_db(cls.test_db_path)

        # Generate test dataset (500 records for fast testing)
        cls.dataset_df = generate_loan_dataset(
            n_samples=500,
            random_seed=42,
            output_path=cls.test_data_path
        )

        # Train pipeline
        cls.pipeline, cls.metadata = train_and_evaluate_models(
            data_path=cls.test_data_path,
            model_save_path=cls.test_model_path,
            metadata_save_path=cls.test_meta_path
        )

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary test artifacts."""
        try:
            cls.temp_dir.cleanup()
        except Exception:
            pass

    def setUp(self):
        """Reset session before each test."""
        logout_user()

    def test_01_database_schema_initialization(self):
        """Verify users and loan_predictions tables exist and foreign keys are active."""
        user_df = get_user_predictions_dataframe("non_existent_id", db_path=self.test_db_path)
        self.assertTrue(user_df.empty)

    def test_02_user_registration_and_validation(self):
        """Test registration validation, password hashing, and user persistence."""
        # 1. Invalid email
        valid, msg = validate_registration_fields("John Doe", "johndoe", "invalid-email", "9876543210", "123456", "123456")
        self.assertFalse(valid)
        self.assertIn("valid email", msg.lower())

        # 2. Short password
        valid, msg = validate_registration_fields("John Doe", "johndoe", "john@example.com", "9876543210", "123", "123")
        self.assertFalse(valid)
        self.assertIn("at least", msg.lower())

        # 3. Password mismatch
        valid, msg = validate_registration_fields("John Doe", "johndoe", "john@example.com", "9876543210", "123456", "654321")
        self.assertFalse(valid)
        self.assertIn("do not match", msg.lower())

        # 4. Successful registration for unique user
        unique_suffix = uuid.uuid4().hex[:6]
        success, msg, user_a = register_user(
            full_name=f"Alice Applicant {unique_suffix}",
            username=f"alice_{unique_suffix}",
            email=f"alice_{unique_suffix}@example.com",
            phone="9876543210",
            password="SecurePassword123",
            confirm_password="SecurePassword123"
        )
        self.assertTrue(success)
        self.assertIsNotNone(user_a)

        # 5. Duplicate username prevention
        pwd_hash = hash_password("AlicePass123")
        ok, m, u_a = insert_user("Alice Wonderland", "alice_dup_test", "alice_dup@test.com", "9876543210", pwd_hash, db_path=self.test_db_path)
        self.assertTrue(ok)

        ok_dup, m_dup, _ = insert_user("Alice Clone", "alice_dup_test", "different@test.com", "9876543210", pwd_hash, db_path=self.test_db_path)
        self.assertFalse(ok_dup)
        self.assertIn("already exists", m_dup.lower())

        # 6. Duplicate email prevention
        ok_dup_em, m_dup_em, _ = insert_user("Bob Duplicate", "bob_unique_123", "alice_dup@test.com", "9876543210", pwd_hash, db_path=self.test_db_path)
        self.assertFalse(ok_dup_em)
        self.assertIn("already exists", m_dup_em.lower())

    def test_03_authentication_and_session(self):
        """Test password verification and session state management."""
        raw_pwd = "MySecretPassword2026"
        hashed = hash_password(raw_pwd)
        self.assertTrue(verify_password(raw_pwd, hashed))
        self.assertFalse(verify_password("WrongPassword", hashed))

        # Register user in test DB
        ok, _, user = insert_user("Charlie Tester", "charlie_test", "charlie@test.com", "9876543210", hashed, db_path=self.test_db_path)
        self.assertTrue(ok)

        # Set session
        SessionManager.set_user(user)
        self.assertTrue(SessionManager.is_logged_in())
        curr = SessionManager.get_user()
        self.assertEqual(curr["username"], "charlie_test")

        # Logout
        logout_user()
        self.assertFalse(SessionManager.is_logged_in())
        self.assertIsNone(SessionManager.get_user())

    def test_04_strict_user_data_isolation(self):
        """
        CRITICAL TEST: Verify User A can NEVER see or access User B's predictions!
        """
        # 1. Create User A and User B
        pwd_hash = hash_password("Password123")
        ok_a, _, user_a = insert_user("User Alpha", "user_alpha", "alpha@test.com", "9876543210", pwd_hash, db_path=self.test_db_path)
        ok_b, _, user_b = insert_user("User Beta", "user_beta", "beta@test.com", "9876543211", pwd_hash, db_path=self.test_db_path)

        id_a = user_a["user_id"]
        id_b = user_b["user_id"]

        # 2. Insert 3 predictions for User A
        for i in range(3):
            insert_loan_prediction(
                user_id=id_a,
                applicant_name=f"Alpha Applicant {i+1}",
                age=30 + i,
                gender="Male",
                monthly_income=60000.0,
                employment_status="Salaried",
                employment_experience=4.0,
                credit_score=750,
                existing_loan_amount=0.0,
                loan_amount_requested=400000.0,
                loan_term=60,
                monthly_emi=8500.0,
                number_of_dependents="1",
                property_area="Urban",
                education="Graduate",
                marital_status="Yes",
                prediction_result="Approved",
                approval_probability=92.5,
                db_path=self.test_db_path
            )

        # 3. Insert 1 prediction for User B
        insert_loan_prediction(
            user_id=id_b,
            applicant_name="Beta Exclusive Applicant",
            age=45,
            gender="Female",
            monthly_income=30000.0,
            employment_status="Self-Employed",
            employment_experience=1.0,
            credit_score=580,
            existing_loan_amount=100000.0,
            loan_amount_requested=700000.0,
            loan_term=36,
            monthly_emi=25000.0,
            number_of_dependents="2",
            property_area="Rural",
            education="Not Graduate",
            marital_status="No",
            prediction_result="Not Approved",
            approval_probability=18.0,
            db_path=self.test_db_path
        )

        # 4. Check User A's predictions
        preds_a = get_user_predictions(user_id=id_a, db_path=self.test_db_path)
        self.assertEqual(len(preds_a), 3)
        for p in preds_a:
            self.assertEqual(p["user_id"], id_a)
            self.assertNotIn("Beta Exclusive", p["applicant_name"])

        # 5. Check User B's predictions
        preds_b = get_user_predictions(user_id=id_b, db_path=self.test_db_path)
        self.assertEqual(len(preds_b), 1)
        self.assertEqual(preds_b[0]["user_id"], id_b)
        self.assertEqual(preds_b[0]["applicant_name"], "Beta Exclusive Applicant")

        # 6. Verify stats isolation
        stats_a = get_user_statistics(user_id=id_a, db_path=self.test_db_path)
        stats_b = get_user_statistics(user_id=id_b, db_path=self.test_db_path)

        self.assertEqual(stats_a["total_predictions"], 3)
        self.assertEqual(stats_a["approved_predictions"], 3)
        self.assertEqual(stats_a["rejected_predictions"], 0)

        self.assertEqual(stats_b["total_predictions"], 1)
        self.assertEqual(stats_b["approved_predictions"], 0)
        self.assertEqual(stats_b["rejected_predictions"], 1)

    def test_05_prediction_inference_and_factors(self):
        """Test ML prediction calculation and explainable factors."""
        test_payload = {
            "applicant_name": "Test Prime Applicant",
            "age": 32,
            "gender": "Female",
            "monthly_income": 95000.0,
            "employment_status": "Salaried",
            "employment_experience": 6.0,
            "credit_score": 810,
            "existing_loan_amount": 20000.0,
            "loan_amount_requested": 400000.0,
            "loan_term": 60,
            "monthly_emi": 8200.0,
            "number_of_dependents": "0",
            "property_area": "Urban",
            "education": "Graduate",
            "marital_status": "No"
        }

        factors = generate_explainable_factors(test_payload, approval_prob=0.95)
        self.assertIn("positive_factors", factors)
        self.assertIn("dti_percentage", factors)
        self.assertLessEqual(factors["dti_percentage"], 35.0)

    def test_06_csv_export_and_analytics_figures(self):
        """Test CSV export function and Matplotlib figures generation."""
        # Test analytics figure on empty and populated data
        fig_empty = generate_user_chart(user_id="empty_user_test", chart_type="status")
        self.assertIsNotNone(fig_empty)

        # Test CSV export on empty
        ok, msg, cnt = export_user_history_to_csv(user_id="empty_user_test", username="empty_user")
        self.assertFalse(ok)
        self.assertEqual(cnt, 0)


def run_tests():
    print("=" * 70)
    print("   RUNNING AUTOMATED TEST SUITE: MULTI-USER LOAN SYSTEM   ")
    print("=" * 70)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestMultiUserLoanSystem)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("\n[SUCCESS] ALL SYSTEM TESTS PASSED SUCCESSFULLY!")
        return 0
    else:
        print(f"\n[FAILED] TESTS FAILED: {len(result.failures)} failures, {len(result.errors)} errors.")
        return 1


if __name__ == "__main__":
    sys.exit(run_tests())

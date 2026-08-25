# 🏦 Multi-User AI Loan Approval Prediction System

A complete, modern, attractive, and fully functional **Multi-User AI Loan Approval Prediction System** desktop application built in Python using **Tkinter**, **ttk**, **SQLite3**, **Scikit-Learn**, **Pandas**, **NumPy**, **Matplotlib**, and **Joblib**.

This application is strictly user-based: each registered user has their own private account, personal dashboard, explainable loan predictions, personal prediction history, and custom financial analytics.

> [!IMPORTANT]
> **Strict User Data Isolation**: One user can NEVER see, search, or access another user's personal prediction history or analytics. All prediction records in SQLite are strictly associated with the authenticated user's ID.

---

## 🌟 Key Features

### 1. 🌐 Modern Welcome Screen
* High-impact hero screen with professional branding.
* Quick action navigation to **Login**, **Create New Account**, and **Exit**.

### 2. 📝 User Registration System
* 6-field registration form:
  * **Full Name**
  * **Username** (Unique check)
  * **Email Address** (Regex validated, Unique check)
  * **Phone Number** (10–15 digits format check)
  * **Password** (Minimum length validation, salted SHA-256 encryption)
  * **Confirm Password** (Match validation)
* Instant feedback and automatic redirect to login upon success.

### 3. 🔐 Secure User Login & Session Handling
* Login via **Username or Email** + Password.
* Show/Hide Password toggle (`👁️ Show` / `🙈 Hide`).
* Secure session state management (`current_user` object).
* Clear error feedback for invalid credentials.

### 4. 🏠 Personal User Dashboard
* Personalized header: **`Welcome, {User Full Name} 👋`**.
* 4 live metric KPI cards:
  * **Total Predictions** (Personal volume)
  * **Approved Loans** (Live approval rate %)
  * **Rejected Loans** (Risk flagged applications)
  * **Latest Prediction** (Status & timestamp)
* Quick-action shortcut cards to predict new loans, view history, or inspect analytics.
* Recent personal predictions mini-table.

### 5. 📝 15-Field AI Loan Prediction Form
* **Applicant Demographics**: Applicant Name, Age, Gender, Marital Status, Number of Dependents, Education, Property Area.
* **Financial Profile**: Employment Status, Experience (Years), Monthly Income (₹), Existing Loan (₹), Credit Score (300–850).
* **Loan Terms**: Loan Amount Requested (₹), Loan Term (Months), Monthly EMI (₹).
* **✨ Auto Calculate EMI**: One-click risk-adjusted EMI calculator.
* **⚡ Quick Demo Presets**: One-click fill for *Low-Risk*, *Moderate-Risk*, and *High-Risk* applicant profiles.

### 6. 📊 Explainable Prediction Result
* Dynamic banner:
  * **`✅ LOAN APPROVED`** (High confidence percentage, positive assessment).
  * **`⚠️ LOAN NOT APPROVED`** (Detailed root-cause underwriting risk reasons).
* Key financial indicators (DTI ratio %, Loan-to-Income multiplier).
* Positive factors checklist & actionable financial guidance.
* Automatic database persistence under the logged-in user's ID.

### 7. 📋 Personal Prediction History
* Interactive Treeview table displaying only the logged-in user's records.
* Live real-time search by applicant name or prediction reference ID.
* Status filtering: **All**, **Approved**, **Not Approved**.
* 📥 **Export My History to CSV**: Export personal records to a spreadsheet file.

### 8. 📈 Personal User Analytics
* Embedded dark-themed Matplotlib charts generated solely from the user's prediction history:
  1. 🍩 **Portfolio Status**: Approved vs Rejected Donut chart.
  2. 💰 **Loan Amount Distribution**: Histogram with average loan amount marker.
  3. 📊 **Credit Score Distribution**: Histogram with 650 benchmark line.
  4. 💵 **Monthly Income Distribution**: Histogram with median earnings marker.
  5. 📈 **Prediction Activity Timeline**: Cumulative trend of applications over time.
* User-friendly placeholder view if no predictions exist yet.

### 9. 🤖 Machine Learning Architecture & Retraining
* Automatic benchmarking and champion selection across:
  * **Random Forest Classifier**
  * **Logistic Regression**
  * **Decision Tree Classifier**
* Evaluation metrics: **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.
* ⚡ **Live Asynchronous Retraining**: Retrain the model pipeline in the background with a single click.

---

## 📁 Folder Structure

```text
Multi_User_Loan_Prediction_System/
│
├── main.py                     # Bootstrap & application entry point
├── config.py                   # Central settings (DB name, password policy, paths)
├── requirements.txt           # Python dependencies
├── README.md                  # Comprehensive user manual
├── loan_prediction.db         # SQLite multi-user database
├── test_system.py             # Automated unit and integration test suite
│
├── data/
│   └── loan_data.csv          # 2,000+ realistic synthetic underwriting records
│
├── models/
│   ├── loan_model.pkl         # Serialized Scikit-Learn champion pipeline
│   └── model_metadata.pkl     # Benchmark statistics & feature rankings
│
├── exports/                   # Default folder for user CSV history exports
│
├── assets/                    # GUI assets and icon resources
│   └── icons/
│
└── src/
    ├── __init__.py            # Package initialization
    ├── database.py            # SQLite schema initialization, CRUD & user isolation
    ├── authentication.py      # Salted SHA-256 hashing, login & session manager
    ├── user_registration.py   # Form field validations & duplicate prevention
    ├── data_generator.py      # 2,000+ realistic loan records generator
    ├── data_processor.py      # Sklearn ColumnTransformer preprocessing pipeline
    ├── model_training.py      # ML classifier training, benchmarking & serialization
    ├── prediction.py          # Prediction inference & explainable underwriting rules
    ├── analytics.py           # Personal user Matplotlib figures
    ├── reports.py             # CSV export utility
    └── gui.py                 # Modern dark-mode multi-screen Tkinter GUI
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.10+** | Core programming language |
| **Tkinter / ttk** | Modern desktop graphical user interface |
| **SQLite3** | Relational multi-user database with foreign key isolation |
| **Scikit-Learn** | ML pipelines, classifiers, ColumnTransformer, metrics |
| **Pandas** | Data processing, CSV manipulation, dataframe queries |
| **NumPy** | Numerical operations and statistical distributions |
| **Matplotlib** | Embedded dark-mode charts and data visualizations |
| **Joblib** | Serialization and loading of trained ML pipelines |
| **Hashlib** | Salted SHA-256 cryptographic password hashing |

---

## 🚀 Installation & How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python main.py
```

### 3. Automated System Testing
Run the comprehensive test suite verifying database isolation, registration, ML training, predictions, and CSV exports:
```bash
python test_system.py
```

---

## 🔒 Security & Privacy

* **Password Security**: Passwords are never stored in plain text. Salted SHA-256 hashes are used.
* **Data Isolation**: All database queries for history and analytics strictly enforce `WHERE user_id = ?` matching `current_user['user_id']`.
* **No Admin / Manager Backdoors**: The system does not expose managerial overrides, ensuring user privacy.

---

## ⚠️ Disclaimer

This system is developed for educational, demonstration, and analytical decision-support purposes. Actual lending decisions by licensed banking institutions depend on comprehensive credit bureau checks, regulatory policies, physical verification, and internal underwriting rules.

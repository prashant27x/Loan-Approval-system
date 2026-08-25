"""
Machine Learning Model Training & Evaluation Pipeline
Trains, benchmarks, and evaluates multiple classification algorithms:
- Random Forest Classifier
- Logistic Regression
- Decision Tree Classifier

Automatically selects and serializes the best performing champion model.
"""

import os
from datetime import datetime
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import DATA_FILE, MODEL_FILE, METADATA_FILE
from src.data_processor import (
    build_preprocessor,
    extract_features_and_target,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)
from src.data_generator import generate_loan_dataset


def train_and_evaluate_models(
    data_path: str = DATA_FILE,
    model_save_path: str = MODEL_FILE,
    metadata_save_path: str = METADATA_FILE,
    random_state: int = 42
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load dataset, train multiple classifiers, evaluate metrics, select champion, and serialize.
    """
    # 1. Check / Generate dataset if missing
    if not os.path.exists(data_path):
        print(f"[ML Pipeline] Dataset not found at '{data_path}'. Generating 2,000 synthetic records...")
        generate_loan_dataset(n_samples=2000, output_path=data_path)

    print(f"[ML Pipeline] Loading dataset from '{data_path}'...")
    raw_df = pd.read_csv(data_path)
    total_records = len(raw_df)

    X, y = extract_features_and_target(raw_df)

    # 2. Train-Test Split (80/20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    # 3. Model Candidates
    candidate_models = {
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=random_state
        ),
        "Decision Tree Classifier": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=random_state
        )
    }

    benchmark_results = {}
    best_model_name = None
    best_f1_score = -1.0
    best_pipeline = None

    print("-" * 65)
    print("      MODEL TRAINING & BENCHMARKING (ACCURACY / PREC / REC / F1)     ")
    print("-" * 65)

    for name, clf in candidate_models.items():
        preprocessor = build_preprocessor()
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        
        # Probabilities for ROC-AUC
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            auc_metric = round(float(roc_auc_score(y_test, y_prob)), 4)
        else:
            auc_metric = 0.0

        acc = round(float(accuracy_score(y_test, y_pred)), 4)
        prec = round(float(precision_score(y_test, y_pred, zero_division=0)), 4)
        rec = round(float(recall_score(y_test, y_pred, zero_division=0)), 4)
        f1 = round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
        cm = confusion_matrix(y_test, y_pred).tolist()

        benchmark_results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc_metric,
            "confusion_matrix": cm,
            "pipeline": pipeline
        }

        print(f"[{name}] Acc: {acc*100:.2f}% | Prec: {prec*100:.2f}% | Rec: {rec*100:.2f}% | F1: {f1*100:.2f}% | AUC: {auc_metric:.4f}")

        # Champion selection prioritized by F1 score, then Accuracy
        if (f1 > best_f1_score) or (f1 == best_f1_score and acc > benchmark_results.get(best_model_name, {}).get("accuracy", 0)):
            best_f1_score = f1
            best_model_name = name
            best_pipeline = pipeline

    print("-" * 65)
    print(f"[Champion] Model Selected: '{best_model_name}' (F1: {best_f1_score*100:.2f}%)")
    print("-" * 65)

    # 4. Feature Names
    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    cat_encoder = fitted_preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = NUMERIC_FEATURES + cat_feature_names

    # 5. Extract Feature Importances if available
    feature_importances = {}
    clf_step = best_pipeline.named_steps["classifier"]
    if hasattr(clf_step, "feature_importances_"):
        raw_importances = clf_step.feature_importances_
        for feat_name, imp in zip(all_feature_names, raw_importances):
            feature_importances[feat_name] = round(float(imp), 4)
        # Sort descending
        feature_importances = dict(sorted(feature_importances.items(), key=lambda x: x[1], reverse=True))

    # 6. Build Metadata Dictionary
    serializable_benchmarks = {}
    for k, v in benchmark_results.items():
        serializable_benchmarks[k] = {
            "accuracy": v["accuracy"],
            "precision": v["precision"],
            "recall": v["recall"],
            "f1_score": v["f1_score"],
            "roc_auc": v["roc_auc"],
            "confusion_matrix": v["confusion_matrix"]
        }

    metadata = {
        "best_model_name": best_model_name,
        "best_accuracy": benchmark_results[best_model_name]["accuracy"],
        "best_precision": benchmark_results[best_model_name]["precision"],
        "best_recall": benchmark_results[best_model_name]["recall"],
        "best_f1_score": benchmark_results[best_model_name]["f1_score"],
        "best_roc_auc": benchmark_results[best_model_name]["roc_auc"],
        "confusion_matrix": benchmark_results[best_model_name]["confusion_matrix"],
        "benchmark_comparison": serializable_benchmarks,
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_records": total_records,
        "train_records": len(X_train),
        "test_records": len(X_test),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_feature_names": all_feature_names,
        "feature_importances": feature_importances
    }

    # 7. Serialize Champion Model & Metadata
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(best_pipeline, model_save_path)
    joblib.dump(metadata, metadata_save_path)

    print(f"[ML Pipeline] Model saved to '{model_save_path}'")
    print(f"[ML Pipeline] Metadata saved to '{metadata_save_path}'")

    return best_pipeline, metadata


def load_model_and_metadata(
    model_path: str = MODEL_FILE,
    metadata_path: str = METADATA_FILE
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load pre-trained champion pipeline and benchmark metadata.
    Trains from scratch if files are missing.
    """
    if not os.path.exists(model_path) or not os.path.exists(metadata_path):
        return train_and_evaluate_models(model_save_path=model_path, metadata_save_path=metadata_path)

    pipeline = joblib.load(model_path)
    metadata = joblib.load(metadata_path)
    return pipeline, metadata

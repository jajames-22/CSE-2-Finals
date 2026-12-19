"""
Heart Disease Prediction — Training Script (train.py)
CSE 2 Final Requirement

Loads the Kaggle Heart Disease dataset (heart.csv or heart_data.zip), removes
duplicate records to prevent train/test data leakage, compares four machine
learning classifiers via 5-fold stratified cross-validation, evaluates the best
model on a held-out 20% test set, and saves the trained pipeline to
heart_disease_model.joblib.
"""

import csv
import io
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).parent
DATA_CSV_PATH = BASE_DIR / "heart.csv"
DATA_ZIP_PATH = BASE_DIR / "heart_data.zip"
MODEL_PATH = BASE_DIR / "heart_disease_model.joblib"

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
TARGET_NAME = "target"

# Column indices in FEATURE_NAMES for ColumnTransformer
NUMERIC_IDX = [FEATURE_NAMES.index(c) for c in ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]]
CATEGORICAL_IDX = [FEATURE_NAMES.index(c) for c in ["cp", "restecg", "slope", "thal"]]
BINARY_IDX = [FEATURE_NAMES.index(c) for c in ["sex", "fbs", "exang"]]


def load_dataset() -> tuple[np.ndarray, np.ndarray, int, int]:
    """Load heart.csv directly or from heart_data.zip, and deduplicate rows."""
    if DATA_CSV_PATH.exists():
        with open(DATA_CSV_PATH, mode="r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    elif DATA_ZIP_PATH.exists():
        with zipfile.ZipFile(DATA_ZIP_PATH, "r") as zf:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if not csv_members:
                raise FileNotFoundError(f"No CSV file found inside {DATA_ZIP_PATH}")
            with zf.open(csv_members[0]) as raw_file:
                text_stream = io.TextIOWrapper(raw_file, encoding="utf-8", newline="")
                rows = list(csv.DictReader(text_stream))
    else:
        raise FileNotFoundError(
            f"Dataset not found. Place 'heart.csv' or 'heart_data.zip' in {BASE_DIR}"
        )

    X_raw = np.array([[float(r[col]) for col in FEATURE_NAMES] for r in rows], dtype=np.float64)
    y_raw = np.array([int(r[TARGET_NAME]) for r in rows], dtype=np.int64)
    raw_count = X_raw.shape[0]

    # Remove exact duplicate rows while preserving first-seen order
    combined = np.column_stack([X_raw, y_raw])
    _, unique_indices = np.unique(combined, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)

    X = X_raw[unique_indices]
    y = y_raw[unique_indices]
    duplicates_removed = raw_count - X.shape[0]
    return X, y, raw_count, duplicates_removed


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_IDX),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_IDX),
            ("bin", "passthrough", BINARY_IDX),
        ]
    )


def get_candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42
        ),
        "SVM (RBF)": CalibratedClassifierCV(
            SVC(C=1.0, kernel="rbf", random_state=42), ensemble=False
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }


def main() -> None:
    print("=" * 68)
    print("Heart Disease Prediction — Model Training")
    print("=" * 68)

    X, y, raw_count, duplicates_removed = load_dataset()
    missing_count = int(np.isnan(X).sum() + np.isnan(y).sum())

    print(f"Raw dataset rows     : {raw_count}")
    print(f"Features             : {len(FEATURE_NAMES)}")
    print(f"Missing values       : {missing_count}")
    print(f"Duplicates removed   : {duplicates_removed}")
    print(f"Unique patient rows  : {X.shape[0]}")
    print(
        f"Class distribution   : No Disease (0) = {int((y == 0).sum())}, "
        f"Heart Disease (1) = {int((y == 1).sum())}"
    )

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train / Test split   : {X_train.shape[0]} train / {X_test.shape[0]} test")

    # 5-fold stratified cross-validation comparison
    print("\n5-Fold Stratified Cross-Validation (Training Set):")
    print("-" * 68)
    print(f"{'Model':<24} {'CV Acc':>10} {'CV F1':>10} {'CV ROC-AUC':>12}")
    print("-" * 68)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_summary = {}
    best_name = None
    best_auc = -1.0
    best_pipeline = None

    for name, clf in get_candidate_models().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"]
        )
        mean_acc = float(scores["test_accuracy"].mean())
        mean_f1 = float(scores["test_f1"].mean())
        mean_auc = float(scores["test_roc_auc"].mean())

        cv_summary[name] = {
            "cv_accuracy": round(mean_acc, 4),
            "cv_f1": round(mean_f1, 4),
            "cv_roc_auc": round(mean_auc, 4),
        }
        print(f"{name:<24} {mean_acc:>10.4f} {mean_f1:>10.4f} {mean_auc:>12.4f}")

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_name = name
            best_pipeline = pipe

    print("-" * 68)
    print(f"Selected Best Model  : {best_name} (CV ROC-AUC: {best_auc:.4f})")

    # Fit best model on full training set and evaluate on held-out test set
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    print("\nHeld-Out Test Set Evaluation:")
    print(f"  Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"  Precision : {test_metrics['precision']:.4f}")
    print(f"  Recall    : {test_metrics['recall']:.4f}")
    print(f"  F1-Score  : {test_metrics['f1_score']:.4f}")
    print(f"  ROC-AUC   : {test_metrics['roc_auc']:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=["No Heart Disease (0)", "Heart Disease (1)"]
        )
    )

    artifact = {
        "model": best_pipeline,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "target_labels": {0: "No Heart Disease", 1: "Heart Disease"},
        "cv_results": cv_summary,
        "test_metrics": test_metrics,
        "dataset_info": {
            "raw_rows": raw_count,
            "duplicates_removed": duplicates_removed,
            "unique_rows": int(X.shape[0]),
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
        },
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()


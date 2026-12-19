"""
Heart Disease Prediction — Testing Script (test.py)
CSE 2 Final Requirement

Loads the saved trained model (heart_disease_model.joblib) and supports:
  1. Default evaluation mode (`python test.py`):
     Evaluates the saved model on the held-out 20% test split (61 unseen
     patients) and runs predictions on sample patient profiles.
  2. Interactive patient testing (`python test.py --interactive`):
     Prompts for 13 clinical measurements and predicts heart disease risk.
  3. Batch CSV prediction (`python test.py --csv input.csv --output out.csv`):
     Generates predictions for all rows in a CSV file.
"""

import argparse
import csv
import io
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).parent
DATA_CSV_PATH = BASE_DIR / "heart.csv"
DATA_ZIP_PATH = BASE_DIR / "heart_data.zip"
MODEL_PATH = BASE_DIR / "heart_disease_model.joblib"

FEATURE_PROMPTS = [
    ("age", "Age in years (e.g., 54)", float),
    ("sex", "Sex (1 = male, 0 = female)", int),
    ("cp", "Chest pain type (0 = typical, 1 = atypical, 2 = non-anginal, 3 = asymptomatic)", int),
    ("trestbps", "Resting blood pressure in mm Hg (e.g., 130)", float),
    ("chol", "Serum cholesterol in mg/dl (e.g., 240)", float),
    ("fbs", "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)", int),
    ("restecg", "Resting ECG results (0 = normal, 1 = ST-T abnormality, 2 = LV hypertrophy)", int),
    ("thalach", "Maximum heart rate achieved (e.g., 150)", float),
    ("exang", "Exercise induced angina (1 = yes, 0 = no)", int),
    ("oldpeak", "ST depression induced by exercise relative to rest (e.g., 1.0)", float),
    ("slope", "Slope of peak exercise ST segment (0 = upsloping, 1 = flat, 2 = downsloping)", int),
    ("ca", "Number of major vessels colored by fluoroscopy (0-4)", int),
    ("thal", "Thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect)", int),
]


def load_model(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python train.py` first."
        )
    return joblib.load(model_path)


def load_deduplicated_dataset(feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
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

    X_raw = np.array([[float(r[col]) for col in feature_names] for r in rows], dtype=np.float64)
    y_raw = np.array([int(r["target"]) for r in rows], dtype=np.int64)

    combined = np.column_stack([X_raw, y_raw])
    _, unique_indices = np.unique(combined, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)
    return X_raw[unique_indices], y_raw[unique_indices]


def run_evaluation(artifact: dict) -> None:
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    target_labels = artifact["target_labels"]

    print("=" * 68)
    print(f"Heart Disease Prediction — Model Testing ({artifact['model_name']})")
    print("=" * 68)

    X, y = load_deduplicated_dataset(feature_names)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"Held-out test samples : {len(y_test)}")
    print(f"Accuracy              : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision             : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall                : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score              : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC               : {roc_auc_score(y_test, y_prob):.4f}")

    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=["No Heart Disease (0)", "Heart Disease (1)"]
        )
    )

    print("Sample Test Predictions (first 5 held-out patients):")
    print("-" * 68)
    print(f"{'#':<4} {'Age':>5} {'Actual':<18} {'Predicted':<18} {'Prob(Disease)':>14}")
    print("-" * 68)
    for i in range(min(5, len(y_test))):
        actual_lbl = target_labels[int(y_test[i])]
        pred_lbl = target_labels[int(y_pred[i])]
        print(f"{i + 1:<4} {int(X_test[i, 0]):>5} {actual_lbl:<18} {pred_lbl:<18} {y_prob[i] * 100:>13.2f}%")

    # Also test 2 synthetic sample patient profiles
    print("\nCustom Sample Patient Tests:")
    print("-" * 68)
    sample_patients = [
        ("Patient A (Lower-Risk Profile)", [63, 1, 0, 145, 254, 0, 0, 147, 1, 2.6, 1, 2, 3]),
        ("Patient B (Higher-Risk Profile)", [41, 0, 2, 112, 204, 0, 1, 172, 0, 0.0, 2, 0, 2]),
    ]
    for label, features in sample_patients:
        row = np.array([features], dtype=np.float64)
        pred = int(model.predict(row)[0])
        prob = float(model.predict_proba(row)[0, 1]) * 100
        print(f"  {label:<32} -> {target_labels[pred]} ({prob:.2f}% probability)")


def run_interactive(artifact: dict) -> None:
    model = artifact["model"]
    target_labels = artifact["target_labels"]

    print("=" * 68)
    print(f"Interactive Heart Disease Test ({artifact['model_name']})")
    print("=" * 68)
    print("Enter patient clinical measurements:\n")

    values = []
    for col, desc, cast_fn in FEATURE_PROMPTS:
        while True:
            raw = input(f"  {col} - {desc}: ").strip()
            try:
                values.append(float(cast_fn(raw)))
                break
            except ValueError:
                print(f"    Invalid input. Please enter a valid {cast_fn.__name__}.")

    row = np.array([values], dtype=np.float64)
    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0, 1]) * 100

    print("\n" + "-" * 68)
    print(f"Prediction  : {target_labels[pred]} (class {pred})")
    print(f"Probability : {prob:.2f}% chance of Heart Disease")
    print("-" * 68)


def run_csv(artifact: dict, csv_path: Path, output_path: Path | None) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    target_labels = artifact["target_labels"]

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    missing = [col for col in feature_names if col not in fieldnames]
    if missing:
        raise ValueError(f"CSV is missing required feature columns: {missing}")

    X = np.array([[float(r[col]) for col in feature_names] for r in rows], dtype=np.float64)
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    disease_count = int((preds == 1).sum())
    healthy_count = int((preds == 0).sum())

    print("=" * 68)
    print(f"Batch Prediction Results ({len(rows)} rows)")
    print("=" * 68)
    print(f"  Heart Disease (1)    : {disease_count}")
    print(f"  No Heart Disease (0) : {healthy_count}")

    if output_path is not None:
        out_fields = fieldnames + ["prediction", "prediction_label", "heart_disease_probability"]
        with open(output_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=out_fields)
            writer.writeheader()
            for r, p, pr in zip(rows, preds, probs):
                row_out = dict(r)
                row_out["prediction"] = int(p)
                row_out["prediction_label"] = target_labels[int(p)]
                row_out["heart_disease_probability"] = f"{float(pr):.4f}"
                writer.writerow(row_out)
        print(f"Saved batch predictions to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test and run predictions with the trained heart disease model.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to trained .joblib model.")
    parser.add_argument("--interactive", action="store_true", help="Prompt for a single patient's features.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to a CSV file for batch testing.")
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV output path for batch predictions.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = load_model(args.model)

    if args.interactive:
        run_interactive(artifact)
    elif args.csv is not None:
        run_csv(artifact, args.csv, args.output)
    else:
        run_evaluation(artifact)


if __name__ == "__main__":
    main()


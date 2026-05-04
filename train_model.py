"""
ML Detection Agent — Training Script
=====================================
Trains:
  1. Threat model   : Random Forest + XGBoost ensemble  → threat_model.pkl
  2. Anomaly model  : Isolation Forest                  → anomaly_model.pkl

Evaluates on processed_test.csv and prints:
  - Accuracy, Precision, Recall (weighted)
  - Full classification report
  - Confusion matrix (console + confusion_matrix.png)

Usage:
    python train_model.py [--train processed_train.csv] [--test processed_test.csv]
"""

import argparse
import os
import sys
import time
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, VotingClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

import xgboost as xgb

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────
LABEL_COL_CANDIDATES = ["Label", "label", "Class", "class", "attack_cat", "Attack", "ClassLabel"]
RANDOM_STATE = 42
N_JOBS = -1
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
THREAT_MODEL_PATH = os.path.join(MODEL_DIR, "threat_model.pkl")
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model.pkl")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")


# ─────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────
def detect_label_column(df: pd.DataFrame) -> str:
    """Return the first matching label column found in df."""
    for col in LABEL_COL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        f"No label column found. Tried: {LABEL_COL_CANDIDATES}. "
        f"Columns in file: {list(df.columns)}"
    )


def load_data(single_path: str):
    print(f"[*] Loading dataset from : {single_path}")
    df = pd.read_csv(single_path, low_memory=False)

    label_col = detect_label_column(df)
    print(f"[*] Label column detected : '{label_col}'")

    y_raw = df[label_col].astype(str).str.strip()
    X = df.drop(columns=[label_col])

    # Drop non-numeric columns
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print(f"[!] Dropping non-numeric columns: {non_numeric}")
        X = X.drop(columns=non_numeric)

    # Clean data
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"[*] Classes ({len(le.classes_)}): {list(le.classes_)}")
    print(f"[*] Total samples : {len(X):,}")
    print(f"[*] Features      : {X.shape[1]}")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"[*] Train samples : {len(X_train):,}")
    print(f"[*] Test samples  : {len(X_test):,}")

    return X_train, X_test, y_train, y_test, le



# ─────────────────────────────────────────────────────────
# Model Building
# ─────────────────────────────────────────────────────────
def build_threat_model(X_train: np.ndarray, y_train: np.ndarray):
    print("\n[*] ── Training Threat Detection Model (Light Version) ──")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        n_jobs=1,              # VERY IMPORTANT (avoid memory explosion)
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)
    print("    [✓] Random Forest training complete.")
    return model

def build_anomaly_model(X_train: np.ndarray, y_train: np.ndarray):
    """
    Train Isolation Forest on BENIGN (class 0) samples only.
    If all samples are the same class, train on full data.
    """
    print("\n[*] ── Training Anomaly Detection Model ─────────────────────")
    normal_mask = y_train == 0   # class 0 → BENIGN after LabelEncoder sort
    X_normal = X_train[normal_mask]
    n_normal = len(X_normal)
    if n_normal < 10:
        print("    [IF] Too few normal samples; training on full dataset.")
        X_normal = X_train
    else:
        print(f"    [IF] Training on {n_normal:,} BENIGN samples …")

    iso = IsolationForest(
        n_estimators=100,
        n_jobs=1,
        contamination=0.05,
        max_samples="auto",
        random_state=RANDOM_STATE,
    )
    t0 = time.time()
    iso.fit(X_normal)
    print(f"    [IF] Done in {time.time() - t0:.1f}s")
    return iso


# ─────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────
def evaluate_threat_model(model, X_test, y_test, class_names):
    print("\n[*] ── Threat Model Evaluation ──────────────────────────────")
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"    Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("    Confusion Matrix:")
    print(cm)
    _save_confusion_matrix(cm, class_names)

    return {"accuracy": acc, "precision": prec, "recall": rec, "confusion_matrix": cm}


def evaluate_anomaly_model(model, X_test, y_test):
    print("\n[*] ── Anomaly Model Evaluation ─────────────────────────────")
    # IsolationForest: -1 → anomaly, 1 → normal
    preds = model.predict(X_test)          # -1 or 1
    scores = model.decision_function(X_test)

    # Map: anomaly (-1) → 1, normal (1) → 0
    binary_pred = (preds == -1).astype(int)
    # Ground truth: class 0 = normal (BENIGN), else = attack
    binary_true = (y_test != 0).astype(int)

    acc  = accuracy_score(binary_true, binary_pred)
    prec = precision_score(binary_true, binary_pred, zero_division=0)
    rec  = recall_score(binary_true, binary_pred, zero_division=0)
    print(f"    Anomaly Detection Accuracy  : {acc:.4f}")
    print(f"    Anomaly Detection Precision : {prec:.4f}")
    print(f"    Anomaly Detection Recall    : {rec:.4f}")
    print(f"    Decision score range        : [{scores.min():.4f}, {scores.max():.4f}]")
    print("\n    Anomaly Classification Report (0=normal, 1=attack):")
    print(classification_report(binary_true, binary_pred, zero_division=0))
    return {"accuracy": acc, "precision": prec, "recall": rec}


def _save_confusion_matrix(cm: np.ndarray, class_names: list):
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("Confusion Matrix — Threat Model", fontsize=14)
    plt.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)
    print(f"\n[*] Confusion matrix saved → {CONFUSION_MATRIX_PATH}")


# ─────────────────────────────────────────────────────────
# Save / Load utilities
# ─────────────────────────────────────────────────────────
def save_model(model, path: str, label_encoder=None):
    payload = {"model": model}
    if label_encoder is not None:
        payload["label_encoder"] = label_encoder
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(path) / 1_048_576
    print(f"[*] Saved → {path}  ({size_mb:.2f} MB)")


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ML Detection Agent — Trainer")
    parser.add_argument("--data", required=True, help="Path to processed dataset CSV")
    args = parser.parse_args()

    # ── Data loading ──
    if not os.path.isfile(args.data):
        print("Dataset not found.")
        sys.exit(1)

    X_train, X_test, y_train, y_test, le = load_data(args.data)
    class_names = list(le.classes_)

    X_train_arr = X_train.values.astype(np.float32)
    X_test_arr  = X_test.values.astype(np.float32)

    # ── Threat model ──
    threat_model = build_threat_model(X_train_arr, y_train)
    threat_metrics = evaluate_threat_model(threat_model, X_test_arr, y_test, class_names)

    # ── Anomaly model ──
    anomaly_model = build_anomaly_model(X_train_arr, y_train)
    anomaly_metrics = evaluate_anomaly_model(anomaly_model, X_test_arr, y_test)

    # ── Save models ──
    print("\n[*] ── Saving Models ─────────────────────────────────────────")
    # Bundle feature column names + label encoder with threat model
    threat_payload = {
        "model"          : threat_model,
        "label_encoder"  : le,
        "feature_columns": list(X_train.columns),
    }
    with open(THREAT_MODEL_PATH, "wb") as f:
        pickle.dump(threat_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    size = os.path.getsize(THREAT_MODEL_PATH) / 1_048_576
    print(f"[*] threat_model.pkl  saved → {THREAT_MODEL_PATH}  ({size:.2f} MB)")

    anomaly_payload = {
        "model"          : anomaly_model,
        "feature_columns": list(X_train.columns),
    }
    with open(ANOMALY_MODEL_PATH, "wb") as f:
        pickle.dump(anomaly_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    size = os.path.getsize(ANOMALY_MODEL_PATH) / 1_048_576
    print(f"[*] anomaly_model.pkl saved → {ANOMALY_MODEL_PATH}  ({size:.2f} MB)")

    # ── Summary ──
    print("\n" + "═" * 60)
    print(" TRAINING COMPLETE — SUMMARY")
    print("═" * 60)
    print(f"  Threat Model   Accuracy  : {threat_metrics['accuracy']*100:.2f}%")
    print(f"  Threat Model   Precision : {threat_metrics['precision']:.4f}")
    print(f"  Threat Model   Recall    : {threat_metrics['recall']:.4f}")
    print(f"  Anomaly Model  Accuracy  : {anomaly_metrics['accuracy']*100:.2f}%")
    print(f"  Anomaly Model  Precision : {anomaly_metrics['precision']:.4f}")
    print(f"  Anomaly Model  Recall    : {anomaly_metrics['recall']:.4f}")
    print("═" * 60)
    print(f"\n  Models  : {THREAT_MODEL_PATH}")
    print(f"            {ANOMALY_MODEL_PATH}")
    print(f"  CM Plot : {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()

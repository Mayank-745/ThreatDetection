"""
train_dl_anomaly.py
====================
Training script for the Deep Learning anomaly detection pipeline.

Trains one of three architectures on the processed dataset:
  • autoencoder       — Fast dense autoencoder (default for tabular data)
  • vae               — Variational autoencoder with β-KL regularisation
  • lstm_autoencoder  — Sequence-aware LSTM autoencoder

After training:
  • Saves pipeline to dl_anomaly_pipeline.pt
  • Evaluates on test data and prints metrics
  • Saves training loss curve to dl_training_curve.png

Usage
-----
    # Train VAE on processed CSV (label column auto-detected)
    python train_dl_anomaly.py --data data_pipeline/packetdata_cleaned.csv

    # Train dense autoencoder with custom settings
    python train_dl_anomaly.py --data processed_train.csv --arch autoencoder --epochs 80 --latent 64

    # Train LSTM autoencoder
    python train_dl_anomaly.py --data processed_train.csv --arch lstm_autoencoder --seq-len 15

    # Evaluate existing pipeline
    python train_dl_anomaly.py --data test.csv --eval-only

Dependencies
------------
    pip install torch pandas numpy scikit-learn matplotlib seaborn
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# ── Make project root importable ──────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dl_anomaly.pipeline import DLAnomalyPipeline

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_DATA    = os.path.join(ROOT, "data_pipeline", "ids2018_cleaned.csv")
DEFAULT_OUT     = os.path.join(ROOT, "dl_anomaly_pipeline.pt")
CURVE_OUT       = os.path.join(ROOT, "dl_training_curve.png")
LABEL_CANDIDATES = ["Label", "label", "Class", "class", "attack_cat", "Attack", "ClassLabel", "attack_type"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _detect_label_col(df: pd.DataFrame) -> str | None:
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    return None


def _load_csv(path: str) -> pd.DataFrame:
    logger.info(f"Loading data: {path}")
    df = pd.read_csv(path, low_memory=False, on_bad_lines="skip")
    logger.info(f"  Shape: {df.shape}")
    label_col = _detect_label_col(df)
    if label_col:
        vc = df[label_col].astype(str).str.strip().value_counts()
        logger.info(f"  Label distribution ({label_col}):\n{vc.to_string()}")
    return df


def _save_loss_curve(losses: list[float], path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(losses) + 1), losses, linewidth=2, color="#4f8ef7")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Training Loss", fontsize=12)
    ax.set_title("DL Anomaly Pipeline — Training Loss Curve", fontsize=14)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Training curve saved → {path}")


def _print_metrics(metrics: dict) -> None:
    print("\n" + "═" * 60)
    print("  DL ANOMALY DETECTION — EVALUATION RESULTS")
    print("═" * 60)
    print(f"  Precision         : {metrics['precision']:.4f}")
    print(f"  Recall            : {metrics['recall']:.4f}")
    print(f"  F1 Score          : {metrics['f1']:.4f}")
    print(f"  AUC-ROC           : {metrics['auc_roc']:.4f}")
    print(f"  Anomaly Threshold : {metrics['threshold']:.6f}")
    print(f"  Anomalies Detected: {metrics['n_anomalies_detected']:,}")
    print(f"  True Attacks      : {metrics['n_true_attacks']:,}")
    print("\n  Classification Report:")
    print(metrics["classification_report"])
    print("═" * 60)


def _print_cm(cm_list: list[list[int]]) -> None:
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["BENIGN", "ANOMALY"],
                yticklabels=["BENIGN", "ANOMALY"], ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("DL Anomaly — Confusion Matrix", fontsize=13)
    plt.tight_layout()
    cm_path = os.path.join(ROOT, "dl_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved → {cm_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="DL Anomaly Detection Pipeline — Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",      default=DEFAULT_DATA,  help="Path to CSV dataset")
    parser.add_argument("--out",       default=DEFAULT_OUT,   help="Output .pt bundle path")
    parser.add_argument("--arch",      default="vae",         choices=["autoencoder", "vae", "lstm_autoencoder"],
                        help="Model architecture")
    parser.add_argument("--epochs",    type=int,   default=50,  help="Training epochs")
    parser.add_argument("--batch",     type=int,   default=512, help="Batch size")
    parser.add_argument("--lr",        type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--latent",    type=int,   default=32,   help="Latent dimension size")
    parser.add_argument("--hidden",    type=int, nargs="+", default=[256, 128], help="Hidden layer sizes")
    parser.add_argument("--beta",      type=float, default=1.0,  help="KL weight (VAE only)")
    parser.add_argument("--seq-len",   type=int,   default=10,   help="Sequence length (LSTM only)")
    parser.add_argument("--dropout",   type=float, default=0.2,  help="Dropout rate")
    parser.add_argument("--threshold-pct", type=float, default=85.0,
                        help="Percentile for anomaly threshold (e.g. 95 = 95th percentile of normal errors)")
    parser.add_argument("--device",    default="auto", choices=["auto", "cuda", "cpu"], help="Compute device")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; just evaluate existing pipeline")
    parser.add_argument("--test-split", type=float, default=0.2, help="Fraction of data used for testing")
    parser.add_argument("--label-col", default=None, help="Override label column name")
    parser.add_argument("--normal-label", default="BENIGN", help="Value in label column indicating normal traffic")
    args = parser.parse_args()

    # ── Validate ──
    if not os.path.isfile(args.data):
        logger.error(f"Dataset not found: {args.data}")
        sys.exit(1)

    # ── Load data ──
    df = _load_csv(args.data)
    label_col    = args.label_col or _detect_label_col(df)
    normal_label = args.normal_label

    # Train/test split
    from sklearn.model_selection import train_test_split
    if args.arch == "lstm_autoencoder":
        # Do not shuffle temporal data
        split_idx = int(len(df) * (1 - args.test_split))
        df_train = df.iloc[:split_idx]
        df_test  = df.iloc[split_idx:]
    else:
        if label_col and label_col in df.columns:
            df_train, df_test = train_test_split(
                df, test_size=args.test_split, random_state=42,
                stratify=df[label_col].astype(str).str.strip()
            )
        else:
            df_train, df_test = train_test_split(df, test_size=args.test_split, random_state=42)

    logger.info(f"Train: {len(df_train):,}  |  Test: {len(df_test):,}")

    # ── Eval-only mode ──
    if args.eval_only:
        if not os.path.isfile(args.out):
            logger.error(f"Pipeline not found: {args.out}")
            sys.exit(1)
        logger.info(f"Loading existing pipeline: {args.out}")
        pipe = DLAnomalyPipeline.load(args.out, device=args.device)
        metrics = pipe.evaluate(df_test, label_col=label_col, normal_label=normal_label)
        _print_metrics(metrics)
        _print_cm(metrics["confusion_matrix"])
        return

    # ── Build pipeline ──
    pipe = DLAnomalyPipeline(
        arch          = args.arch,
        hidden_dims   = args.hidden,
        latent_dim    = args.latent,
        beta          = args.beta,
        seq_len       = args.seq_len,
        dropout       = args.dropout,
        threshold_pct = args.threshold_pct,
        device        = args.device,
    )

    # ── Train ──
    t_start = time.time()
    train_meta = pipe.fit(
        df         = df_train,
        label_col  = label_col,
        normal_label = normal_label,
        epochs     = args.epochs,
        batch_size = args.batch,
        lr         = args.lr,
    )
    elapsed = time.time() - t_start

    logger.info(f"\n  Training complete in {elapsed:.1f}s")
    logger.info(f"  Architecture   : {train_meta['arch']}")
    logger.info(f"  Parameters     : {train_meta['n_params']:,}")
    logger.info(f"  Final Loss     : {train_meta['final_train_loss']:.6f}")
    logger.info(f"  Threshold (p{train_meta['threshold_pct']:.0f}): {train_meta['threshold']:.6f}")

    # ── Save ──
    pipe.save(args.out)
    logger.info(f"  Pipeline saved → {args.out}")

    # ── Evaluate on test set ──
    logger.info("\n  Evaluating on test set …")
    metrics = pipe.evaluate(df_test, label_col=label_col, normal_label=normal_label)
    _print_metrics(metrics)
    _print_cm(metrics["confusion_matrix"])

    # ── Summary ──
    print("\n" + "═" * 60)
    print("  TRAINING SUMMARY")
    print("═" * 60)
    print(f"  Architecture    : {args.arch.upper()}")
    print(f"  Input Features  : {train_meta['input_dim']}")
    print(f"  Latent Dim      : {args.latent}")
    print(f"  Epochs          : {args.epochs}")
    print(f"  Threshold       : {train_meta['threshold']:.6f}")
    print(f"  Training Time   : {elapsed:.1f}s")
    print(f"  Model saved     : {args.out}")
    print(f"  F1 Score        : {metrics['f1']:.4f}")
    print(f"  AUC-ROC         : {metrics['auc_roc']:.4f}")
    print("═" * 60)


if __name__ == "__main__":
    main()

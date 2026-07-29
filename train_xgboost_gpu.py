"""
XGBoost GPU Trainer — Zeek Dataset
------------------------------------
Trains XGBoost using GPU acceleration (tree_method=hist, device=cuda)
on the zeek_dataset processed CSVs with a live tqdm progress bar.

Outputs:
  • xgb_threat_model.pkl  — binary threat classifier (label: 0 / 1)
  • xgb_attack_model.pkl  — multiclass attack-type classifier
  • xgb_confusion_matrix.png

Usage:
    python train_xgboost_gpu.py
    python train_xgboost_gpu.py --train zeek_dataset/processed_train.csv
    python train_xgboost_gpu.py --train zeek_dataset/processed_train.csv --test zeek_dataset/processed_test.csv
    python train_xgboost_gpu.py --rounds 200 --max-depth 8 --cpu   # force CPU
"""

import argparse
import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)

warnings.filterwarnings("ignore")

# --------------------------------------------------------------
# Paths
# --------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRAIN  = os.path.join(HERE, "ML dataset", "processed_train.csv")
DEFAULT_TEST   = os.path.join(HERE, "ML dataset", "processed_test.csv")
OUT_THREAT     = os.path.join(HERE, "MLmodel", "xgb_threat_model.pkl")
OUT_ATTACK     = os.path.join(HERE, "MLmodel", "xgb_attack_model.pkl")
OUT_CM         = os.path.join(HERE, "MLmodel", "xgb_confusion_matrix.png")

RANDOM_STATE = 42

# --------------------------------------------------------------
# Pretty banner helpers
# --------------------------------------------------------------
def banner(text: str):
    width = 62
    print("\n" + "=" * width)
    print(f"  {text}")
    print("=" * width)

def info(msg: str):
    print(f"  [*] {msg}")

def ok(msg: str):
    print(f"  [+] {msg}")

def warn(msg: str):
    print(f"  [!] {msg}")

# --------------------------------------------------------------
# GPU probe
# --------------------------------------------------------------
def probe_gpu() -> bool:
    """Return True if XGBoost can use CUDA."""
    try:
        dm  = xgb.DMatrix([[1, 2], [3, 4]], label=[0, 1])
        bst = xgb.train(
            {"tree_method": "hist", "device": "cuda"},
            dm, num_boost_round=1, verbose_eval=False
        )
        return True
    except Exception:
        return False

# --------------------------------------------------------------
# tqdm XGBoost callback
# --------------------------------------------------------------
class TqdmCallback(xgb.callback.TrainingCallback):
    """
    Progress bar callback for xgb.train().
    Shows: round, train-logloss/mlogloss, eval-logloss/mlogloss (if eval set).
    """

    def __init__(self, total_rounds: int, task_name: str = "XGBoost Training"):
        self.total_rounds = total_rounds
        self.task_name    = task_name
        self._bar: tqdm | None = None
        self._t0 = time.time()

    def before_training(self, model):
        self._bar = tqdm(
            total=self.total_rounds,
            desc=f"  [>] {self.task_name}",
            unit="round",
            bar_format=(
                "{desc}: {percentage:5.1f}%|{bar:30}| "
                "{n_fmt}/{total_fmt} rounds "
                "[{elapsed}<{remaining}, {rate_fmt}]{postfix}"
            ),
            dynamic_ncols=True,
            colour="cyan",
        )
        return model

    def after_iteration(self, model, epoch: int, evals_log: dict):
        if self._bar is None:
            return False

        postfix: dict = {}
        for dataset, metrics in evals_log.items():
            for metric_name, values in metrics.items():
                key = f"{dataset[:3]}-{metric_name}"
                postfix[key] = f"{values[-1]:.5f}"

        self._bar.set_postfix(postfix)
        self._bar.update(1)
        return False   # False = do NOT stop training

    def after_training(self, model):
        if self._bar:
            self._bar.close()
        elapsed = time.time() - self._t0
        ok(f"Training finished in {elapsed:.1f}s "
           f"({elapsed/60:.1f} min)")
        return model

# --------------------------------------------------------------
# Data loading
# --------------------------------------------------------------
def load_data(train_path: str, test_path: str | None):
    banner("Data Loading")

    # -- Training data ------------------------------------
    info(f"Reading training file …  {train_path}")
    t0  = time.time()
    df_train = pd.read_csv(train_path, low_memory=False)
    ok(f"Loaded {len(df_train):,} rows × {df_train.shape[1]} cols  "
       f"({time.time()-t0:.1f}s)")

    # Detect labels
    if "label" not in df_train.columns:
        raise ValueError("Column 'label' not found in training CSV.")

    # -- Feature / target split ----------------------------
    drop_cols = [c for c in ["label", "attack_type"] if c in df_train.columns]
    X_train   = df_train.drop(columns=drop_cols)
    y_binary_train = df_train["label"].astype(int).values

    # Multiclass: encode attack_type if present
    le_atk    = None
    y_atk_train = None
    if "attack_type" in df_train.columns:
        le_atk = LabelEncoder()
        y_atk_train = le_atk.fit_transform(
            df_train["attack_type"].astype(str).str.strip()
        )
        info(f"Attack types ({len(le_atk.classes_)}): "
             f"{list(le_atk.classes_)}")

    # Drop any remaining non-numeric columns
    non_num = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_num:
        warn(f"Dropping non-numeric columns: {non_num}")
        X_train = X_train.drop(columns=non_num)

    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    feature_cols = list(X_train.columns)

    info(f"Features: {len(feature_cols)}")
    info(f"Binary classes — 0: BENIGN,  1: ATTACK")
    info(f"Class balance — 0: {(y_binary_train==0).sum():,}  "
         f"1: {(y_binary_train==1).sum():,}")

    # -- Test data ----------------------------------------
    if test_path and os.path.isfile(test_path):
        info(f"Reading test file …  {test_path}")
        t0 = time.time()
        df_test = pd.read_csv(test_path, low_memory=False)
        ok(f"Loaded {len(df_test):,} rows  ({time.time()-t0:.1f}s)")

        X_test = df_test.drop(
            columns=[c for c in drop_cols if c in df_test.columns],
            errors="ignore"
        )
        non_num_t = X_test.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_num_t:
            X_test = X_test.drop(columns=non_num_t)

        # Align columns
        missing = set(feature_cols) - set(X_test.columns)
        for mc in missing:
            X_test[mc] = 0
        X_test = X_test[feature_cols]
        X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

        y_binary_test = df_test["label"].astype(int).values if "label" in df_test.columns else None
        y_atk_test    = (
            le_atk.transform(df_test["attack_type"].astype(str).str.strip())
            if (le_atk is not None and "attack_type" in df_test.columns)
            else None
        )

    else:
        warn("No test file provided — splitting 20% of training data for evaluation.")
        splits = train_test_split(
            X_train, y_binary_train,
            test_size=0.2, random_state=RANDOM_STATE, stratify=y_binary_train
        )
        X_train, X_test, y_binary_train, y_binary_test = splits

        if y_atk_train is not None:
            _, _, y_atk_train, y_atk_test = train_test_split(
                X_train, y_atk_train,
                test_size=0.2, random_state=RANDOM_STATE,
                stratify=y_atk_train
            )
        else:
            y_atk_test = None

    return (
        X_train.values.astype(np.float32),
        X_test.values.astype(np.float32),
        y_binary_train,
        y_binary_test,
        y_atk_train,
        y_atk_test,
        feature_cols,
        le_atk,
    )

# --------------------------------------------------------------
# Build XGBoost params
# --------------------------------------------------------------
def make_binary_params(use_gpu: bool, max_depth: int, eta: float) -> dict:
    p = {
        "objective"        : "binary:logistic",
        "eval_metric"      : "logloss",
        "tree_method"      : "hist",
        "max_depth"        : max_depth,
        "eta"              : eta,
        "subsample"        : 0.8,
        "colsample_bytree" : 0.8,
        "min_child_weight" : 5,
        "gamma"            : 0.1,
        "seed"             : RANDOM_STATE,
    }
    if use_gpu:
        p["device"] = "cuda"
    return p


def make_multiclass_params(num_class: int, use_gpu: bool,
                            max_depth: int, eta: float) -> dict:
    p = {
        "objective"        : "multi:softprob",
        "eval_metric"      : "mlogloss",
        "num_class"        : num_class,
        "tree_method"      : "hist",
        "max_depth"        : max_depth,
        "eta"              : eta,
        "subsample"        : 0.8,
        "colsample_bytree" : 0.8,
        "min_child_weight" : 5,
        "gamma"            : 0.1,
        "seed"             : RANDOM_STATE,
    }
    if use_gpu:
        p["device"] = "cuda"
    return p

# --------------------------------------------------------------
# Train
# --------------------------------------------------------------
def train_binary(X_train, y_train, X_test, y_test,
                 use_gpu: bool, rounds: int,
                 max_depth: int, eta: float):
    banner("Binary Threat Classifier  (0=BENIGN / 1=ATTACK)")
    params = make_binary_params(use_gpu, max_depth, eta)
    info(f"Device  : {'GPU (CUDA)' if use_gpu else 'CPU'}")
    info(f"Rounds  : {rounds}   max_depth: {max_depth}   eta: {eta}")

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest  = xgb.DMatrix(X_test,  label=y_test)

    watchlist = [(dtrain, "train"), (dtest, "eval")]

    cb = TqdmCallback(total_rounds=rounds, task_name="Binary Classifier")

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        evals=watchlist,
        callbacks=[cb],
        verbose_eval=False,
    )
    return model


def train_multiclass(X_train, y_train, X_test, y_test,
                     num_class: int, use_gpu: bool,
                     rounds: int, max_depth: int, eta: float):
    banner(f"Multiclass Attack Classifier  ({num_class} classes)")
    params = make_multiclass_params(num_class, use_gpu, max_depth, eta)
    info(f"Device  : {'GPU (CUDA)' if use_gpu else 'CPU'}")
    info(f"Rounds  : {rounds}   max_depth: {max_depth}   eta: {eta}")

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest  = xgb.DMatrix(X_test,  label=y_test)

    watchlist = [(dtrain, "train"), (dtest, "eval")]

    cb = TqdmCallback(total_rounds=rounds, task_name="Attack Classifier")

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        evals=watchlist,
        callbacks=[cb],
        verbose_eval=False,
    )
    return model

# --------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------
def evaluate_binary(model, X_test, y_test):
    banner("Binary Model Evaluation")
    dtest  = xgb.DMatrix(X_test)
    probs  = model.predict(dtest)
    y_pred = (probs >= 0.5).astype(int)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    info(f"Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    info(f"Precision : {prec:.4f}")
    info(f"Recall    : {rec:.4f}")
    print()
    print(classification_report(y_test, y_pred,
                                 target_names=["BENIGN", "ATTACK"],
                                 zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    return acc, prec, rec, cm, ["BENIGN", "ATTACK"]


def evaluate_multiclass(model, X_test, y_test, class_names):
    banner(f"Multiclass Model Evaluation  ({len(class_names)} classes)")
    dtest  = xgb.DMatrix(X_test)
    probs  = model.predict(dtest).reshape(-1, len(class_names))
    y_pred = probs.argmax(axis=1)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    info(f"Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    info(f"Precision : {prec:.4f}")
    info(f"Recall    : {rec:.4f}")
    print()
    # Show short report (avoid very wide output for many classes)
    print(classification_report(y_test, y_pred,
                                 target_names=class_names,
                                 zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    return acc, prec, rec, cm

# --------------------------------------------------------------
# Confusion matrix plot
# --------------------------------------------------------------
def save_confusion_matrix(cm: np.ndarray, class_names: list,
                           title: str, path: str):
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n - 1)))
    sns.heatmap(
        cm, annot=(n <= 20), fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    ok(f"Confusion matrix saved -> {path}")

# --------------------------------------------------------------
# Save model
# --------------------------------------------------------------
def save_model(model: xgb.Booster, path: str,
               feature_cols: list, label_encoder=None,
               task: str = "binary"):
    payload = {
        "model"          : model,
        "feature_columns": feature_cols,
        "task"           : task,
    }
    if label_encoder is not None:
        payload["label_encoder"] = label_encoder

    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(path) / 1_048_576
    ok(f"Saved -> {path}  ({size_mb:.2f} MB)")

# --------------------------------------------------------------
# Main
# --------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train XGBoost on Zeek dataset (GPU-accelerated)"
    )
    parser.add_argument("--train",     default=DEFAULT_TRAIN,
                        help="Path to processed_train.csv")
    parser.add_argument("--test",      default=DEFAULT_TEST,
                        help="Path to processed_test.csv (optional)")
    parser.add_argument("--rounds",    type=int,   default=150,
                        help="Number of boosting rounds (default 150)")
    parser.add_argument("--max-depth", type=int,   default=7,
                        help="Max tree depth (default 7)")
    parser.add_argument("--eta",       type=float, default=0.1,
                        help="Learning rate (default 0.1)")
    parser.add_argument("--cpu",       action="store_true",
                        help="Force CPU even if GPU is available")
    parser.add_argument("--binary-only", action="store_true",
                        help="Skip multiclass attack-type model")
    args = parser.parse_args()

    # -- GPU check --------------------------------------------─
    banner("XGBoost GPU Trainer — Zeek Dataset")

    if args.cpu:
        use_gpu = False
        warn("CPU mode forced by --cpu flag.")
    else:
        info("Probing GPU …")
        use_gpu = probe_gpu()
        if use_gpu:
            ok("CUDA GPU detected — training on GPU!")
        else:
            warn("GPU not available — falling back to CPU.")

    # -- Load data --------------------------------------------─
    (
        X_train, X_test,
        y_bin_train, y_bin_test,
        y_atk_train, y_atk_test,
        feature_cols, le_atk
    ) = load_data(args.train, args.test)

    total_t0 = time.time()

    # -- Binary model ------------------------------------------
    # Downsample ATTACK (1) to match BENIGN (0) for binary task
    idx_0 = np.where(y_bin_train == 0)[0]
    idx_1 = np.where(y_bin_train == 1)[0]

    if len(idx_1) > len(idx_0):
        info(f"Downsampling binary ATTACK class ({len(idx_1):,} -> {len(idx_0):,}) for balanced training.")
        sampled_idx_1 = np.random.choice(idx_1, len(idx_0), replace=False)
        bin_train_idx = np.concatenate([idx_0, sampled_idx_1])
        np.random.shuffle(bin_train_idx)
        
        X_train_bin = X_train[bin_train_idx]
        y_bin_train_run = y_bin_train[bin_train_idx]
    else:
        X_train_bin = X_train
        y_bin_train_run = y_bin_train

    # Also balance the test set for a balanced confusion matrix / evaluation
    if y_bin_test is not None:
        idx_0_t = np.where(y_bin_test == 0)[0]
        idx_1_t = np.where(y_bin_test == 1)[0]
        if len(idx_1_t) > len(idx_0_t):
            sampled_idx_1_t = np.random.choice(idx_1_t, len(idx_0_t), replace=False)
            bin_test_idx = np.concatenate([idx_0_t, sampled_idx_1_t])
            X_test_bin = X_test[bin_test_idx]
            y_bin_test_run = y_bin_test[bin_test_idx]
        else:
            X_test_bin = X_test
            y_bin_test_run = y_bin_test
    else:
        X_test_bin = X_test
        y_bin_test_run = None

    bin_model = train_binary(
        X_train_bin, y_bin_train_run, X_test_bin, y_bin_test_run,
        use_gpu=use_gpu, rounds=args.rounds,
        max_depth=args.max_depth, eta=args.eta,
    )
    bin_acc, bin_prec, bin_rec, bin_cm, bin_classes = evaluate_binary(
        bin_model, X_test_bin, y_bin_test_run
    )
    save_confusion_matrix(
        bin_cm, bin_classes,
        title="XGBoost — Binary Threat Classifier",
        path=OUT_CM
    )
    save_model(bin_model, OUT_THREAT, feature_cols, task="binary")

    # -- Multiclass model --------------------------------------
    atk_acc = atk_prec = atk_rec = None

    if not args.binary_only and y_atk_train is not None and le_atk is not None:

        num_cls = len(le_atk.classes_)

        # INFO: GPU MEMORY SAFE SAMPLING
        SAMPLE_SIZE = 3_000_000

        if len(X_train) > SAMPLE_SIZE:
            info(f"Sampling {SAMPLE_SIZE:,} rows for multiclass training "
                f"(from {len(X_train):,}) to avoid GPU OOM")

            idx = np.random.choice(len(X_train), SAMPLE_SIZE, replace=False)

            X_train_mc = X_train[idx]
            y_train_mc = y_atk_train[idx]
        else:
            X_train_mc = X_train
            y_train_mc = y_atk_train

        atk_model = train_multiclass(
            X_train_mc, y_train_mc, X_test, y_atk_test,
            num_class=num_cls, use_gpu=use_gpu,
            rounds=args.rounds, max_depth=args.max_depth, eta=args.eta,
        )

        atk_acc, atk_prec, atk_rec, atk_cm = evaluate_multiclass(
            atk_model, X_test, y_atk_test, list(le_atk.classes_)
        )

        atk_cm_path = OUT_CM.replace(".png", "_multiclass.png")

        save_confusion_matrix(
            atk_cm,
            list(le_atk.classes_),
            title="XGBoost — Attack Type Classifier",
            path=atk_cm_path
        )

        save_model(
            atk_model,
            OUT_ATTACK,
            feature_cols,
            label_encoder=le_atk,
            task="multiclass"
        )

    else:
        if args.binary_only:
            warn("Skipped multiclass model (--binary-only).")
        else:
            warn("No 'attack_type' column found — skipping multiclass model.")

    # -- Final summary ----------------------------------------─
    total_elapsed = time.time() - total_t0
    banner("Training Complete — Summary")
    info(f"Total elapsed time : {total_elapsed:.1f}s  ({total_elapsed/60:.1f} min)")
    info(f"Device used        : {'GPU (CUDA)' if use_gpu else 'CPU'}")
    print()
    print("  ┌----------------------------------------------------─┐")
    print(f"  │  Binary Threat Model                                │")
    print(f"  │    Accuracy  : {bin_acc*100:6.2f}%                            │")
    print(f"  │    Precision : {bin_prec:.4f}                              │")
    print(f"  │    Recall    : {bin_rec:.4f}                              │")
    if atk_acc is not None:
        print(f"  ├----------------------------------------------------─┤")
        print(f"  │  Attack Type Model                                  │")
        print(f"  │    Accuracy  : {atk_acc*100:6.2f}%                            │")
        print(f"  │    Precision : {atk_prec:.4f}                              │")
        print(f"  │    Recall    : {atk_rec:.4f}                              │")
    print("  └----------------------------------------------------─┘")
    print()
    info(f"Binary model    -> {OUT_THREAT}")
    if atk_acc is not None:
        info(f"Attack model    -> {OUT_ATTACK}")
    info(f"Confusion matrix -> {OUT_CM}")
    print()


if __name__ == "__main__":
    main()

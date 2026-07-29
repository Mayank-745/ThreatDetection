"""
ML Detection Agent — Inference Script
======================================
Exposes predict_threat(data) which uses:
  • xgb_threat_model.pkl  → XGBoost binary classifier  (primary)
  • xgb_attack_model.pkl  → XGBoost multiclass attack-type classifier
  • anomaly_model.pkl     → Isolation Forest anomaly detector

Falls back to threat_model.pkl (Random Forest) if XGBoost model is absent.

Usage as a module:
    from inference import predict_threat, predict_single, predict_batch
    result = predict_threat(df_or_dict)

Usage from CLI (smoke-test):
    python inference.py
"""

import os
import pickle
import warnings
from typing import Union, List, Dict, Any, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore")

# ── DL Anomaly pipeline integration (optional — graceful if not trained) ──────
try:
    from dl_anomaly_inference import predict_dl_anomaly as _predict_dl_anomaly
    from dl_anomaly_inference import get_dl_pipeline_info as _get_dl_info
    _DL_AVAILABLE = True
except ImportError:
    _DL_AVAILABLE = False
    _predict_dl_anomaly = None
    _get_dl_info = None

# CIC-IDS2018 feature columns expected by the DL autoencoder
_CIC_FEATURE_COLS = [
    "Dst Port", "Protocol", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
    "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Fwd Pkt Len Max", "Fwd Pkt Len Min",
    "Fwd Pkt Len Mean", "Fwd Pkt Len Std", "Bwd Pkt Len Max", "Bwd Pkt Len Min",
    "Bwd Pkt Len Mean", "Bwd Pkt Len Std", "Flow Byts/s", "Flow Pkts/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Len", "Bwd Header Len", "Fwd Pkts/s", "Bwd Pkts/s",
    "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt",
    "ACK Flag Cnt", "URG Flag Cnt", "CWE Flag Count", "ECE Flag Cnt",
    "Down/Up Ratio", "Pkt Size Avg", "Fwd Seg Size Avg", "Bwd Seg Size Avg",
    "Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg",
    "Bwd Byts/b Avg", "Bwd Pkts/b Avg", "Bwd Blk Rate Avg",
    "Subflow Fwd Pkts", "Subflow Fwd Byts", "Subflow Bwd Pkts", "Subflow Bwd Byts",
    "Init Fwd Win Byts", "Init Bwd Win Byts", "Fwd Act Data Pkts", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]


def _extract_cic_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame containing only the 78 CIC-IDS2018 columns.
    If none of the CIC columns are present (e.g. data comes from a CSV source
    rather than the PCAP extractor), fall back to the original df so the DL
    model can attempt column-alignment itself.
    """
    present = [c for c in _CIC_FEATURE_COLS if c in df.columns]
    if len(present) >= 10:          # enough CIC cols — use them
        cic_df = pd.DataFrame(index=df.index)
        for col in _CIC_FEATURE_COLS:
            cic_df[col] = df[col] if col in df.columns else 0.0
        return cic_df
    # Fallback: return full df and let the DL pipeline handle alignment
    return df

# ─────────────────────────────────────────────────────────
# Paths (resolve relative to this file's directory)
# ─────────────────────────────────────────────────────────
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# XGBoost models (primary)
_XGB_THREAT_PATH  = os.path.join(_BASE_DIR, "MLmodel", "xgb_threat_model.pkl")
_XGB_ATTACK_PATH  = os.path.join(_BASE_DIR, "MLmodel", "xgb_attack_model.pkl")

# Legacy Random Forest threat model (fallback)
_RF_THREAT_PATH   = os.path.join(_BASE_DIR, "threat_model.pkl")

# Anomaly model (shared)
_ANOMALY_PATH     = os.path.join(_BASE_DIR, "anomaly_model.pkl")

# Label candidates to drop before inference
_LABEL_COLS = [
    "Label", "label", "Class", "class",
    "attack_cat", "Attack", "ClassLabel", "attack_type",
]

# ─────────────────────────────────────────────────────────
# Attack-type integer → human-readable name mapping
# Derived from zeek_parser.py encode_categorical() sorting:
#   pandas .astype("category").cat.codes (alphabetical, case-sensitive)
# ─────────────────────────────────────────────────────────
ATTACK_TYPE_MAP: dict = {
    "0": "BENIGN",
    "1": "DDoS",
    "2": "DoS",
    "3": "MITM",
    "4": "XSS",
    "5": "Backdoor",
    "6": "Injection",
    "7": "Password",
    "8": "Ransomware",
    "9": "Scanning",
}

# ─────────────────────────────────────────────────────────
# Module-level cache — loaded once on first call
# ─────────────────────────────────────────────────────────
_xgb_threat_payload:  Optional[dict] = None
_xgb_attack_payload:  Optional[dict] = None
_rf_threat_payload:   Optional[dict] = None
_anomaly_payload:     Optional[dict] = None
_using_xgb: bool = False   # set after first load


# ─────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────
def _load_models():
    """Lazy-load models into module-level cache on first call."""
    global _xgb_threat_payload, _xgb_attack_payload
    global _rf_threat_payload, _anomaly_payload, _using_xgb

    # ── Binary / multiclass threat model ──────────────────
    if _xgb_threat_payload is None and _rf_threat_payload is None:
        if os.path.isfile(_XGB_THREAT_PATH):
            with open(_XGB_THREAT_PATH, "rb") as f:
                _xgb_threat_payload = pickle.load(f)

            # Also load attack-type model if present
            if os.path.isfile(_XGB_ATTACK_PATH):
                with open(_XGB_ATTACK_PATH, "rb") as f:
                    _xgb_attack_payload = pickle.load(f)

            _using_xgb = True

        elif os.path.isfile(_RF_THREAT_PATH):
            with open(_RF_THREAT_PATH, "rb") as f:
                _rf_threat_payload = pickle.load(f)
            _using_xgb = False

        else:
            raise FileNotFoundError(
                "No threat model found. Expected one of:\n"
                f"  {_XGB_THREAT_PATH}\n"
                f"  {_RF_THREAT_PATH}\n"
                "Run train_xgboost_gpu.py (or train_model.py) first."
            )

    # ── Anomaly model ──────────────────────────────────────
    if _anomaly_payload is None:
        if os.path.isfile(_ANOMALY_PATH):
            with open(_ANOMALY_PATH, "rb") as f:
                _anomaly_payload = pickle.load(f)
        # anomaly model is optional — don't raise if missing


def reload_models():
    """Force-reload all models from disk (e.g. after retraining)."""
    global _xgb_threat_payload, _xgb_attack_payload
    global _rf_threat_payload, _anomaly_payload, _using_xgb

    _xgb_threat_payload = None
    _xgb_attack_payload = None
    _rf_threat_payload  = None
    _anomaly_payload    = None
    _using_xgb          = False
    _load_models()
    print(f"[*] Models reloaded — using {'XGBoost' if _using_xgb else 'RandomForest'}.")


def get_model_info() -> Dict[str, Any]:
    """Return metadata about which models are currently loaded."""
    _load_models()
    info: Dict[str, Any] = {"engine": "XGBoost" if _using_xgb else "RandomForest"}

    if _using_xgb and _xgb_threat_payload:
        info["threat_model"] = "xgb_threat_model.pkl"
        info["features"]     = _xgb_threat_payload.get("feature_columns", [])
        info["task"]         = _xgb_threat_payload.get("task", "binary")

        if _xgb_attack_payload:
            le = _xgb_attack_payload.get("label_encoder")
            raw_classes = list(le.classes_) if le else []
            info["attack_model"]   = "xgb_attack_model.pkl"
            info["attack_classes"] = [
                ATTACK_TYPE_MAP.get(str(c), str(c)) for c in raw_classes
            ]
    elif _rf_threat_payload:
        info["threat_model"] = "threat_model.pkl (RandomForest)"
        info["features"]     = _rf_threat_payload.get("feature_columns", [])

    has_anomaly = _anomaly_payload is not None
    info["anomaly_model"] = "anomaly_model.pkl" if has_anomaly else "not loaded"

    # DL anomaly pipeline info
    if _DL_AVAILABLE and _get_dl_info is not None:
        try:
            dl_info = _get_dl_info()
            info["dl_anomaly_model"] = dl_info
        except Exception:
            info["dl_anomaly_model"] = {"available": False}
    else:
        info["dl_anomaly_model"] = {"available": False}

    return info


# ─────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────
def _to_dataframe(data: Union[pd.DataFrame, dict, List[dict]]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, dict):
        return pd.DataFrame([data])
    if isinstance(data, list):
        return pd.DataFrame(data)
    raise TypeError(
        f"predict_threat() expects DataFrame, dict, or list of dicts. Got: {type(data)}"
    )


def _preprocess(df: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
    """
    Align input DataFrame to the trained feature set.
    Drops label columns, fills missing columns with 0, handles NaN/Inf.
    """
    df = df.copy()
    
    # Drop label columns if present
    drop = [c for c in _LABEL_COLS if c in df.columns]
    if drop:
        df = df.drop(columns=drop)

    # Force to numeric
    for col in df.columns:
        if col in feature_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Align to training columns
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0.0

    df = df[feature_columns]
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df.values.astype(np.float32)


# ─────────────────────────────────────────────────────────
# XGBoost inference helpers
# ─────────────────────────────────────────────────────────
def _xgb_binary_predict(X: np.ndarray):
    """Returns (binary_labels: np.ndarray, confidence: np.ndarray)."""
    booster: xgb.Booster = _xgb_threat_payload["model"]
    dm = xgb.DMatrix(X)
    probs = booster.predict(dm)           # shape (n,)  — P(attack)
    labels = (probs >= 0.5).astype(int)
    confidence = np.where(labels == 1, probs, 1 - probs)
    return labels, confidence, probs


def _xgb_attack_predict(X: np.ndarray) -> List[str]:
    """Returns list of human-readable attack-type names for each row."""
    if _xgb_attack_payload is None:
        return ["UNKNOWN"] * len(X)

    booster: xgb.Booster = _xgb_attack_payload["model"]
    le = _xgb_attack_payload.get("label_encoder")
    n_class = len(le.classes_) if le else 2

    dm = xgb.DMatrix(X)
    raw = booster.predict(dm)             # shape (n * n_class,) or (n, n_class)
    probs = raw.reshape(-1, n_class)
    indices = probs.argmax(axis=1)

    if le is not None:
        raw_labels = list(le.inverse_transform(indices))
    else:
        raw_labels = [str(i) for i in indices]

    # Resolve integer codes to human-readable names
    return [ATTACK_TYPE_MAP.get(str(lbl), str(lbl)) for lbl in raw_labels]


# ─────────────────────────────────────────────────────────
# Core public API
# ─────────────────────────────────────────────────────────
def predict_threat(
    data: Union[pd.DataFrame, dict, List[dict]]
) -> List[Dict[str, Any]]:
    """
    Run threat + anomaly detection on one or more network flow records.

    Parameters
    ----------
    data : pd.DataFrame | dict | list of dicts
        Each row represents one network traffic flow.

    Returns
    -------
    list of dict, one per input row:
        threat_label   (str)   : "BENIGN" or attack name
        attack_type    (str)   : fine-grained attack category (XGB multiclass)
        is_attack      (bool)  : True when not BENIGN
        confidence     (float) : model confidence for predicted class
        anomaly_score  (float) : Isolation Forest score (< 0 → anomaly)
        is_anomaly     (bool)  : True if anomaly model flagged it
        model_engine   (str)   : "XGBoost" or "RandomForest"
    """
    _load_models()

    df = _to_dataframe(data)
    n  = len(df)

    results: List[Dict[str, Any]] = []

    # ── XGBoost path ──────────────────────────────────────
    if _using_xgb:
        feat_cols = _xgb_threat_payload["feature_columns"]
        X = _preprocess(df.copy(), feat_cols)

        bin_labels, confidence, attack_probs = _xgb_binary_predict(X)
        attack_types = _xgb_attack_predict(X)

        # Anomaly
        if _anomaly_payload:
            anom_feat = _anomaly_payload.get("feature_columns", feat_cols)
            X_anom = _preprocess(df.copy(), anom_feat)
            anom_raw    = _anomaly_payload["model"].predict(X_anom)
            anom_scores = _anomaly_payload["model"].decision_function(X_anom)
            is_anomaly  = anom_raw == -1
        else:
            anom_scores = np.zeros(n)
            is_anomaly  = np.zeros(n, dtype=bool)

        # ── DL anomaly scoring ────────────────────────────────────────────
        # Pass CIC-IDS2018 feature columns — the DL model was trained on them.
        dl_results = []
        if _DL_AVAILABLE and _predict_dl_anomaly is not None:
            try:
                dl_results = _predict_dl_anomaly(_extract_cic_df(df.copy()))
            except Exception:
                dl_results = []
        _dl_default = {"dl_anomaly_score": 0.0, "is_dl_anomaly": False, "dl_confidence": 0.0, "dl_arch": "unavailable"}

        for i in range(n):
            label = "ATTACK" if bin_labels[i] == 1 else "BENIGN"
            atk   = attack_types[i] if bin_labels[i] == 1 else "BENIGN"
            dl_r  = dl_results[i] if i < len(dl_results) else _dl_default
            results.append({
                "threat_label"    : label,
                "attack_type"     : atk,
                "is_attack"       : bool(bin_labels[i] == 1),
                "confidence"      : float(round(float(confidence[i]), 4)),
                "anomaly_score"   : float(round(float(anom_scores[i]), 4)),
                "is_anomaly"      : bool(is_anomaly[i]),
                "model_engine"    : "XGBoost",
                # DL anomaly fields
                "dl_anomaly_score": dl_r["dl_anomaly_score"],
                "is_dl_anomaly"   : dl_r["is_dl_anomaly"],
                "dl_confidence"   : dl_r["dl_confidence"],
                "dl_arch"         : dl_r["dl_arch"],
            })

    # ── RandomForest fallback path ─────────────────────────
    else:
        threat_model    = _rf_threat_payload["model"]
        le              = _rf_threat_payload["label_encoder"]
        feat_cols       = _rf_threat_payload["feature_columns"]

        X = _preprocess(df.copy(), feat_cols)
        preds  = threat_model.predict(X)
        probas = threat_model.predict_proba(X)
        class_names = list(le.classes_)

        if _anomaly_payload:
            anom_feat = _anomaly_payload.get("feature_columns", feat_cols)
            X_anom = _preprocess(df.copy(), anom_feat)
            anom_raw    = _anomaly_payload["model"].predict(X_anom)
            anom_scores = _anomaly_payload["model"].decision_function(X_anom)
            is_anomaly  = anom_raw == -1
        else:
            anom_scores = np.zeros(n)
            is_anomaly  = np.zeros(n, dtype=bool)

        # ── DL anomaly scoring ────────────────────────────────────────────
        dl_results = []
        if _DL_AVAILABLE and _predict_dl_anomaly is not None:
            try:
                dl_results = _predict_dl_anomaly(_extract_cic_df(df.copy()))
            except Exception:
                dl_results = []
        _dl_default = {"dl_anomaly_score": 0.0, "is_dl_anomaly": False, "dl_confidence": 0.0, "dl_arch": "unavailable"}

        for i in range(n):
            label = le.inverse_transform([preds[i]])[0]
            conf  = float(probas[i][preds[i]])
            dl_r  = dl_results[i] if i < len(dl_results) else _dl_default
            results.append({
                "threat_label"    : label,
                "attack_type"     : label,
                "is_attack"       : label.upper() != "BENIGN",
                "confidence"      : float(round(conf, 4)),
                "anomaly_score"   : float(round(float(anom_scores[i]), 4)),
                "is_anomaly"      : bool(is_anomaly[i]),
                "model_engine"    : "RandomForest",
                # DL anomaly fields
                "dl_anomaly_score": dl_r["dl_anomaly_score"],
                "is_dl_anomaly"   : dl_r["is_dl_anomaly"],
                "dl_confidence"   : dl_r["dl_confidence"],
                "dl_arch"         : dl_r["dl_arch"],
            })

    return results


# ─────────────────────────────────────────────────────────
# Convenience wrappers
# ─────────────────────────────────────────────────────────
def predict_single(record: dict) -> Dict[str, Any]:
    """Single-record shorthand. Returns one result dict."""
    return predict_threat(record)[0]


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run prediction on DataFrame and append result columns:
        threat_label, attack_type, is_attack, confidence,
        anomaly_score, is_anomaly, model_engine
    """
    results = predict_threat(df)
    out = df.copy()
    for key in ("threat_label", "attack_type", "is_attack",
                "confidence", "anomaly_score", "is_anomaly", "model_engine"):
        out[key] = [r[key] for r in results]
    return out


# ─────────────────────────────────────────────────────────
# CLI Smoke Test
# ─────────────────────────────────────────────────────────
def _smoke_test():
    import json

    print("=" * 62)
    print("  AntiG Inference Smoke Test")
    print("=" * 62)

    _load_models()
    info = get_model_info()
    print(f"\n  Engine  : {info['engine']}")
    print(f"  Features: {len(info.get('features', []))}")
    if "attack_classes" in info:
        print(f"  Classes : {info['attack_classes']}")
    print()

    feat_cols = info.get("features", [])
    if not feat_cols:
        print("[!] Cannot determine features — aborting smoke test.")
        return

    rng  = np.random.default_rng(42)
    data = rng.standard_normal((5, len(feat_cols))).astype(np.float32)
    df   = pd.DataFrame(data, columns=feat_cols)

    print("  Running predict_threat() on 5 synthetic rows …\n")
    results = predict_threat(df)

    for i, r in enumerate(results):
        display = {k: v for k, v in r.items()}
        print(f"  Row {i}: {json.dumps(display, indent=4)}")

    print("\n  [✓] Smoke test passed.\n")


if __name__ == "__main__":
    _smoke_test()

"""
services/ml_service.py
-----------------------
XGBoost-based ML inference service for the FastAPI backend.

Wraps inference.py (located at project root) to provide:
  • load_models()       — lazy-load XGB + anomaly models
  • predict(data)       — run threat + attack-type + anomaly inference
  • get_model_info()    — return loaded model metadata

This service is consumed by routers/threat_router.py.
"""

from __future__ import annotations

import sys
import os
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from backend.config import (
    ROOT_DIR,
    XGB_THREAT_MODEL_PATH,
    XGB_ATTACK_MODEL_PATH,
    THREAT_MODEL_PATH,
    ANOMALY_MODEL_PATH,
)
from backend.models.schemas import SeverityLevel, ThreatPrediction

logger = logging.getLogger(__name__)

# ─── Make project root importable so we can import inference.py ───────────────
_ROOT = str(ROOT_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ─── Lazy import guard ────────────────────────────────────────────────────────
_inference = None

def _get_inference():
    global _inference
    if _inference is None:
        import inference as _inf
        _inference = _inf
    return _inference


# ─────────────────────────────────────────────────────────────────────────────
# Severity mapping
# ─────────────────────────────────────────────────────────────────────────────
_ATTACK_SEVERITY: Dict[str, SeverityLevel] = {
    "BENIGN":    SeverityLevel.INFO,
    "dos":       SeverityLevel.HIGH,
    "ddos":      SeverityLevel.CRITICAL,
    "portscan":  SeverityLevel.MEDIUM,
    "bruteforce":SeverityLevel.HIGH,
    "webattack": SeverityLevel.HIGH,
    "infiltration": SeverityLevel.CRITICAL,
    "bot":       SeverityLevel.HIGH,
    "attack":    SeverityLevel.HIGH,
}

def _map_severity(threat_label: str, is_anomaly: bool, confidence: float) -> SeverityLevel:
    key = threat_label.lower().replace("-", "").replace("_", "").replace(" ", "")
    if key == "benign" and not is_anomaly:
        return SeverityLevel.INFO
    if key == "benign" and is_anomaly:
        return SeverityLevel.MEDIUM

    for k, sev in _ATTACK_SEVERITY.items():
        if k in key:
            return sev

    # Unknown attack type — severity by confidence
    if confidence >= 0.90:
        return SeverityLevel.HIGH
    if confidence >= 0.70:
        return SeverityLevel.MEDIUM
    return SeverityLevel.LOW


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def load_models() -> None:
    """Pre-warm model cache (call at application startup)."""
    inf = _get_inference()
    inf._load_models()
    info = inf.get_model_info()
    logger.info(
        f"ML models loaded — engine={info['engine']}, "
        f"features={len(info.get('features', []))}"
    )


def get_model_info() -> Dict[str, Any]:
    """Return metadata about loaded models."""
    inf = _get_inference()
    return inf.get_model_info()


def predict(
    data: Union[pd.DataFrame, dict, List[dict]],
    n_samples: Optional[int] = None,
) -> List[ThreatPrediction]:
    """
    Run XGBoost threat + anomaly detection.

    Parameters
    ----------
    data      : DataFrame | dict | list[dict]
    n_samples : If set and data is a DataFrame, only first N rows are used.

    Returns
    -------
    List of ThreatPrediction Pydantic models, one per input row.
    """
    inf = _get_inference()

    if isinstance(data, pd.DataFrame) and n_samples:
        data = data.head(n_samples)

    raw_results: List[Dict[str, Any]] = inf.predict_threat(data)

    predictions: List[ThreatPrediction] = []
    for r in raw_results:
        threat_label = r.get("threat_label", "UNKNOWN")
        attack_type  = r.get("attack_type",  threat_label)
        confidence   = r.get("confidence",   0.0)
        is_anomaly   = r.get("is_anomaly",   False)
        anomaly_score= r.get("anomaly_score",0.0)
        engine       = r.get("model_engine", "Unknown")

        # Use multiclass attack type as label when it's more specific
        display_label = (
            attack_type
            if (attack_type not in ("UNKNOWN", "BENIGN", "ATTACK") and attack_type != threat_label)
            else threat_label
        )

        severity = _map_severity(display_label, is_anomaly, confidence)

        predictions.append(
            ThreatPrediction(
                threat_label  = display_label,
                confidence    = confidence,
                is_anomaly    = is_anomaly,
                anomaly_score = anomaly_score,
                severity      = severity,
                model_used    = engine,
                note          = None,
                # DL anomaly fields (None when DL pipeline not trained yet)
                dl_anomaly_score = r.get("dl_anomaly_score"),
                is_dl_anomaly    = r.get("is_dl_anomaly"),
                dl_confidence    = r.get("dl_confidence"),
                dl_arch          = r.get("dl_arch"),
            )
        )

    return predictions


def predict_dataframe_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run prediction on a full DataFrame and return aggregate statistics.
    Used for batch / bulk analysis responses.
    """
    predictions = predict(df)

    total      = len(predictions)
    attacks    = []
    anomalies  = 0
    dl_anoms   = 0
    
    # Strictly count from predictions list to avoid summary drift
    # FAIL-SAFE COUNTING (v2.1)
    for p in predictions:
        if str(p.threat_label).upper() != "BENIGN":
            attacks.append(p)
        
        # Explicit boolean check for DL anomalies
        if p.is_dl_anomaly is True:
            dl_anoms += 1
        elif hasattr(p.is_dl_anomaly, "any") and p.is_dl_anomaly: # handle numpy scalar
            dl_anoms += 1
            
        if bool(p.is_anomaly):
            anomalies += 1

    from collections import Counter
    label_dist = Counter(p.threat_label for p in predictions)
    severity_dist = Counter(p.severity.value for p in predictions)

    avg_conf  = float(np.mean([p.confidence  for p in predictions])) if predictions else 0.0
    avg_anom  = float(np.mean([p.anomaly_score for p in predictions])) if predictions else 0.0
    
    dl_scores = [p.dl_anomaly_score for p in predictions if p.dl_anomaly_score is not None]
    avg_dl_anom = float(np.mean(dl_scores)) if dl_scores else 0.0

    if dl_scores:
        logger.info(
            f"!!! [DL_SCORES_STATS] Min: {np.min(dl_scores):.6f} | Max: {np.max(dl_scores):.6f} | "
            f"Mean: {np.mean(dl_scores):.6f} | Threshold: 1.0"
        )

    logger.info(f"!!! [ML_SERVICE_v2.1] Summary computed: total={total}, attacks={len(attacks)}, dl_anom={dl_anoms}")

    return {
        "total_records"        : total,
        "attack_count"         : len(attacks),
        "anomaly_count"        : anomalies,
        "dl_anomaly_count"     : int(dl_anoms),
        "benign_count"         : total - len(attacks),
        "threat_distribution"  : dict(label_dist),
        "severity_distribution": dict(severity_dist),
        "avg_confidence"       : round(avg_conf, 4),
        "avg_anomaly_score"    : round(avg_anom, 4),
        "avg_dl_anomaly_score" : round(avg_dl_anom, 6),
        "model_engine"         : predictions[0].model_used if predictions else "XGBoost",
    }

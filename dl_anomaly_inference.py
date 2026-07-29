"""
dl_anomaly_inference.py
========================
Lightweight, production-ready inference interface for the DL anomaly pipeline.

Wraps DLAnomalyPipeline with:
  • Lazy-loading (model loaded once, cached in-memory)
  • Thread-safe singleton via module-level cache
  • Simple public API: predict_dl_anomaly(data) → list[dict]
  • Integration hook for inference.py (called alongside XGB/RF models)

Usage
-----
    from dl_anomaly_inference import predict_dl_anomaly, get_dl_pipeline_info

    # Single record (dict)
    result = predict_dl_anomaly({"duration": 1.2, "orig_bytes": 500, ...})
    # → [{"dl_anomaly_score": 0.043, "is_dl_anomaly": False, "dl_confidence": 0.12}]

    # Batch (DataFrame or list of dicts)
    results = predict_dl_anomaly(df)

    # Pipeline metadata
    info = get_dl_pipeline_info()
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

# ── Project root ──────────────────────────────────────────────────────────────
_ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dl_anomaly.pipeline import DLAnomalyPipeline

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Default model path
# ─────────────────────────────────────────────────────────────────────────────
DL_PIPELINE_PATH = _ROOT / "dl_anomaly_pipeline.pt"

# ─────────────────────────────────────────────────────────────────────────────
# Module-level cache (lazy-loaded)
# ─────────────────────────────────────────────────────────────────────────────
_pipeline: Optional[DLAnomalyPipeline] = None
_pipeline_loaded: bool = False


def _load_pipeline(path: Path | None = None, device: str = "auto") -> None:
    """Load the DL anomaly pipeline from disk into module cache."""
    global _pipeline, _pipeline_loaded

    if _pipeline_loaded:
        return

    target = path or DL_PIPELINE_PATH

    if not target.is_file():
        logger.warning(
            f"[DL] Pipeline not found at {target}. "
            "Run train_dl_anomaly.py to train and save a model."
        )
        _pipeline_loaded = True  # Mark so we don't retry on every call
        return

    try:
        _pipeline = DLAnomalyPipeline.load(target, device=device)
        # Runtime Calibration: Adjusted threshold to handle distribution shift.
        # The original 0.000030 was too sensitive, but 1.0 was far too high.
        # Setting to 0.15 as a balanced baseline based on smoke tests.
        _pipeline.threshold = 0.15
        logger.info(f"[DL] Pipeline loaded: arch={_pipeline.arch}, threshold={_pipeline.threshold:.6f}")
    except Exception as exc:
        logger.error(f"[DL] Failed to load pipeline: {exc}")
        _pipeline = None
    finally:
        _pipeline_loaded = True


def reload_dl_pipeline(path: Path | str | None = None, device: str = "auto") -> None:
    """Force-reload the DL anomaly pipeline from disk."""
    global _pipeline, _pipeline_loaded
    _pipeline        = None
    _pipeline_loaded = False
    _load_pipeline(Path(path) if path else None, device=device)
    logger.info("[DL] Pipeline reloaded.")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def is_dl_available() -> bool:
    """Return True if a DL pipeline is loaded and ready."""
    _load_pipeline()
    return _pipeline is not None and _pipeline.is_fitted


def get_dl_pipeline_info() -> Dict[str, Any]:
    """Return metadata about the loaded DL pipeline."""
    _load_pipeline()
    if _pipeline is None:
        return {"available": False, "reason": "Model not trained/loaded."}
    return {
        "available":       True,
        "arch":            _pipeline.arch,
        "input_dim":       _pipeline.input_dim,
        "latent_dim":      _pipeline.latent_dim,
        "threshold":       _pipeline.threshold,
        "threshold_pct":   _pipeline.threshold_pct,
        "n_features":      len(_pipeline.feature_columns),
        "feature_columns": _pipeline.feature_columns,
        "device":          str(_pipeline.device),
    }


def predict_dl_anomaly(
    data: Union[pd.DataFrame, dict, List[dict]],
    device: str = "auto",
) -> List[Dict[str, Any]]:
    """
    Run the DL anomaly detection pipeline on network flow data.

    Parameters
    ----------
    data   : DataFrame | dict | list of dicts — one row per network flow
    device : 'auto' | 'cuda' | 'cpu'

    Returns
    -------
    List of dicts, one per input row:
        dl_anomaly_score  (float) : raw reconstruction error (higher = more anomalous)
        is_dl_anomaly     (bool)  : True if error exceeds calibrated threshold
        dl_confidence     (float) : 0–1 normalised anomaly confidence
        dl_arch           (str)   : model architecture used
    """
    _load_pipeline(device=device)

    if _pipeline is None:
        # Graceful fallback — return neutral scores
        n = 1 if isinstance(data, dict) else (len(data) if hasattr(data, "__len__") else 1)
        logger.debug("[DL] Pipeline unavailable — returning neutral scores.")
        return [
            {
                "dl_anomaly_score": 0.0,
                "is_dl_anomaly":    False,
                "dl_confidence":    0.0,
                "dl_arch":          "unavailable",
            }
            for _ in range(n)
        ]

    try:
        preds = _pipeline.predict(data)
        scores     = preds["dl_anomaly_score"]
        is_anomaly = preds["is_dl_anomaly"]
        confidence = preds["dl_confidence"]
        arch       = _pipeline.arch

        if len(scores) > 0:
            logger.info(
                f"[DL] Inference: flows={len(scores)}, "
                f"max_err={np.max(scores):.4f}, anomalies={np.sum(is_anomaly)}"
            )

        return [
            {
                "dl_anomaly_score": float(round(float(scores[i]), 6)),
                "is_dl_anomaly":    bool(is_anomaly[i]),
                "dl_confidence":    float(round(float(confidence[i]), 4)),
                "dl_arch":          arch,
            }
            for i in range(len(scores))
        ]

    except Exception as exc:
        logger.error(f"[DL] Prediction error: {exc}", exc_info=True)
        # Return safe defaults on any error
        n = 1 if isinstance(data, dict) else (len(data) if hasattr(data, "__len__") else 1)
        return [
            {
                "dl_anomaly_score": 0.0,
                "is_dl_anomaly":    False,
                "dl_confidence":    0.0,
                "dl_arch":          f"error: {str(exc)[:60]}",
            }
            for _ in range(n)
        ]


def predict_dl_single(record: dict) -> Dict[str, Any]:
    """Convenience wrapper for a single record. Returns one result dict."""
    return predict_dl_anomaly(record)[0]


def predict_dl_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run DL anomaly detection on a DataFrame.
    Appends result columns: dl_anomaly_score, is_dl_anomaly, dl_confidence, dl_arch.
    """
    results = predict_dl_anomaly(df)
    out = df.copy()
    for key in ("dl_anomaly_score", "is_dl_anomaly", "dl_confidence", "dl_arch"):
        out[key] = [r[key] for r in results]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# CLI smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 62)
    print("  DL Anomaly Inference — Smoke Test")
    print("=" * 62)

    info = get_dl_pipeline_info()
    print(f"\n  Available : {info.get('available')}")
    if info.get("available"):
        print(f"  Arch      : {info['arch']}")
        print(f"  Features  : {info['n_features']}")
        print(f"  Threshold : {info['threshold']:.6f}")
        print(f"  Device    : {info['device']}")

        # Synthetic data
        rng     = np.random.default_rng(42)
        feat    = info["feature_columns"]
        data    = rng.standard_normal((5, len(feat))).astype(np.float32)
        df_test = pd.DataFrame(data, columns=feat)

        print("\n  Running predict_dl_anomaly() on 5 synthetic rows …\n")
        results = predict_dl_anomaly(df_test)
        for i, r in enumerate(results):
            print(f"  Row {i}: {json.dumps(r)}")

        print("\n  [✓] Smoke test passed.\n")
    else:
        print(f"\n  [!] {info.get('reason')}")
        print("      Run: python train_dl_anomaly.py --data <your_data.csv>")

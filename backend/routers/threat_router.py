"""
routers/threat_router.py
-------------------------
FastAPI router for ML-based threat detection endpoints.

Endpoints:
  POST /threat/analyze         — predict on JSON network flow records
  POST /threat/analyze/upload  — predict on uploaded CSV file
  GET  /threat/alerts          — retrieve stored alerts
  GET  /threat/alerts/{id}     — retrieve a single alert
  DELETE /threat/alerts        — clear all alerts
  GET  /threat/model/info      — loaded model metadata
"""

from __future__ import annotations

import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse

from backend.models.schemas import (
    Alert,
    AlertsResponse,
    NetworkFlowRecord,
    SeverityLevel,
    ThreatAnalyzeRequest,
    ThreatAnalyzeResponse,
    ThreatPrediction,
)
from backend.services.alert_store import alert_store
from backend.services.ml_service import get_model_info, predict, predict_dataframe_summary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/threat", tags=["Threat Detection"])

UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# POST /threat/analyze   — JSON body
# ─────────────────────────────────────────────────────────────────────────────
@router.post(
    "/analyze",
    response_model=ThreatAnalyzeResponse,
    summary="Analyze network flow records",
    description=(
        "Submit one or more network flow feature records as JSON. "
        "Returns XGBoost binary threat classification, fine-grained attack type, "
        "Isolation Forest anomaly score, and aggregate statistics."
    ),
)
async def analyze_flows(request: ThreatAnalyzeRequest):
    try:
        records_dicts = [r.model_dump() for r in request.records]
        df = pd.DataFrame(records_dicts)

        predictions: List[ThreatPrediction] = predict(df)
        summary = predict_dataframe_summary(df)

        # ── Store alerts for non-benign detections ────────────────────────────
        report_id = str(uuid.uuid4())
        for pred in predictions:
            if pred.threat_label.upper() != "BENIGN" or pred.is_anomaly or pred.is_dl_anomaly:
                alert = Alert(
                    alert_id              = str(uuid.uuid4()),
                    report_id             = report_id,
                    detected_at           = datetime.now(timezone.utc),
                    log_source            = "json_upload",
                    threat_label          = pred.threat_label,
                    severity              = pred.severity,
                    confidence            = pred.confidence,
                    is_anomaly            = pred.is_anomaly,
                    is_dl_anomaly         = pred.is_dl_anomaly or False,
                    suspicious_event_count= 0,
                )
                alert_store.add_alert(alert)

        return ThreatAnalyzeResponse(
            total_records        = summary["total_records"],
            attack_count         = summary["attack_count"],
            anomaly_count        = summary["anomaly_count"],
            benign_count         = summary["benign_count"],
            threat_distribution  = summary["threat_distribution"],
            severity_distribution= summary["severity_distribution"],
            avg_confidence       = summary["avg_confidence"],
            avg_anomaly_score    = summary["avg_anomaly_score"],
            model_engine         = summary["model_engine"],
            predictions          = predictions,
        )

    except Exception as exc:
        logger.exception("Error in /threat/analyze")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


# ─────────────────────────────────────────────────────────────────────────────
# POST /threat/analyze/upload   — CSV file upload
# ─────────────────────────────────────────────────────────────────────────────
@router.post(
    "/analyze/upload",
    response_model=ThreatAnalyzeResponse,
    summary="Analyze a CSV file of network flows",
    description=(
        "Upload a CSV file where each row is a network flow. "
        "Column names must match the Zeek-processed feature set. "
        "Returns aggregate XGBoost + anomaly detection results."
    ),
)
async def analyze_csv_upload(
    file: UploadFile = File(...),
    max_rows: int = Query(10_000, description="Maximum rows to analyze (default 10 000)")
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only CSV files are supported.",
        )

    saved_path = UPLOAD_DIR / file.filename
    try:
        content = await file.read()
        saved_path.write_bytes(content)

        df = pd.read_csv(saved_path, nrows=max_rows, low_memory=False)

        if df.empty:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Uploaded CSV is empty.",
            )

        predictions: List[ThreatPrediction] = predict(df)
        summary = predict_dataframe_summary(df)

        # ── Store alerts ──────────────────────────────────────────────────────
        report_id = str(uuid.uuid4())
        for pred in predictions:
            if pred.threat_label.upper() != "BENIGN" or pred.is_anomaly or pred.is_dl_anomaly:
                alert = Alert(
                    alert_id              = str(uuid.uuid4()),
                    report_id             = report_id,
                    detected_at           = datetime.now(timezone.utc),
                    log_source            = file.filename,
                    threat_label          = pred.threat_label,
                    severity              = pred.severity,
                    confidence            = pred.confidence,
                    is_anomaly            = pred.is_anomaly,
                    is_dl_anomaly         = pred.is_dl_anomaly or False,
                    suspicious_event_count= 0,
                )
                alert_store.add_alert(alert)

        return ThreatAnalyzeResponse(
            total_records        = summary["total_records"],
            attack_count         = summary["attack_count"],
            anomaly_count        = summary["anomaly_count"],
            dl_anomaly_count     = summary.get("dl_anomaly_count", 0),
            benign_count         = summary["benign_count"],
            threat_distribution  = summary["threat_distribution"],
            severity_distribution= summary["severity_distribution"],
            avg_confidence       = summary["avg_confidence"],
            avg_anomaly_score    = summary["avg_anomaly_score"],
            avg_dl_anomaly_score = summary.get("avg_dl_anomaly_score", 0.0),
            model_engine         = summary["model_engine"],
            predictions          = predictions,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error in /threat/analyze/upload")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    finally:
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# GET /threat/alerts
# ─────────────────────────────────────────────────────────────────────────────
@router.get(
    "/alerts",
    response_model=AlertsResponse,
    summary="Retrieve stored threat alerts",
)
async def get_alerts(
    severity: Optional[SeverityLevel] = Query(
        None, description="Filter by severity (INFO/LOW/MEDIUM/HIGH/CRITICAL)"
    ),
    limit: int = Query(100, ge=1, le=1000, description="Max alerts to return"),
):
    alerts = alert_store.get_alerts(severity=severity, limit=limit)
    return AlertsResponse(total=len(alerts), alerts=alerts)


# ─────────────────────────────────────────────────────────────────────────────
# GET /threat/alerts/{alert_id}
# ─────────────────────────────────────────────────────────────────────────────
@router.get(
    "/alerts/{alert_id}",
    response_model=Alert,
    summary="Retrieve a single alert by ID",
)
async def get_alert(alert_id: str):
    all_alerts = alert_store.get_alerts(limit=10_000)
    match = next((a for a in all_alerts if a.alert_id == alert_id), None)
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert '{alert_id}' not found.",
        )
    return match


# ─────────────────────────────────────────────────────────────────────────────
# DELETE /threat/alerts
# ─────────────────────────────────────────────────────────────────────────────
@router.delete(
    "/alerts",
    summary="Clear all stored alerts",
)
async def clear_alerts():
    alert_store.clear_alerts()
    return JSONResponse(content={"message": "All alerts cleared."})


# ─────────────────────────────────────────────────────────────────────────────
# GET /threat/model/info
# ─────────────────────────────────────────────────────────────────────────────
@router.get(
    "/model/info",
    summary="Model metadata",
    description="Returns which models are loaded, feature count, and attack class names.",
)
async def model_info():
    try:
        return get_model_info()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not loaded: {exc}",
        )

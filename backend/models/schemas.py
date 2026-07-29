"""
models/schemas.py
-----------------
Pydantic schemas for all API request/response models.
These ensure type-safe, validated JSON responses throughout the app.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


# ─── Enums ───────────────────────────────────────────────────────────────────


class SeverityLevel(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ThreatLabel(str, Enum):
    BENIGN = "BENIGN"
    DOS = "DoS"
    DDOS = "DDoS"
    PORT_SCAN = "PortScan"
    BRUTE_FORCE = "BruteForce"
    WEB_ATTACK = "WebAttack"
    INFILTRATION = "Infiltration"
    BOT = "Bot"
    UNKNOWN = "UNKNOWN"


# ─── Threat Prediction ───────────────────────────────────────────────────────


class ThreatPrediction(BaseModel):
    """ML model output for threat classification and anomaly detection."""

    threat_label: str = Field(..., description="Predicted threat category")
    attack_type: Optional[str] = Field(
        None,
        description="Fine-grained attack type from multiclass XGBoost model"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Prediction confidence score (0–1)"
    )
    is_anomaly: bool = Field(..., description="True if isolation forest flagged an anomaly")
    anomaly_score: float = Field(
        ..., description="Raw anomaly score (more negative = more anomalous)"
    )
    severity: SeverityLevel = Field(..., description="Derived severity level")
    model_used: str = Field(..., description="Name / engine of the ML model used")
    note: Optional[str] = Field(None, description="Any warnings or fallback notices")
    # ─ Deep Learning anomaly fields (populated when dl_anomaly_pipeline.pt is trained) ─
    dl_anomaly_score: Optional[float] = Field(
        None, description="DL reconstruction error (higher = more anomalous)"
    )
    is_dl_anomaly: Optional[bool] = Field(
        None, description="True if DL autoencoder flagged this flow as anomalous"
    )
    dl_confidence: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="0–1 normalised DL anomaly confidence"
    )
    dl_arch: Optional[str] = Field(
        None, description="DL model architecture used (autoencoder / vae / lstm_autoencoder)"
    )


# ─── Forensic Results ────────────────────────────────────────────────────────


class SuspiciousEvent(BaseModel):
    """A single suspicious event detected during log analysis."""

    line_number: int = Field(..., description="Line number in the log file")
    timestamp: Optional[str] = Field(None, description="Parsed timestamp from the log line")
    raw_line: str = Field(..., description="Raw log line content")
    matched_keyword: str = Field(..., description="Keyword that triggered the flag")
    severity: SeverityLevel = Field(..., description="Event severity")


class TimelineEntry(BaseModel):
    """A single entry in the reconstructed attack timeline."""

    sequence: int = Field(..., description="Chronological order index")
    timestamp: Optional[str] = Field(None, description="Event timestamp")
    event_type: str = Field(..., description="Type of event (login, access, error, etc.)")
    description: str = Field(..., description="Human-readable event description")
    source_line: int = Field(..., description="Line number in original log")


class ForensicResult(BaseModel):
    """Complete forensic analysis output for a log file."""

    file_name: str = Field(..., description="Original uploaded file name")
    file_hash_sha256: str = Field(..., description="SHA256 hash for evidence integrity")
    file_size_bytes: int = Field(..., description="File size in bytes")
    total_lines: int = Field(..., description="Total lines parsed in the log")
    suspicious_events: List[SuspiciousEvent] = Field(
        default_factory=list, description="All detected suspicious events"
    )
    suspicious_event_count: int = Field(..., description="Total count of suspicious events")
    timeline: List[TimelineEntry] = Field(
        default_factory=list, description="Reconstructed chronological event timeline"
    )
    chain_of_custody: Dict[str, Any] = Field(
        default_factory=dict, description="Metadata ensuring forensic integrity"
    )
    ml_summary: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Aggregate ML inference summary: attack count, anomaly count, "
            "threat distribution, model engine used."
        )
    )
    mitre_techniques: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="MITRE ATT&CK techniques mapped to detected suspicious events"
    )


# ─── Threat-only Analyze Request ────────────────────────────────────────────────────────────


class NetworkFlowRecord(BaseModel):
    """A single network flow feature record for ML prediction."""
    duration:         Optional[float] = 0.0
    proto:            Optional[float] = 0.0
    service:          Optional[float] = 0.0
    orig_bytes:       Optional[float] = 0.0
    resp_bytes:       Optional[float] = 0.0
    conn_state:       Optional[float] = 0.0
    orig_pkts:        Optional[float] = 0.0
    resp_pkts:        Optional[float] = 0.0
    history:          Optional[float] = 0.0
    query_len:        Optional[float] = 0.0
    qtype_name:       Optional[float] = 0.0
    rcode_name:       Optional[float] = 0.0
    method:           Optional[float] = 0.0
    status_code:      Optional[float] = 0.0
    request_body_len: Optional[float] = 0.0
    response_body_len:Optional[float] = 0.0
    version:          Optional[float] = 0.0
    cipher:           Optional[float] = 0.0
    resumed:          Optional[float] = 0.0

    class Config:
        extra = "allow"   # forward-compatible with richer feature sets


class ThreatAnalyzeRequest(BaseModel):
    """Request body for POST /threat/analyze."""
    records: List[NetworkFlowRecord] = Field(
        ..., min_length=1, description="One or more network flow records"
    )


class ThreatAnalyzeResponse(BaseModel):
    """Response for POST /threat/analyze."""
    total_records: int
    attack_count:  int
    anomaly_count: int
    dl_anomaly_count: int = 0
    benign_count:  int
    threat_distribution:   Dict[str, int]
    severity_distribution: Dict[str, int]
    avg_confidence:        float
    avg_anomaly_score:     float
    avg_dl_anomaly_score:  float = 0.0
    model_engine:          str
    predictions:           List[ThreatPrediction]


# ─── Analyze Response ────────────────────────────────────────────────────────


class AnalyzeResponse(BaseModel):
    """Combined response from POST /analyze."""

    report_id: str = Field(..., description="Unique ID for retrieving the full report")
    analyzed_at: datetime = Field(..., description="UTC timestamp of analysis")
    threat_prediction: ThreatPrediction = Field(..., description="ML threat classification result")
    forensic_results: ForensicResult = Field(..., description="Forensic analysis output")
    summary: str = Field(..., description="Human-readable one-line summary")


# ─── Alert ───────────────────────────────────────────────────────────────────


class Alert(BaseModel):
    """A detected threat alert stored after analysis."""

    alert_id: str = Field(..., description="Unique alert identifier")
    report_id: str = Field(..., description="Associated forensic report ID")
    detected_at: datetime = Field(..., description="UTC timestamp of detection")
    log_source: str = Field(..., description="Name of the analyzed log file")
    threat_label: str = Field(..., description="Detected threat category")
    severity: SeverityLevel = Field(..., description="Alert severity level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence score")
    is_anomaly: bool = Field(..., description="Whether anomaly detection flagged this")
    is_dl_anomaly: bool = Field(default=False, description="Whether DL anomaly pipeline flagged this")
    suspicious_event_count: int = Field(..., description="Number of suspicious log events")


class AlertsResponse(BaseModel):
    """Response for GET /alerts."""

    total: int = Field(..., description="Total number of alerts returned")
    alerts: List[Alert] = Field(..., description="List of detected threat alerts")


# ─── Report Response ──────────────────────────────────────────────────────────


class ReportResponse(BaseModel):
    """Full forensic report returned by GET /report/{id}."""

    report_id: str = Field(..., description="Unique report identifier")
    created_at: datetime = Field(..., description="Report creation timestamp")
    threat_prediction: ThreatPrediction = Field(..., description="ML prediction details")
    forensic_results: ForensicResult = Field(..., description="Full forensic analysis")
    summary: str = Field(..., description="Human-readable summary")


# ─── Error Response ───────────────────────────────────────────────────────────


class ErrorResponse(BaseModel):
    """Standard error response envelope."""

    error: str = Field(..., description="Error type/title")
    detail: str = Field(..., description="Detailed error message")
    status_code: int = Field(..., description="HTTP status code")

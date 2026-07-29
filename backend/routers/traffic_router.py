"""
backend/routers/traffic_router.py
---------------------------------
Router for Option 2: Raw Network Traffic (PCAP) Analysis.
Orchestrates Zeek + CICFlowMeter extraction and unified inference.
"""

import os
import uuid
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any

from fastapi import APIRouter, File, UploadFile, HTTPException, status
from pydantic import BaseModel

from data_pipeline.unified_pipeline import UnifiedPipeline
from backend.services.ml_service import predict
from backend.services.alert_store import alert_store
from backend.models.schemas import Alert, SeverityLevel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/traffic", tags=["Raw Traffic Analysis"])

UPLOAD_DIR = Path("temp_uploads/pcaps")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

class UnifiedVerdictResponse(BaseModel):
    flow_id: str
    timestamp: str
    xgboost: Dict[str, Any]
    autoencoder: Dict[str, Any]
    final_verdict: str
    severity: str

@router.post(
    "/analyze-pcap",
    response_model=List[UnifiedVerdictResponse],
    summary="Process raw PCAP via Option 2 Pipeline",
    description="Upload a PCAP file to extract TON-IoT + CIC features and get a unified model verdict."
)
async def analyze_pcap(file: UploadFile = File(...)):
    if not file.filename.endswith((".pcap", ".pcapng")):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only .pcap and .pcapng files are supported."
        )

    pcap_path = UPLOAD_DIR / f"{uuid.uuid4()}_{file.filename}"
    
    try:
        # 1. Save uploaded PCAP
        content = await file.read()
        pcap_path.write_bytes(content)
        
        # 2. Trigger Extraction Pipeline
        logger.info(f"[*] Processing PCAP: {file.filename}")
        
        from data_pipeline.scapy_extractor import extract_zeek_features_from_pcap
        merged_df = extract_zeek_features_from_pcap(pcap_path)
        
        if merged_df.empty:
            logger.warning(f"No flows extracted from {file.filename}")
            return []

        # 3. Run Inference — pass full dataframe so DL model can align all features
        predictions = predict(merged_df)
        
        # 4. Format to response
        verdicts = []
        report_id = str(uuid.uuid4())
        
        for i, pred in enumerate(predictions):
            row = merged_df.iloc[i]
            flow_id = f"{row['id.orig_h']}:{row['id.orig_p']}-{row['id.resp_h']}:{row['id.resp_p']}"
            
            is_attack = pred.threat_label.upper() != "BENIGN" or bool(pred.is_dl_anomaly)
            
            verdict = UnifiedVerdictResponse(
                flow_id=flow_id,
                timestamp=datetime.now().isoformat(),
                xgboost={
                    "threat_label": pred.threat_label,
                    "confidence":   round(pred.confidence, 4),
                    "attack_type":  pred.threat_label
                },
                autoencoder={
                    "is_dl_anomaly":    bool(pred.is_dl_anomaly),
                    "dl_anomaly_score": round(float(pred.dl_anomaly_score or 0.0), 6),
                    "dl_arch":          pred.dl_arch or "vae"
                },
                final_verdict= "ATTACK" if is_attack else "BENIGN",
                severity= pred.severity.value
            )
            verdicts.append(verdict)


            # ── Store alerts for detections ────────────────────────────
            if is_attack:
                alert = Alert(
                    alert_id              = str(uuid.uuid4()),
                    report_id             = report_id,
                    detected_at           = datetime.now(timezone.utc),
                    log_source            = flow_id,
                    threat_label          = pred.threat_label,
                    severity              = pred.severity,
                    confidence            = pred.confidence,
                    is_anomaly            = pred.is_anomaly,
                    is_dl_anomaly         = bool(pred.is_dl_anomaly),
                    suspicious_event_count= 0,
                )
                alert_store.add_alert(alert)

        return verdicts

    except Exception as exc:
        logger.exception("PCAP Analysis Failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )
    finally:
        if pcap_path.exists():
            pcap_path.unlink()

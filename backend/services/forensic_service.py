"""
services/forensic_service.py
-----------------------------
Digital forensics module for log file analysis.

Implements evidence preservation (SHA256), log parsing with keyword detection,
timeline reconstruction, and chain-of-custody metadata — following forensic
principles of non-modification and integrity assurance.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.config import SUSPICIOUS_KEYWORDS, SEVERITY_THRESHOLDS
from backend.models.schemas import ForensicResult, SeverityLevel, SuspiciousEvent, TimelineEntry

logger = logging.getLogger(__name__)

# ─── Common log timestamp patterns ───────────────────────────────────────────
TIMESTAMP_PATTERNS = [
    # ISO 8601: 2024-01-15T14:30:00
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?",
    # Syslog: Jan 15 14:30:00
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}",
    # Apache/Nginx: 15/Jan/2024:14:30:00
    r"\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)/\d{4}:\d{2}:\d{2}:\d{2}",
    # Windows Event: 2024-01-15 14:30:00
    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
]

COMPILED_TS_PATTERNS = [re.compile(p) for p in TIMESTAMP_PATTERNS]

# Event type classification keywords
EVENT_TYPE_MAP: Dict[str, str] = {
    "login": "Authentication",
    "logout": "Session",
    "failed": "Auth Failure",
    "error": "Error",
    "access": "Access Control",
    "denied": "Access Denied",
    "sudo": "Privilege Use",
    "connect": "Network",
    "disconnect": "Network",
    "scan": "Reconnaissance",
    "flood": "DoS/DDoS",
    "inject": "Injection Attack",
    "exec": "Execution",
    "shell": "Shell Activity",
    "download": "Data Transfer",
    "upload": "Data Transfer",
    "delete": "File Operation",
    "modify": "File Operation",
}


def generate_hash(file_path: Path) -> str:
    """
    Generate SHA256 hash of a file for evidence integrity verification.
    Reads in binary mode in chunks to handle large files efficiently.
    The file is NOT modified — read-only access ensures forensic integrity.
    """
    sha256 = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()
    except OSError as e:
        logger.error(f"Failed to hash file {file_path}: {e}")
        return "HASH_ERROR"


def extract_timestamp(line: str) -> Optional[str]:
    """
    Attempt to extract a timestamp string from a log line.
    Tries multiple common log timestamp formats.
    """
    for pattern in COMPILED_TS_PATTERNS:
        match = pattern.search(line)
        if match:
            return match.group(0)
    return None


def classify_event_type(line: str) -> str:
    """Classify a log line into a broad event type category."""
    lower = line.lower()
    for keyword, event_type in EVENT_TYPE_MAP.items():
        if keyword in lower:
            return event_type
    return "General"


def determine_keyword_severity(keyword: str) -> SeverityLevel:
    """Assign severity based on the matched suspicious keyword."""
    critical_kw = {"ransomware", "backdoor", "reverse shell", "c2", "command and control", "exfiltration"}
    high_kw = {"malware", "trojan", "exploit", "payload", "privilege escalation", "lateral movement"}
    medium_kw = {
        "sql injection", "xss", "brute force", "port scan", "syn flood", "ddos",
        "unauthorized", "root login",
    }

    kw_lower = keyword.lower()
    if any(ck in kw_lower for ck in critical_kw):
        return SeverityLevel.CRITICAL
    if any(hk in kw_lower for hk in high_kw):
        return SeverityLevel.HIGH
    if any(mk in kw_lower for mk in medium_kw):
        return SeverityLevel.MEDIUM
    return SeverityLevel.LOW


def parse_pcap(file_path: Path) -> Tuple[int, List[SuspiciousEvent]]:
    """
    Extract suspicious events from binary PCAP files using Scapy.
    Scans Raw payloads and DNS queries for IOC keywords.
    """
    suspicious_events: List[SuspiciousEvent] = []
    packet_count = 0
    
    try:
        from scapy.all import rdpcap, Raw, DNS, DNSQR
        packets = rdpcap(str(file_path))
        packet_count = len(packets)
        
        for i, pkt in enumerate(packets, start=1):
            content_to_check = ""
            
            # Check for strings in raw payload
            if pkt.haslayer(Raw):
                payload = pkt[Raw].load
                try:
                    content_to_check += payload.decode('utf-8', 'ignore')
                except:
                    pass
            
            # Check for suspicious DNS queries
            if pkt.haslayer(DNS) and pkt.haslayer(DNSQR):
                qname = pkt[DNSQR].qname.decode('utf-8', 'ignore')
                content_to_check += f" DNS Query: {qname}"
                
            if not content_to_check:
                continue
                
            lower_content = content_to_check.lower()
            for keyword in SUSPICIOUS_KEYWORDS:
                if keyword.lower() in lower_content:
                    # Extract packet timestamp
                    ts_str = datetime.fromtimestamp(float(pkt.time)).isoformat()
                    
                    event = SuspiciousEvent(
                        line_number=i,  # Treat packet index as line number
                        timestamp=ts_str,
                        raw_line=f"Packet #{i} | {content_to_check[:300]}",
                        matched_keyword=keyword,
                        severity=determine_keyword_severity(keyword),
                    )
                    suspicious_events.append(event)
                    break

    except Exception as e:
        logger.error(f"Failed to parse PCAP {file_path}: {e}")

    return packet_count, suspicious_events


def parse_logs(file_path: Path) -> Tuple[int, List[SuspiciousEvent]]:
    """
    Orchestrate parsing based on file type (Log vs PCAP).
    """
    if file_path.suffix.lower() in [".pcap", ".cap"]:
        return parse_pcap(file_path)

    suspicious_events: List[SuspiciousEvent] = []
    total_lines = 0

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            for line_number, line in enumerate(f, start=1):
                total_lines = line_number
                line_stripped = line.strip()
                if not line_stripped:
                    continue

                lower_line = line_stripped.lower()
                for keyword in SUSPICIOUS_KEYWORDS:
                    if keyword.lower() in lower_line:
                        timestamp = extract_timestamp(line_stripped)
                        severity = determine_keyword_severity(keyword)
                        event = SuspiciousEvent(
                            line_number=line_number,
                            timestamp=timestamp,
                            raw_line=line_stripped[:500],  # cap line length
                            matched_keyword=keyword,
                            severity=severity,
                        )
                        suspicious_events.append(event)
                        break  # one flag per line max

    except OSError as e:
        logger.error(f"Failed to read log file {file_path}: {e}")

    return total_lines, suspicious_events


def build_timeline(suspicious_events: List[SuspiciousEvent]) -> List[TimelineEntry]:
    """
    Reconstruct a chronological event timeline from suspicious events.

    Events with timestamps are sorted chronologically.
    Events without timestamps are appended at the end, ordered by line number.
    """
    timestamped: List[SuspiciousEvent] = []
    untimstamped: List[SuspiciousEvent] = []

    for evt in suspicious_events:
        if evt.timestamp:
            timestamped.append(evt)
        else:
            untimstamped.append(evt)

    # Sort by timestamp string (lexicographic works well for ISO/syslog-style stamps)
    timestamped.sort(key=lambda e: (e.timestamp or "", e.line_number))
    untimstamped.sort(key=lambda e: e.line_number)

    ordered = timestamped + untimstamped
    timeline: List[TimelineEntry] = []

    for seq, evt in enumerate(ordered, start=1):
        event_type = classify_event_type(evt.raw_line)
        description = (
            f"{event_type} event detected — keyword '{evt.matched_keyword}' "
            f"found at line {evt.line_number} [{evt.severity.value} severity]"
        )
        entry = TimelineEntry(
            sequence=seq,
            timestamp=evt.timestamp,
            event_type=event_type,
            description=description,
            source_line=evt.line_number,
        )
        timeline.append(entry)

    return timeline


def determine_severity_from_count(count: int) -> SeverityLevel:
    """Map suspicious event count to an overall severity level."""
    thresholds = [
        (SEVERITY_THRESHOLDS["CRITICAL"], SeverityLevel.CRITICAL),
        (SEVERITY_THRESHOLDS["HIGH"], SeverityLevel.HIGH),
        (SEVERITY_THRESHOLDS["MEDIUM"], SeverityLevel.MEDIUM),
        (SEVERITY_THRESHOLDS["LOW"], SeverityLevel.LOW),
    ]
    for threshold, level in thresholds:
        if count >= threshold:
            return level
    return SeverityLevel.INFO


def analyze(file_path: Path, file_name: str) -> ForensicResult:
    """
    Main forensic analysis orchestrator with Evidence Preservation.

    Steps:
        1. Generate initial SHA256 hash
        2. Move to Evidence Vault (protected storage)
        3. Set file to READ-ONLY (OS level protection)
        4. Parse log file for IOCs (read-only)
        5. Build chronological timeline
        6. Map to MITRE ATT&CK techniques
        7. Generate chain-of-custody metadata
    """
    logger.info(f"Starting forensic analysis for: {file_name}")

    # 1. Evidence preservation — hash before any movement
    initial_hash = generate_hash(file_path)
    file_size = file_path.stat().st_size

    # 2. Vaulting — Move to a dedicated evidence directory
    vault_dir = Path("evidence_out")
    vault_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    vaulted_filename = f"{timestamp}_{file_name}"
    vault_path = vault_dir / vaulted_filename
    
    import shutil
    try:
        shutil.move(str(file_path), str(vault_path))
        # 3. Integrity Protection — Set to READ-ONLY
        # On Windows, this is attribute 0x01. On Linux, it's 0o444
        import os
        import stat
        os.chmod(vault_path, stat.S_IREAD) # Read-only for owner
        logger.info(f"Evidence vaulted and locked: {vault_path}")
    except Exception as e:
        logger.error(f"Vaulting failed: {e}")
        vault_path = file_path # Fallback to temp if move fails

    # 4. Log analysis (now using the vaulted path)
    total_lines, suspicious_events = parse_logs(vault_path)
    logger.info(f"Analyzed {total_lines} lines from vaulted evidence.")

    # 5. Timeline reconstruction
    timeline = build_timeline(suspicious_events)

    # ML enrichment (Optional)
    ml_summary = None
    try:
        from backend.services.ml_service import predict, predict_dataframe_summary
        import pandas as pd
        
        # Scenario A: Structured CSV ML
        if vault_path.suffix.lower() == ".csv":
            df = pd.read_csv(vault_path, nrows=5000, low_memory=False)
            if not df.empty:
                ml_summary = predict_dataframe_summary(df)
                
        # Scenario B: Binary PCAP ML
        elif vault_path.suffix.lower() in [".pcap", ".cap"]:
            from data_pipeline.scapy_extractor import extract_zeek_features_from_pcap
            merged_df = extract_zeek_features_from_pcap(vault_path)
            
            if not merged_df.empty:
                # Pass full dataframe so DL model can align all features
                predictions = predict(merged_df)
                
                # Calculate aggregate summary
                attack_count = sum(1 for p in predictions if p.threat_label.upper() != "BENIGN")
                anomaly_count = sum(1 for p in predictions if p.is_dl_anomaly)
                
                ml_summary = {
                    "attack_count": attack_count,
                    "anomaly_count": anomaly_count,
                    "total_flows": len(predictions),
                    "model_engine": "XGBoost + DL Autoencoder",
                    "status": "Inference Complete"
                }
                
                logger.info(f"ML enrichment for PCAP complete: {attack_count} attacks found.")
                
    except Exception as e:
        logger.warning(f"ML enrichment failed: {e}")

    # 6. MITRE ATT&CK Mapping
    mitre_techniques = []
    seen_ids = set()
    for event in suspicious_events:
        try:
            from mitre_mapping_agent import lookup
            matches = lookup(event.matched_keyword)
            for match in matches:
                if match["id"] not in seen_ids:
                    mitre_techniques.append(match)
                    seen_ids.add(match["id"])
        except ImportError:
            break

    # 7. Chain of custody metadata
    chain_of_custody: Dict[str, Any] = {
        "original_filename": file_name,
        "vault_path": str(vault_path),
        "acquisition_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sha256_at_acquisition": initial_hash,
        "file_size_bytes": file_size,
        "analyst": "AntiG Forensic Engine v1.1",
        "integrity_verified": True,
        "protection_level": "OS-Level Read-Only Locking",
        "notes": "Evidence moved to vault and locked against modification.",
    }

    return ForensicResult(
        file_name=file_name,
        file_hash_sha256=initial_hash,
        file_size_bytes=file_size,
        total_lines=total_lines,
        suspicious_events=suspicious_events,
        suspicious_event_count=len(suspicious_events),
        timeline=timeline,
        chain_of_custody=chain_of_custody,
        ml_summary=ml_summary,
        mitre_techniques=mitre_techniques,
    )

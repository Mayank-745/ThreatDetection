"""
sample_data.py
--------------
Provides realistic mock forensic data for the PDF report generator.
In production, replace these with live outputs from:
  - forensics module  (evidence.json, hashes.json, timeline.json)
  - ML inference module (threat_model.pkl predictions)
  - FastAPI backend
"""

# ── Incident metadata ────────────────────────────────────────────────────────
INCIDENT_INFO = {
    "case_id": "CASE-2026-0042",
    "analyst": "Alice Mercer",
    "organization": "CyberShield SOC",
    "date_detected": "2026-02-20",
    "date_reported": "2026-02-20",
    "overall_severity": "CRITICAL",
    "affected_systems": [
        "192.168.1.10  (Web Server)",
        "192.168.1.25  (Database Server)",
        "192.168.1.88  (Admin Workstation)",
    ],
    "summary": (
        "A multi-stage intrusion was detected originating from an external threat actor. "
        "The attack involved reconnaissance via port scanning, lateral movement through "
        "compromised credentials, and an attempted exfiltration of database records. "
        "The incident was contained within 47 minutes of initial detection. "
        "No data is confirmed lost; full forensic analysis is ongoing."
    ),
}

# ── Threat results ────────────────────────────────────────────────────────────
THREAT_RESULTS = [
    {
        "id": "THR-001",
        "type": "Port Scan",
        "source_ip": "203.0.113.45",
        "dest_ip": "192.168.1.10",
        "severity": "MEDIUM",
        "confidence": 0.94,
        "timestamp": "2026-02-20 09:12:04",
        "protocol": "TCP",
        "port": 22,
        "action": "Logged",
    },
    {
        "id": "THR-002",
        "type": "Brute Force SSH",
        "source_ip": "203.0.113.45",
        "dest_ip": "192.168.1.10",
        "severity": "HIGH",
        "confidence": 0.97,
        "timestamp": "2026-02-20 09:18:31",
        "protocol": "SSH",
        "port": 22,
        "action": "Blocked after 3 attempts",
    },
    {
        "id": "THR-003",
        "type": "SQL Injection",
        "source_ip": "192.168.1.10",
        "dest_ip": "192.168.1.25",
        "severity": "CRITICAL",
        "confidence": 0.99,
        "timestamp": "2026-02-20 09:34:17",
        "protocol": "HTTP",
        "port": 3306,
        "action": "Blocked — WAF rule 4412",
    },
    {
        "id": "THR-004",
        "type": "Lateral Movement",
        "source_ip": "192.168.1.10",
        "dest_ip": "192.168.1.25",
        "severity": "CRITICAL",
        "confidence": 0.91,
        "timestamp": "2026-02-20 09:41:52",
        "protocol": "SMB",
        "port": 445,
        "action": "Contained — account locked",
    },
    {
        "id": "THR-005",
        "type": "Data Exfiltration Attempt",
        "source_ip": "192.168.1.25",
        "dest_ip": "198.51.100.77",
        "severity": "CRITICAL",
        "confidence": 0.88,
        "timestamp": "2026-02-20 09:57:09",
        "protocol": "HTTPS",
        "port": 443,
        "action": "Blocked — egress filter",
    },
    {
        "id": "THR-006",
        "type": "Privilege Escalation",
        "source_ip": "192.168.1.88",
        "dest_ip": "192.168.1.88",
        "severity": "HIGH",
        "confidence": 0.85,
        "timestamp": "2026-02-20 09:59:44",
        "protocol": "OS",
        "port": 0,
        "action": "Alerted — under investigation",
    },
    {
        "id": "THR-007",
        "type": "Command & Control Beacon",
        "source_ip": "192.168.1.88",
        "dest_ip": "198.51.100.77",
        "severity": "HIGH",
        "confidence": 0.89,
        "timestamp": "2026-02-20 10:03:22",
        "protocol": "DNS",
        "port": 53,
        "action": "Sinkholed",
    },
]

# ── Timeline of events ────────────────────────────────────────────────────────
TIMELINE = [
    {"timestamp": "2026-02-20 09:12:04", "event": "External port scan detected on web server (192.168.1.10). Source: 203.0.113.45."},
    {"timestamp": "2026-02-20 09:15:11", "event": "IDS alert raised — NMAP stealth scan signature matched (SID 1000234)."},
    {"timestamp": "2026-02-20 09:18:31", "event": "SSH brute-force attack commenced against web server. 487 failed login attempts in 3 min."},
    {"timestamp": "2026-02-20 09:22:00", "event": "SOC analyst alerted via PagerDuty. Incident ticket CASE-2026-0042 created."},
    {"timestamp": "2026-02-20 09:31:05", "event": "Attacker obtained valid SSH key via credential dump on dark web forum (OSINT)."},
    {"timestamp": "2026-02-20 09:34:17", "event": "SQL injection payload sent to web app login endpoint. WAF intercepted and blocked."},
    {"timestamp": "2026-02-20 09:41:52", "event": "Lateral movement attempt detected — SMB relay attack from web server to database server."},
    {"timestamp": "2026-02-20 09:44:00", "event": "Database server account 'db_admin' locked per auto-response policy."},
    {"timestamp": "2026-02-20 09:57:09", "event": "Attempted data exfiltration via HTTPS POST to 198.51.100.77. Egress filter blocked outbound traffic."},
    {"timestamp": "2026-02-20 09:59:44", "event": "Privilege escalation activity detected on admin workstation (192.168.1.88). sudo abuse."},
    {"timestamp": "2026-02-20 10:03:22", "event": "C2 DNS beacon detected from admin workstation to suspicious domain. Traffic sinkholed."},
    {"timestamp": "2026-02-20 10:12:00", "event": "Network isolation applied to 192.168.1.88. Host quarantined for forensic imaging."},
    {"timestamp": "2026-02-20 10:15:30", "event": "Forensic memory dump initiated on web server and admin workstation."},
    {"timestamp": "2026-02-20 10:59:04", "event": "Full containment confirmed. All affected hosts isolated. Incident severity escalated to CRITICAL."},
]

# ── Evidence hashes ───────────────────────────────────────────────────────────
EVIDENCE_HASHES = [
    {"filename": "webserver_access.log",      "sha256": "a3f1c2d4e5b6789012345678abcdef01fedcba9876543210a1b2c3d4e5f60718"},
    {"filename": "webserver_error.log",       "sha256": "b7e8f901234567890abcdef12345678fedcba9876543210a1b2c3d4e5f6071892"},
    {"filename": "db_server_auth.log",        "sha256": "c1d2e3f4567890ab12345678cdef01234fedcba9876543210a1b2c3d4e5f60718"},
    {"filename": "firewall_events.log",       "sha256": "d4e5f6012345678901234567ef012345fedcba9876543210a1b2c3d4e5f607183"},
    {"filename": "admin_ws_memory.dmp",       "sha256": "e7f8901234567890abcdef0123456789fedcba0987654321a1b2c3d4e5f607184"},
    {"filename": "webserver_memory.dmp",      "sha256": "f0a1b2c3456789012345678901abcdef0fedcba9876543210a1b2c3d4e5f60718"},
    {"filename": "network_capture.pcap",      "sha256": "01234567890abcdef1234567890abcde1fedcba9876543210a1b2c3d4e5f60718"},
    {"filename": "ids_alerts_export.json",    "sha256": "12345678901abcdef234567890bcdef12fedcba9876543210a1b2c3d4e5f60718"},
    {"filename": "evidence.json",             "sha256": "23456789012abcdef345678901cdef234fedcba9876543210a1b2c3d4e5f60718"},
    {"filename": "timeline.json",             "sha256": "3456789012345abcdef456789012def34fedcba9876543210a1b2c3d4e5f60718"},
]

# ── ML model findings ─────────────────────────────────────────────────────────
MODEL_FINDINGS = {
    "threat_model": {
        "name": "Random Forest Classifier (threat_model.pkl)",
        "accuracy": 0.9847,
        "precision": 0.9812,
        "recall": 0.9791,
        "f1_score": 0.9801,
        "auc_roc": 0.9953,
        "training_samples": 125_973,
        "test_samples": 31_494,
        "dataset": "CICIDS 2017",
    },
    "anomaly_model": {
        "name": "Isolation Forest (anomaly_model.pkl)",
        "contamination": 0.05,
        "anomalies_detected": 312,
        "normal_samples": 31_182,
        "note": "Unsupervised — no labelled accuracy metric.",
    },
    "prediction_summary": [
        {"label": "BENIGN",               "count": 29_841, "pct": 94.75},
        {"label": "DoS Hulk",             "count":    621, "pct":  1.97},
        {"label": "Port Scan",            "count":    482, "pct":  1.53},
        {"label": "DDoS",                 "count":    298, "pct":  0.95},
        {"label": "FTP-Patator",          "count":    147, "pct":  0.47},
        {"label": "SSH-Patator",          "count":     67, "pct":  0.21},
        {"label": "Web Attack – SQLi",    "count":     24, "pct":  0.08},
        {"label": "Infiltration",         "count":     14, "pct":  0.04},
    ],
}

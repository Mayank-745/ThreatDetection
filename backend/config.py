"""
config.py
---------
Central configuration for the AI Cyber Threat Detection backend.
All paths and settings are defined here for easy modification.
"""

import os
from pathlib import Path

# ─── Base directories ───────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent
ROOT_DIR  = BASE_DIR.parent          # project root (d:/AntiG)
MODELS_DIR  = BASE_DIR / "ml_models"
REPORTS_DIR = BASE_DIR / "reports"

# Auto-create directories if they don't exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── ML model paths ──────────────────────────────────────────────────────────
# XGBoost models (primary — trained on zeek_dataset with GPU)
XGB_THREAT_MODEL_PATH  = ROOT_DIR / "MLmodel/xgb_threat_model.pkl"
XGB_ATTACK_MODEL_PATH  = ROOT_DIR / "MLmodel/xgb_attack_model.pkl"

# Legacy Random Forest model (fallback)
THREAT_MODEL_PATH  = ROOT_DIR / "threat_model.pkl"
ANOMALY_MODEL_PATH = ROOT_DIR / "anomaly_model.pkl"
PREPROCESSOR_PATH  = MODELS_DIR / "preprocessor.pkl"

# ─── API settings ────────────────────────────────────────────────────────────
APP_TITLE = "AI Cyber Threat Detection API"
APP_DESCRIPTION = (
    "FastAPI backend for AI-driven cyber threat detection and forensic analysis. "
    "Upload log files to get ML-powered threat predictions and detailed forensic reports."
)
APP_VERSION = "1.0.0"

# Maximum log file size: 50 MB
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024

# ─── CORS ────────────────────────────────────────────────────────────────────
CORS_ALLOW_ORIGINS = ["*"]  # Restrict in production

# ─── Forensic config ─────────────────────────────────────────────────────────
# Keywords that trigger a "suspicious event" flag during log parsing
SUSPICIOUS_KEYWORDS = [
    "failed login",
    "authentication failure",
    "invalid user",
    "access denied",
    "permission denied",
    "sudo:",
    "brute force",
    "port scan",
    "syn flood",
    "ddos",
    "sql injection",
    "xss",
    "unauthorized",
    "error 403",
    "error 401",
    "root login",
    "malware",
    "trojan",
    "ransomware",
    "exfiltration",
    "privilege escalation",
    "lateral movement",
    "command and control",
    "c2",
    "exploit",
    "payload",
    "reverse shell",
    "backdoor",
    "meterpreter",
    "beaconing",
    "powershell -e",
    "nc -e",
    "netcat",
    "nmap",
    "masscan",
    "sqlmap",
    "gobuster",
    "dirbuster",
]

# Severity thresholds based on suspicious event count
SEVERITY_THRESHOLDS = {
    "CRITICAL": 10,
    "HIGH": 5,
    "MEDIUM": 2,
    "LOW": 1,
    "INFO": 0,
}

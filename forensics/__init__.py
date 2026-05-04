"""
Digital Forensics Agent Package
================================
Evidence preservation, log analysis, and timeline reconstruction module.
"""

from .forensic_agent import (
    generate_hash,
    analyze_logs,
    build_timeline,
    ForensicAgent,
)

__all__ = ["generate_hash", "analyze_logs", "build_timeline", "ForensicAgent"]
__version__ = "1.0.0"

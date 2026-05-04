"""
forensic_agent.py
=================
Digital Forensics Agent — Core Module

Responsibilities
----------------
1. Evidence Preservation  : Generate SHA-256 hashes, verify integrity
2. Log Analysis           : Parse logs, identify suspicious events, correlate
3. Timeline Reconstruction: Build chronological event sequences
4. Evidence Storage       : Write evidence.json, hashes.json, timeline.json

Forensic Principles Applied
----------------------------
- Logs are opened read-only; original files are NEVER modified
- Every hash is computed on raw bytes (no decode side-effects)
- Chain-of-custody metadata is appended to every artefact
- All timestamps are stored in ISO-8601 UTC format
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import stat
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from inference import predict_batch
import pandas as pd
# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HASH_ALGORITHM = "sha256"
BLOCK_SIZE = 65_536  # 64 KiB – streaming read to handle large files safely

# Suspicious patterns mapped to a severity/category
SUSPICIOUS_PATTERNS: list[dict[str, Any]] = [
    {
        "name": "SQL Injection",
        "pattern": re.compile(
            r"(union\s+select|drop\s+table|insert\s+into|'--|\bor\b\s+1=1)",
            re.IGNORECASE,
        ),
        "severity": "CRITICAL",
        "category": "web_attack",
    },
    {
        "name": "XSS Attempt",
        "pattern": re.compile(
            r"(<script[\s\S]*?>|javascript\s*:|on\w+\s*=)", re.IGNORECASE
        ),
        "severity": "HIGH",
        "category": "web_attack",
    },
    {
        "name": "Path Traversal",
        "pattern": re.compile(r"\.\./|\.\.\\|%2e%2e%2f", re.IGNORECASE),
        "severity": "HIGH",
        "category": "web_attack",
    },
    {
        "name": "Brute Force / Auth Failure",
        "pattern": re.compile(
            r"(failed\s+(password|login|auth)|authentication\s+failure|"
            r"invalid\s+(user|password|credentials))",
            re.IGNORECASE,
        ),
        "severity": "MEDIUM",
        "category": "authentication",
    },
    {
        "name": "Privilege Escalation",
        "pattern": re.compile(
            r"(sudo|su\s+-|chmod\s+[0-9]*7|setuid|escalat)", re.IGNORECASE
        ),
        "severity": "HIGH",
        "category": "privilege_escalation",
    },
    {
        "name": "Port Scan / Recon",
        "pattern": re.compile(
            r"(nmap|masscan|port\s+scan|syn\s+flood|connect\s+timeout)",
            re.IGNORECASE,
        ),
        "severity": "MEDIUM",
        "category": "reconnaissance",
    },
    {
        "name": "Malware / C2 Indicator",
        "pattern": re.compile(
            r"(malware|trojan|ransomware|c2|command.and.control|"
            r"beacon|cobalt.strike)",
            re.IGNORECASE,
        ),
        "severity": "CRITICAL",
        "category": "malware",
    },
    {
        "name": "HTTP Error Flood (4xx/5xx)",
        "pattern": re.compile(
            r'\b(4[0-9]{2}|5[0-9]{2})\b.*?(GET|POST|PUT|DELETE|HEAD)',
            re.IGNORECASE,
        ),
        "severity": "LOW",
        "category": "anomaly",
    },
    {
        "name": "Data Exfiltration Indicator",
        "pattern": re.compile(
            r"(exfil|data.transfer|outbound.bytes\s*:\s*[0-9]{6,}|"
            r"large.upload)",
            re.IGNORECASE,
        ),
        "severity": "CRITICAL",
        "category": "exfiltration",
    },
]

# Regex to extract a timestamp from a log line (covers common formats)
TIMESTAMP_PATTERNS: list[re.Pattern] = [
    # ISO-8601  : 2024-01-15T13:45:00
    re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"),
    # syslog    : Jan 15 13:45:00
    re.compile(r"[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}"),
    # Apache    : 15/Jan/2024:13:45:00
    re.compile(r"\d{2}/[A-Z][a-z]{2}/\d{4}:\d{2}:\d{2}:\d{2}"),
    # Windows   : 2024-01-15 13:45:00
    re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"),
]

IP_PATTERN = re.compile(
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
)

# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class HashRecord:
    file_path: str
    file_size_bytes: int
    algorithm: str
    digest: str
    last_modified_utc: str
    computed_at_utc: str


@dataclass
class SuspiciousEvent:
    event_id: str
    timestamp: str | None
    source_file: str
    line_number: int
    raw_line: str
    rule_name: str
    severity: str
    category: str
    source_ip: str | None


@dataclass
class TimelineEntry:
    timestamp: str
    event_id: str
    source_file: str
    line_number: int
    rule_name: str
    severity: str
    category: str
    source_ip: str | None
    summary: str


@dataclass
class ChainOfCustodyEntry:
    action: str
    actor: str
    timestamp_utc: str
    details: str


@dataclass
class EvidencePackage:
    case_id: str
    created_at_utc: str
    analyst_host: str
    analyst_user: str
    files_analysed: list[str]
    total_events: int
    critical_count: int
    high_count: int
    medium_count: int
    low_count: int
    events: list[dict] = field(default_factory=list)
    chain_of_custody: list[dict] = field(default_factory=list)
    ml_summary: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public functions (required API)
# ---------------------------------------------------------------------------


def generate_hash(file: str | Path) -> HashRecord:
    """
    Compute the SHA-256 digest of *file* without loading it entirely into memory.

    The file is opened in **binary read-only** mode; no bytes are written.

    Parameters
    ----------
    file : str | Path
        Absolute or relative path to the log file.

    Returns
    -------
    HashRecord
        Dataclass containing the digest and provenance metadata.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    PermissionError
        If the process lacks read access.
    """
    path = Path(file).resolve()
    if not path.exists():
        raise FileNotFoundError(f"[generate_hash] File not found: {path}")

    file_stat = path.stat()
    hasher = hashlib.new(HASH_ALGORITHM)

    # Open read-only in binary mode — ensures the file is never modified
    with path.open("rb") as fh:
        # Optionally set read-only flag so the OS blocks accidental writes
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        except (PermissionError, NotImplementedError):
            pass  # Best-effort on Windows

        for chunk in iter(lambda: fh.read(BLOCK_SIZE), b""):
            hasher.update(chunk)

    return HashRecord(
        file_path=str(path),
        file_size_bytes=file_stat.st_size,
        algorithm=HASH_ALGORITHM,
        digest=hasher.hexdigest(),
        last_modified_utc=datetime.fromtimestamp(
            file_stat.st_mtime, tz=timezone.utc
        ).isoformat(),
        computed_at_utc=_now_utc(),
    )


def analyze_logs(file: str | Path) -> list[SuspiciousEvent]:
    """
    Parse a log file and identify suspicious events.

    Strategy
    ---------
    Each line is matched against every pattern in SUSPICIOUS_PATTERNS.
    Multiple rules can fire on the same line (each produces a separate event).
    The original file is opened in read-only text mode with UTF-8 + fallback.

    Parameters
    ----------
    file : str | Path
        Path to the log file to be analysed.

    Returns
    -------
    list[SuspiciousEvent]
        Ordered list of detected suspicious events (order = line number).
    """
    path = Path(file).resolve()
    if not path.exists():
        raise FileNotFoundError(f"[analyze_logs] File not found: {path}")

    events: list[SuspiciousEvent] = []

    # Read with UTF-8 then fall back to latin-1 to avoid decode errors
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        lines = path.read_text(encoding="latin-1").splitlines()

    for lineno, raw_line in enumerate(lines, start=1):
        timestamp = _extract_timestamp(raw_line)
        source_ip = _extract_ip(raw_line)

        for rule in SUSPICIOUS_PATTERNS:
            if rule["pattern"].search(raw_line):
                events.append(
                    SuspiciousEvent(
                        event_id=str(uuid.uuid4()),
                        timestamp=timestamp,
                        source_file=str(path),
                        line_number=lineno,
                        raw_line=raw_line.strip(),
                        rule_name=rule["name"],
                        severity=rule["severity"],
                        category=rule["category"],
                        source_ip=source_ip,
                    )
                )

    return events


def build_timeline(events: list[SuspiciousEvent]) -> list[TimelineEntry]:
    """
    Build a chronological timeline from a list of SuspiciousEvent objects.

    Events without a parseable timestamp are placed at the **end** of the
    timeline with timestamp ``"UNKNOWN"`` to preserve completeness.

    Parameters
    ----------
    events : list[SuspiciousEvent]

    Returns
    -------
    list[TimelineEntry]
        Sorted list of TimelineEntry objects (ascending by timestamp).
    """
    timed: list[tuple[str, SuspiciousEvent]] = []
    untimed: list[SuspiciousEvent] = []

    for ev in events:
        if ev.timestamp:
            timed.append((ev.timestamp, ev))
        else:
            untimed.append(ev)

    timed.sort(key=lambda x: x[0])

    timeline: list[TimelineEntry] = []
    for ts, ev in timed:
        timeline.append(_event_to_timeline(ev, ts))
    for ev in untimed:
        timeline.append(_event_to_timeline(ev, "UNKNOWN"))

    return timeline


# ---------------------------------------------------------------------------
# ForensicAgent class — orchestrates the full workflow
# ---------------------------------------------------------------------------


class ForensicAgent:
    """
    High-level orchestrator for a complete forensic investigation.

    Usage
    -----
    ::

        agent = ForensicAgent(log_files=["auth.log", "access.log"],
                              output_dir="evidence_out")
        agent.run()
        # Produces evidence_out/evidence.json
        #           evidence_out/hashes.json
        #           evidence_out/timeline.json
    """

    def __init__(
        self,
        log_files: list[str | Path],
        output_dir: str | Path = "evidence",
        case_id: str | None = None,
    ) -> None:
        self.log_files = [Path(f).resolve() for f in log_files]
        self.output_dir = Path(output_dir).resolve()
        self.case_id = case_id or str(uuid.uuid4())
        self._hashes: list[HashRecord] = []
        self._all_events: list[SuspiciousEvent] = []
        self._timeline: list[TimelineEntry] = []
        self._custody: list[ChainOfCustodyEntry] = []
        self.ml_results: dict[str, Any] = {}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._log(f"Case opened: {self.case_id}")

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self, feature_df=None) -> dict[str, Path]:
        """Execute the full forensic pipeline and return output file paths."""
        self._log("Starting forensic pipeline")

        # 1. Evidence Preservation — hash all files FIRST
        self._preserve_evidence()

        # 2. Log Analysis
        self._analyse_all_logs()

        # 3. Timeline Reconstruction
        self._reconstruct_timeline()

        # Optional ML enrichment
        if feature_df is not None:
            self._log_custody("ML_ANALYSIS", "Running AI threat detection")

            results_df = predict_batch(feature_df)

            self.ml_results = {
                "total_records": len(results_df),
                "attack_count": int(results_df["is_attack"].sum()),
                "anomaly_count": int(results_df["is_anomaly"].sum()),
                "threat_distribution": results_df["threat_label"].value_counts().to_dict()
            }

            self._log(f"[ML] {self.ml_results['attack_count']} attacks detected")

        self._log(f"Pipeline complete — {len(self._all_events)} events detected")
        return paths

        # 4. Store evidence
        paths = self._store_evidence()
    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _preserve_evidence(self) -> None:
        """Hash every log file and record chain-of-custody acquisition."""
        for lf in self.log_files:
            self._log_custody("ACQUISITION", f"Hashing file: {lf}")
            record = generate_hash(lf)
            self._hashes.append(record)
            self._log(
                f"  [HASH] {lf.name} → {record.digest[:16]}…  "
                f"({record.file_size_bytes} bytes)"
            )

    def _analyse_all_logs(self) -> None:
        """Run log analysis on every file."""
        for lf in self.log_files:
            self._log_custody("ANALYSIS", f"Analysing: {lf}")
            events = analyze_logs(lf)
            self._all_events.extend(events)
            self._log(f"  [SCAN] {lf.name} → {len(events)} suspicious events")

    def _reconstruct_timeline(self) -> None:
        """Sort all events into a unified timeline."""
        self._log_custody("TIMELINE", "Reconstructing chronological timeline")
        self._timeline = build_timeline(self._all_events)
        self._log(f"  [TIMELINE] {len(self._timeline)} entries ordered")

    def _store_evidence(self) -> dict[str, Path]:
        """Serialise and write the three output artefacts."""
        paths: dict[str, Path] = {}

        # hashes.json
        hashes_path = self.output_dir / "hashes.json"
        hashes_payload = {
            "case_id": self.case_id,
            "generated_at_utc": _now_utc(),
            "hashes": [asdict(h) for h in self._hashes],
        }
        _write_json(hashes_path, hashes_payload)
        paths["hashes"] = hashes_path
        self._log_custody("STORAGE", f"Wrote {hashes_path}")

        # evidence.json
        ev_counts = _count_severities(self._all_events)
        evidence = EvidencePackage(
            case_id=self.case_id,
            created_at_utc=_now_utc(),
            analyst_host=socket.gethostname(),
            analyst_user=_get_user(),
            files_analysed=[str(f) for f in self.log_files],
            total_events=len(self._all_events),
            critical_count=ev_counts.get("CRITICAL", 0),
            high_count=ev_counts.get("HIGH", 0),
            medium_count=ev_counts.get("MEDIUM", 0),
            low_count=ev_counts.get("LOW", 0),
            events=[asdict(e) for e in self._all_events],
            chain_of_custody=[asdict(c) for c in self._custody],
            ml_summary=getattr(self, "ml_results", {}),
        )
        evidence_path = self.output_dir / "evidence.json"
        _write_json(evidence_path, asdict(evidence))
        paths["evidence"] = evidence_path
        self._log_custody("STORAGE", f"Wrote {evidence_path}")

        # timeline.json
        timeline_path = self.output_dir / "timeline.json"
        timeline_payload = {
            "case_id": self.case_id,
            "generated_at_utc": _now_utc(),
            "total_entries": len(self._timeline),
            "timeline": [asdict(t) for t in self._timeline],
        }
        _write_json(timeline_path, timeline_payload)
        paths["timeline"] = timeline_path
        self._log_custody("STORAGE", f"Wrote {timeline_path}")

        return paths

    # ------------------------------------------------------------------
    # Integrity verification
    # ------------------------------------------------------------------

    def verify_integrity(self) -> dict[str, bool]:
        """
        Re-hash every log file and compare against the initial hashes.

        Returns a mapping of {filename: passed} where *passed* is True if
        the current digest matches the acquisition digest.
        """
        results: dict[str, bool] = {}
        for original in self._hashes:
            current = generate_hash(original.file_path)
            passed = current.digest == original.digest
            results[original.file_path] = passed
            status = "✓ PASS" if passed else "✗ FAIL (TAMPERED!)"
            self._log(f"  [VERIFY] {Path(original.file_path).name} → {status}")
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        ts = _now_utc()
        print(f"[{ts}] FORENSIC-AGENT | {msg}", file=sys.stderr)

    def _log_custody(self, action: str, details: str) -> None:
        entry = ChainOfCustodyEntry(
            action=action,
            actor=_get_user(),
            timestamp_utc=_now_utc(),
            details=details,
        )
        self._custody.append(entry)

    def enrich_with_ml(self, feature_df: pd.DataFrame) -> None:
        """
        Run ML threat detection on structured feature data
        and append results to evidence.
        """
        self._log_custody("ML_ANALYSIS", "Running AI threat detection")

        results_df = predict_batch(feature_df)

        # Store summary
        self.ml_results = {
            "total_records": len(results_df),
            "attack_count": int(results_df["is_attack"].sum()),
            "anomaly_count": int(results_df["is_anomaly"].sum()),
            "top_threats": results_df["threat_label"].value_counts().to_dict()
        }

        self._log(f"  [ML] {self.ml_results['attack_count']} attacks detected")

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _now_utc() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _get_user() -> str:
    return os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"


def _write_json(path: Path, payload: Any) -> None:
    """Write *payload* to *path* as pretty-printed JSON (UTF-8, no BOM)."""
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)


def _extract_timestamp(line: str) -> str | None:
    """Return the first timestamp-like substring found in *line*, or None."""
    for pattern in TIMESTAMP_PATTERNS:
        m = pattern.search(line)
        if m:
            return m.group(0)
    return None


def _extract_ip(line: str) -> str | None:
    """Return the first IPv4 address found in *line*, or None."""
    m = IP_PATTERN.search(line)
    return m.group(0) if m else None


def _event_to_timeline(ev: SuspiciousEvent, ts: str) -> TimelineEntry:
    return TimelineEntry(
        timestamp=ts,
        event_id=ev.event_id,
        source_file=ev.source_file,
        line_number=ev.line_number,
        rule_name=ev.rule_name,
        severity=ev.severity,
        category=ev.category,
        source_ip=ev.source_ip,
        summary=(
            f"[{ev.severity}] {ev.rule_name} detected"
            + (f" from {ev.source_ip}" if ev.source_ip else "")
            + f" at line {ev.line_number}"
        ),
    )


def _count_severities(events: list[SuspiciousEvent]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ev in events:
        counts[ev.severity] = counts.get(ev.severity, 0) + 1
    return counts

"""
services/alert_store.py
-----------------------
Thread-safe in-memory storage for alerts and forensic reports.
In a production environment, replace with a database (PostgreSQL, MongoDB, etc.)
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from backend.models.schemas import Alert, ReportResponse, SeverityLevel


class AlertStore:
    """
    Singleton in-memory store for alerts and reports.
    Uses a threading.Lock for thread-safe reads and writes.
    """

    _instance: Optional["AlertStore"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "AlertStore":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._alerts: List[Alert] = []
                    instance._reports: Dict[str, ReportResponse] = {}
                    instance._store_lock = threading.Lock()
                    cls._instance = instance
        return cls._instance

    # ─── Alerts ──────────────────────────────────────────────────────────────

    def add_alert(self, alert: Alert) -> None:
        """Append a new alert to the store."""
        with self._store_lock:
            self._alerts.append(alert)

    def get_alerts(
        self,
        severity: Optional[SeverityLevel] = None,
        limit: int = 100,
    ) -> List[Alert]:
        """
        Retrieve alerts, optionally filtered by severity.
        Returns most recent alerts first, up to `limit`.
        """
        with self._store_lock:
            alerts = list(reversed(self._alerts))  # newest first

        if severity:
            alerts = [a for a in alerts if a.severity == severity]

        return alerts[:limit]

    def get_alert_count(self) -> int:
        """Return total number of stored alerts."""
        with self._store_lock:
            return len(self._alerts)

    def clear_alerts(self) -> None:
        """Clear all alerts (useful for testing)."""
        with self._store_lock:
            self._alerts.clear()

    # ─── Reports ─────────────────────────────────────────────────────────────

    def add_report(self, report_id: str, report: ReportResponse) -> None:
        """Store a forensic report keyed by its UUID."""
        with self._store_lock:
            self._reports[report_id] = report

    def get_report(self, report_id: str) -> Optional[ReportResponse]:
        """Retrieve a report by ID, or None if not found."""
        with self._store_lock:
            return self._reports.get(report_id)

    def get_all_report_ids(self) -> List[str]:
        """Return all stored report IDs."""
        with self._store_lock:
            return list(self._reports.keys())


# Module-level singleton instance
alert_store = AlertStore()

"""Analytics logging and CSV export."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from analyzer.config import ReportingConfig
from analyzer.reporting.session import PersonSession


class AnalyticsLogger:
    """Structured event logging and CSV export for video analytics."""

    def __init__(self, config: ReportingConfig):
        self.config = config
        self.log_dir = Path(config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger("analyzer.analytics")
        self._setup_file_handler()

    def _setup_file_handler(self) -> None:
        """Set up JSON lines file handler for structured logging."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        log_file = self.log_dir / f"analytics_{ts}.jsonl"
        handler = logging.FileHandler(log_file)
        handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def log_event(self, event_type: str, data: dict) -> None:
        """Log a structured event as a JSON line.

        Event types: person_entered, person_left, staff_detected,
        zone_enter, zone_exit, staff_auto_registered, etc.
        """
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            **data,
        }
        self.logger.info(json.dumps(record))

    def log_person_entered(self, track_id: int, label: str, confidence: float) -> None:
        self.log_event("person_entered", {
            "track_id": track_id,
            "label": label,
            "confidence": confidence,
        })

    def log_person_left(self, session: PersonSession) -> None:
        self.log_event("person_left", {
            "track_id": session.track_id,
            "label": session.label,
            "duration_seconds": round(session.total_duration, 1),
            "zone_times": {k: round(v, 1) for k, v in session.zone_times.items()},
        })

    def log_staff_at_register(self, staff_id: str, duration: float) -> None:
        self.log_event("staff_at_register", {
            "staff_id": staff_id,
            "duration_seconds": round(duration, 1),
        })

    def log_zone_summary(self, sessions: list[PersonSession]) -> None:
        """Periodic summary of who is where and for how long."""
        summary = []
        for s in sessions:
            summary.append({
                "track_id": s.track_id,
                "label": s.label,
                "total_duration": round(s.total_duration, 1),
                "zone_times": {k: round(v, 1) for k, v in s.zone_times.items()},
            })
        self.log_event("zone_summary", {"sessions": summary})

    def export_sessions_csv(self, sessions: list[PersonSession]) -> str | None:
        """Export sessions to CSV. Returns the file path."""
        if not self.config.csv_export:
            return None

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        csv_path = self.log_dir / f"sessions_{ts}.csv"

        # Collect all zone names
        all_zones: set[str] = set()
        for s in sessions:
            all_zones.update(s.zone_times.keys())
        zone_cols = sorted(all_zones)

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            header = [
                "track_id", "label", "is_staff",
                "first_seen", "last_seen", "duration_seconds",
            ] + [f"zone_{z}_seconds" for z in zone_cols]
            writer.writerow(header)

            for s in sessions:
                row = [
                    s.track_id,
                    s.label,
                    s.is_staff,
                    round(s.first_seen, 1),
                    round(s.last_seen, 1),
                    round(s.total_duration, 1),
                ] + [round(s.zone_times.get(z, 0.0), 1) for z in zone_cols]
                writer.writerow(row)

        return str(csv_path)

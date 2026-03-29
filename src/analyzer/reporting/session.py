"""Per-person session tracking — aggregates time, zones, and classification."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PersonSession:
    """Tracking session for a single person from first to last detection."""

    track_id: int
    label: str  # staff_id, "staff_auto_N", or "visitor"
    first_seen: float  # timestamp in seconds
    last_seen: float
    total_duration: float = 0.0
    zone_times: dict[str, float] = field(default_factory=dict)
    is_active: bool = True

    @property
    def is_staff(self) -> bool:
        return self.label != "visitor"


class SessionTracker:
    """Manage per-person sessions across frames."""

    def __init__(self):
        self.sessions: dict[int, PersonSession] = {}
        self.completed: list[PersonSession] = []

    def update(
        self,
        track_id: int,
        label: str,
        timestamp: float,
        zone_times: dict[str, float],
        elapsed: float,
    ) -> PersonSession:
        """Update or create a session for a tracked person.

        Args:
            track_id: Stable tracker ID.
            label: Classification label (staff ID or "visitor").
            timestamp: Current time in seconds.
            zone_times: Cumulative zone times for this track.
            elapsed: Time since last frame.

        Returns:
            The updated session.
        """
        if track_id not in self.sessions:
            self.sessions[track_id] = PersonSession(
                track_id=track_id,
                label=label,
                first_seen=timestamp,
                last_seen=timestamp,
            )

        session = self.sessions[track_id]
        session.last_seen = timestamp
        session.total_duration += elapsed
        session.label = label  # may get promoted from visitor to staff
        session.zone_times = dict(zone_times)
        return session

    def finalize(self, track_id: int) -> PersonSession | None:
        """Mark a session as complete when its track is lost."""
        session = self.sessions.pop(track_id, None)
        if session is not None:
            session.is_active = False
            self.completed.append(session)
        return session

    def get_active_sessions(self) -> list[PersonSession]:
        """Get all currently active sessions."""
        return list(self.sessions.values())

    def get_active_staff_sessions(self) -> list[PersonSession]:
        """Get active sessions classified as staff."""
        return [s for s in self.sessions.values() if s.is_staff]

    def get_visitor_count(self) -> int:
        """Count currently active visitors (non-staff)."""
        return sum(1 for s in self.sessions.values() if not s.is_staff)

    def get_total_visitor_count(self) -> int:
        """Total unique visitors seen (active + completed)."""
        active = sum(1 for s in self.sessions.values() if not s.is_staff)
        completed = sum(1 for s in self.completed if not s.is_staff)
        return active + completed

    def get_all_completed(self) -> list[PersonSession]:
        """Get all finalized sessions."""
        return list(self.completed)

"""Tests for session tracking."""

from analyzer.reporting.session import SessionTracker


def test_create_and_update_session():
    tracker = SessionTracker()
    session = tracker.update(
        track_id=1, label="visitor", timestamp=0.0, zone_times={}, elapsed=0.1,
    )

    assert session.track_id == 1
    assert session.label == "visitor"
    assert session.is_active

    tracker.update(track_id=1, label="visitor", timestamp=1.0, zone_times={}, elapsed=1.0)
    assert abs(session.total_duration - 1.1) < 0.01


def test_promote_to_staff():
    tracker = SessionTracker()
    tracker.update(track_id=1, label="visitor", timestamp=0.0, zone_times={}, elapsed=0.1)
    tracker.update(track_id=1, label="staff_auto_1", timestamp=300.0, zone_times={}, elapsed=0.1)

    session = tracker.sessions[1]
    assert session.label == "staff_auto_1"
    assert session.is_staff


def test_finalize_session():
    tracker = SessionTracker()
    tracker.update(track_id=1, label="visitor", timestamp=0.0, zone_times={}, elapsed=0.1)
    session = tracker.finalize(1)

    assert session is not None
    assert not session.is_active
    assert 1 not in tracker.sessions
    assert session in tracker.completed


def test_visitor_count():
    tracker = SessionTracker()
    tracker.update(track_id=1, label="visitor", timestamp=0.0, zone_times={}, elapsed=0.1)
    tracker.update(track_id=2, label="staff_1", timestamp=0.0, zone_times={}, elapsed=0.1)
    tracker.update(track_id=3, label="visitor", timestamp=0.0, zone_times={}, elapsed=0.1)

    assert tracker.get_visitor_count() == 2
    assert len(tracker.get_active_staff_sessions()) == 1

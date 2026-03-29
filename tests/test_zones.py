"""Tests for zone monitoring."""

from analyzer.config import ZoneDefinition
from analyzer.zones.monitor import ZoneMonitor


def test_point_inside_zone():
    zones = {
        "register": ZoneDefinition(
            name="Register",
            points=[(0, 0), (200, 0), (200, 200), (0, 200)],
        )
    }
    monitor = ZoneMonitor(zones)

    # Person bbox with foot-point at (100, 150) — inside the zone
    bbox = (50.0, 50.0, 150.0, 150.0)
    result = monitor.check_zones(track_id=1, bbox=bbox, elapsed_seconds=1.0)

    assert "register" in result
    assert monitor.get_zone_times(1)["register"] == 1.0


def test_point_outside_zone():
    zones = {
        "register": ZoneDefinition(
            name="Register",
            points=[(0, 0), (100, 0), (100, 100), (0, 100)],
        )
    }
    monitor = ZoneMonitor(zones)

    # Person bbox with foot-point at (250, 250) — outside
    bbox = (200.0, 200.0, 300.0, 300.0)
    result = monitor.check_zones(track_id=1, bbox=bbox, elapsed_seconds=1.0)

    assert result == []
    assert monitor.get_zone_times(1) == {}


def test_zone_time_accumulation():
    zones = {
        "register": ZoneDefinition(
            name="Register",
            points=[(0, 0), (200, 0), (200, 200), (0, 200)],
        )
    }
    monitor = ZoneMonitor(zones)
    bbox = (50.0, 50.0, 150.0, 150.0)

    monitor.check_zones(track_id=1, bbox=bbox, elapsed_seconds=0.5)
    monitor.check_zones(track_id=1, bbox=bbox, elapsed_seconds=0.5)
    monitor.check_zones(track_id=1, bbox=bbox, elapsed_seconds=0.5)

    assert abs(monitor.get_zone_times(1)["register"] - 1.5) < 0.01


def test_cleanup_track():
    zones = {
        "register": ZoneDefinition(
            name="Register",
            points=[(0, 0), (200, 0), (200, 200), (0, 200)],
        )
    }
    monitor = ZoneMonitor(zones)
    bbox = (50.0, 50.0, 150.0, 150.0)

    monitor.check_zones(track_id=1, bbox=bbox, elapsed_seconds=1.0)
    cleaned = monitor.cleanup_track(1)

    assert "register" in cleaned
    assert monitor.get_zone_times(1) == {}

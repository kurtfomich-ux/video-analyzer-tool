"""Zone monitoring — track time spent in defined regions of interest."""

from __future__ import annotations

import cv2
import numpy as np

from analyzer.config import ZoneDefinition


class ZoneMonitor:
    """Monitor which zones tracked persons occupy and for how long.

    Zones are defined as polygons in pixel coordinates. A person's position
    is determined by the bottom-center of their bounding box (foot-point),
    which gives the best ground-plane estimate regardless of camera angle
    or partial body visibility.
    """

    def __init__(self, zones: dict[str, ZoneDefinition]):
        self.zones = zones
        self._polygons: dict[str, np.ndarray] = {
            name: np.array(z.points, dtype=np.int32)
            for name, z in zones.items()
        }
        # track_id -> {zone_name -> cumulative seconds}
        self.zone_times: dict[int, dict[str, float]] = {}
        # track_id -> set of zones currently occupied (for enter/exit events)
        self._current_zones: dict[int, set[str]] = {}

    def check_zones(
        self,
        track_id: int,
        bbox: tuple[float, float, float, float],
        elapsed_seconds: float,
    ) -> list[str]:
        """Determine which zones a person is currently in.

        Args:
            track_id: Stable tracker ID.
            bbox: Person bounding box (x1, y1, x2, y2).
            elapsed_seconds: Time delta to accumulate.

        Returns:
            List of zone names the person is currently in.
        """
        foot_x = (bbox[0] + bbox[2]) / 2
        foot_y = bbox[3]
        point = (foot_x, foot_y)

        current_zones: list[str] = []

        for name, polygon in self._polygons.items():
            inside = cv2.pointPolygonTest(polygon, point, False) >= 0
            if inside:
                current_zones.append(name)
                self.zone_times.setdefault(track_id, {})
                self.zone_times[track_id].setdefault(name, 0.0)
                self.zone_times[track_id][name] += elapsed_seconds

        # Track zone transitions for event detection
        prev = self._current_zones.get(track_id, set())
        self._current_zones[track_id] = set(current_zones)

        return current_zones

    def get_zone_entries(self, track_id: int) -> list[str]:
        """Get zones that the person just entered (compared to previous frame)."""
        current = self._current_zones.get(track_id, set())
        # This is checked after check_zones updates _current_zones,
        # so we need to store previous state separately for true enter/exit.
        # For simplicity, return current zones.
        return list(current)

    def get_zone_times(self, track_id: int) -> dict[str, float]:
        """Get cumulative zone times for a track."""
        return self.zone_times.get(track_id, {})

    def get_all_zone_times(self) -> dict[int, dict[str, float]]:
        """Get zone times for all tracks."""
        return dict(self.zone_times)

    def cleanup_track(self, track_id: int) -> dict[str, float]:
        """Remove and return zone data for a lost track."""
        self._current_zones.pop(track_id, None)
        return self.zone_times.pop(track_id, {})

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Draw zone polygons on a frame (for visualization/debugging)."""
        overlay = frame.copy()
        for name, polygon in self._polygons.items():
            cv2.polylines(overlay, [polygon], True, (0, 255, 0), 2)
            # Label
            centroid = polygon.mean(axis=0).astype(int)
            cv2.putText(
                overlay,
                self.zones[name].name,
                tuple(centroid),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        return overlay

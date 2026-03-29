"""Staff vs. visitor classification using appearance + time heuristics."""

from __future__ import annotations

import logging

import numpy as np

from analyzer.config import StaffConfig
from analyzer.staff.features import AppearanceExtractor
from analyzer.staff.registry import StaffRegistry

logger = logging.getLogger(__name__)


class StaffClassifier:
    """Classify tracked persons as staff or visitors.

    Classification logic (in priority order):
    1. Match appearance features against the staff registry (ReID).
    2. If no registry match, check cumulative time in frame.
    3. If time exceeds threshold and auto_classify is enabled,
       auto-register as staff.
    4. Otherwise, classify as visitor.
    """

    # Label constants
    VISITOR = "visitor"
    STAFF_AUTO = "staff_auto"

    def __init__(
        self,
        config: StaffConfig,
        registry: StaffRegistry,
        extractor: AppearanceExtractor,
    ):
        self.config = config
        self.registry = registry
        self.extractor = extractor
        # track_id -> cumulative seconds in frame
        self._track_durations: dict[int, float] = {}
        # track_id -> last assigned label
        self._track_labels: dict[int, str] = {}
        # track_id -> cached features
        self._track_features: dict[int, np.ndarray] = {}
        self._auto_id_counter = 0

    def classify(
        self,
        track_id: int,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
        elapsed_seconds: float,
    ) -> str:
        """Classify a tracked person as staff (with ID) or visitor.

        Args:
            track_id: Stable tracker ID.
            frame: Current BGR frame.
            bbox: Person bounding box (x1, y1, x2, y2).
            elapsed_seconds: Time since last classification for this track.

        Returns:
            Staff ID string, "staff_auto", or "visitor".
        """
        # Extract appearance features
        features = self.extractor.extract(frame, bbox)

        if features is not None:
            self._track_features[track_id] = features

            # Step 1: Check against staff registry
            matched_id = self.registry.match(features)
            if matched_id:
                self.registry.update_features(matched_id, features)
                self.registry.add_time(matched_id, elapsed_seconds)
                self._track_labels[track_id] = matched_id
                logger.debug("Track %d matched staff: %s", track_id, matched_id)
                return matched_id

        # Step 2: Accumulate time
        self._track_durations[track_id] = (
            self._track_durations.get(track_id, 0.0) + elapsed_seconds
        )

        # Step 3: Auto-classify by time
        if (
            self.config.auto_classify
            and self._track_durations[track_id] > self.config.time_threshold_seconds
            and self._track_labels.get(track_id) != self.STAFF_AUTO
        ):
            label = self._auto_register(track_id)
            return label

        # Return cached label if already classified
        return self._track_labels.get(track_id, self.VISITOR)

    def get_cached_label(self, track_id: int) -> str:
        """Return the last classification for a track without re-extracting features."""
        return self._track_labels.get(track_id, self.VISITOR)

    def add_time(self, track_id: int, elapsed_seconds: float) -> None:
        """Accumulate frame time for a track (called on frames where classify is skipped)."""
        self._track_durations[track_id] = (
            self._track_durations.get(track_id, 0.0) + elapsed_seconds
        )
        # Check auto-classify threshold even on non-classify frames
        if (
            self.config.auto_classify
            and self._track_durations[track_id] > self.config.time_threshold_seconds
            and self._track_labels.get(track_id, self.VISITOR) == self.VISITOR
        ):
            self._auto_register(track_id)

    def _auto_register(self, track_id: int) -> str:
        """Auto-register a long-present person as staff."""
        self._auto_id_counter += 1
        auto_id = f"staff_auto_{self._auto_id_counter}"

        features = self._track_features.get(track_id)
        if features is not None:
            self.registry.register(
                staff_id=auto_id,
                name=f"Auto-detected staff #{self._auto_id_counter}",
                features=features,
                manual=False,
            )
            logger.info(
                "Track %d auto-registered as staff: %s (%.0fs in frame)",
                track_id,
                auto_id,
                self._track_durations.get(track_id, 0),
            )

        self._track_labels[track_id] = auto_id
        return auto_id

    def cleanup_lost_tracks(self, active_track_ids: set[int]) -> None:
        """Remove data for tracks that are no longer active."""
        lost = set(self._track_durations) - active_track_ids
        for tid in lost:
            self._track_durations.pop(tid, None)
            self._track_labels.pop(tid, None)
            self._track_features.pop(tid, None)

    def get_track_duration(self, track_id: int) -> float:
        """Get cumulative time a track has been in frame."""
        return self._track_durations.get(track_id, 0.0)

    def is_staff(self, track_id: int) -> bool:
        """Check if a track is classified as staff."""
        label = self._track_labels.get(track_id, self.VISITOR)
        return label != self.VISITOR

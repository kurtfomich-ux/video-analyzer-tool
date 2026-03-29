"""Person tracking using YOLOv8 + ByteTrack integration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from analyzer.config import TrackingConfig


@dataclass
class TrackedPerson:
    """A tracked person with a stable ID across frames."""

    track_id: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    frame_number: int
    timestamp: float  # seconds from video start

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-center of bbox — best ground-position estimate."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class PersonTracker:
    """Combined detection + tracking using ultralytics built-in ByteTrack.

    Uses model.track(persist=True) to maintain stable track IDs across frames.
    Lower confidence threshold enables tracking of partial body detections.
    """

    def __init__(self, config: TrackingConfig):
        self.model = YOLO(config.model)
        self.config = config
        self._frame_count = 0

    def update(
        self, frame: np.ndarray, timestamp: float = 0.0
    ) -> list[TrackedPerson]:
        """Detect and track people in a frame.

        Args:
            frame: BGR image (numpy array).
            timestamp: Current time in seconds from video start.

        Returns:
            List of tracked persons with stable IDs.
        """
        self._frame_count += 1

        results = self.model.track(
            frame,
            persist=True,
            tracker=self.config.tracker,
            conf=self.config.confidence,
            iou=0.5,
            classes=self.config.classes,
            imgsz=self.config.imgsz,
            verbose=False,
        )

        tracked: list[TrackedPerson] = []

        for result in results:
            if result.boxes is None or result.boxes.id is None:
                continue

            boxes = result.boxes
            for i in range(len(boxes)):
                bbox = tuple(boxes.xyxy[i].cpu().numpy().tolist())
                track_id = int(boxes.id[i].cpu().numpy())
                conf = float(boxes.conf[i])
                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

                # Skip tiny detections
                if area < 1500:
                    continue

                tracked.append(
                    TrackedPerson(
                        track_id=track_id,
                        bbox=bbox,
                        confidence=conf,
                        frame_number=self._frame_count,
                        timestamp=timestamp,
                    )
                )

        return tracked

    def reset(self) -> None:
        """Reset tracker state (e.g., when switching video sources)."""
        self.model = YOLO(self.config.model)
        self._frame_count = 0

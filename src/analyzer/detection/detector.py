"""YOLOv8 person detection with support for partial body views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from analyzer.config import DetectionConfig


@dataclass
class Detection:
    """A single person detection."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int = 0  # always 0 (person)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-center of bbox — best ground-position estimate."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)


class PersonDetector:
    """Detect people in frames using YOLOv8.

    Uses a low confidence threshold (default 0.3) to catch partial body
    detections (legs, torso) that YOLO assigns lower confidence scores.
    A minimum bounding-box area filter removes tiny false positives.
    """

    def __init__(self, config: DetectionConfig):
        self.model = YOLO(config.model)
        self.config = config

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a single frame, return person detections."""
        results = self.model(
            frame,
            conf=self.config.confidence,
            iou=self.config.iou_threshold,
            classes=self.config.classes,
            imgsz=self.config.imgsz,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                bbox = tuple(box.xyxy[0].cpu().numpy().tolist())
                conf = float(box.conf[0])
                det = Detection(bbox=bbox, confidence=conf)
                # Filter tiny detections that are likely false positives
                if det.area >= self.config.min_bbox_area:
                    detections.append(det)

        return detections

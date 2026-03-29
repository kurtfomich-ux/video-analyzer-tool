"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class CameraConfig:
    source: str | int = 0
    resolution: tuple[int, int] = (1280, 720)
    fps: int = 15


@dataclass
class DetectionConfig:
    model: str = "yolov8m.pt"
    confidence: float = 0.3
    iou_threshold: float = 0.5
    classes: list[int] = field(default_factory=lambda: [0])
    imgsz: int = 640
    min_bbox_area: int = 1500


@dataclass
class TrackingConfig:
    tracker: str = "bytetrack.yaml"
    max_age: int = 90
    model: str = "yolov8m.pt"
    confidence: float = 0.3
    classes: list[int] = field(default_factory=lambda: [0])
    imgsz: int = 640


@dataclass
class StaffConfig:
    time_threshold_seconds: int = 300
    feature_match_threshold: float = 0.55
    registry_path: str = "data/staff_registry.json"
    auto_classify: bool = True
    classify_every_n_frames: int = 15
    max_feature_templates: int = 5


@dataclass
class ZoneDefinition:
    name: str
    points: list[tuple[int, int]]


@dataclass
class SchedulingConfig:
    enabled: bool = True
    idle_skip_seconds: float = 2.0       # seconds to skip when region is empty
    backtrack_max_seconds: float = 5.0   # max seconds to seek back
    exit_grace_seconds: float = 3.0      # empty time before switching to idle
    detection_region: list[tuple[int, int]] | None = None  # polygon ROI (None = full frame)
    tracking_sample_every_n: int = 1     # process every Nth frame during tracking


@dataclass
class ReportingConfig:
    log_dir: str = "logs/"
    log_interval_seconds: int = 60
    csv_export: bool = True


@dataclass
class AppConfig:
    camera: CameraConfig
    detection: DetectionConfig
    tracking: TrackingConfig
    staff: StaffConfig
    zones: dict[str, ZoneDefinition]
    scheduling: SchedulingConfig
    reporting: ReportingConfig


def load_config(path: str) -> AppConfig:
    """Load and validate configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    camera_raw = raw.get("camera", {})
    camera = CameraConfig(
        source=camera_raw.get("source", 0),
        resolution=tuple(camera_raw.get("resolution", [1280, 720])),
        fps=camera_raw.get("fps", 15),
    )

    det_raw = raw.get("detection", {})
    detection = DetectionConfig(
        model=det_raw.get("model", "yolov8m.pt"),
        confidence=det_raw.get("confidence", 0.3),
        iou_threshold=det_raw.get("iou_threshold", 0.5),
        classes=det_raw.get("classes", [0]),
        imgsz=det_raw.get("imgsz", 640),
        min_bbox_area=det_raw.get("min_bbox_area", 1500),
    )

    tracking = TrackingConfig(
        tracker=raw.get("tracking", {}).get("tracker", "bytetrack.yaml"),
        max_age=raw.get("tracking", {}).get("max_age", 90),
        model=detection.model,
        confidence=detection.confidence,
        classes=detection.classes,
        imgsz=detection.imgsz,
    )

    staff_raw = raw.get("staff", {})
    staff = StaffConfig(
        time_threshold_seconds=staff_raw.get("time_threshold_seconds", 300),
        feature_match_threshold=staff_raw.get("feature_match_threshold", 0.55),
        registry_path=staff_raw.get("registry_path", "data/staff_registry.json"),
        auto_classify=staff_raw.get("auto_classify", True),
        classify_every_n_frames=staff_raw.get("classify_every_n_frames", 15),
        max_feature_templates=staff_raw.get("max_feature_templates", 5),
    )

    zones_raw = raw.get("zones", {})
    zones: dict[str, ZoneDefinition] = {}
    for zone_key, zone_data in zones_raw.items():
        points = [tuple(p) for p in zone_data.get("points", [])]
        zones[zone_key] = ZoneDefinition(
            name=zone_data.get("name", zone_key),
            points=points,
        )

    sched_raw = raw.get("scheduling", {})
    det_region_raw = sched_raw.get("detection_region")
    det_region = (
        [tuple(p) for p in det_region_raw] if det_region_raw else None
    )
    scheduling = SchedulingConfig(
        enabled=sched_raw.get("enabled", True),
        idle_skip_seconds=sched_raw.get("idle_skip_seconds", 2.0),
        backtrack_max_seconds=sched_raw.get("backtrack_max_seconds", 5.0),
        exit_grace_seconds=sched_raw.get("exit_grace_seconds", 3.0),
        detection_region=det_region,
        tracking_sample_every_n=sched_raw.get("tracking_sample_every_n", 1),
    )

    rep_raw = raw.get("reporting", {})
    reporting = ReportingConfig(
        log_dir=rep_raw.get("log_dir", "logs/"),
        log_interval_seconds=rep_raw.get("log_interval_seconds", 60),
        csv_export=rep_raw.get("csv_export", True),
    )

    return AppConfig(
        camera=camera,
        detection=detection,
        tracking=tracking,
        staff=staff,
        zones=zones,
        scheduling=scheduling,
        reporting=reporting,
    )

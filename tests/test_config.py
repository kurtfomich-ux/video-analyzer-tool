"""Tests for configuration loading."""

from analyzer.config import load_config


def test_load_default_config(tmp_path):
    config_file = tmp_path / "test.yaml"
    config_file.write_text("""
camera:
  source: "test.mp4"
  resolution: [640, 480]
  fps: 10

detection:
  model: "yolov8n.pt"
  confidence: 0.25
  classes: [0]

tracking:
  tracker: "bytetrack.yaml"

staff:
  time_threshold_seconds: 120
  auto_classify: true

zones:
  register:
    name: "Register"
    points: [[0, 0], [100, 0], [100, 100], [0, 100]]

reporting:
  log_dir: "test_logs/"
""")
    config = load_config(str(config_file))

    assert config.camera.source == "test.mp4"
    assert config.camera.resolution == (640, 480)
    assert config.detection.confidence == 0.25
    assert config.staff.time_threshold_seconds == 120
    assert "register" in config.zones
    assert config.zones["register"].name == "Register"
    assert len(config.zones["register"].points) == 4


def test_load_config_defaults(tmp_path):
    """Config with minimal values should use defaults."""
    config_file = tmp_path / "minimal.yaml"
    config_file.write_text("camera:\n  source: 0\n")
    config = load_config(str(config_file))

    assert config.detection.confidence == 0.3
    assert config.staff.time_threshold_seconds == 300
    assert config.reporting.csv_export is True
    assert config.scheduling.enabled is True
    assert config.scheduling.idle_skip_seconds == 2.0


def test_load_scheduling_config(tmp_path):
    config_file = tmp_path / "sched.yaml"
    config_file.write_text("""
camera:
  source: "test.mp4"

scheduling:
  enabled: true
  idle_skip_seconds: 3.0
  backtrack_max_seconds: 4.0
  exit_grace_seconds: 2.0
  detection_region: [[0, 0], [640, 0], [640, 480], [0, 480]]
  tracking_sample_every_n: 2
""")
    config = load_config(str(config_file))

    assert config.scheduling.idle_skip_seconds == 3.0
    assert config.scheduling.backtrack_max_seconds == 4.0
    assert config.scheduling.detection_region is not None
    assert len(config.scheduling.detection_region) == 4
    assert config.scheduling.tracking_sample_every_n == 2

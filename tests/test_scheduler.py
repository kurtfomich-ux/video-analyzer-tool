"""Tests for adaptive frame scheduling logic."""

from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np

from analyzer.scheduling.frame_scheduler import (
    FrameScheduler,
    SchedulerConfig,
    SchedulerState,
)


def _make_cap_mock(total_frames=300, fps=15.0):
    """Create a mock cv2.VideoCapture."""
    cap = MagicMock()
    cap.get.side_effect = lambda prop: {
        5: fps,            # CAP_PROP_FPS
        7: total_frames,   # CAP_PROP_FRAME_COUNT
        1: 0,              # CAP_PROP_POS_FRAMES
        0: 0.0,            # CAP_PROP_POS_MSEC
    }.get(prop, 0)
    cap.isOpened.return_value = True
    return cap


def test_scheduler_starts_idle():
    cap = _make_cap_mock()
    config = SchedulerConfig(idle_skip_seconds=1.0)
    from analyzer.config import DetectionConfig
    det_config = DetectionConfig()

    with patch("analyzer.scheduling.frame_scheduler.PersonDetector"):
        scheduler = FrameScheduler(cap, config, det_config)

    assert scheduler.state == SchedulerState.IDLE


def test_scheduler_config_defaults():
    config = SchedulerConfig()
    assert config.idle_skip_seconds == 2.0
    assert config.backtrack_max_seconds == 5.0
    assert config.exit_grace_seconds == 3.0
    assert config.detection_region is None
    assert config.tracking_sample_every_n == 1


def test_scheduler_stats_initial():
    cap = _make_cap_mock()
    config = SchedulerConfig()
    from analyzer.config import DetectionConfig
    det_config = DetectionConfig()

    with patch("analyzer.scheduling.frame_scheduler.PersonDetector"):
        scheduler = FrameScheduler(cap, config, det_config)

    stats = scheduler.get_stats()
    assert stats["frames_processed"] == 0
    assert stats["frames_skipped"] == 0
    assert stats["state"] == "IDLE"


def test_tracking_state_transitions_on_empty():
    """When tracking and region goes empty for grace period, should go IDLE."""
    cap = _make_cap_mock(total_frames=1000, fps=15.0)

    # Make read() return blank frames
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    cap.read.return_value = (True, blank)
    cap.grab.return_value = True

    config = SchedulerConfig(exit_grace_seconds=1.0)
    from analyzer.config import DetectionConfig
    det_config = DetectionConfig()

    with patch("analyzer.scheduling.frame_scheduler.PersonDetector") as MockDet:
        mock_detector = MockDet.return_value
        mock_detector.detect.return_value = []  # always empty

        scheduler = FrameScheduler(cap, config, det_config)
        # Force into tracking state
        scheduler.state = SchedulerState.TRACKING
        scheduler._empty_streak = 0.0

        # Process enough frames for grace period to elapse
        for _ in range(20):
            info = scheduler._handle_tracking()
            if scheduler.state == SchedulerState.IDLE:
                break

        assert scheduler.state == SchedulerState.IDLE

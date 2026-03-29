"""Adaptive frame scheduling with skip-ahead and backward tracking.

Optimization strategy:
1. IDLE: No one in the detection region — skip forward by `idle_skip_seconds`.
2. PROBE: After a skip, run detection on the current frame.
   - If empty → stay IDLE, skip again.
   - If person detected → switch to BACKTRACK.
3. BACKTRACK: Seek backward frame-by-frame from the detection point to find
   the exact frame where the person first entered the detection region.
4. TRACKING: Process every frame (or every Nth for speed) while people are
   in the detection region.  When the region has been empty for
   `exit_grace_seconds`, switch back to IDLE.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto

import cv2
import numpy as np

from analyzer.config import DetectionConfig
from analyzer.detection.detector import PersonDetector

logger = logging.getLogger(__name__)


class SchedulerState(Enum):
    IDLE = auto()       # No one detected — skipping frames
    BACKTRACK = auto()  # Person found after skip — seeking backward
    TRACKING = auto()   # Actively tracking people in region


@dataclass
class SchedulerConfig:
    """Configuration for adaptive frame scheduling."""
    idle_skip_seconds: float = 2.0      # seconds to skip when region is empty
    backtrack_max_seconds: float = 5.0  # max seconds to backtrack
    exit_grace_seconds: float = 3.0     # seconds of empty before going idle
    detection_region: list[tuple[int, int]] | None = None  # polygon ROI, None = full frame
    tracking_sample_every_n: int = 1    # process every Nth frame during tracking


@dataclass
class FrameInfo:
    """Metadata for a retrieved frame."""
    frame: np.ndarray
    frame_number: int
    timestamp: float  # seconds from video start
    has_detections: bool = False


class FrameScheduler:
    """Controls which frames to process based on detection activity.

    Works with seekable video sources (files). For live streams (RTSP/webcam),
    backtracking is disabled and only forward skipping is used.
    """

    def __init__(
        self,
        cap: cv2.VideoCapture,
        scheduler_config: SchedulerConfig,
        detection_config: DetectionConfig,
    ):
        self.cap = cap
        self.config = scheduler_config
        self.detector = PersonDetector(detection_config)

        self.fps: float = cap.get(cv2.CAP_PROP_FPS) or 15.0
        self.total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.is_seekable: bool = self.total_frames > 0  # files are seekable, streams aren't

        self.state = SchedulerState.IDLE
        self._empty_streak: float = 0.0  # seconds since last detection
        self._skip_frames = int(self.config.idle_skip_seconds * self.fps)
        self._backtrack_max_frames = int(self.config.backtrack_max_seconds * self.fps)
        self._grace_frames = int(self.config.exit_grace_seconds * self.fps)

        # ROI mask for detection region
        self._roi_mask: np.ndarray | None = None
        self._frame_shape: tuple[int, int] | None = None

        # Stats
        self.frames_skipped: int = 0
        self.frames_processed: int = 0

    def _build_roi_mask(self, frame_shape: tuple[int, int]) -> np.ndarray | None:
        """Build a binary mask for the detection region polygon."""
        if self.config.detection_region is None:
            return None
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array(self.config.detection_region, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def _detect_in_region(self, frame: np.ndarray) -> bool:
        """Run detection only within the configured region of interest."""
        if self._roi_mask is None or self.config.detection_region is None:
            # Full frame detection
            detections = self.detector.detect(frame)
            return len(detections) > 0

        # Mask out everything outside the detection region
        # But we still send the full frame to YOLO — just filter results by ROI
        detections = self.detector.detect(frame)
        if not detections:
            return False

        # Check if any detection's foot-point falls within the ROI
        for det in detections:
            fx, fy = det.foot_point
            fx_int, fy_int = int(fx), int(fy)
            h, w = self._roi_mask.shape
            if 0 <= fy_int < h and 0 <= fx_int < w:
                if self._roi_mask[fy_int, fx_int] > 0:
                    return True
        return False

    def _current_frame_number(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

    def _current_timestamp(self) -> float:
        return self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def _seek_to_frame(self, frame_num: int) -> bool:
        """Seek to a specific frame number."""
        if not self.is_seekable:
            return False
        frame_num = max(0, min(frame_num, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        return True

    def _read_frame(self) -> FrameInfo | None:
        """Read the next frame from the video source."""
        ret, frame = self.cap.read()
        if not ret:
            return None

        frame_num = self._current_frame_number()
        timestamp = frame_num / self.fps

        # Lazily build ROI mask on first frame
        if self._frame_shape is None:
            self._frame_shape = frame.shape[:2]
            self._roi_mask = self._build_roi_mask(self._frame_shape)

        return FrameInfo(
            frame=frame,
            frame_number=frame_num,
            timestamp=timestamp,
        )

    def next_frame(self) -> FrameInfo | None:
        """Get the next frame to process according to the scheduling strategy.

        Returns:
            FrameInfo for the next frame to process, or None if video ended.
        """
        if self.state == SchedulerState.IDLE:
            return self._handle_idle()
        elif self.state == SchedulerState.BACKTRACK:
            # Backtracking is handled as a batch in _handle_idle
            # This shouldn't be called directly, but handle gracefully
            return self._handle_tracking()
        else:  # TRACKING
            return self._handle_tracking()

    def _handle_idle(self) -> FrameInfo | None:
        """IDLE state: skip ahead then probe for detections."""
        while True:
            # Skip forward
            if self.is_seekable:
                current = self._current_frame_number()
                target = current + self._skip_frames
                if target >= self.total_frames:
                    return None  # End of video
                self._seek_to_frame(target)
                self.frames_skipped += self._skip_frames
            else:
                # For live streams, just skip frames by reading and discarding
                for _ in range(self._skip_frames):
                    ret = self.cap.grab()
                    if not ret:
                        return None
                    self.frames_skipped += 1

            # Probe: read frame and check for detections
            info = self._read_frame()
            if info is None:
                return None

            has_people = self._detect_in_region(info.frame)

            if has_people:
                info.has_detections = True
                logger.info(
                    "Person detected at frame %d (%.1fs) — backtracking",
                    info.frame_number, info.timestamp,
                )
                # Backtrack to find entry point
                entry_frame = self._backtrack(info.frame_number)
                if entry_frame is not None:
                    info = entry_frame
                self.state = SchedulerState.TRACKING
                self._empty_streak = 0.0
                self.frames_processed += 1
                return info
            else:
                # Still empty, continue skipping
                logger.debug(
                    "Frame %d empty — skipping %.1fs",
                    info.frame_number, self.config.idle_skip_seconds,
                )
                continue

    def _backtrack(self, detection_frame: int) -> FrameInfo | None:
        """Seek backward to find the first frame where the person appeared.

        Uses binary-search-like approach: jump back by half the max backtrack
        window, check, narrow down.
        """
        if not self.is_seekable:
            return None

        earliest_frame = max(0, detection_frame - self._backtrack_max_frames)
        first_detection = detection_frame

        # Linear backward scan from detection point
        # Start from the furthest back and scan forward to find the first appearance
        self._seek_to_frame(earliest_frame)

        found_start = detection_frame  # default if backtrack fails
        scan_frame = earliest_frame

        while scan_frame < detection_frame:
            ret, frame = self.cap.read()
            if not ret:
                break
            scan_frame = self._current_frame_number()

            if self._detect_in_region(frame):
                found_start = scan_frame - 1  # previous frame was the last empty one
                logger.info(
                    "Backtrack: first detection at frame %d (%.1fs), "
                    "was detected at frame %d — recovered %.1fs",
                    found_start,
                    found_start / self.fps,
                    detection_frame,
                    (detection_frame - found_start) / self.fps,
                )
                # Seek to the first detection frame
                self._seek_to_frame(max(earliest_frame, found_start))
                info = self._read_frame()
                if info:
                    info.has_detections = True
                    return info
                break

        # If no earlier detection found, just return to the detection point
        self._seek_to_frame(detection_frame)
        return None

    def _handle_tracking(self) -> FrameInfo | None:
        """TRACKING state: process frames, watch for exit."""
        # Sample every Nth frame for speed
        if self.config.tracking_sample_every_n > 1:
            for _ in range(self.config.tracking_sample_every_n - 1):
                ret = self.cap.grab()
                if not ret:
                    return None
                self.frames_skipped += 1

        info = self._read_frame()
        if info is None:
            return None

        has_people = self._detect_in_region(info.frame)
        info.has_detections = has_people
        self.frames_processed += 1

        if has_people:
            self._empty_streak = 0.0
        else:
            self._empty_streak += (1.0 / self.fps) * self.config.tracking_sample_every_n
            if self._empty_streak >= self.config.exit_grace_seconds:
                logger.info(
                    "Region empty for %.1fs at frame %d — switching to IDLE",
                    self._empty_streak, info.frame_number,
                )
                self.state = SchedulerState.IDLE
                self._empty_streak = 0.0

        return info

    def get_stats(self) -> dict:
        """Return scheduling statistics."""
        total = self.frames_processed + self.frames_skipped
        savings = (self.frames_skipped / total * 100) if total > 0 else 0
        return {
            "state": self.state.name,
            "frames_processed": self.frames_processed,
            "frames_skipped": self.frames_skipped,
            "total_frames_seen": total,
            "compute_savings_pct": round(savings, 1),
        }

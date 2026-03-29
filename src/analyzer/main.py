"""Main entry point — orchestrates detection, tracking, classification, and reporting."""

from __future__ import annotations

import argparse
import logging
import sys

import cv2
import numpy as np

from analyzer.config import AppConfig, load_config
from analyzer.reporting.logger import AnalyticsLogger
from analyzer.reporting.session import SessionTracker
from analyzer.scheduling.frame_scheduler import (
    FrameScheduler,
    SchedulerConfig,
    SchedulerState,
)
from analyzer.staff.classifier import StaffClassifier
from analyzer.staff.features import AppearanceExtractor
from analyzer.staff.registry import StaffRegistry
from analyzer.tracking.tracker import PersonTracker
from analyzer.zones.monitor import ZoneMonitor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class VideoAnalyzer:
    """Main video analysis pipeline.

    Two modes of operation:
    - **Scheduled** (default): Uses FrameScheduler to skip empty periods and
      backtrack when a person first appears, saving compute.
    - **Continuous**: Processes every frame sequentially (scheduling.enabled=false).
    """

    def __init__(self, config: AppConfig):
        self.config = config

        # Core modules
        self.tracker = PersonTracker(config.tracking)
        self.extractor = AppearanceExtractor()
        self.registry = StaffRegistry(
            registry_path=config.staff.registry_path,
            feature_match_threshold=config.staff.feature_match_threshold,
            max_templates=config.staff.max_feature_templates,
        )
        self.classifier = StaffClassifier(config.staff, self.registry, self.extractor)
        self.zone_monitor = ZoneMonitor(config.zones)
        self.session_tracker = SessionTracker()
        self.analytics = AnalyticsLogger(config.reporting)

        self._seen_tracks: set[int] = set()

    def run(self, show_preview: bool = False) -> None:
        """Main processing loop — dispatches to scheduled or continuous mode."""
        cap = cv2.VideoCapture(self.config.camera.source)
        if not cap.isOpened():
            logger.error("Cannot open video source: %s", self.config.camera.source)
            sys.exit(1)

        try:
            if self.config.scheduling.enabled:
                self._run_scheduled(cap, show_preview)
            else:
                self._run_continuous(cap, show_preview)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()
            self._finalize_all()
            self.registry.save()

    # ------------------------------------------------------------------
    # Scheduled mode: skip empty periods, backtrack on first detection
    # ------------------------------------------------------------------

    def _run_scheduled(self, cap: cv2.VideoCapture, show_preview: bool) -> None:
        """Process video using adaptive frame scheduling.

        Flow:
        1. IDLE — region empty, scheduler skips ahead by idle_skip_seconds
        2. Person detected — scheduler backtracks to find exact entry frame
        3. TRACKING — every frame processed until region empty for exit_grace_seconds
        4. Back to IDLE
        """
        sched_cfg = SchedulerConfig(
            idle_skip_seconds=self.config.scheduling.idle_skip_seconds,
            backtrack_max_seconds=self.config.scheduling.backtrack_max_seconds,
            exit_grace_seconds=self.config.scheduling.exit_grace_seconds,
            detection_region=self.config.scheduling.detection_region,
            tracking_sample_every_n=self.config.scheduling.tracking_sample_every_n,
        )
        scheduler = FrameScheduler(cap, sched_cfg, self.config.detection)

        video_fps = cap.get(cv2.CAP_PROP_FPS) or self.config.camera.fps
        frame_time = 1.0 / video_fps
        classify_interval = self.config.staff.classify_every_n_frames
        report_every = int(video_fps * self.config.reporting.log_interval_seconds)

        frames_since_report = 0
        total_processed = 0

        logger.info(
            "Scheduled mode — skip %.1fs idle, backtrack up to %.1fs, "
            "grace %.1fs before idle",
            sched_cfg.idle_skip_seconds,
            sched_cfg.backtrack_max_seconds,
            sched_cfg.exit_grace_seconds,
        )

        while True:
            info = scheduler.next_frame()
            if info is None:
                break

            total_processed += 1
            frames_since_report += 1
            timestamp = info.timestamp

            # When scheduler transitions from IDLE to TRACKING after a backtrack,
            # we need to reset the tracker because YOLO ByteTrack state is stale
            # after seeking. We detect this by checking if frame numbers jumped.
            tracked_persons = self.tracker.update(info.frame, timestamp)
            active_ids = {p.track_id for p in tracked_persons}

            # Process tracked persons
            for person in tracked_persons:
                if total_processed % classify_interval == 0:
                    label = self.classifier.classify(
                        person.track_id, info.frame, person.bbox,
                        frame_time * classify_interval,
                    )
                else:
                    self.classifier.add_time(person.track_id, frame_time)
                    label = self.classifier.get_cached_label(person.track_id)

                zones = self.zone_monitor.check_zones(
                    person.track_id, person.bbox, frame_time,
                )
                zone_times = self.zone_monitor.get_zone_times(person.track_id)

                self.session_tracker.update(
                    person.track_id, label, timestamp, zone_times, frame_time,
                )

                if person.track_id not in self._seen_tracks:
                    self._seen_tracks.add(person.track_id)
                    self.analytics.log_person_entered(
                        person.track_id, label, person.confidence,
                    )

                if label != StaffClassifier.VISITOR and "cash_register" in zones:
                    cash_time = zone_times.get("cash_register", 0)
                    if cash_time > 0 and int(cash_time) % 60 == 0:
                        self.analytics.log_staff_at_register(label, cash_time)

            self._finalize_lost(active_ids)

            # When scheduler goes back to IDLE, reset tracker state for clean restart
            if scheduler.state == SchedulerState.IDLE:
                self.tracker.reset()

            # Periodic reporting
            if report_every > 0 and frames_since_report >= report_every:
                frames_since_report = 0
                self._log_periodic_report(total_processed, scheduler)

            # Preview
            if show_preview:
                preview = self._draw_preview(
                    info.frame, tracked_persons, scheduler,
                )
                cv2.imshow("Video Analyzer", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        # Final stats
        stats = scheduler.get_stats()
        logger.info(
            "Scheduling stats: processed %d, skipped %d, saved %.1f%% compute",
            stats["frames_processed"],
            stats["frames_skipped"],
            stats["compute_savings_pct"],
        )

    # ------------------------------------------------------------------
    # Continuous mode: process every frame (no skipping)
    # ------------------------------------------------------------------

    def _run_continuous(self, cap: cv2.VideoCapture, show_preview: bool) -> None:
        """Process every frame sequentially."""
        video_fps = cap.get(cv2.CAP_PROP_FPS) or self.config.camera.fps
        frame_time = 1.0 / video_fps
        classify_interval = self.config.staff.classify_every_n_frames
        report_interval_frames = int(video_fps * self.config.reporting.log_interval_seconds)

        frame_count = 0
        logger.info(
            "Continuous mode — source: %s, fps: %.1f",
            self.config.camera.source, video_fps,
        )

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            timestamp = frame_count * frame_time

            tracked_persons = self.tracker.update(frame, timestamp)
            active_ids = {p.track_id for p in tracked_persons}

            for person in tracked_persons:
                if frame_count % classify_interval == 0:
                    label = self.classifier.classify(
                        person.track_id, frame, person.bbox,
                        frame_time * classify_interval,
                    )
                else:
                    self.classifier.add_time(person.track_id, frame_time)
                    label = self.classifier.get_cached_label(person.track_id)

                zones = self.zone_monitor.check_zones(
                    person.track_id, person.bbox, frame_time,
                )
                zone_times = self.zone_monitor.get_zone_times(person.track_id)

                self.session_tracker.update(
                    person.track_id, label, timestamp, zone_times, frame_time,
                )

                if person.track_id not in self._seen_tracks:
                    self._seen_tracks.add(person.track_id)
                    self.analytics.log_person_entered(
                        person.track_id, label, person.confidence,
                    )

                if label != StaffClassifier.VISITOR and "cash_register" in zones:
                    cash_time = zone_times.get("cash_register", 0)
                    if cash_time > 0 and int(cash_time) % 60 == 0:
                        self.analytics.log_staff_at_register(label, cash_time)

            self._finalize_lost(active_ids)

            if report_interval_frames > 0 and frame_count % report_interval_frames == 0:
                active_sessions = self.session_tracker.get_active_sessions()
                self.analytics.log_zone_summary(active_sessions)
                visitors = self.session_tracker.get_visitor_count()
                staff = len(self.session_tracker.get_active_staff_sessions())
                logger.info(
                    "Frame %d | Active: %d staff, %d visitors | Total visitors: %d",
                    frame_count, staff, visitors,
                    self.session_tracker.get_total_visitor_count(),
                )

            if show_preview:
                preview = self._draw_preview(frame, tracked_persons)
                cv2.imshow("Video Analyzer", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        logger.info("Continuous mode complete. Processed %d frames.", frame_count)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _finalize_lost(self, active_ids: set[int]) -> None:
        """Finalize sessions for tracks that have been lost."""
        lost_ids = set(self.session_tracker.sessions.keys()) - active_ids
        for tid in lost_ids:
            session = self.session_tracker.finalize(tid)
            if session:
                self.analytics.log_person_left(session)
                zone_times = self.zone_monitor.cleanup_track(tid)
                logger.info(
                    "Track %d left (%s) — duration: %.1fs, zones: %s",
                    tid, session.label, session.total_duration, zone_times,
                )
        self.classifier.cleanup_lost_tracks(active_ids)

    def _finalize_all(self) -> None:
        """Finalize all remaining sessions and export."""
        for tid in list(self.session_tracker.sessions.keys()):
            session = self.session_tracker.finalize(tid)
            if session:
                self.analytics.log_person_left(session)

        all_sessions = self.session_tracker.get_all_completed()
        csv_path = self.analytics.export_sessions_csv(all_sessions)
        if csv_path:
            logger.info("Sessions exported to: %s", csv_path)

    def _log_periodic_report(self, total_processed: int, scheduler=None) -> None:
        active_sessions = self.session_tracker.get_active_sessions()
        self.analytics.log_zone_summary(active_sessions)
        visitors = self.session_tracker.get_visitor_count()
        staff = len(self.session_tracker.get_active_staff_sessions())
        msg = (
            f"Processed {total_processed} frames | "
            f"Active: {staff} staff, {visitors} visitors | "
            f"Total visitors: {self.session_tracker.get_total_visitor_count()}"
        )
        if scheduler:
            stats = scheduler.get_stats()
            msg += f" | Compute saved: {stats['compute_savings_pct']}%"
        logger.info(msg)

    def _draw_preview(
        self,
        frame: np.ndarray,
        tracked_persons,
        scheduler=None,
    ) -> np.ndarray:
        """Draw bounding boxes, labels, zones, and scheduling state on frame."""
        preview = self.zone_monitor.draw_zones(frame)

        # Draw detection region if configured
        if scheduler and scheduler.config.detection_region:
            pts = np.array(scheduler.config.detection_region, dtype=np.int32)
            cv2.polylines(preview, [pts], True, (0, 165, 255), 2)  # orange
            cv2.putText(
                preview, "Detection Region",
                (pts[0][0] + 5, pts[0][1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1,
            )

        for person in tracked_persons:
            x1, y1, x2, y2 = map(int, person.bbox)
            label = self.classifier.get_cached_label(person.track_id)
            is_staff = self.classifier.is_staff(person.track_id)
            duration = self.classifier.get_track_duration(person.track_id)

            color = (0, 0, 255) if is_staff else (255, 200, 0)
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)

            text = f"#{person.track_id} {label} ({duration:.0f}s)"
            cv2.putText(
                preview, text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )

        # Stats overlay
        visitors = self.session_tracker.get_visitor_count()
        staff_count = len(self.session_tracker.get_active_staff_sessions())
        stats_text = f"Staff: {staff_count} | Visitors: {visitors}"

        if scheduler:
            state_name = scheduler.state.name
            sched_stats = scheduler.get_stats()
            stats_text += f" | {state_name} | saved {sched_stats['compute_savings_pct']}%"

        cv2.putText(
            preview, stats_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )

        return preview

    def register_staff_interactive(self) -> None:
        """Interactive mode: click on a person in the video to register as staff."""
        cap = cv2.VideoCapture(self.config.camera.source)
        if not cap.isOpened():
            logger.error("Cannot open video source: %s", self.config.camera.source)
            sys.exit(1)

        selected_track: int | None = None

        def on_click(event, x, y, flags, param):
            nonlocal selected_track
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            for person in param.get("tracked", []):
                bx1, by1, bx2, by2 = map(int, person.bbox)
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    selected_track = person.track_id
                    break

        cv2.namedWindow("Staff Registration")
        callback_data: dict = {"tracked": []}
        cv2.setMouseCallback("Staff Registration", on_click, callback_data)

        logger.info("Staff registration mode. Click on a person to register. Press 'q' to quit.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            tracked_persons = self.tracker.update(frame)
            callback_data["tracked"] = tracked_persons

            preview = self.zone_monitor.draw_zones(frame)
            for person in tracked_persons:
                x1, y1, x2, y2 = map(int, person.bbox)
                cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 200, 0), 2)
                cv2.putText(
                    preview, f"#{person.track_id}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2,
                )

            if selected_track is not None:
                for person in tracked_persons:
                    if person.track_id == selected_track:
                        features = self.extractor.extract(frame, person.bbox)
                        if features is not None:
                            staff_id = f"staff_{selected_track}"
                            self.registry.register(
                                staff_id=staff_id,
                                name=f"Staff (registered from track #{selected_track})",
                                features=features,
                                manual=True,
                            )
                            self.registry.save()
                            logger.info("Registered staff: %s", staff_id)
                        break
                selected_track = None

            cv2.putText(
                preview,
                "Click on a person to register as staff. Press 'q' to quit.",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
            cv2.imshow("Staff Registration", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Flower Shop Video Analyzer — person detection, staff tracking, zone monitoring"
    )
    parser.add_argument(
        "--config", default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--source", default=None,
        help="Video source (overrides config). File path, RTSP URL, or camera index.",
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Show live preview with annotations",
    )
    parser.add_argument(
        "--register-staff", action="store_true",
        help="Interactive staff registration mode",
    )
    parser.add_argument(
        "--no-scheduling", action="store_true",
        help="Disable adaptive frame scheduling (process every frame)",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.source is not None:
        try:
            config.camera.source = int(args.source)
        except ValueError:
            config.camera.source = args.source

    if args.no_scheduling:
        config.scheduling.enabled = False

    analyzer = VideoAnalyzer(config)

    if args.register_staff:
        analyzer.register_staff_interactive()
    else:
        analyzer.run(show_preview=args.preview)


if __name__ == "__main__":
    main()

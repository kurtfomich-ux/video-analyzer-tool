"""Main entry point — orchestrates detection, tracking, classification, and reporting."""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2
import numpy as np

from analyzer.config import AppConfig, load_config
from analyzer.reporting.logger import AnalyticsLogger
from analyzer.reporting.session import SessionTracker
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

    Combines person detection/tracking, staff classification,
    zone monitoring, and analytics reporting.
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

        # Track which IDs we've already logged as "entered"
        self._seen_tracks: set[int] = set()

    def run(self, show_preview: bool = False) -> None:
        """Main processing loop.

        Args:
            show_preview: If True, show annotated video in a window.
        """
        cap = cv2.VideoCapture(self.config.camera.source)
        if not cap.isOpened():
            logger.error("Cannot open video source: %s", self.config.camera.source)
            sys.exit(1)

        video_fps = cap.get(cv2.CAP_PROP_FPS) or self.config.camera.fps
        frame_time = 1.0 / video_fps
        classify_interval = self.config.staff.classify_every_n_frames
        report_interval_frames = int(video_fps * self.config.reporting.log_interval_seconds)

        frame_count = 0
        logger.info(
            "Starting analysis — source: %s, fps: %.1f, classify every %d frames",
            self.config.camera.source, video_fps, classify_interval,
        )

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                timestamp = frame_count * frame_time

                # --- Step 1: Detect + Track ---
                tracked_persons = self.tracker.update(frame, timestamp)
                active_ids = {p.track_id for p in tracked_persons}

                # --- Step 2: Process each tracked person ---
                for person in tracked_persons:
                    # Classify (staff vs visitor)
                    if frame_count % classify_interval == 0:
                        label = self.classifier.classify(
                            person.track_id,
                            frame,
                            person.bbox,
                            frame_time * classify_interval,
                        )
                    else:
                        self.classifier.add_time(person.track_id, frame_time)
                        label = self.classifier.get_cached_label(person.track_id)

                    # Zone check
                    zones = self.zone_monitor.check_zones(
                        person.track_id, person.bbox, frame_time
                    )
                    zone_times = self.zone_monitor.get_zone_times(person.track_id)

                    # Update session
                    self.session_tracker.update(
                        person.track_id, label, timestamp, zone_times, frame_time
                    )

                    # Log new entries
                    if person.track_id not in self._seen_tracks:
                        self._seen_tracks.add(person.track_id)
                        self.analytics.log_person_entered(
                            person.track_id, label, person.confidence
                        )

                    # Log staff at cash register
                    if label != StaffClassifier.VISITOR and "cash_register" in zones:
                        cash_time = zone_times.get("cash_register", 0)
                        if cash_time > 0 and int(cash_time) % 60 == 0:
                            self.analytics.log_staff_at_register(label, cash_time)

                # --- Step 3: Finalize lost tracks ---
                self._finalize_lost(active_ids)

                # --- Step 4: Periodic reporting ---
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

                # --- Optional preview ---
                if show_preview:
                    preview = self._draw_preview(frame, tracked_persons)
                    cv2.imshow("Video Analyzer", preview)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()
            self._finalize_all()
            self.registry.save()
            logger.info("Analysis complete. Processed %d frames.", frame_count)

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

    def _draw_preview(self, frame: np.ndarray, tracked_persons) -> np.ndarray:
        """Draw bounding boxes, labels, and zones on frame."""
        preview = self.zone_monitor.draw_zones(frame)

        for person in tracked_persons:
            x1, y1, x2, y2 = map(int, person.bbox)
            label = self.classifier.get_cached_label(person.track_id)
            is_staff = self.classifier.is_staff(person.track_id)
            duration = self.classifier.get_track_duration(person.track_id)

            color = (0, 0, 255) if is_staff else (255, 200, 0)  # red=staff, blue=visitor
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)

            text = f"#{person.track_id} {label} ({duration:.0f}s)"
            cv2.putText(
                preview, text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )

        # Stats overlay
        visitors = self.session_tracker.get_visitor_count()
        staff_count = len(self.session_tracker.get_active_staff_sessions())
        stats = f"Staff: {staff_count} | Visitors: {visitors}"
        cv2.putText(
            preview, stats, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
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
            # Find which tracked person bbox contains the click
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
                # Find the person and register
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
    args = parser.parse_args()

    config = load_config(args.config)

    if args.source is not None:
        # Try to parse as int (webcam index)
        try:
            config.camera.source = int(args.source)
        except ValueError:
            config.camera.source = args.source

    analyzer = VideoAnalyzer(config)

    if args.register_staff:
        analyzer.register_staff_interactive()
    else:
        analyzer.run(show_preview=args.preview)


if __name__ == "__main__":
    main()

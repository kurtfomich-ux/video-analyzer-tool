"""Tests for staff classifier logic (with mocked feature extractor)."""

from unittest.mock import MagicMock

import numpy as np

from analyzer.config import StaffConfig
from analyzer.staff.classifier import StaffClassifier
from analyzer.staff.features import AppearanceExtractor
from analyzer.staff.registry import StaffRegistry


def _make_classifier(tmp_path, threshold_seconds=10):
    """Create a classifier with mocked feature extraction."""
    config = StaffConfig(
        time_threshold_seconds=threshold_seconds,
        feature_match_threshold=0.55,
        registry_path=str(tmp_path / "staff.json"),
        auto_classify=True,
        classify_every_n_frames=1,
        max_feature_templates=3,
    )
    registry = StaffRegistry(
        registry_path=config.registry_path,
        feature_match_threshold=config.feature_match_threshold,
        max_templates=config.max_feature_templates,
    )
    extractor = MagicMock(spec=AppearanceExtractor)
    # Return random but consistent features
    extractor.extract.return_value = np.random.randn(576).astype(np.float32)
    extractor.extract.return_value /= np.linalg.norm(extractor.extract.return_value)

    classifier = StaffClassifier(config, registry, extractor)
    return classifier, registry, extractor


def test_initial_classification_is_visitor(tmp_path):
    classifier, _, _ = _make_classifier(tmp_path)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100.0, 100.0, 200.0, 300.0)

    label = classifier.classify(1, frame, bbox, 1.0)
    assert label == "visitor"


def test_auto_classify_after_threshold(tmp_path):
    classifier, _, extractor = _make_classifier(tmp_path, threshold_seconds=5)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100.0, 100.0, 200.0, 300.0)

    # Simulate 6 seconds of presence
    for _ in range(6):
        label = classifier.classify(1, frame, bbox, 1.0)

    assert label != "visitor"
    assert label.startswith("staff_auto")


def test_registered_staff_matched(tmp_path):
    classifier, registry, extractor = _make_classifier(tmp_path)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100.0, 100.0, 200.0, 300.0)

    # Register staff with specific features
    staff_feat = np.random.randn(576).astype(np.float32)
    staff_feat /= np.linalg.norm(staff_feat)
    registry.register("staff_anna", "Anna", staff_feat, manual=True)

    # Make extractor return very similar features
    extractor.extract.return_value = staff_feat + np.random.randn(576).astype(np.float32) * 0.01
    extractor.extract.return_value /= np.linalg.norm(extractor.extract.return_value)

    label = classifier.classify(1, frame, bbox, 1.0)
    assert label == "staff_anna"


def test_cleanup_lost_tracks(tmp_path):
    classifier, _, _ = _make_classifier(tmp_path)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100.0, 100.0, 200.0, 300.0)

    classifier.classify(1, frame, bbox, 1.0)
    classifier.classify(2, frame, bbox, 1.0)

    classifier.cleanup_lost_tracks({2})
    assert classifier.get_track_duration(1) == 0.0
    assert classifier.get_track_duration(2) == 1.0

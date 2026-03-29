"""Tests for staff registry persistence."""

import numpy as np

from analyzer.staff.registry import StaffRegistry


def test_register_and_match(tmp_path):
    path = str(tmp_path / "staff.json")
    registry = StaffRegistry(path, feature_match_threshold=0.5)

    features = np.random.randn(576).astype(np.float32)
    features /= np.linalg.norm(features)

    registry.register("staff_1", "Alice", features, manual=True)

    # Should match with the same features
    matched = registry.match(features)
    assert matched == "staff_1"

    # Should not match with random features
    random_feat = np.random.randn(576).astype(np.float32)
    random_feat /= np.linalg.norm(random_feat)
    assert registry.match(random_feat) is None


def test_persistence(tmp_path):
    path = str(tmp_path / "staff.json")

    # Register
    reg1 = StaffRegistry(path, feature_match_threshold=0.5)
    features = np.random.randn(576).astype(np.float32)
    features /= np.linalg.norm(features)
    reg1.register("staff_1", "Alice", features, manual=True)
    reg1.save()

    # Reload
    reg2 = StaffRegistry(path, feature_match_threshold=0.5)
    assert "staff_1" in reg2.entries
    assert reg2.entries["staff_1"].name == "Alice"

    # Should still match
    matched = reg2.match(features)
    assert matched == "staff_1"


def test_feature_template_limit(tmp_path):
    path = str(tmp_path / "staff.json")
    registry = StaffRegistry(path, max_templates=3)

    base = np.random.randn(576).astype(np.float32)
    base /= np.linalg.norm(base)
    registry.register("staff_1", "Bob", base)

    # Add more templates
    for _ in range(5):
        feat = base + np.random.randn(576).astype(np.float32) * 0.01
        feat /= np.linalg.norm(feat)
        registry.update_features("staff_1", feat)

    assert len(registry.entries["staff_1"].feature_templates) == 3

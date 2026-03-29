"""Staff registry — persistent storage of staff appearance data."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analyzer.staff.features import AppearanceExtractor


@dataclass
class StaffEntry:
    """Registered staff member with appearance features."""

    staff_id: str
    name: str
    feature_templates: list[np.ndarray] = field(default_factory=list)
    avg_features: np.ndarray | None = None
    registered_at: str = ""
    manually_registered: bool = False
    total_time_seen: float = 0.0  # cumulative seconds across sessions

    def update_avg(self) -> None:
        """Recompute average feature vector from templates."""
        if not self.feature_templates:
            return
        stacked = np.stack(self.feature_templates)
        avg = stacked.mean(axis=0)
        norm = np.linalg.norm(avg)
        if norm > 0:
            avg = avg / norm
        self.avg_features = avg


class StaffRegistry:
    """Persistent registry of staff members with appearance features.

    Staff entries are saved as JSON with feature vectors encoded as base64.
    Supports both manual registration and auto-registration from long-present tracks.
    """

    def __init__(self, registry_path: str, feature_match_threshold: float = 0.55,
                 max_templates: int = 5):
        self.registry_path = Path(registry_path)
        self.feature_match_threshold = feature_match_threshold
        self.max_templates = max_templates
        self.entries: dict[str, StaffEntry] = {}
        self._load()

    def register(self, staff_id: str, name: str, features: np.ndarray,
                 manual: bool = False) -> StaffEntry:
        """Register a new staff member or update existing."""
        if staff_id in self.entries:
            entry = self.entries[staff_id]
            self._add_template(entry, features)
            return entry

        entry = StaffEntry(
            staff_id=staff_id,
            name=name,
            feature_templates=[features.copy()],
            avg_features=features.copy(),
            registered_at=datetime.now(timezone.utc).isoformat(),
            manually_registered=manual,
        )
        self.entries[staff_id] = entry
        self.save()
        return entry

    def match(self, features: np.ndarray) -> str | None:
        """Match feature vector against all registered staff.

        Returns:
            staff_id of the best match above threshold, or None.
        """
        best_score = 0.0
        best_id = None

        for sid, entry in self.entries.items():
            if entry.avg_features is None:
                continue
            score = AppearanceExtractor.compare(features, entry.avg_features)
            if score > self.feature_match_threshold and score > best_score:
                best_score = score
                best_id = sid

        return best_id

    def update_features(self, staff_id: str, new_features: np.ndarray) -> None:
        """Add a new feature template for a staff member (keeps a rolling window)."""
        entry = self.entries.get(staff_id)
        if entry is None:
            return
        self._add_template(entry, new_features)

    def add_time(self, staff_id: str, seconds: float) -> None:
        """Add observed time for a staff member."""
        if staff_id in self.entries:
            self.entries[staff_id].total_time_seen += seconds

    def _add_template(self, entry: StaffEntry, features: np.ndarray) -> None:
        """Add feature template, maintaining max count."""
        entry.feature_templates.append(features.copy())
        if len(entry.feature_templates) > self.max_templates:
            entry.feature_templates.pop(0)
        entry.update_avg()

    def save(self) -> None:
        """Persist registry to JSON."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        for sid, entry in self.entries.items():
            templates_b64 = [
                base64.b64encode(t.tobytes()).decode() for t in entry.feature_templates
            ]
            avg_b64 = (
                base64.b64encode(entry.avg_features.tobytes()).decode()
                if entry.avg_features is not None
                else None
            )
            feat_dim = entry.feature_templates[0].shape[0] if entry.feature_templates else 0
            data[sid] = {
                "name": entry.name,
                "feature_templates": templates_b64,
                "avg_features": avg_b64,
                "feature_dim": feat_dim,
                "registered_at": entry.registered_at,
                "manually_registered": entry.manually_registered,
                "total_time_seen": entry.total_time_seen,
            }
        with open(self.registry_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self) -> None:
        """Load registry from JSON if it exists."""
        if not self.registry_path.exists():
            return
        with open(self.registry_path) as f:
            data = json.load(f)

        for sid, d in data.items():
            feat_dim = d.get("feature_dim", 576)
            templates = [
                np.frombuffer(base64.b64decode(b), dtype=np.float32).reshape(feat_dim)
                for b in d.get("feature_templates", [])
            ]
            avg = None
            if d.get("avg_features"):
                avg = np.frombuffer(
                    base64.b64decode(d["avg_features"]), dtype=np.float32
                ).reshape(feat_dim)

            entry = StaffEntry(
                staff_id=sid,
                name=d["name"],
                feature_templates=templates,
                avg_features=avg,
                registered_at=d.get("registered_at", ""),
                manually_registered=d.get("manually_registered", False),
                total_time_seen=d.get("total_time_seen", 0.0),
            )
            self.entries[sid] = entry

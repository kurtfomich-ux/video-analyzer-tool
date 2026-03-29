"""Appearance feature extraction for person re-identification."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision import models, transforms


class AppearanceExtractor:
    """Extract appearance feature vectors from person crops for re-identification.

    Uses MobileNetV3-Small with the classification head removed as a lightweight
    feature extractor. Produces L2-normalized 576-d vectors suitable for cosine
    similarity matching.

    For a flower shop, staff typically wear consistent clothing (aprons, uniforms),
    so even simple features provide reliable matching.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),  # standard ReID input size
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _build_model(self) -> torch.nn.Module:
        """Load MobileNetV3-Small without classification head."""
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        # Remove classifier, keep features + avgpool
        model = torch.nn.Sequential(
            backbone.features,
            backbone.avgpool,
            torch.nn.Flatten(),
        )
        model.to(self.device)
        model.eval()
        return model

    def extract(self, frame: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
        """Extract appearance features from a person crop.

        Args:
            frame: Full BGR frame.
            bbox: Person bounding box (x1, y1, x2, y2).

        Returns:
            L2-normalized feature vector, or None if crop is invalid.
        """
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 - x1 < 10 or y2 - y1 < 10:
            return None

        crop = frame[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        tensor = self.transform(crop_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model(tensor)

        feat = features.squeeze().cpu().numpy()
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm
        return feat

    @staticmethod
    def compare(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
        """Cosine similarity between two L2-normalized feature vectors."""
        return float(np.dot(feat_a, feat_b))

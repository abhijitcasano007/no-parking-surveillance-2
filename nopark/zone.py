"""The no-parking zone: a polygon stored in normalised (0-1) coordinates.

Normalised points mean the same zone.json works for a 720p recording and a
1080p live stream, as long as the camera hasn't moved.
"""
from __future__ import annotations

import json

import cv2
import numpy as np


class Zone:
    def __init__(self, norm_points: list[list[float]]):
        if len(norm_points) < 3:
            raise ValueError("A zone needs at least 3 points")
        self.norm_points = [(float(x), float(y)) for x, y in norm_points]
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def polygon(self, width: int, height: int) -> np.ndarray:
        """Zone polygon in pixel coordinates for a frame of this size."""
        key = (width, height)
        if key not in self._cache:
            pts = [(x * width, y * height) for x, y in self.norm_points]
            self._cache[key] = np.array(pts, dtype=np.int32)
        return self._cache[key]

    def contains(self, point: tuple[float, float], width: int, height: int) -> bool:
        poly = self.polygon(width, height)
        return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0

    def read_area(self, width: int, height: int, margin: float) -> np.ndarray:
        """The zone grown by `margin` (0.5 = 50% bigger) around its centre.
        Plates are read in this area so they're caught while vehicles approach."""
        key = (width, height, round(margin, 3))
        if key not in self._cache:
            poly = self.polygon(width, height).astype(np.float32)
            centre = poly.mean(axis=0)
            grown = centre + (poly - centre) * (1.0 + margin)
            grown[:, 0] = np.clip(grown[:, 0], 0, width - 1)
            grown[:, 1] = np.clip(grown[:, 1], 0, height - 1)
            self._cache[key] = grown.astype(np.int32)
        return self._cache[key]

    def in_read_area(self, point: tuple[float, float], width: int, height: int, margin: float) -> bool:
        poly = self.read_area(width, height, margin)
        return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0

    @classmethod
    def load(cls, path: str) -> "Zone":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["points"])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"points": [list(p) for p in self.norm_points]}, f, indent=2)


def anchor_point(bbox: tuple[int, int, int, int], mode: str = "center") -> tuple[float, float]:
    """Point used to decide if a vehicle is inside the zone.

    "center" suits high camera angles (signboard / balcony).
    "bottom" (where the wheels touch the road) suits eye-level cameras.
    """
    x1, y1, x2, y2 = bbox
    if mode == "bottom":
        return ((x1 + x2) / 2, y2)
    return ((x1 + x2) / 2, (y1 + y2) / 2)

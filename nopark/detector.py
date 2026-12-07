"""Vehicle detection (YOLO) + tracking (ByteTrack) via Ultralytics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    track_id: int
    cls: int
    label: str
    conf: float
    bbox: tuple[int, int, int, int]


class VehicleTracker:
    """Detects vehicles and gives each one a stable ID across frames."""

    def __init__(self, model_path: str, classes: list[int] | None, conf: float = 0.35,
                 imgsz: int = 640, device: str | int = "cpu", tracker: str = "bytetrack.yaml"):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.classes = classes
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.tracker = tracker

    def track(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.track(frame, persist=True, tracker=self.tracker, classes=self.classes,
                             conf=self.conf, imgsz=self.imgsz, device=self.device,
                             verbose=False)[0]
        boxes = r.boxes
        if boxes is None or boxes.id is None:
            return []
        out = []
        for xyxy, tid, c, cf in zip(boxes.xyxy.cpu().numpy(), boxes.id.int().cpu().tolist(),
                                    boxes.cls.int().cpu().tolist(), boxes.conf.cpu().tolist()):
            out.append(Detection(int(tid), int(c), r.names[int(c)], float(cf),
                                 tuple(int(v) for v in xyxy)))
        return out


class VehicleDetector:
    """Plain detection without tracking - used on the high-res photo."""

    def __init__(self, model_path: str, classes: list[int] | None, conf: float = 0.35,
                 device: str | int = "cpu"):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.classes = classes
        self.conf = conf
        self.device = device

    def detect(self, image: np.ndarray, imgsz: int = 1280) -> list[tuple[int, int, int, int]]:
        r = self.model.predict(image, classes=self.classes, conf=self.conf, imgsz=imgsz,
                               device=self.device, verbose=False)[0]
        if r.boxes is None:
            return []
        return [tuple(int(v) for v in b) for b in r.boxes.xyxy.cpu().numpy()]


def crop(frame: np.ndarray, bbox: tuple[int, int, int, int], pad: float = 0.05) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = int(pad * (x2 - x1)), int(pad * (y2 - y1))
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    return frame[y1:y2, x1:x2].copy()


def match_in_photo(photo_boxes: list[tuple[int, int, int, int]], photo_shape: tuple,
                   stream_bbox: tuple[int, int, int, int], stream_shape: tuple,
                   max_dist: float = 0.15) -> tuple[int, int, int, int] | None:
    """Find the same vehicle in the high-res photo by comparing normalised centres
    (the photo and the video stream have different resolutions)."""
    sh, sw = stream_shape[:2]
    ph, pw = photo_shape[:2]
    x1, y1, x2, y2 = stream_bbox
    target = ((x1 + x2) / 2 / sw, (y1 + y2) / 2 / sh)
    best, best_d = None, None
    for b in photo_boxes:
        c = ((b[0] + b[2]) / 2 / pw, (b[1] + b[3]) / 2 / ph)
        d = ((c[0] - target[0]) ** 2 + (c[1] - target[1]) ** 2) ** 0.5
        if d <= max_dist and (best_d is None or d < best_d):
            best, best_d = b, d
    return best

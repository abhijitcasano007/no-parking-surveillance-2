"""Drawing helpers for the live window and the evidence images."""
from __future__ import annotations

import cv2
import numpy as np

GREEN = (80, 200, 80)
AMBER = (0, 180, 255)
RED = (40, 40, 230)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def _scale(frame: np.ndarray) -> float:
    return max(0.5, frame.shape[1] / 1280)


def draw_zone(frame: np.ndarray, polygon: np.ndarray, color=RED, alpha: float = 0.18) -> None:
    layer = frame.copy()
    cv2.fillPoly(layer, [polygon], color)
    cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, dst=frame)
    cv2.polylines(frame, [polygon], True, color, max(1, int(2 * _scale(frame))))


def draw_box(frame: np.ndarray, bbox, color, text: str = "", thickness: int = 2) -> None:
    s = _scale(frame)
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(thickness if thickness < 2 else 2, int(thickness * s)))
    if text:
        fs = 0.55 * s
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 6
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(frame, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, WHITE,
                    max(1, int(1.5 * s)), cv2.LINE_AA)


def draw_banner(frame: np.ndarray, text: str, color=BLACK) -> None:
    s = _scale(frame)
    fs = 0.6 * s
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    pad = int(8 * s)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], th + 2 * pad), color, -1)
    cv2.putText(frame, text, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, fs, WHITE,
                max(1, int(1.5 * s)), cv2.LINE_AA)

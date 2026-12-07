"""Indian number plate reading (ANPR).

Steps:
  1. Find the plate inside the vehicle crop (custom YOLO plate model if you have
     one, otherwise let EasyOCR search the whole vehicle crop).
  2. Clean up the image (grayscale, upscale, contrast boost).
  3. OCR it with EasyOCR.
  4. Fix common OCR mix-ups (O/0, I/1, B/8 ...) based on position.
  5. Keep only text that matches a real Indian plate format.
  6. Vote across many frames and keep the most common reading.
"""
from __future__ import annotations

import os
import re
import threading
from collections import Counter, defaultdict

import cv2
import numpy as np

ALLOWED_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# State / UT codes used on Indian plates.
STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP",
    "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL",
    "OD", "OR", "PB", "PY", "RJ", "SK", "TG", "TN", "TR", "TS", "UA", "UK", "UP", "WB",
}

# Letter that OCR confused for a digit, and the other way round.
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1",
            "Z": "2", "S": "5", "B": "8", "G": "6"}
TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}

MAX_FIXES = 2  # more corrections than this = probably not a plate


def clean_text(raw: str) -> str:
    text = re.sub(r"[^A-Z0-9]", "", raw.upper())
    # High-security plates have "IND" printed on them.
    if text.startswith("IND"):
        text = text[3:]
    if text.endswith("IND"):
        text = text[:-3]
    return text


def _coerce(segment: str, kind: str) -> tuple[str, int] | None:
    """Force a segment to be all letters ('A') or all digits ('D')."""
    out, fixes = [], 0
    for ch in segment:
        if kind == "A":
            if ch.isalpha():
                out.append(ch)
            elif ch in TO_ALPHA:
                out.append(TO_ALPHA[ch])
                fixes += 1
            else:
                return None
        else:
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT:
                out.append(TO_DIGIT[ch])
                fixes += 1
            else:
                return None
    return "".join(out), fixes


def _coerce_parts(parts: list[tuple[str, str]]) -> tuple[str, int] | None:
    text, fixes = "", 0
    for segment, kind in parts:
        res = _coerce(segment, kind)
        if res is None:
            return None
        text += res[0]
        fixes += res[1]
    return text, fixes


def normalize_plate(raw: str) -> str | None:
    """Return a valid Indian plate string, or None if `raw` can't be one.

    Normal:    KA 01 AB 1234   -> 2 letters, 1-2 digits, 0-3 letters, 4 digits
    BH series: 22 BH 1234 AA   -> 2 digits, BH, 4 digits, 1-2 letters
    """
    t = clean_text(raw)
    n = len(t)
    candidates: list[tuple[str, int]] = []

    for d in (1, 2):
        a = n - 6 - d
        if 0 <= a <= 3:
            parts = [(t[:2], "A"), (t[2:2 + d], "D"), (t[2 + d:2 + d + a], "A"), (t[2 + d + a:], "D")]
            res = _coerce_parts(parts)
            if res and res[0][:2] in STATE_CODES:
                candidates.append(res)

    if n in (9, 10):
        parts = [(t[:2], "D"), (t[2:4], "A"), (t[4:8], "D"), (t[8:], "A")]
        res = _coerce_parts(parts)
        if res and res[0][2:4] == "BH":
            candidates.append(res)

    candidates = [c for c in candidates if c[1] <= MAX_FIXES]
    if not candidates:
        return None
    return min(candidates, key=lambda c: c[1])[0]


def _reading_order(results: list) -> list:
    """Sort OCR boxes line by line (top to bottom), left to right inside a line.
    Needed for two-line plates (most bikes)."""
    items = []
    for box, text, conf in results:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append({"text": text, "conf": float(conf), "cy": (min(ys) + max(ys)) / 2,
                      "h": max(ys) - min(ys), "x": min(xs)})
    items.sort(key=lambda i: i["cy"])
    lines: list[list[dict]] = []
    for item in items:
        if lines and abs(item["cy"] - lines[-1][0]["cy"]) < 0.5 * max(item["h"], lines[-1][0]["h"]):
            lines[-1].append(item)
        else:
            lines.append([item])
    ordered = []
    for line in lines:
        ordered.extend(sorted(line, key=lambda i: i["x"]))
    return ordered


def best_plate_from_ocr(results: list) -> tuple[str, float] | None:
    """Pick the best valid plate from raw EasyOCR results [(box, text, conf), ...].
    Tries each piece alone, neighbouring pieces joined, and everything joined."""
    items = _reading_order(results)
    candidates = []
    for i, it in enumerate(items):
        candidates.append((it["text"], it["conf"]))
        if i + 1 < len(items):
            nxt = items[i + 1]
            candidates.append((it["text"] + nxt["text"], (it["conf"] + nxt["conf"]) / 2))
    if len(items) > 2:
        candidates.append(("".join(i["text"] for i in items),
                           sum(i["conf"] for i in items) / len(items)))

    best = None
    for text, conf in candidates:
        plate = normalize_plate(text)
        if plate and (best is None or conf > best[1]):
            best = (plate, conf)
    return best


def preprocess(img: np.ndarray, target_width: int, max_width: int | None = None) -> np.ndarray:
    """Grayscale + resize + contrast boost. Small crops are upscaled to target_width;
    huge crops (4K video) are shrunk to max_width, because OCR time grows with size."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    if w < target_width:
        scale = min(4.0, target_width / max(w, 1))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif max_width and w > max_width:
        scale = max_width / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


class PlateReader:
    def __init__(self, plate_model: str | None = None, use_gpu: bool = False, conf: float = 0.25):
        self.use_gpu = use_gpu
        self.conf = conf
        self._ocr = None
        self._lock = threading.Lock()  # OCR/YOLO objects aren't thread-safe
        self._plate_det = None
        if plate_model and os.path.exists(plate_model):
            from ultralytics import YOLO
            self._plate_det = YOLO(plate_model)
            print(f"[plates] Using plate detector: {plate_model}")
        else:
            print("[plates] No plate model found - OCR will search the whole vehicle crop "
                  "(works, but a trained plate model is more accurate).")

    @property
    def ocr(self):
        if self._ocr is None:
            import easyocr
            self._ocr = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)
        return self._ocr

    def _find_plate(self, vehicle: np.ndarray) -> np.ndarray | None:
        if self._plate_det is None:
            return None
        res = self._plate_det.predict(vehicle, conf=self.conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        i = int(res.boxes.conf.argmax())
        x1, y1, x2, y2 = res.boxes.xyxy[i].cpu().numpy().astype(int)
        h, w = vehicle.shape[:2]
        pad_x, pad_y = int(0.05 * (x2 - x1)), int(0.1 * (y2 - y1))
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        return vehicle[y1:y2, x1:x2]

    def read(self, vehicle: np.ndarray) -> tuple[str, float] | None:
        """Read a plate from a vehicle crop. Returns (plate, confidence) or None."""
        if vehicle is None or vehicle.size == 0:
            return None
        with self._lock:
            plate_img = self._find_plate(vehicle)
            if plate_img is not None and plate_img.size:
                img = preprocess(plate_img, target_width=320, max_width=640)
            else:
                img = preprocess(vehicle, target_width=640, max_width=1000)
            results = self.ocr.readtext(img, allowlist=ALLOWED_CHARS, detail=1, paragraph=False)
        return best_plate_from_ocr(results)


class PlateVotes:
    """Collects plate readings per vehicle and returns the most common one."""

    def __init__(self):
        self.votes: dict[int, Counter] = defaultdict(Counter)
        self.conf: dict[tuple[int, str], float] = {}

    def add(self, track_id: int, plate: str, conf: float) -> None:
        self.votes[track_id][plate] += 1
        key = (track_id, plate)
        self.conf[key] = max(self.conf.get(key, 0.0), conf)

    def best(self, track_id: int, min_votes: int = 1) -> tuple[str, int, float] | None:
        counter = self.votes.get(track_id)
        if not counter:
            return None
        plate, count = counter.most_common(1)[0]
        if count < min_votes:
            return None
        return plate, count, self.conf.get((track_id, plate), 0.0)

    def count(self, track_id: int, plate: str | None) -> int:
        if plate is None:
            return 0
        return self.votes.get(track_id, Counter()).get(plate, 0)

    def rename(self, old_id: int, new_id: int) -> None:
        if old_id in self.votes:
            self.votes[new_id].update(self.votes.pop(old_id))
            for (tid, plate), c in list(self.conf.items()):
                if tid == old_id:
                    self.conf[(new_id, plate)] = max(self.conf.get((new_id, plate), 0.0), c)
                    del self.conf[(tid, plate)]

    def prune(self, keep_ids: set[int]) -> None:
        for tid in list(self.votes):
            if tid not in keep_ids:
                del self.votes[tid]
        for key in list(self.conf):
            if key[0] not in keep_ids:
                del self.conf[key]

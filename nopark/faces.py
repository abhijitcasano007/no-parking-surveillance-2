"""Face matching against the registered-people database (OpenCV YuNet + SFace).

Only used when a rider's face is visible (no helmet / open helmet). A match
needs a high similarity score AND to be seen in several frames, to avoid
messaging the wrong person.
"""
from __future__ import annotations

import os
import threading
from collections import defaultdict

import cv2
import numpy as np

DETECT_MODEL = "models/face_detection_yunet_2023mar.onnx"
RECOGNIZE_MODEL = "models/face_recognition_sface_2021dec.onnx"


class FaceEngine:
    """Finds faces in an image and turns each into a 128-number embedding."""

    def __init__(self, detect_model: str = DETECT_MODEL, recognize_model: str = RECOGNIZE_MODEL,
                 score_threshold: float = 0.8):
        if not (os.path.exists(detect_model) and os.path.exists(recognize_model)):
            raise FileNotFoundError(f"Face models not found ({detect_model}, {recognize_model})")
        self.detector = cv2.FaceDetectorYN.create(detect_model, "", (320, 320), score_threshold)
        self.recognizer = cv2.FaceRecognizerSF.create(recognize_model, "")
        self._lock = threading.Lock()

    def faces(self, image: np.ndarray, max_width: int = 1280) -> list[tuple[np.ndarray, int]]:
        """Return [(embedding, face_width_px), ...] for every face in the image."""
        h, w = image.shape[:2]
        scale = min(1.0, max_width / max(w, 1))
        small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
        out = []
        with self._lock:
            self.detector.setInputSize((small.shape[1], small.shape[0]))
            _, found = self.detector.detect(small)
            if found is None:
                return out
            for f in found:
                f = f.copy()
                f[:14] /= scale  # back to full-resolution coordinates
                aligned = self.recognizer.alignCrop(image, f)
                emb = self.recognizer.feature(aligned).flatten().astype(np.float32)
                out.append((emb, int(f[2])))
        return out

    def largest_face(self, image: np.ndarray) -> np.ndarray | None:
        found = self.faces(image, max_width=1920)
        if not found:
            return None
        return max(found, key=lambda x: x[1])[0]

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        a = a / (np.linalg.norm(a) + 1e-9)
        b = b / (np.linalg.norm(b) + 1e-9)
        return float(np.dot(a, b))


def best_match(embedding: np.ndarray, known: dict[str, np.ndarray],
               threshold: float) -> tuple[str, float] | None:
    """Compare one face with every registered person (each may have several
    enrolled photos). Returns (person_id, score) if the best score passes."""
    best_id, best_score = None, -1.0
    for pid, embs in known.items():
        for e in np.atleast_2d(embs):
            s = FaceEngine.similarity(embedding, e)
            if s > best_score:
                best_id, best_score = pid, s
    if best_id is not None and best_score >= threshold:
        return best_id, best_score
    return None


class FaceVotes:
    """Counts face matches per tracked vehicle across frames."""

    def __init__(self):
        self.counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.scores: dict[tuple[int, str], float] = {}

    def add(self, track_id: int, person_id: str, score: float) -> None:
        self.counts[track_id][person_id] += 1
        key = (track_id, person_id)
        self.scores[key] = max(self.scores.get(key, 0.0), score)

    def best(self, track_id: int, min_matches: int = 2) -> tuple[str, int, float] | None:
        c = self.counts.get(track_id)
        if not c:
            return None
        pid, n = max(c.items(), key=lambda kv: kv[1])
        if n < min_matches:
            return None
        return pid, n, self.scores.get((track_id, pid), 0.0)

    def rename(self, old_id: int, new_id: int) -> None:
        if old_id in self.counts:
            for pid, n in self.counts.pop(old_id).items():
                self.counts[new_id][pid] += n
                key = (new_id, pid)
                self.scores[key] = max(self.scores.get(key, 0.0), self.scores.pop((old_id, pid), 0.0))

    def prune(self, keep_ids: set[int]) -> None:
        for tid in list(self.counts):
            if tid not in keep_ids:
                del self.counts[tid]
        for key in list(self.scores):
            if key[0] not in keep_ids:
                del self.scores[key]


def rider_region(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Area where the rider's face can be: the vehicle box grown upwards and sideways."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = max(0, int(x1 - 0.25 * bw)), min(w, int(x2 + 0.25 * bw))
    y1 = max(0, int(y1 - 0.9 * bh))
    return frame[y1:y2, x1:x2]

"""Video input: a recorded video file (also supports a webcam number or a
stream URL).

Live streams are read in a background thread that always keeps only the newest
frame. Without this, OpenCV buffers old frames and the system falls seconds
behind reality.

Video files are read in order, skipping frames to match `process_fps`, and the
timestamp is the *video* time - so a 45 s rule means 45 s of footage even if
your laptop processes slower than real time.
"""
from __future__ import annotations

import os
import sys
import threading
import time

import cv2
import numpy as np
import requests


def _open(source, size: tuple[int, int] | None = None):
    """Open a video file, stream URL, or webcam index.

    On Windows the DirectShow backend handles virtual webcams best."""
    if str(source).isdigit():
        index = int(source)
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
        if size:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        return cap
    return cv2.VideoCapture(source)


class FrameSource:
    def __init__(self, source, process_fps: float = 4, camera_size: tuple[int, int] | None = None):
        self.source = source
        self.camera_size = camera_size
        self.is_live = not (isinstance(source, str) and os.path.isfile(source))
        self.cap = _open(source, camera_size)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open video source: {source}\n"
                "  - Video file: is it inside the recordings/ folder, and is the name exactly right?\n"
                "  - If an iPhone video won't open, re-record with Camera > Formats > Most Compatible.")
        if self.is_live:
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[stream] Camera resolution: {w}x{h}")

        if self.is_live:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._min_interval = 1.0 / max(process_fps, 0.1)
            self._last_return = 0.0
            self._lock = threading.Lock()
            self._frame = None
            self._t = 0.0
            self._seq = 0
            self._last_seq = 0
            self._running = True
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()
        else:
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
            self.video_fps = fps
            self.step = max(1, round(fps / max(process_fps, 0.1)))
            self._index = -1

    def _reader(self) -> None:
        fails = 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                fails += 1
                time.sleep(0.5)
                if fails >= 10:  # stream dropped: reconnect
                    print("[stream] Lost connection, reconnecting...")
                    self.cap.release()
                    self.cap = _open(self.source, self.camera_size)
                    fails = 0
                continue
            fails = 0
            with self._lock:
                self._frame = frame
                self._t = time.time()
                self._seq += 1

    def read(self, timeout: float = 15.0) -> tuple[bool, np.ndarray | None, float]:
        """Returns (ok, frame, timestamp_seconds)."""
        if not self.is_live:
            for _ in range(self.step - 1):
                if not self.cap.grab():
                    return False, None, 0.0
                self._index += 1
            ok, frame = self.cap.read()
            if not ok:
                return False, None, 0.0
            self._index += 1
            return True, frame, self._index / self.video_fps

        wait = self._min_interval - (time.time() - self._last_return)
        if wait > 0:
            time.sleep(wait)
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._frame is not None and self._seq != self._last_seq:
                    self._last_seq = self._seq
                    self._last_return = time.time()
                    return True, self._frame.copy(), self._t
            time.sleep(0.005)
        return False, None, 0.0

    def release(self) -> None:
        if self.is_live:
            self._running = False
            self._thread.join(timeout=2)
        self.cap.release()


def first_frame(source, camera_size: tuple[int, int] | None = None) -> np.ndarray:
    """Grab one frame (used by the zone picker)."""
    cap = _open(source, camera_size)
    frame = None
    for _ in range(15):  # streams sometimes give a few empty frames first
        ok, f = cap.read()
        if ok:
            frame = f
            if os.path.isfile(str(source)):
                break
    cap.release()
    if frame is None:
        raise RuntimeError(f"Could not read a frame from {source}")
    return frame


def fetch_photo(url: str, timeout: float = 10.0) -> np.ndarray | None:
    """Optional: fetch a full-resolution photo from a camera app that offers a
    snapshot URL (e.g. Android IP Webcam's http://IP:8080/photo.jpg)."""
    if not url:
        return None
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        return img
    except (requests.RequestException, cv2.error) as e:
        print(f"[photo] Could not fetch high-res photo: {e}")
        return None

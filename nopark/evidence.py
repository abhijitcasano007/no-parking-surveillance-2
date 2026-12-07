"""Saves evidence images and logs every violation to SQLite."""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime

import cv2
import numpy as np

from .detector import crop
from .overlay import RED, draw_banner, draw_box, draw_zone

SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id      INTEGER,
    vehicle       TEXT,
    plate         TEXT,
    plate_conf    REAL,
    plate_source  TEXT,      -- 'stream-votes', 'hi-res-photo' or NULL
    dwell_s       REAL,
    flagged_at    TEXT,      -- wall-clock time the violation was logged
    source        TEXT,
    source_time_s REAL,      -- seconds into the video (useful for recordings)
    frame_path    TEXT,
    crop_path     TEXT,
    photo_path    TEXT,
    alert_sent    INTEGER DEFAULT 0,
    person        TEXT,      -- registered person, if identified
    person_source TEXT,      -- 'plate' or 'face'
    location      TEXT
);
"""

# Columns added in later versions - older databases get them automatically.
NEW_COLUMNS = {"person": "TEXT", "person_source": "TEXT", "location": "TEXT"}


class EvidenceStore:
    def __init__(self, folder: str, db_path: str):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        existing = {row[1] for row in self.db.execute("PRAGMA table_info(violations)")}
        for col, kind in NEW_COLUMNS.items():
            if col not in existing:
                self.db.execute(f"ALTER TABLE violations ADD COLUMN {col} {kind}")
        self.db.commit()

    def _day_folder(self, now: datetime) -> str:
        path = os.path.join(self.folder, now.strftime("%Y-%m-%d"))
        os.makedirs(path, exist_ok=True)
        return path

    def record(self, frame: np.ndarray, zone_polygon: np.ndarray, track, dwell: float,
               plate: str | None, plate_conf: float | None, source: str,
               source_time: float, location: str = "") -> dict:
        now = datetime.now()
        folder = self._day_folder(now)
        stem = f"{now.strftime('%H%M%S')}_id{track.track_id}"

        annotated = frame.copy()
        draw_zone(annotated, zone_polygon)
        draw_box(annotated, track.bbox, RED, f"{track.label} {plate or 'plate not read'}", 3)
        where = f" | {location}" if location else ""
        draw_banner(annotated, f"NO-PARKING VIOLATION | {track.label} | {plate or 'plate not read'} | "
                               f"parked {dwell:.0f}s | {now.strftime('%Y-%m-%d %H:%M:%S')}{where}", RED)

        frame_path = os.path.join(folder, f"{stem}_frame.jpg")
        crop_path = os.path.join(folder, f"{stem}_vehicle.jpg")
        cv2.imwrite(frame_path, annotated)
        cv2.imwrite(crop_path, crop(frame, track.bbox, pad=0.1))

        with self._lock:
            cur = self.db.execute(
                "INSERT INTO violations (track_id, vehicle, plate, plate_conf, plate_source, dwell_s,"
                " flagged_at, source, source_time_s, frame_path, crop_path, location)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (track.track_id, track.label, plate, plate_conf,
                 "stream-votes" if plate else None, round(dwell, 1),
                 now.isoformat(timespec="seconds"), str(source), round(source_time, 2),
                 frame_path, crop_path, location))
            self.db.commit()
            vid = cur.lastrowid
        return {"id": vid, "frame_path": frame_path, "crop_path": crop_path,
                "flagged_at": now, "stem": stem, "folder": folder}

    def save_photo(self, rec: dict, photo: np.ndarray) -> str:
        path = os.path.join(rec["folder"], f"{rec['stem']}_photo.jpg")
        cv2.imwrite(path, photo)
        with self._lock:
            self.db.execute("UPDATE violations SET photo_path=? WHERE id=?", (path, rec["id"]))
            self.db.commit()
        return path

    def update_plate(self, vid: int, plate: str, conf: float, source: str) -> None:
        with self._lock:
            self.db.execute("UPDATE violations SET plate=?, plate_conf=?, plate_source=? WHERE id=?",
                            (plate, conf, source, vid))
            self.db.commit()

    def update_person(self, vid: int, person: str, source: str) -> None:
        with self._lock:
            self.db.execute("UPDATE violations SET person=?, person_source=? WHERE id=?",
                            (person, source, vid))
            self.db.commit()

    def mark_alert_sent(self, vid: int) -> None:
        with self._lock:
            self.db.execute("UPDATE violations SET alert_sent=1 WHERE id=?", (vid,))
            self.db.commit()

    def close(self) -> None:
        self.db.close()

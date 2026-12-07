"""Loads config.yaml and fills in defaults for anything left out."""
from __future__ import annotations

import copy
import os

import yaml

DEFAULTS = {
    "source": 1,
    "camera_width": 1920,
    "camera_height": 1080,
    "photo_url": "",
    "zone_file": "zone.json",
    "vehicle_model": "models/yolo11n.pt",
    "vehicle_classes": [2, 3, 5, 7],  # COCO: car, motorcycle, bus, truck
    "device": "cpu",
    "conf": 0.35,
    "imgsz": 640,
    "process_fps": 4,
    "zone_point": "center",  # "center" or "bottom"
    "parking": {
        "limit_seconds": 30,
        "move_tolerance": 0.12,
        "lost_grace_seconds": 5,
    },
    "plates": {
        "enabled": True,
        "plate_model": "models/plate.pt",
        "read_area_margin": 0.5,
        "read_every_seconds": 0.25,
        "confident_votes": 3,
        "max_fast_reads": 40,
        "slow_read_every_seconds": 2.0,
        "min_votes": 1,
    },
    "location": {"name": "No-parking zone", "latitude": None, "longitude": None},
    "smooth_output": True,
    "faces": {
        "enabled": True,
        "detect_model": "models/face_detection_yunet_2023mar.onnx",
        "recognize_model": "models/face_recognition_sface_2021dec.onnx",
        "match_threshold": 0.45,
        "min_matches": 2,
        "min_face_px": 60,
        "check_every_seconds": 0.5,
    },
    "registry": {"folder": "registry"},
    "notifications": {"officer_sms": []},
    "evidence_dir": "violations",
    "db_path": "violations.db",
    "show_window": True,
    "save_output_video": "",
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str = "config.yaml") -> dict:
    data = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    return _merge(DEFAULTS, data)

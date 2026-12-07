"""Draw the no-parking zone by clicking on a frame from your camera or video.

    python zone_picker.py                         # uses the source in config.yaml
    python zone_picker.py --source recordings/test.mp4

Controls:
    Left click   add a corner
    Right click  remove the last corner
    C            clear all corners
    S            save to zone.json (needs 3+ corners)
    Q / Esc      quit
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from nopark.config import load_config
from nopark.overlay import RED, draw_banner, draw_zone
from nopark.stream import first_frame
from nopark.zone import Zone

WINDOW = "Zone picker - click corners, S to save, Q to quit"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source")
    p.add_argument("--out")
    args = p.parse_args()
    cfg = load_config(args.config)
    source = args.source or cfg["source"]
    out = args.out or cfg["zone_file"]

    frame = first_frame(source, (cfg["camera_width"], cfg["camera_height"]))
    h, w = frame.shape[:2]
    points: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        view = frame.copy()
        if len(points) >= 3:
            draw_zone(view, np.array(points, dtype=np.int32))
        for i, pt in enumerate(points):
            cv2.circle(view, pt, max(4, w // 250), RED, -1)
            if i:
                cv2.line(view, points[i - 1], pt, RED, max(1, w // 640))
        draw_banner(view, f"Corners: {len(points)} | Left click add | Right click undo | C clear | S save | Q quit")
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            points.clear()
        if key == ord("s"):
            if len(points) < 3:
                print("Need at least 3 corners.")
                continue
            Zone([[x / w, y / h] for x, y in points]).save(out)
            print(f"Saved zone with {len(points)} corners to {out}")
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Save every Nth second of a video as images - for labelling your own
training data (plates, or vehicles seen from a high angle) on Roboflow.

    python tools/extract_frames.py recordings/test.mp4 --every 2 --out frames/
"""
import argparse
import os

import cv2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--every", type=float, default=2.0, help="seconds between saved frames")
    p.add_argument("--out", default="frames")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(fps * args.every))
    name = os.path.splitext(os.path.basename(args.video))[0]
    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(os.path.join(args.out, f"{name}_{i:06d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    print(f"Saved {saved} frames to {args.out}")


if __name__ == "__main__":
    main()

"""Register people (with their consent) so the system can message them.

Add a person from 2-5 clear, front-facing photos of their face:
    python tools/enroll_person.py add --name "Akhil" --phone +919876543210 \\
        --plates KL59D0588 --photos me1.jpg me2.jpg me3.jpg --consent

...or from moments in a video where their face is clearly visible:
    python tools/enroll_person.py add --name "Akhil" --phone +919876543210 \\
        --video recordings/IMG_4634.MOV --times 15 18 20 --consent

Optional: --telegram-chat-id 123456789  (the person must first send /start to
your bot; Telegram bots can't message someone by phone number).

    python tools/enroll_person.py list
    python tools/enroll_person.py remove --id p001

Only face *embeddings* (128 numbers per photo) are stored, not the photos.
Everything stays in the registry/ folder on this computer.
"""
import argparse
import os
import sys
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nopark.config import load_config  # noqa: E402
from nopark.faces import FaceEngine  # noqa: E402
from nopark.registry import Person, Registry  # noqa: E402


def frames_from_video(path: str, times: list[float]):
    cap = cv2.VideoCapture(path)
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            yield f"{os.path.basename(path)} @ {t}s", frame
        else:
            print(f"  ! could not read {path} at {t}s")
    cap.release()


def cmd_add(args, cfg, reg):
    if not args.consent:
        sys.exit("Refusing to register: add --consent only after the person has agreed "
                 "to be registered and contacted.")
    fc = cfg["faces"]
    engine = FaceEngine(fc["detect_model"], fc["recognize_model"])
    images = []
    for p in args.photos or []:
        img = cv2.imread(p)
        if img is None:
            print(f"  ! could not open {p}")
        else:
            images.append((p, img))
    if args.video:
        images.extend(frames_from_video(args.video, args.times or []))

    embeddings = []
    for name, img in images:
        emb = engine.largest_face(img)
        if emb is None:
            print(f"  ! no face found in {name}")
        else:
            embeddings.append(emb)
            print(f"  + face added from {name}")
    if images and not embeddings:
        sys.exit("No faces found - use clearer, front-facing photos.")

    person = Person(id=reg.next_id(), name=args.name, phone=args.phone or "",
                    telegram_chat_id=args.telegram_chat_id or "", plates=args.plates or [],
                    consent=True, enrolled_at=datetime.now().isoformat(timespec="seconds"))
    reg.add(person, np.array(embeddings) if embeddings else None)
    print(f"Registered {person.name} as {person.id} "
          f"({len(embeddings)} face photo(s), plates: {', '.join(person.plates) or 'none'})")


def cmd_list(reg):
    if not reg.people:
        print("No one registered yet.")
    for p in reg.people.values():
        faces = len(np.atleast_2d(reg.embeddings[p.id])) if p.id in reg.embeddings else 0
        print(f"{p.id}  {p.name:<20} phone: {p.phone or '-':<15} telegram: {p.telegram_chat_id or '-':<12} "
              f"plates: {', '.join(p.plates) or '-':<15} faces: {faces}")


def main():
    ap = argparse.ArgumentParser(description="Register people for violation notifications")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--name", required=True)
    a.add_argument("--phone", help="with country code, e.g. +919876543210")
    a.add_argument("--telegram-chat-id")
    a.add_argument("--plates", nargs="*", help="vehicle number plates, e.g. KL59D0588")
    a.add_argument("--photos", nargs="*")
    a.add_argument("--video")
    a.add_argument("--times", nargs="*", type=float, help="seconds into --video where the face is clear")
    a.add_argument("--consent", action="store_true", help="the person has agreed to be registered")
    sub.add_parser("list")
    r = sub.add_parser("remove")
    r.add_argument("--id", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    reg = Registry(cfg["registry"]["folder"])
    if args.cmd == "add":
        cmd_add(args, cfg, reg)
    elif args.cmd == "list":
        cmd_list(reg)
    elif args.cmd == "remove":
        print("Removed." if reg.remove(args.id) else f"No person with id {args.id}")


if __name__ == "__main__":
    main()

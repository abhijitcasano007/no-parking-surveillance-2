"""Automated No-Parking Surveillance System - main pipeline.

    python main.py                                      # uses config.yaml
    python main.py --source recordings/IMG_4634.MOV     # run on a recorded video
    python main.py --no-window                          # no preview window

Per processed frame:
    camera -> YOLO vehicle detection -> ByteTrack IDs -> inside zone?
    -> plate OCR + face check while it enters -> stood still > limit?
    -> evidence + log -> officers alerted (photo, time, location)
    -> registered person identified (by plate or face) -> message to their phone
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from nopark.config import load_config
from nopark.detector import VehicleDetector, VehicleTracker, crop, match_in_photo
from nopark.evidence import EvidenceStore
from nopark.faces import FaceEngine, FaceVotes, best_match, rider_region
from nopark.notify import Notifier, officer_message, person_message
from nopark.overlay import AMBER, GREEN, RED, draw_banner, draw_box, draw_zone
from nopark.parking import Observation, ParkingMonitor
from nopark.plates import PlateReader, PlateVotes
from nopark.registry import Registry
from nopark.stream import FrameSource, fetch_photo
from nopark.zone import Zone, anchor_point


def parse_args():
    p = argparse.ArgumentParser(description="No-parking violation detector")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", help="Override the video source (file path, camera number or stream URL)")
    p.add_argument("--no-window", action="store_true", help="Don't show the preview window")
    return p.parse_args()


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        if not os.path.exists(cfg["zone_file"]):
            sys.exit(f"No zone file found ({cfg['zone_file']}). Run:  python zone_picker.py")
        self.zone = Zone.load(cfg["zone_file"])
        self.location = cfg["location"]

        print("[init] Loading vehicle model...")
        self.tracker = VehicleTracker(cfg["vehicle_model"], cfg["vehicle_classes"], cfg["conf"],
                                      cfg["imgsz"], cfg["device"])
        pk = cfg["parking"]
        self.monitor = ParkingMonitor(pk["limit_seconds"], pk["move_tolerance"], pk["lost_grace_seconds"])

        # ---- number plates
        pc = cfg["plates"]
        self.plates = PlateReader(pc["plate_model"], use_gpu=cfg["device"] != "cpu") if pc["enabled"] else None
        self.votes = PlateVotes()
        self.last_read: dict[int, float] = {}
        self.read_count: dict[int, int] = {}

        # ---- registered people + faces
        self.registry = Registry(cfg["registry"]["folder"])
        self.faces = None
        self.face_votes = FaceVotes()
        self.face_last: dict[int, float] = {}
        fc = cfg["faces"]
        if fc["enabled"]:
            if not self.registry.embeddings:
                print("[faces] No registered faces yet - face matching off. "
                      "Add people with: python tools/enroll_person.py add ...")
            else:
                try:
                    self.faces = FaceEngine(fc["detect_model"], fc["recognize_model"])
                    print(f"[faces] Face matching ON ({len(self.registry.embeddings)} registered people)")
                except FileNotFoundError as e:
                    print(f"[faces] {e} - face matching off.")

        self.last_seen: dict[int, float] = {}
        # Fined vehicles we keep watching until they leave: their plate or
        # rider's face may only become visible later.
        self.pending: dict[int, dict] = {}

        self.store = EvidenceStore(cfg["evidence_dir"], cfg["db_path"])
        self.notifier = Notifier(cfg)
        print(f"[init] Alerts: {self.notifier.status()}")
        print(f"[init] Location: {self.location.get('name')}")

        self.photo_detector = None
        if cfg["photo_url"]:
            self.photo_detector = VehicleDetector(cfg["vehicle_model"], cfg["vehicle_classes"],
                                                  cfg["conf"], cfg["device"])
        # Saving, fetching photos and sending messages run in the background
        # so the video loop never freezes. One worker keeps messages in order.
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.violation_count = 0

    # ----------------------------------------------------------------- helpers
    def _wanted(self, det, in_zone_ids: set[int], w: int, h: int, margin: float) -> int | None:
        """Priority for reading this vehicle (lower = sooner), or None to skip.
        Fined vehicles first, then vehicles in the zone, then ones approaching it."""
        tid = det.track_id
        if tid in self.pending:
            return 0
        if tid in in_zone_ids:
            return 1
        point = anchor_point(det.bbox, self.cfg["zone_point"])
        if self.zone.in_read_area(point, w, h, margin):
            return 2
        return None

    def _identify(self, tid: int):
        """Registered person for this vehicle: by plate first (most reliable), else by face."""
        best = self.votes.best(tid, self.cfg["plates"]["min_votes"])
        if best:
            person = self.registry.by_plate(best[0])
            if person:
                return person, "number plate"
        fb = self.face_votes.best(tid, self.cfg["faces"]["min_matches"])
        if fb:
            person = self.registry.get(fb[0])
            if person:
                return person, f"face match ({fb[2]:.2f})"
        return None, None

    # ------------------------------------------------------------------ plates
    def _read_plates(self, frame, detections, in_zone_ids: set[int], now: float) -> None:
        """Try to read one plate per frame (OCR is slow). Plates are read while
        vehicles approach and enter the zone, so a plate is caught before the
        vehicle turns sideways; fined vehicles keep being read until they leave."""
        if self.plates is None:
            return
        pc = self.cfg["plates"]
        h, w = frame.shape[:2]
        candidates = []
        for det in detections:
            prio = self._wanted(det, in_zone_ids, w, h, pc["read_area_margin"])
            if prio is None:
                continue
            tid = det.track_id
            best = self.votes.best(tid)
            if best and best[1] >= pc["confident_votes"]:
                continue
            tries = self.read_count.get(tid, 0)
            every = pc["read_every_seconds"] if tries < pc["max_fast_reads"] else pc["slow_read_every_seconds"]
            last = self.last_read.get(tid, -1e9)
            if now - last >= every:
                candidates.append((prio, last, det))
        if not candidates:
            return
        _, _, det = min(candidates, key=lambda c: (c[0], c[1]))
        tid = det.track_id
        self.last_read[tid] = now
        self.read_count[tid] = self.read_count.get(tid, 0) + 1
        result = self.plates.read(crop(frame, det.bbox, pad=0.08))
        if result:
            self.votes.add(tid, *result)
            if tid in self.pending:
                self._follow_up(tid)

    # ------------------------------------------------------------------- faces
    def _check_faces(self, frame, detections, in_zone_ids: set[int], now: float) -> None:
        """Look for the rider's face (visible only without a helmet) and compare it
        with registered people. One vehicle per frame."""
        if self.faces is None:
            return
        fc = self.cfg["faces"]
        h, w = frame.shape[:2]
        candidates = []
        for det in detections:
            prio = self._wanted(det, in_zone_ids, w, h, self.cfg["plates"]["read_area_margin"])
            if prio is None or self.face_votes.best(det.track_id, fc["min_matches"]):
                continue
            last = self.face_last.get(det.track_id, -1e9)
            if now - last >= fc["check_every_seconds"]:
                candidates.append((prio, last, det))
        if not candidates:
            return
        _, _, det = min(candidates, key=lambda c: (c[0], c[1]))
        tid = det.track_id
        self.face_last[tid] = now
        for emb, face_w in self.faces.faces(rider_region(frame, det.bbox)):
            if face_w < fc["min_face_px"]:
                continue
            match = best_match(emb, self.registry.embeddings, fc["match_threshold"])
            if match:
                self.face_votes.add(tid, *match)
        if tid in self.pending:
            self._follow_up(tid)

    # -------------------------------------------------------------- violations
    def _on_violation(self, tr, frame, now: float, source) -> None:
        self.violation_count += 1
        dwell = tr.dwell(now)
        best = self.votes.best(tr.track_id, self.cfg["plates"]["min_votes"])
        plate, conf = (best[0], best[2]) if best else (None, None)
        person, how = self._identify(tr.track_id)
        polygon = self.zone.polygon(frame.shape[1], frame.shape[0])
        rec = self.store.record(frame, polygon, tr, dwell, plate, conf, source, now,
                                self.location.get("name", ""))
        if person:
            self.store.update_person(rec["id"], person.name, how)
        print(f"[VIOLATION #{rec['id']}] {tr.label} ID {tr.track_id} | plate: {plate or 'not read'} | "
              f"person: {person.name + ' (' + how + ')' if person else 'not identified'} | parked {dwell:.0f}s")
        self.pending[tr.track_id] = {"id": rec["id"], "plate": plate,
                                     "person_id": person.id if person else None,
                                     "label": tr.label, "dwell": dwell, "when": rec["flagged_at"]}
        self.worker.submit(self._finish_violation, rec, tr.label, tr.bbox, frame.shape,
                           plate, dwell, person, how)

    def _finish_violation(self, rec, label, bbox, frame_shape, plate, dwell, person, how) -> None:
        try:
            if self.cfg["photo_url"]:  # optional hi-res photo (Android IP Webcam)
                photo = fetch_photo(self.cfg["photo_url"])
                if photo is not None:
                    self.store.save_photo(rec, photo)
                    if self.plates is not None:
                        match = match_in_photo(self.photo_detector.detect(photo), photo.shape,
                                               bbox, frame_shape)
                        if match is not None:
                            result = self.plates.read(crop(photo, match, pad=0.08))
                            if result:
                                plate = result[0]
                                self.store.update_plate(rec["id"], result[0], result[1], "hi-res-photo")
            text = officer_message(rec["id"], label, plate, person.name if person else None, how,
                                   self.location, dwell, rec["flagged_at"])
            if self.notifier.officers(rec["frame_path"], text):
                self.store.mark_alert_sent(rec["id"])
            if person:
                self.notifier.person(person, person_message(person.name, label, plate, self.location,
                                                            dwell, rec["flagged_at"]))
        except Exception as e:  # never let a background error kill the system
            print(f"[worker] Error while finishing violation {rec['id']}: {e}")

    def _follow_up(self, tid: int) -> None:
        """New information about an already-fined vehicle: a plate read later,
        a better plate reading, or the person identified later."""
        p = self.pending[tid]
        updates = []

        best = self.votes.best(tid, self.cfg["plates"]["min_votes"])
        if best:
            plate, count, conf = best
            old = p["plate"]
            if plate != old and (old is None or count > self.votes.count(tid, old)):
                p["plate"] = plate
                self.store.update_plate(p["id"], plate, conf, "follow-up-read")
                updates.append(f"Plate identified: {plate}" if old is None
                               else f"Plate corrected: {plate} (first read as {old})")

        new_person = None
        person, how = self._identify(tid)
        if person and person.id != p["person_id"]:
            p["person_id"] = person.id
            new_person = person
            self.store.update_person(p["id"], person.name, how)
            updates.append(f"Registered owner/rider: {person.name} (identified by {how})")

        if not updates:
            return
        print(f"[UPDATE #{p['id']}] " + " | ".join(updates))
        text = f"Update for no-parking violation #{p['id']}\n" + "\n".join(updates)
        self.worker.submit(self.notifier.officers_text, text)
        if new_person:
            msg = person_message(new_person.name, p["label"], p["plate"], self.location, p["dwell"], p["when"])
            self.worker.submit(self.notifier.person, new_person, msg)

    # --------------------------------------------------------------- bookkeeping
    def _cleanup(self, now: float) -> None:
        gone_after = self.cfg["parking"]["lost_grace_seconds"]
        for tid in list(self.pending):
            if now - self.last_seen.get(tid, now) > gone_after:
                del self.pending[tid]  # the fined vehicle has left the view
        for tid in list(self.last_seen):
            if now - self.last_seen[tid] > 30 and tid not in self.monitor.tracks and tid not in self.pending:
                for d in (self.last_seen, self.last_read, self.read_count, self.face_last):
                    d.pop(tid, None)
        keep = set(self.last_seen) | set(self.monitor.tracks) | set(self.pending)
        self.votes.prune(keep)
        self.face_votes.prune(keep)

    def _rename(self, old_id: int, new_id: int) -> None:
        """The tracker gave a vehicle a new ID - move everything we know to the new ID."""
        self.votes.rename(old_id, new_id)
        self.face_votes.rename(old_id, new_id)
        for d in (self.pending, self.last_read, self.read_count, self.face_last):
            if old_id in d:
                d[new_id] = d.pop(old_id)

    # ------------------------------------------------------------------ drawing
    def _draw(self, frame, detections, now: float) -> None:
        h, w = frame.shape[:2]
        if self.plates is not None:
            area = self.zone.read_area(w, h, self.cfg["plates"]["read_area_margin"])
            cv2.polylines(frame, [area], True, AMBER, 1)
        draw_zone(frame, self.zone.polygon(w, h))
        limit = self.cfg["parking"]["limit_seconds"]
        for det in detections:
            tid = det.track_id
            tr = self.monitor.tracks.get(tid)
            best = self.votes.best(tid)
            plate = f" {best[0]}" if best else ""
            person, _ = self._identify(tid)
            who = f" | {person.name}" if person else ""
            if tid in self.pending or (tr is not None and tr.violated):
                draw_box(frame, det.bbox, RED, f"VIOLATION{plate}{who}", 3)
            elif tr is None:
                draw_box(frame, det.bbox, GREEN, f"{det.label} {tid}{plate}{who}", 1)
            else:
                draw_box(frame, det.bbox, AMBER, f"{det.label} {tid} {tr.dwell(now):.0f}/{limit:.0f}s{plate}{who}", 2)
        draw_banner(frame, f"{self.location.get('name', '')} | in zone: {len(self.monitor.tracks)} | "
                           f"violations: {self.violation_count} | Q to quit")

    # --------------------------------------------------------------------- run
    def run(self, source, show_window: bool) -> None:
        cam_size = (self.cfg["camera_width"], self.cfg["camera_height"])
        src = FrameSource(source, self.cfg["process_fps"], cam_size)
        stride, out_fps = 1, self.cfg["process_fps"]
        if not src.is_live and self.cfg["smooth_output"]:
            # Smooth video: read EVERY frame for the preview/output video, but only
            # run detection on every Nth one (same results, smooth playback).
            src.release()
            src = FrameSource(source, process_fps=10_000)
            stride = max(1, round(src.video_fps / self.cfg["process_fps"]))
            out_fps = src.video_fps
        print(f"[run] Reading from {source} ({'live' if src.is_live else 'video file'})")

        writer = None
        detections = []
        zone_mode = self.cfg["zone_point"]
        index = -1
        started = time.time()
        if show_window:
            cv2.namedWindow("No-Parking Surveillance", cv2.WINDOW_NORMAL)
        try:
            while True:
                ok, frame, now = src.read()
                if not ok:
                    print("[run] End of video / no frames.")
                    break
                index += 1
                h, w = frame.shape[:2]

                if index % stride == 0:
                    detections = self.tracker.track(frame)
                    observations = []
                    for det in detections:
                        pt = anchor_point(det.bbox, zone_mode)
                        observations.append(Observation(det.track_id, det.label, det.bbox, pt,
                                                        self.zone.contains(pt, w, h)))
                        self.last_seen[det.track_id] = now
                    new_violations = self.monitor.update(now, observations)
                    for old_id, new_id in self.monitor.renames:
                        self._rename(old_id, new_id)

                    in_zone_ids = {o.track_id for o in observations if o.in_zone}
                    self._read_plates(frame, detections, in_zone_ids, now)
                    self._check_faces(frame, detections, in_zone_ids, now)
                    for tr in new_violations:
                        self._on_violation(tr, frame, now, source)
                    self._cleanup(now)

                if show_window or self.cfg["save_output_video"]:
                    view = frame.copy()
                    self._draw(view, detections, now)
                    if self.cfg["save_output_video"]:
                        out = view if w <= 1920 else cv2.resize(view, (1920, int(h * 1920 / w)))
                        if writer is None:
                            writer = cv2.VideoWriter(self.cfg["save_output_video"],
                                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                                     out_fps, out.shape[1::-1])
                        writer.write(out)
                    if show_window:
                        cv2.imshow("No-Parking Surveillance", view)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
        except KeyboardInterrupt:
            print("\n[run] Stopped.")
        finally:
            src.release()
            if writer is not None:
                writer.release()
                print(f"[run] Saved annotated video: {self.cfg['save_output_video']}")
            if show_window:
                cv2.destroyAllWindows()
            print("[run] Finishing pending alerts...")
            self.worker.shutdown(wait=True)
            self.store.close()
            print(f"[run] Done in {time.time() - started:.0f} s. "
                  f"{self.violation_count} violation(s) logged to {self.cfg['db_path']}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.source is not None:
        cfg["source"] = args.source
    show = cfg["show_window"] and not args.no_window
    Pipeline(cfg).run(cfg["source"], show)


if __name__ == "__main__":
    main()

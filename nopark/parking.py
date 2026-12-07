"""Decides when a vehicle counts as *parked* in the no-parking zone.

Rule: a vehicle is a violation once it has stayed inside the zone, without
moving more than a small amount, for `limit_seconds`.

This file has no OpenCV/YOLO code, so the logic is easy to unit test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Observation:
    """One tracked vehicle in one processed frame."""
    track_id: int
    label: str
    bbox: tuple[int, int, int, int]
    point: tuple[float, float]
    in_zone: bool


@dataclass
class ZoneTrack:
    """State kept for a vehicle while it is inside the zone."""
    track_id: int
    label: str
    bbox: tuple[int, int, int, int]
    anchor: tuple[float, float]   # where it stopped
    still_since: float            # when it stopped at the anchor
    last_seen: float
    violated: bool = False
    violated_at: float | None = None

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return math.hypot(x2 - x1, y2 - y1)

    def dwell(self, now: float) -> float:
        return max(0.0, now - self.still_since)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class ParkingMonitor:
    def __init__(self, limit_seconds: float = 20, move_tolerance: float = 0.12,
                 lost_grace_seconds: float = 5):
        """
        limit_seconds      how long a vehicle may stand still before it's a violation
        move_tolerance     movement allowed while "still", as a fraction of the
                           vehicle's box diagonal (0.12 = 12%), so it works at any
                           resolution or distance
        lost_grace_seconds keep a vehicle's timer this long if the tracker loses it
                           (someone walks in front of it, etc.)
        """
        self.limit = limit_seconds
        self.move_tolerance = move_tolerance
        self.grace = lost_grace_seconds
        self.tracks: dict[int, ZoneTrack] = {}
        self.renames: list[tuple[int, int]] = []  # (old_id, new_id) from the last update

    def _tolerance(self, track: ZoneTrack) -> float:
        return self.move_tolerance * max(track.size, 1.0)

    def _rematch(self, ob: Observation, now: float, current_ids: set[int]) -> ZoneTrack | None:
        """The tracker sometimes gives a vehicle a new ID after it was hidden.
        If a recently lost vehicle was standing right here, treat it as the same one."""
        best, best_d = None, None
        for tid, tr in self.tracks.items():
            if tid in current_ids or now - tr.last_seen > self.grace:
                continue
            d = _dist(ob.point, tr.anchor)
            if d <= self._tolerance(tr) and (best_d is None or d < best_d):
                best, best_d = tr, d
        if best is None:
            return None
        old_id = best.track_id
        del self.tracks[old_id]
        best.track_id = ob.track_id
        self.tracks[ob.track_id] = best
        self.renames.append((old_id, ob.track_id))
        return best

    def update(self, now: float, observations: list[Observation]) -> list[ZoneTrack]:
        """Feed one frame's observations. Returns vehicles that *just* became violations."""
        self.renames = []
        current_ids = {ob.track_id for ob in observations}
        seen: set[int] = set()
        new_violations: list[ZoneTrack] = []

        for ob in observations:
            if not ob.in_zone:
                self.tracks.pop(ob.track_id, None)  # left the zone: forget it
                continue
            seen.add(ob.track_id)

            tr = self.tracks.get(ob.track_id) or self._rematch(ob, now, current_ids)
            if tr is None:
                tr = ZoneTrack(ob.track_id, ob.label, ob.bbox, ob.point, now, now)
                self.tracks[ob.track_id] = tr

            tr.bbox, tr.label, tr.last_seen = ob.bbox, ob.label, now

            if _dist(ob.point, tr.anchor) > self._tolerance(tr):
                # Still moving: restart the clock at the new position.
                tr.anchor = ob.point
                if not tr.violated:
                    tr.still_since = now
            elif not tr.violated and now - tr.still_since >= self.limit:
                tr.violated = True
                tr.violated_at = now
                new_violations.append(tr)

        for tid in list(self.tracks):
            if tid not in seen and now - self.tracks[tid].last_seen > self.grace:
                del self.tracks[tid]

        return new_violations

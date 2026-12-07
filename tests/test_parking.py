from nopark.parking import Observation, ParkingMonitor

BOX = (100, 100, 300, 200)   # diagonal ~224 px, so 12% tolerance ~27 px


def ob(tid=1, point=(200, 150), in_zone=True, bbox=BOX):
    return Observation(tid, "car", bbox, point, in_zone)


def test_parked_vehicle_becomes_violation_after_limit():
    m = ParkingMonitor(limit_seconds=10)
    for t in range(0, 10):
        assert m.update(t, [ob()]) == []
    hits = m.update(10, [ob()])
    assert len(hits) == 1 and hits[0].track_id == 1


def test_violation_is_reported_only_once():
    m = ParkingMonitor(limit_seconds=5)
    reported = sum(len(m.update(t, [ob()])) for t in range(0, 30))
    assert reported == 1


def test_small_jitter_still_counts_as_parked():
    m = ParkingMonitor(limit_seconds=5)
    hits = []
    for t in range(0, 7):
        hits += m.update(t, [ob(point=(200 + (t % 2) * 8, 150))])
    assert len(hits) == 1


def test_moving_vehicle_never_flagged():
    m = ParkingMonitor(limit_seconds=5)
    hits = []
    for t in range(0, 30):
        hits += m.update(t, [ob(point=(100 + t * 40, 150))])
    assert hits == []


def test_leaving_zone_resets_timer():
    m = ParkingMonitor(limit_seconds=10)
    for t in range(0, 8):
        m.update(t, [ob()])
    m.update(8, [ob(in_zone=False)])
    for t in range(9, 15):
        assert m.update(t, [ob()]) == []


def test_brief_occlusion_keeps_timer():
    m = ParkingMonitor(limit_seconds=10, lost_grace_seconds=5)
    for t in range(0, 6):
        m.update(t, [ob()])
    m.update(7, [])                 # hidden for 2 s
    m.update(8, [])
    hits = []
    for t in range(9, 11):
        hits += m.update(t, [ob()])
    assert len(hits) == 1           # timer kept from t=0


def test_lost_too_long_is_forgotten():
    m = ParkingMonitor(limit_seconds=10, lost_grace_seconds=3)
    m.update(0, [ob()])
    m.update(10, [])
    assert m.tracks == {}


def test_new_tracker_id_at_same_spot_keeps_timer():
    m = ParkingMonitor(limit_seconds=10, lost_grace_seconds=5)
    for t in range(0, 6):
        m.update(t, [ob(tid=1)])
    hits = []
    for t in range(6, 11):
        hits += m.update(t, [ob(tid=7)])   # tracker switched ID 1 -> 7
    assert len(hits) == 1 and hits[0].track_id == 7

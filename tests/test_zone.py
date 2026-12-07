from nopark.zone import Zone, anchor_point

SQUARE = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]


def test_contains_any_resolution():
    z = Zone(SQUARE)
    assert z.contains((640, 360), 1280, 720)
    assert z.contains((960, 540), 1920, 1080)
    assert not z.contains((50, 50), 1280, 720)


def test_save_and_load(tmp_path):
    path = tmp_path / "zone.json"
    Zone(SQUARE).save(str(path))
    assert Zone.load(str(path)).norm_points == [tuple(p) for p in SQUARE]


def test_anchor_points():
    assert anchor_point((0, 0, 100, 50), "center") == (50, 25)
    assert anchor_point((0, 0, 100, 50), "bottom") == (50, 50)


def test_read_area_is_bigger_than_zone():
    z = Zone(SQUARE)
    # just outside the zone, but inside the 50% bigger read area
    assert not z.contains((300, 360), 1280, 720)
    assert z.in_read_area((300, 360), 1280, 720, 0.5)
    # far corner stays outside both
    assert not z.in_read_area((5, 5), 1280, 720, 0.5)

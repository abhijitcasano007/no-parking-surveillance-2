from nopark.plates import PlateVotes, best_plate_from_ocr, normalize_plate


def box(x, y, w=100, h=30):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_clean_plate():
    assert normalize_plate("KA 01 AB 1234") == "KA01AB1234"
    assert normalize_plate("ka-01-ab-1234") == "KA01AB1234"


def test_fixes_ocr_confusions():
    assert normalize_plate("KAO1AB1234") == "KA01AB1234"   # O read instead of 0
    assert normalize_plate("KA01A8I234") == "KA01AB1234"   # 8 for B, I for 1


def test_other_formats():
    assert normalize_plate("DL3CAB1234") == "DL3CAB1234"
    assert normalize_plate("MH12DE1433") == "MH12DE1433"
    assert normalize_plate("22 BH 1234 AA") == "22BH1234AA"
    assert normalize_plate("IND KA05MN4321") == "KA05MN4321"


def test_rejects_non_plates():
    assert normalize_plate("HELLO") is None
    assert normalize_plate("SWIFT") is None
    assert normalize_plate("XX01AB1234") is None   # not a state code
    assert normalize_plate("KA01AB12") is None     # too short


def test_two_line_bike_plate():
    results = [(box(0, 0), "KA01AB", 0.9), (box(10, 40), "1234", 0.8)]
    assert best_plate_from_ocr(results)[0] == "KA01AB1234"


def test_single_line_split_in_two_pieces():
    results = [(box(120, 2), "AB1234", 0.8), (box(0, 0), "KA01", 0.9)]
    assert best_plate_from_ocr(results)[0] == "KA01AB1234"


def test_ignores_other_text_on_vehicle():
    results = [(box(0, 0), "SWIFT", 0.95), (box(0, 200), "KA05MN4321", 0.7)]
    assert best_plate_from_ocr(results)[0] == "KA05MN4321"


def test_votes_pick_most_common():
    v = PlateVotes()
    v.add(1, "KA01AB1234", 0.6)
    v.add(1, "KA01AB1284", 0.7)
    v.add(1, "KA01AB1234", 0.5)
    assert v.best(1)[0] == "KA01AB1234"
    assert v.best(1, min_votes=3) is None
    v.rename(1, 9)
    assert v.best(9)[1] == 2

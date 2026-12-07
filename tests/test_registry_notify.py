from datetime import datetime

import numpy as np
import pytest

from nopark.faces import FaceVotes, best_match
from nopark.notify import map_link, officer_message, person_message
from nopark.registry import Person, Registry

LOC = {"name": "Basement parking, Block A", "latitude": 12.97, "longitude": 77.59}
WHEN = datetime(2026, 11, 27, 14, 5, 57)


def test_registry_add_lookup_remove(tmp_path):
    reg = Registry(str(tmp_path))
    reg.add(Person(id="p001", name="Test", phone="+911234567890", plates=["KL 59 D 0588"], consent=True),
            np.ones((2, 128), np.float32))
    reg2 = Registry(str(tmp_path))           # reload from disk
    assert reg2.by_plate("KL59D0588").name == "Test"
    assert reg2.by_plate("KA01AB1234") is None
    assert reg2.embeddings["p001"].shape == (2, 128)
    assert reg2.remove("p001") and Registry(str(tmp_path)).people == {}


def test_registry_refuses_without_consent(tmp_path):
    with pytest.raises(ValueError):
        Registry(str(tmp_path)).add(Person(id="p001", name="X", consent=False), None)


def test_face_best_match_threshold():
    a = np.zeros(128, np.float32); a[0] = 1
    b = np.zeros(128, np.float32); b[1] = 1
    known = {"p001": np.stack([a]), "p002": np.stack([b])}
    probe = a + 0.1 * b
    assert best_match(probe, known, 0.45)[0] == "p001"
    assert best_match(np.ones(128, np.float32) * -1, known, 0.45) is None


def test_face_votes_need_several_frames():
    v = FaceVotes()
    v.add(5, "p001", 0.7)
    assert v.best(5, min_matches=2) is None
    v.add(5, "p001", 0.8)
    assert v.best(5, min_matches=2) == ("p001", 2, 0.8)
    v.rename(5, 9)
    assert v.best(9, min_matches=2)[0] == "p001"


def test_messages_contain_key_details():
    text = officer_message(3, "motorcycle", "KL59D0588", "Test", "number plate", LOC, 30, WHEN)
    for part in ("#3", "KL59D0588", "Test", "Basement parking", "maps.google.com", "27 Nov 2026"):
        assert part in text
    msg = person_message("Test", "motorcycle", "KL59D0588", LOC, 30, WHEN)
    assert "Dear Test" in msg and "KL59D0588" in msg and "Basement parking" in msg
    assert map_link({"name": "x"}) == ""

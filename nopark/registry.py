"""Registered people: name, phone, Telegram chat, vehicle plates and face data.

Only people who have agreed (consent=True) are stored. Faces are stored as
numbers (128-value face embeddings), not as photos.

Files:
    registry/people.json      list of people
    registry/<id>.npy         face embeddings for that person
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

from .plates import clean_text


@dataclass
class Person:
    id: str
    name: str
    phone: str = ""
    telegram_chat_id: str = ""
    plates: list[str] = field(default_factory=list)
    consent: bool = False
    enrolled_at: str = ""
    face_file: str = ""


class Registry:
    def __init__(self, folder: str = "registry"):
        self.folder = folder
        self.path = os.path.join(folder, "people.json")
        self.people: dict[str, Person] = {}
        self.embeddings: dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        self.people, self.embeddings = {}, {}
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for row in data.get("people", []):
            p = Person(**row)
            if not p.consent:  # never use anyone who hasn't agreed
                continue
            self.people[p.id] = p
            emb_path = os.path.join(self.folder, p.face_file) if p.face_file else ""
            if emb_path and os.path.exists(emb_path):
                self.embeddings[p.id] = np.load(emb_path).astype(np.float32)

    def save(self) -> None:
        os.makedirs(self.folder, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"people": [asdict(p) for p in self.people.values()]}, f, indent=2)

    def next_id(self) -> str:
        n = 1
        while f"p{n:03d}" in self.people:
            n += 1
        return f"p{n:03d}"

    def add(self, person: Person, embeddings: np.ndarray | None) -> None:
        if not person.consent:
            raise ValueError("Cannot register a person without their consent.")
        if embeddings is not None and len(embeddings):
            os.makedirs(self.folder, exist_ok=True)
            person.face_file = f"{person.id}.npy"
            np.save(os.path.join(self.folder, person.face_file), embeddings.astype(np.float32))
            self.embeddings[person.id] = embeddings.astype(np.float32)
        self.people[person.id] = person
        self.save()

    def remove(self, person_id: str) -> bool:
        p = self.people.pop(person_id, None)
        if p is None:
            return False
        if p.face_file:
            try:
                os.remove(os.path.join(self.folder, p.face_file))
            except OSError:
                pass
        self.embeddings.pop(person_id, None)
        self.save()
        return True

    def get(self, person_id: str) -> Person | None:
        return self.people.get(person_id)

    def by_plate(self, plate: str | None) -> Person | None:
        if not plate:
            return None
        target = clean_text(plate)
        for p in self.people.values():
            if any(clean_text(x) == target for x in p.plates):
                return p
        return None

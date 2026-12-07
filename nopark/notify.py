"""Who gets told about a violation, and what the message says.

Officers:  Telegram (photo + details) to TELEGRAM_CHAT_ID, and optional SMS to
           the numbers in config.yaml (notifications.officer_sms).
Person:    if identified in the registry, a Telegram message (if they have a
           telegram_chat_id) or else an SMS to their phone number.

SMS uses Twilio. Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN and
TWILIO_FROM_NUMBER as environment variables. Without them, SMS text is printed.
"""
from __future__ import annotations

import os
from datetime import datetime

import requests

from .alerts import TelegramAlerter


class SmsSender:
    def __init__(self, sid: str | None, token: str | None, from_number: str | None):
        self.sid, self.token, self.from_number = sid, token, from_number

    @classmethod
    def from_env(cls) -> "SmsSender":
        return cls(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"),
                   os.getenv("TWILIO_FROM_NUMBER"))

    @property
    def enabled(self) -> bool:
        return bool(self.sid and self.token and self.from_number)

    def send(self, to: str, text: str) -> bool:
        if not to:
            return False
        if not self.enabled:
            print(f"[sms] (SMS not configured) to {to}:\n{text}")
            return False
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.sid}/Messages.json"
        try:
            r = requests.post(url, data={"To": to, "From": self.from_number, "Body": text},
                              auth=(self.sid, self.token), timeout=20)
            if not r.ok:
                print(f"[sms] Twilio error {r.status_code}: {r.text[:200]}")
            return r.ok
        except requests.RequestException as e:
            print(f"[sms] Could not send SMS: {e}")
            return False


def map_link(location: dict) -> str:
    lat, lon = location.get("latitude"), location.get("longitude")
    if lat is None or lon is None:
        return ""
    return f"https://maps.google.com/?q={lat},{lon}"


def officer_message(vid: int, vehicle: str, plate: str | None, person: str | None,
                    person_source: str | None, location: dict, dwell: float,
                    when: datetime) -> str:
    lines = [f"NO-PARKING VIOLATION #{vid}",
             f"Vehicle: {vehicle}",
             f"Plate: {plate or 'not read'}"]
    if person:
        lines.append(f"Registered owner/rider: {person} (identified by {person_source})")
    lines.append(f"Location: {location.get('name', 'unknown')}")
    link = map_link(location)
    if link:
        lines.append(f"Map: {link}")
    lines += [f"Parked: {dwell:.0f} s",
              f"Time: {when.strftime('%d %b %Y, %H:%M:%S')}"]
    return "\n".join(lines)


def person_message(name: str, vehicle: str, plate: str | None, location: dict,
                   dwell: float, when: datetime) -> str:
    what = f"your {vehicle}" + (f" ({plate})" if plate else "")
    return (f"Dear {name}, {what} was parked in a no-parking zone at "
            f"{location.get('name', 'the marked area')} on {when.strftime('%d %b %Y at %H:%M')} "
            f"for {dwell:.0f} s. This has been reported to the parking officers. "
            f"Please move your vehicle.")


class Notifier:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.telegram = TelegramAlerter.from_env()
        self.sms = SmsSender.from_env()
        self.officer_sms: list[str] = cfg["notifications"].get("officer_sms") or []

    def status(self) -> str:
        return (f"Telegram {'ON' if self.telegram.enabled else 'OFF'}, "
                f"SMS {'ON' if self.sms.enabled else 'OFF'} (console only when OFF)")

    def officers(self, photo_path: str, text: str) -> bool:
        sent = self.telegram.send(photo_path, text)
        for number in self.officer_sms:
            self.sms.send(number, text + "\n(Photo sent on Telegram)")
        return sent

    def officers_text(self, text: str) -> None:
        self.telegram.send_text(text)
        for number in self.officer_sms:
            self.sms.send(number, text)

    def person(self, person, text: str) -> bool:
        """Tell the identified person. Telegram bots can only message people who
        have started the bot, so we use their chat id if we have it, else SMS."""
        if person is None or not person.consent:
            return False
        if person.telegram_chat_id and self.telegram.token:
            return self.telegram.send_text(text, chat_id=person.telegram_chat_id)
        if person.phone:
            return self.sms.send(person.phone, text)
        print(f"[notify] {person.name} has no phone or Telegram chat id registered.")
        return False

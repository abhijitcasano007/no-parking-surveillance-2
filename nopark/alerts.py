"""Telegram messages. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (the officers'
chat or group) as environment variables - never put the token in a file you
push to GitHub."""
from __future__ import annotations

import os

import requests


class TelegramAlerter:
    def __init__(self, token: str | None, chat_id: str | None):
        self.token = token
        self.chat_id = chat_id

    @classmethod
    def from_env(cls) -> "TelegramAlerter":
        return cls(os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"))

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, image_path: str, caption: str, chat_id: str | None = None) -> bool:
        """Send a photo with a caption (to the officers' chat unless chat_id is given)."""
        target = chat_id or self.chat_id
        if not (self.token and target):
            print("[telegram] (Telegram not configured) photo + message:\n" + caption)
            return False
        url = f"https://api.telegram.org/bot{self.token}/sendPhoto"
        try:
            with open(image_path, "rb") as f:
                r = requests.post(url, data={"chat_id": target, "caption": caption[:1024]},
                                  files={"photo": f}, timeout=30)
            if not r.ok:
                print(f"[telegram] Error {r.status_code}: {r.text[:200]}")
            return r.ok
        except (requests.RequestException, OSError) as e:
            print(f"[telegram] Could not send photo: {e}")
            return False

    def send_text(self, text: str, chat_id: str | None = None) -> bool:
        target = chat_id or self.chat_id
        if not (self.token and target):
            print("[telegram] (Telegram not configured) message:\n" + text)
            return False
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            r = requests.post(url, data={"chat_id": target, "text": text}, timeout=20)
            if not r.ok:
                print(f"[telegram] Error {r.status_code}: {r.text[:200]}")
            return r.ok
        except requests.RequestException as e:
            print(f"[telegram] Could not send message: {e}")
            return False

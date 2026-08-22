"""Telegram alerts. Never raises - a broken alerter must not stop the bot."""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)


class Alerter:
    def __init__(self, token: str, chat_id: str) -> None:
        self.token = token
        self.chat_id = chat_id

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.enabled:
            log.debug("alert (disabled): %s", text)
            return False
        try:
            data = urllib.parse.urlencode({
                "chat_id": self.chat_id, "text": text,
                "disable_web_page_preview": "true"}).encode()
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as r:
                return bool(json.load(r).get("ok"))
        except Exception:
            log.warning("alert failed", exc_info=True)
            return False

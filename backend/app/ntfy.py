"""ntfy push notifications (https://ntfy.sh).

Each person gets a random, unguessable topic of their own. On a public ntfy server the topic acts like a password,
so it is kept server-side, never listed with the rules, and only returned to the browser that created it.
"""
import logging
import secrets
from pathlib import Path
from urllib.parse import urlparse

import httpx

from . import db
from .config import get_settings

log = logging.getLogger("ntfy")


class NtfyError(RuntimeError):
    pass


class Ntfy:
    def __init__(self) -> None:
        s = get_settings()
        self.enabled = s.ntfy_enabled
        self.server = s.ntfy_server_url  # used by the backend to publish
        self.phone_url = s.ntfy_phone_url  # shown to people so their phones can subscribe
        self._headers = {"Authorization": f"Bearer {s.ntfy_token}"} if s.ntfy_token else {}
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=8.0))

    async def close(self) -> None:
        await self._client.aclose()

    def status(self) -> dict:
        return {"enabled": self.enabled, "server": self.phone_url}

    def describe(self, code: str, topic: str) -> dict:
        host = urlparse(self.phone_url)
        return {
            "code": code,
            "topic": topic,
            "server": self.phone_url,
            "web_url": f"{self.phone_url}/{topic}",
            # deep link that opens the ntfy mobile app on the subscribe screen (https servers only)
            "app_url": f"ntfy://{host.netloc}/{topic}" if host.scheme == "https" else None,
        }

    def new_link(self) -> dict:
        code = secrets.token_urlsafe(9)
        topic = "camwatch-" + secrets.token_urlsafe(18)
        db.create_ntfy_link(code, topic)
        return self.describe(code, topic)

    async def send(self, topic: str, title: str, message: str, photo: Path | None = None, priority: int = 4) -> str:
        if not self.enabled:
            raise NtfyError("ntfy is disabled on this server")
        params = {"title": title, "message": message[:3000], "priority": str(priority), "tags": "rotating_light"}
        url = f"{self.server}/{topic}"
        try:
            if photo and photo.exists():
                r = await self._client.put(url, params={**params, "filename": photo.name},
                                           content=photo.read_bytes(), headers=self._headers)
            else:
                r = await self._client.post(url, params=params, headers=self._headers)
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise NtfyError(f"ntfy server answered HTTP {e.response.status_code}") from None
        except httpx.HTTPError as e:
            raise NtfyError(f"{type(e).__name__}: {e}".replace(topic, "***")) from None
        return "sent"

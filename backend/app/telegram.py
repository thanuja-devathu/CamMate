"""Telegram delivery and one-time-link pairing.

Pairing flow (no phone numbers or chat IDs are ever typed or shown):
  1. Dashboard asks for a code -> we return https://t.me/<bot>?start=<code>
  2. The person opens it in Telegram and presses Start -> Telegram sends "/start <code>" to the bot
  3. We long-poll getUpdates (works without a public URL), link that chat to the code and confirm
The browser keeps the code, and rules created from it alert only that chat.
"""
import asyncio
import logging
import secrets
from contextlib import suppress
from pathlib import Path

import httpx

from . import db
from .config import get_settings

log = logging.getLogger("telegram")


class TelegramError(RuntimeError):
    pass


class Telegram:
    def __init__(self) -> None:
        s = get_settings()
        self.token = s.telegram_bot_token
        self.configured = bool(self.token)
        self._base = f"{s.telegram_api_base.rstrip('/')}/bot{self.token}"
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(40.0, connect=8.0))
        self.username: str | None = None
        self.error: str | None = None
        self._task: asyncio.Task | None = None

    # The token is part of every request URL, so it must never end up in logs or error text.
    def _clean(self, text: str) -> str:
        return text.replace(self.token, "***") if self.token else text

    async def _call(self, method: str, form_fields: dict | None = None, files: dict | None = None) -> dict | list:
        form_fields = {name: value for name, value in (form_fields or {}).items() if value is not None}
        try:
            if files:
                response = await self._client.post(f"{self._base}/{method}", data=form_fields, files=files)
            else:
                response = await self._client.post(f"{self._base}/{method}", json=form_fields)
        except httpx.HTTPError as e:
            raise TelegramError(self._clean(f"{type(e).__name__}: {e}")) from None
        try:
            body = response.json()
        except ValueError:
            raise TelegramError(f"Telegram returned HTTP {response.status_code}") from None
        if not isinstance(body, dict):
            raise TelegramError("Telegram returned an invalid response")
        if response.is_error or body.get("ok") is not True:
            raise TelegramError(self._clean(str(body.get("description", f"HTTP {response.status_code}"))))
        if not isinstance(body.get("result"), (dict, list)):
            raise TelegramError("Telegram returned no valid result")
        return body["result"]

    # ---- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        if not self.configured:
            return
        try:
            self.username = await self._bot_username()
        except TelegramError as e:
            self.error = str(e)
            log.warning("Telegram bot check failed: %s", e)
        self._task = asyncio.create_task(self._poll())

    async def _bot_username(self) -> str:
        result = await self._call("getMe")
        if not isinstance(result, dict) or not isinstance(result.get("username"), str) or not result["username"]:
            raise TelegramError("Telegram returned no bot username")
        return result["username"]

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self._client.aclose()

    def status(self) -> dict:
        return {"configured": self.configured, "bot_username": self.username, "error": self.error}

    # ---- pairing -------------------------------------------------------------
    def new_pairing(self) -> dict:
        code = secrets.token_urlsafe(9)
        db.create_link(code)
        link = f"https://t.me/{self.username}?start={code}" if self.username else None
        return {"code": code, "link": link}

    async def _poll(self) -> None:
        offset: int | None = None
        backoff = 2.0
        while True:
            try:
                updates = await self._call("getUpdates", {"timeout": 25, "offset": offset, "allowed_updates": ["message"]})
                if not isinstance(updates, list):
                    raise TelegramError("Telegram returned an invalid updates list")
                for u in updates:
                    offset = u["update_id"] + 1
                    await self._handle(u)
                self.error, backoff = None, 2.0
                if not self.username:
                    self.username = await self._bot_username()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.error = self._clean(str(e))
                log.warning("Telegram polling error: %s", self.error)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _handle(self, update: dict) -> None:
        msg = update.get("message") or {}
        chat = msg.get("chat") or {}
        text = (msg.get("text") or "").strip()
        if chat.get("type") != "private" or not text.startswith("/"):
            return
        chat_id = str(chat["id"])
        cmd, _, arg = text.partition(" ")
        cmd = cmd.split("@")[0].lower()
        name = (msg.get("from") or {}).get("first_name") or "Telegram user"
        try:
            if cmd == "/start" and arg.strip():
                ok = db.pair_link(arg.strip(), chat_id, name)
                reply = (f"✅ Connected, {name}. Alerts for the rules you create in the dashboard will arrive here, "
                         "and only here. Send /stop any time to pause them." if ok
                         else "That link has expired or was already used. Press Connect Telegram in the dashboard again.")
            elif cmd == "/start":
                reply = "Open the Connect Telegram link from the camera dashboard to link this chat."
            elif cmd == "/stop":
                n = db.unlink_chat(chat_id)
                reply = f"🛑 Disconnected. {n} rule(s) paused. You will not receive further alerts."
            else:
                return
            await self.send(chat_id, reply)
        except TelegramError as e:
            log.warning("Telegram reply failed: %s", e)

    # ---- alerts --------------------------------------------------------------
    async def send(self, chat_id: str, text: str, photo: Path | None = None) -> str:
        """Send text (with the snapshot as the photo caption if given). Raises TelegramError on failure."""
        if not self.configured:
            raise TelegramError("Telegram is not configured")
        if photo and photo.exists():
            await self._call("sendPhoto", {"chat_id": chat_id, "caption": text[:1000]},
                             files={"photo": (photo.name, photo.read_bytes(), "image/jpeg")})
        else:
            await self._call("sendMessage", {"chat_id": chat_id, "text": text[:4000]})
        return "sent"

"""Reading Fendi's group as Tommy's own Telegram account (Telethon).

One-off setup on the laptop: TELEGRAM_API_ID / TELEGRAM_API_HASH in .env (from
my.telegram.org), then fendi_login.bat: Tommy types his phone number and the
code Telegram sends, and picks the group. The login is kept in
logs/fendi/telegram.session (never committed; it's as good as a password)."""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
from pathlib import Path

FOLDER = Path("logs/fendi")
SESSION = FOLDER / "telegram"          # Telethon adds .session
CHAT_FILE = FOLDER / "chat.json"


def api_creds() -> tuple[int, str]:
    try:
        return int(os.environ["TELEGRAM_API_ID"]), os.environ["TELEGRAM_API_HASH"]
    except (KeyError, ValueError):
        raise SystemExit("TELEGRAM_API_ID / TELEGRAM_API_HASH missing from .env "
                         "(get them at my.telegram.org)") from None


def chat_id() -> int:
    try:
        return int(json.loads(CHAT_FILE.read_text())["id"])
    except (OSError, ValueError, KeyError):
        raise SystemExit("No Fendi group picked yet: run fendi_login.bat") from None


def _as_event(m) -> tuple:
    reply = getattr(getattr(m, "reply_to", None), "reply_to_msg_id", None)
    return ("msg", int(m.id), m.message or "", m.date, int(reply) if reply else None)


class Listener(threading.Thread):
    """Puts ("msg", id, text, date_utc, reply_to_id) on ``out`` for every new
    message in the group (after catching up from ``since_id``), or
    ("error", text) if it can't run."""

    def __init__(self, out: queue.Queue, since_id: int) -> None:
        super().__init__(daemon=True, name="fendi-telegram")
        self.out, self.since_id = out, since_id

    def run(self) -> None:
        try:
            from telethon import TelegramClient, events
        except ImportError:
            self.out.put(("error", "telethon not installed: pip install -r requirements.txt"))
            return
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            api_id, api_hash = api_creds()
            cid = chat_id()
        except SystemExit as exc:
            self.out.put(("error", str(exc)))
            return
        client = TelegramClient(str(SESSION), api_id, api_hash, loop=loop)

        async def main() -> None:
            await client.connect()
            if not await client.is_user_authorized():
                self.out.put(("error", "Telegram not logged in: run fendi_login.bat"))
                return
            chat = await client.get_entity(cid)
            if self.since_id:
                async for m in client.iter_messages(chat, min_id=self.since_id, reverse=True, limit=300):
                    self.out.put(_as_event(m))

            @client.on(events.NewMessage(chats=chat))
            async def _new(ev) -> None:
                self.out.put(_as_event(ev.message))

            # 21 Dec 2026: he often edits the SL / TP into a signal later
            @client.on(events.MessageEdited(chats=chat))
            async def _edit(ev) -> None:
                m = ev.message
                _, mid, text, date, reply = _as_event(m)
                self.out.put(("edit", mid, text, getattr(m, "edit_date", None) or date, reply))

            self.out.put(("ready", getattr(chat, "title", str(cid))))
            await client.run_until_disconnected()

        try:
            loop.run_until_complete(main())
        except Exception as exc:  # noqa: BLE001
            self.out.put(("error", f"Telegram stopped: {exc}"))
        finally:
            try:
                loop.run_until_complete(client.disconnect())
            except Exception:  # noqa: BLE001
                pass

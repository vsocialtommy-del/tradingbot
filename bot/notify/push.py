"""Phone notifications for closed trades (Tommy, 29 Nov 2026).

Claude FTMO only. When a trade fully closes (no position of it left open
in MT5) the bot sends one notification to every phone that turned them on
in the dashboard:

    Claude FTMO
    🟢 TP: £34.12
    🟢 Total daily balance: £104.00

Loss = 🔴 SL, exactly £0 = ⚪ BE. The day total is today's closed P&L
(the same number as "Today" on the dashboard).

Keys: web push needs a key pair. The bot makes its own the first time
(``keys/push_vapid.pem`` on the laptop, never leaves it) and puts only the
public half in Supabase (``push_config``) for the dashboard. Phones save
their subscription in ``push_subscriptions`` (dashboard, main PIN only).
Needs ``migrations/019_push.sql``; until then it switches itself off with
one warning. Sending runs on a background thread, so trading never waits.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

SITE = "https://tradingbot-signals-one.vercel.app"


def _money(v: float) -> str:
    return f"{'-' if v < 0 else ''}£{abs(v):,.2f}"


def message(profit: float, day_total: float | None) -> str:
    """The two lines of the notification."""
    p = round(profit, 2)
    if p > 0:
        first = f"🟢 TP: {_money(p)}"
    elif p < 0:
        first = f"🔴 SL: {_money(p)}"
    else:
        first = "⚪ BE: £0.00"
    if day_total is None:
        return first
    d = round(day_total, 2)
    dot = "🟢" if d > 0 else "🔴" if d < 0 else "⚪"
    return f"{first}\n{dot} Total daily balance: {_money(d)}"


def _ts(v: Any) -> datetime:
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


def _read_total(fn: Callable[[], float | None]) -> float | None:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"push: reading today's total failed ({exc}); sent without it")
        return None


class TradeNotifier:
    def __init__(self, supabase: Any, *, title: str, started: datetime,
                 key_path: str | Path = "keys/push_vapid.pem") -> None:
        self._sb = supabase
        self.title = title
        self.started = started
        self.key_path = Path(key_path)
        self._sent: set[str] = set()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="push")
        self._vapid: Any = None
        self._published = False
        self._off_until = 0.0
        self._warned = False

    # ---- called from the bot loop ----------------------------------------

    def note(self, rows: list[dict[str, Any]], open_keys: Iterable[str],
             day_total: float | None | Callable[[], float | None]) -> list[str]:
        """``rows``: closed_trades rows (every closed position). A setup is
        done when none of its positions is still open. Only trades that
        closed after the bot started are sent (no flood on restart).
        ``day_total`` may be a function: it's then called once, only when
        something is about to be sent, so the total is read fresh and
        includes the trade that just closed (30 Nov 2026: a stale total
        left out the last layer). Returns the keys sent this time."""
        if time.monotonic() < self._off_until:
            return []
        open_set = set(open_keys)
        by_key: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_key.setdefault(str(r["setup_key"]), []).append(r)
        sent = []
        for key, rs in sorted(by_key.items(), key=lambda kv: max(str(r["close_time"]) for r in kv[1])):
            if key in self._sent or key in open_set:
                continue
            last = max(_ts(r["close_time"]) for r in rs)
            if last < self.started:
                self._sent.add(key)          # closed before this run: never sent
                continue
            self._sent.add(key)
            if callable(day_total):
                day_total = _read_total(day_total)
            profit = sum(float(r["profit"]) for r in rs)
            body = message(profit, day_total)
            self._pool.submit(self._send_all, body, key)
            sent.append(key)
        return sent

    # ---- background thread ------------------------------------------------

    def _send_all(self, body: str, key: str) -> None:
        try:
            self._ensure_key()
            subs = self._sb.select_rows("push_subscriptions", "endpoint,p256dh,auth")
        except Exception as exc:  # noqa: BLE001
            self._failed(exc)
            return
        if not subs:
            return
        from pywebpush import WebPushException, webpush

        payload = json.dumps({"title": self.title, "body": body, "tag": key})
        for s in subs:
            info = {"endpoint": s["endpoint"], "keys": {"p256dh": s["p256dh"], "auth": s["auth"]}}
            try:
                webpush(info, payload, vapid_private_key=self._vapid,
                        vapid_claims={"sub": SITE}, ttl=3600)
            except WebPushException as exc:
                code = getattr(getattr(exc, "response", None), "status_code", None)
                if code in (404, 410):      # phone turned them off / uninstalled
                    try:
                        self._sb.delete_rows("push_subscriptions", "endpoint", s["endpoint"])
                    except Exception as e2:  # noqa: BLE001
                        logger.debug(f"push: removing a dead phone failed ({e2})")
                else:
                    logger.warning(f"push: sending to a phone failed ({exc})")
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"push: sending to a phone failed ({exc})")
        logger.info(f"push: trade {key} sent to {len(subs)} phone(s): {body.splitlines()[0]}")

    def _ensure_key(self) -> None:
        """Make (once) or load the key pair; publish the public half."""
        from cryptography.hazmat.primitives import serialization
        from py_vapid import Vapid

        if self._vapid is None:
            if self.key_path.exists():
                self._vapid = Vapid.from_file(str(self.key_path))
            else:
                self.key_path.parent.mkdir(parents=True, exist_ok=True)
                v = Vapid()
                v.generate_keys()
                v.save_key(str(self.key_path))
                self._vapid = v
                logger.info(f"push: made a new notification key ({self.key_path})")
        if not self._published:
            raw = self._vapid.public_key.public_bytes(
                serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
            pub = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
            self._sb.upsert_rows("push_config", [{"id": "vapid", "public_key": pub}], on_conflict="id")
            self._published = True

    def publish_key(self) -> None:
        """Called once at start (background) so the dashboard can show the
        "turn on notifications" button before the first trade closes."""
        def go() -> None:
            try:
                self._ensure_key()
            except Exception as exc:  # noqa: BLE001
                self._failed(exc)
        self._pool.submit(go)

    def _failed(self, exc: Exception) -> None:
        s = str(exc).lower()
        if "push_" in s and ("does not exist" in s or "not find" in s or "42p01" in s):
            if not self._warned:
                logger.warning("push: run migrations/019_push.sql in the M1 bot's Supabase to "
                               "turn on phone notifications. Trading not affected.")
                self._warned = True
            self._off_until = time.monotonic() + 600
        else:
            logger.warning(f"push: failed ({exc}); trading not affected")

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

"""The CLAUDE DEMO slot in Fendi mode (``python -m bot.main --bot m5`` when
M5_MODE is fendi, the default since 18 Dec 2026)."""
from __future__ import annotations

import os
import queue
import signal
import threading
import time
from datetime import datetime, timedelta, timezone

from loguru import logger

from bot.execution.mt5_connector import MT5Connector
from bot.fendi.telegram import FOLDER, Listener
from bot.fendi.trader import FENDI_MAGIC, RISK_GBP, SYMBOL, FendiTrader

LABEL = "Golden Results Signal"   # the name on the dashboard (Tommy, 18 Dec 2026)
# The demo's calendar starts fresh from when Fendi mode went live (Tommy,
# 18 Dec 2026). The CLAUDE DEMO trades before it stay in the database.
CALENDAR_FROM = "2026-12-18T18:15:00+00:00"


def _broker_offset(mt5) -> timedelta | None:
    """Broker server clock minus UTC, from the latest tick (MT5 gives server
    time). None when the market is shut and the tick is stale.

    29 Dec 2026: a stale weekend tick that happened to sit within 2 minutes
    of a whole number of hours (e.g. 71 h old) passed as a "71 h offset" and
    put Thursday's trades on Saturday / Sunday in the calendar. A real broker
    clock is UTC-12 to UTC+14, same check as Claude FTMO's."""
    try:
        tick = mt5.get_current_price(SYMBOL)["time"]
    except Exception:  # noqa: BLE001
        return None
    diff = (tick - datetime.now(timezone.utc)).total_seconds()
    hours = round(diff / 3600)
    if abs(diff - hours * 3600) > 120 or not -12 <= hours <= 14:
        return None
    return timedelta(hours=hours)


def _closed_rows(mt5, offset: timedelta, days: float = 2) -> list[dict]:
    """Fendi trades closed in the last ``days`` days, for the calendar. Both
    entries of one signal count as one trade (setup_key = his message id)."""
    from bot.dashboard.bridge import build_closed_trades
    from bot.fendi.trader import FENDI_MAGIC
    now = datetime.now(timezone.utc)
    deals = mt5.get_deals(now - timedelta(days=days) + offset, now + timedelta(days=1))
    known: dict[int, str] = {}
    for d in deals:
        c = d.get("comment") or ""
        if d.get("magic") == FENDI_MAGIC and c.startswith("fendi:") and d.get("position_id"):
            known[int(d["position_id"])] = "fendi" + c.split(":")[1]
    return build_closed_trades(deals, bot="M5", magic=FENDI_MAGIC,
                               server_offset=offset, known=known)


def _scorecard_update(mt5, trader, offset: timedelta) -> None:
    """Every 5 minutes: our £ per signal, what's open / waiting, and what
    price did from his levels (23 Dec 2026)."""
    from bot.fendi.trader import FENDI_MAGIC
    card = trader.card
    if card is None or not card.rows:
        return
    now = datetime.now(timezone.utc)
    oldest = min(datetime.fromisoformat(r["posted"]) for r in card.rows.values())
    deals = mt5.get_deals(max(oldest, now - timedelta(days=14)) + offset - timedelta(hours=1),
                          now + timedelta(days=1))
    pos_sig: dict[int, int] = {}
    for d in deals:
        c = d.get("comment") or ""
        if d.get("magic") == FENDI_MAGIC and c.startswith("fendi:") and d.get("position_id"):
            pos_sig[int(d["position_id"])] = int(c.split(":")[1])
    pl: dict[int, float] = {}
    for d in deals:
        k = pos_sig.get(int(d.get("position_id") or 0))
        if k is not None:
            pl[k] = pl.get(k, 0.0) + float(d.get("profit", 0) or 0) + float(d.get("commission", 0) or 0) \
                + float(d.get("swap", 0) or 0)
    def ids(items) -> set[int]:
        out = set()
        for p in items or []:
            c = p.get("comment") or ""
            if c.startswith("fendi:"):
                out.add(int(c.split(":")[1]))
        return out
    open_ids = ids(mt5.get_open_positions(symbol=SYMBOL))
    waiting_ids = ids(mt5.get_pending_orders(SYMBOL))
    # closed positions only: drop open ones' running deals from the £
    pl = {k: v for k, v in pl.items() if k not in open_ids}
    card.our_results(pl, open_ids, waiting_ids)
    mins = int(min((now - oldest).total_seconds() / 60 + 30, 14 * 1440))
    card.market(mt5.get_ohlc(SYMBOL, "M1", max(mins, 60)), offset, now)
    card.save()


def _dashboard():
    """The dashboard's status writer for the M5 slot, or None if Supabase
    isn't set up (trading carries on either way)."""
    try:
        from bot.dashboard.bridge import DashboardBridge
        from bot.logging.supabase_logger import SupabaseLogger
        return DashboardBridge(SupabaseLogger.from_env(), "M5")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"fendi: no dashboard status ({exc}); trading not affected")
        return None


def _today(rows: list[dict], now: datetime, floating: float) -> dict:
    """The card's Today line: Fendi trades closed today (dashboard day), both
    entries of one signal counted as one trade, like the calendar."""
    from bot.dashboard.bridge import calendar_day
    day = calendar_day(now).isoformat()
    by_signal: dict[str, float] = {}
    for r in sorted(rows, key=lambda r: r["close_time"]):
        if r.get("trading_day") == day:
            k = r.get("setup_key") or str(r.get("position_id"))
            by_signal[k] = by_signal.get(k, 0.0) + float(r.get("profit") or 0.0)
    results = list(by_signal.values())
    streak = 0
    for p in reversed(results):
        if p >= 0:
            break
        streak += 1
    return {"trading_day": day, "realised": round(sum(results), 2),
            "floating": round(floating, 2), "trades": len(results),
            "wins": sum(1 for p in results if p > 0),
            "losses": sum(1 for p in results if p < 0),
            "loss_streak": streak, "blocked": False, "blocked_reason": None}


def _status(mt5, trader, listener_on: bool, started: datetime, risk: float,
            offset: timedelta | None = None) -> dict:
    data: dict = {
        "bot": "M5", "label": LABEL, "mode": "fendi", "timeframe": "Telegram",
        "calendar_from": CALENDAR_FROM,
        "started_at": started.isoformat(), "pid": os.getpid(), "trading_enabled": True,
        "fendi": {
            "telegram": listener_on,
            "live_signals": sum(1 for v in trader.live.values() if not v.done),
            "last_message": trader.last_msg_id, "risk": risk,
        },
    }
    try:
        px = mt5.get_current_price(SYMBOL)
        data.update(bid=round(px["bid"], 2), ask=round(px["ask"], 2),
                    spread=round(px["ask"] - px["bid"], 2))
    except Exception:  # noqa: BLE001
        pass
    try:
        a = mt5.get_account_info()
        data["account"] = {"login": a.get("login"), "server": a.get("server"),
                           "currency": a.get("currency"),
                           "balance": round(float(a.get("balance", 0.0)), 2),
                           "equity": round(float(a.get("equity", 0.0)), 2)}
    except Exception:  # noqa: BLE001
        data["account"] = None
    try:      # open trades + their live P/L on the card (23 Dec 2026: it showed none)
        positions = mt5.get_open_positions(symbol=SYMBOL) or []
    except Exception:  # noqa: BLE001
        positions = []
    data["open_positions"] = [
        {"ticket": p.get("ticket"), "direction": "BUY" if p.get("type") == 0 else "SELL",
         "volume": p.get("volume"), "entry": round(float(p.get("price_open", 0.0)), 2),
         "sl": round(float(p.get("sl", 0.0) or 0.0), 2) or None,
         "tp": round(float(p.get("tp", 0.0) or 0.0), 2) or None,
         "profit": round(float(p.get("profit", 0.0)), 2)}
        for p in positions]
    if offset is not None:   # the Today line (22 Dec 2026: it showed "–")
        try:
            floating = sum(float(p.get("profit", 0.0) or 0.0) for p in positions)
            data["today"] = _today(_closed_rows(mt5, offset), datetime.now(timezone.utc), floating)
        except Exception:  # noqa: BLE001
            pass
    return data


def handle_event(trader, ev: tuple) -> None:
    """One event from the Telegram listener."""
    if ev[0] in ("msg", "pmsg"):
        _, mid, text, when, reply_to = ev
        if ev[0] == "pmsg" and mid > trader.last_msg_id:
            logger.warning(f"fendi: message {mid} came in from the regular read (the live update missed it)")
        trader.on_message(mid, text, when.astimezone(timezone.utc), reply_to)
    elif ev[0] == "edit":
        _, mid, text, when, reply_to = ev
        trader.on_edit(mid, text, when.astimezone(timezone.utc), reply_to)
    elif ev[0] == "ready":
        logger.info(f"fendi: reading {ev[1]}")
    elif ev[0] == "warn":
        logger.warning(f"fendi: {ev[1]}")
    else:
        logger.error(f"fendi: {ev[1]}")


def run() -> None:
    stop = threading.Event()

    def _stop(signum, frame) -> None:
        logger.info(f"signal {signum} received; stopping Fendi mode")
        stop.set()

    for s in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, s):
            signal.signal(getattr(signal, s), _stop)

    mt5 = MT5Connector.from_env(magic=FENDI_MAGIC)
    mt5.connect()
    risk = float(os.environ.get("FENDI_RISK", RISK_GBP))
    trader = FendiTrader(mt5, FOLDER / "state.json", risk=risk)
    trader.load()
    logger.info(f"Fendi mode on {os.environ.get('MT5_LOGIN', '?')}: his signals (risky ones at half risk), "
                f"5 layers (1-2-4-8-16, £{risk:g} at his SL) from his edge to the far edge of his zone, "
                f"hard SL on his number (\"M5 close\": M5 open+close rule, backup SL 10 pts past), "
                f"TP his TP1 (TP open: 4 pts); his first message closes all but the deepest layer, that one to break even")
    dash = _dashboard()
    started = datetime.now(timezone.utc)
    last_status = 0.0
    last_sync = 0.0
    resynced = False
    last_card = 0.0
    offset: timedelta | None = None
    events: queue.Queue = queue.Queue()
    listener: Listener | None = None
    retry_at = 0.0
    last_tick = 0.0
    last_beat = 0.0
    while not stop.is_set():
        now = time.monotonic()
        if (listener is None or not listener.is_alive()) and now >= retry_at:
            listener = Listener(events, trader.last_msg_id)
            listener.start()
            retry_at = now + 60
        try:
            while True:
                handle_event(trader, events.get_nowait())
        except queue.Empty:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"fendi: message handling failed ({exc})")
        if now - last_tick >= 5:
            last_tick = now
            try:
                trader.tick(datetime.now(timezone.utc))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"fendi: check failed ({exc}); reconnecting MT5")
                try:
                    mt5.connect()
                except Exception:  # noqa: BLE001
                    pass
        if dash is not None and now - last_status >= 30:
            last_status = now
            try:
                on = bool(listener and listener.is_alive())
                offset = offset or _broker_offset(mt5)
                dash.write_status(_status(mt5, trader, on, started, risk, offset),
                                  datetime.now(timezone.utc))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"fendi: dashboard status failed ({exc})")
        if dash is not None and now - last_sync >= 60:
            last_sync = now
            try:
                offset = _broker_offset(mt5) or offset
                if offset is not None:
                    login = getattr(mt5, "_login", None)
                    # The first sync after a start re-sends every trade since the
                    # calendar began (upserts by position), so a day that was put
                    # on the wrong date gets corrected (29 Dec 2026).
                    days = 2 if resynced else (
                        datetime.now(timezone.utc) - datetime.fromisoformat(CALENDAR_FROM)).total_seconds() / 86400 + 1
                    if not resynced:
                        dash.synced_positions.clear()
                    dash.sync_trades(_closed_rows(mt5, offset, days),
                                     account=login if isinstance(login, int) else None)
                    resynced = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"fendi: calendar sync failed ({exc}); trading not affected")
        if now - last_card >= 300:
            last_card = now
            try:
                offset = offset or _broker_offset(mt5)
                if offset is not None:
                    _scorecard_update(mt5, trader, offset)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"fendi: scorecard update failed ({exc}); trading not affected")
        if now - last_beat >= 600:
            last_beat = now
            open_ = sum(1 for v in trader.live.values() if not v.done)
            logger.info(f"fendi heartbeat: telegram {'on' if listener and listener.is_alive() else 'OFF'}, "
                        f"{open_} signal(s) live, last message {trader.last_msg_id}"
                        + (f", paper risky: {trader.paper.totals()[0]} done £{trader.paper.totals()[1]:+.0f}"
                           if trader.paper is not None else "")
                        + (f", scorecard: {trader.card.summary()}" if trader.card is not None else ""))
        time.sleep(1)
    try:
        mt5.disconnect()
    except Exception:  # noqa: BLE001
        pass

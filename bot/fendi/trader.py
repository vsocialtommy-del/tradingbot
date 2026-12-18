"""Trading Fendi's signals on the CLAUDE DEMO account (18 Dec 2026).

Backtest (his non-risky signals, FTMO candles, £100 a trade): 77 trades in six
months, +£711. Rules:

* only non-risky signals ("Risky" / "High risk" ones are skipped)
* after he posts: the whole position goes in once price is 20% into his zone
  (a limit order there; at market if price is already deeper, but not past
  his SL)
* his SL is the M5 rule, as he trades it: out only when an M5 candle opens
  AND closes past his SL (the bot checks every closed M5 candle). The SL
  sitting at the broker is a backup 10 pts past his SL, only there in case
  the bot stops; it was never touched in the backtest
* £100 risk is measured to his SL; TP at his TP1 (TP open: 4 pts past the
  zone edge)
* pending orders are cancelled at his first follow-up message or after 4 h
* his first follow-up (a reply to the signal): "risk hit" / "failed" closes
  the trade; anything else moves the SL to break even if the trade is in
  profit then (if not, his SL stays)
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

from bot.fendi.parse import Signal, parse_signal, reply_kind

SYMBOL = "XAUUSD"
RISK_GBP = 100.0
BACKUP_PTS = 10.0             # broker SL this far past his SL (bot-down backup)
PENDING_FOR = timedelta(hours=4)
FENDI_MAGIC = 771100          # tags the demo's Fendi orders


class Broker(Protocol):       # the parts of MT5Connector used here
    def get_current_price(self, symbol: str) -> dict[str, Any]: ...
    def calc_loss_per_lot(self, symbol: str, direction: str, entry: float, sl: float) -> float | None: ...
    def place_limit_order(self, symbol, direction, lot_size, price, sl=None, tp=None, comment="") -> int: ...
    def get_ohlc(self, symbol: str, timeframe: str, count: int) -> Any: ...
    def place_market_order(self, symbol, direction, lot_size, sl=None, tp=None, comment="") -> int: ...
    def cancel_pending_order(self, ticket: int) -> None: ...
    def get_pending_orders(self, symbol: str | None = None) -> list[dict[str, Any]]: ...
    def get_open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]: ...
    def modify_order(self, ticket: int, sl: float | None = None, tp: float | None = None) -> None: ...
    def close_position(self, ticket: int, partial_lots: float | None = None) -> None: ...


@dataclass
class Live:
    """One of his signals the demo is trading."""
    msg_id: int
    direction: str
    entry: float
    sl: float                 # his SL (the M5 rule line)
    tp: float
    ticket: int               # order ticket (= position ticket once filled)
    posted: str               # ISO UTC
    backup: float = 0.0       # broker SL (10 pts past his)
    replied: bool = False
    be: bool = False          # SL moved to break even at his message
    last_bar: int = 0         # last M5 candle checked for the SL rule
    done: bool = False
    note: str = ""


@dataclass
class FendiTrader:
    broker: Broker
    state_file: Path
    risk: float = RISK_GBP
    live: dict[int, Live] = field(default_factory=dict)
    last_msg_id: int = 0

    # ---- state -----------------------------------------------------------
    def load(self) -> None:
        try:
            raw = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return
        self.last_msg_id = int(raw.get("last_msg_id", 0))
        self.live = {int(k): Live(**v) for k, v in raw.get("live", {}).items()}

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        live = {k: asdict(v) for k, v in self.live.items() if not v.done}
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"last_msg_id": self.last_msg_id, "live": live}, indent=1))
        tmp.replace(self.state_file)

    # ---- messages --------------------------------------------------------
    def on_message(self, msg_id: int, text: str, when: datetime, reply_to: int | None) -> None:
        """Every new message in his group, oldest first."""
        if msg_id <= self.last_msg_id:
            return
        self.last_msg_id = msg_id
        try:
            if reply_to is not None and reply_to in self.live:
                self._on_reply(self.live[reply_to], text)
            elif reply_to is None:
                sig = parse_signal(text)
                if sig is not None:
                    self._on_signal(msg_id, sig, when)
        finally:
            self.save()

    def _on_signal(self, msg_id: int, sig: Signal, when: datetime) -> None:
        tag = f"{sig.direction} {sig.bottom:g}-{sig.top:g} SL {sig.sl:g}"
        if sig.risky:
            logger.info(f"fendi: skipped risky signal {tag}")
            return
        if datetime.now(timezone.utc) - when > timedelta(minutes=10):
            logger.info(f"fendi: skipped old signal {tag} (posted {when:%H:%M} UTC)")
            return
        d = 1 if sig.direction == "BUY" else -1
        px = self.broker.get_current_price(SYMBOL)
        here = px["ask"] if d == 1 else px["bid"]        # price we'd get now
        if (here - sig.sl) * d <= 0:
            logger.info(f"fendi: skipped {tag}: price {here:.2f} already past his SL")
            return
        per_lot = self.broker.calc_loss_per_lot(SYMBOL, sig.direction, sig.entry, sig.sl)
        if not per_lot:
            logger.warning(f"fendi: skipped {tag}: can't price the SL")
            return
        lots = max(0.01, math.floor(self.risk / per_lot * 100) / 100)
        comment = f"fendi:{msg_id}"
        backup = round(sig.sl - d * BACKUP_PTS, 2)
        if (here - sig.entry) * d <= 0:                  # already 20%+ into the zone
            ticket = self.broker.place_market_order(SYMBOL, sig.direction, lots, sl=backup,
                                                    tp=sig.tp, comment=comment)
            how = f"at market {here:.2f}"
        else:
            ticket = self.broker.place_limit_order(SYMBOL, sig.direction, lots, sig.entry,
                                                   sl=backup, tp=sig.tp, comment=comment)
            how = f"limit at {sig.entry:.2f}"
        self.live[msg_id] = Live(msg_id, sig.direction, sig.entry, sig.sl, sig.tp, ticket,
                                 when.isoformat(), backup=backup)
        logger.info(f"fendi: {tag} TP {sig.tp:g}: {lots:.2f} lots {how} (ticket {ticket}); "
                    f"out on an M5 open+close past {sig.sl:g}, backup SL {backup:g}")

    def _on_reply(self, lv: Live, text: str) -> None:
        if lv.replied or lv.done:
            return
        lv.replied = True
        kind = reply_kind(text)
        pos = self._position(lv)
        if pos is None:
            self._cancel(lv, "his first message came before it filled")
            return
        d = 1 if lv.direction == "BUY" else -1
        if kind == "bad":
            self.broker.close_position(pos["ticket"])
            lv.done, lv.note = True, "closed on his risk-hit message"
            logger.info(f"fendi: {lv.msg_id} closed: \"{text[:40]}\"")
            return
        px = self.broker.get_current_price(SYMBOL)
        now = px["bid"] if d == 1 else px["ask"]          # price we'd close at
        if (now - lv.entry) * d > 0:
            self.broker.modify_order(pos["ticket"], sl=lv.entry)
            lv.be = True
            logger.info(f"fendi: {lv.msg_id} SL to break even {lv.entry:.2f} after \"{text[:40]}\"")
        else:
            logger.info(f"fendi: {lv.msg_id} his message came while in a loss; his SL stays")

    # ---- housekeeping (every few seconds) ---------------------------------
    def tick(self, now: datetime) -> None:
        changed = False
        bars = None
        for lv in list(self.live.values()):
            if lv.done:
                continue
            pending = self._pending(lv)
            pos = self._position(lv)
            if pending is not None and now - datetime.fromisoformat(lv.posted) > PENDING_FOR:
                self._cancel(lv, "not filled within 4 hours"); changed = True
            elif pending is None and pos is None:
                lv.done, lv.note = True, "closed (TP / BE / backup SL)"; changed = True
                logger.info(f"fendi: {lv.msg_id} finished")
            elif pos is not None and not lv.be:
                if bars is None:
                    bars = self.broker.get_ohlc(SYMBOL, "M5", 3)
                changed |= self._m5_rule(lv, pos, bars)
        if changed:
            self.save()

    def _m5_rule(self, lv: Live, pos: dict[str, Any], bars: Any) -> bool:
        """His SL: out when a closed M5 candle opened AND closed past it.
        ``bars``: the last few M5 candles, the forming one last."""
        if bars is None or len(bars) < 2:
            return False
        bar = bars.iloc[-2]                               # last closed candle
        t = int(bars.index[-2].timestamp())
        if t <= lv.last_bar:
            return False
        lv.last_bar = t
        if t + 300 <= int(pos.get("time", 0)):            # closed before we were in
            return True
        d = 1 if lv.direction == "BUY" else -1
        o, c = float(bar["open"]), float(bar["close"])
        if (lv.sl - o) * d > 0 and (lv.sl - c) * d > 0:
            self.broker.close_position(pos["ticket"])
            lv.done, lv.note = True, "M5 candle opened and closed past his SL"
            logger.info(f"fendi: {lv.msg_id} closed: M5 candle {o:.2f} -> {c:.2f} past his SL {lv.sl:g}")
        return True

    def _pending(self, lv: Live) -> dict[str, Any] | None:
        return next((o for o in self.broker.get_pending_orders(SYMBOL) if int(o["ticket"]) == lv.ticket), None)

    def _position(self, lv: Live) -> dict[str, Any] | None:
        for p in self.broker.get_open_positions(SYMBOL):
            if int(p["ticket"]) == lv.ticket or int(p.get("identifier", 0)) == lv.ticket \
                    or p.get("comment") == f"fendi:{lv.msg_id}":
                return p
        return None

    def _cancel(self, lv: Live, why: str) -> None:
        if self._pending(lv) is not None:
            try:
                self.broker.cancel_pending_order(lv.ticket)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"fendi: cancel {lv.ticket} failed ({exc})")
        lv.done, lv.note = True, why
        logger.info(f"fendi: {lv.msg_id} order cancelled: {why}")

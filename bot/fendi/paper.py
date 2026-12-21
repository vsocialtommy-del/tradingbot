"""Paper-trading Fendi's RISKY signals (21 Dec 2026, Tommy).

The demo doesn't trade his risky signals (6-month backtest: -£377 on 80 of
them, vs +£449 on the non-risky ones). Tommy still wants to see how they end
up over time, so each one is traded on paper with exactly the live rules:
0.01 at the top of his zone + the rest of £100 at 20% in, one visit only, his
SL by the M5 open+close rule (backup 10 pts past), out at his TP1 (TP open:
4 pts past the zone), his first follow-up moves entries in profit to break
even or closes on "risk hit", orders waiting more than 4 h are dropped.

Nothing is sent to MT5: the live price and the last closed M1 / M5 candles
decide fills and exits. Finished ones go to logs/fendi/paper_risky.csv.
"""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from bot.fendi.parse import Signal, reply_kind

SYMBOL = "XAUUSD"
TOP_LOTS = 0.01
BACKUP_PTS = 10.0
PENDING_FOR = timedelta(hours=4)
COMM_PER_LOT = 4.0           # £ round trip, as in the backtests
CSV_NAME = "paper_risky.csv"
FIELDS = ["closed_uk", "msg_id", "direction", "zone", "sl", "tp", "top_fill", "main_fill",
          "exit", "how", "pnl_gbp"]


@dataclass
class PaperLeg:
    name: str                 # "top" (0.01 at the zone edge) or "20" (the rest, 20% in)
    price: float
    lots: float
    fill: float | None = None
    exit: float | None = None
    cancelled: bool = False
    be: bool = False


@dataclass
class PaperTrade:
    msg_id: int
    direction: str
    top: float
    bottom: float
    near: float
    sl: float
    tp: float
    posted: str               # ISO UTC
    vpp: float                # £ per 1.00 price move per 1.00 lot
    legs: list[PaperLeg] = field(default_factory=list)
    touched: bool = False
    touch_bar: int = 0
    last_m1: int = 0
    last_m5: int = 0
    replied: bool = False
    done: bool = False
    how: str = ""

    @property
    def d(self) -> int:
        return 1 if self.direction == "BUY" else -1

    @property
    def backup(self) -> float:
        return self.sl - self.d * BACKUP_PTS


@dataclass
class PaperBook:
    broker: Any
    folder: Path
    risk: float = 100.0
    trades: dict[int, PaperTrade] = field(default_factory=dict)

    # ---- state ------------------------------------------------------------
    def to_state(self) -> dict:
        return {str(k): asdict(v) for k, v in self.trades.items() if not v.done}

    def from_state(self, raw: dict) -> None:
        for k, v in (raw or {}).items():
            legs = [PaperLeg(**g) for g in v.pop("legs", [])]
            self.trades[int(k)] = PaperTrade(**v, legs=legs)

    def has(self, msg_id: int) -> bool:
        return msg_id in self.trades and not self.trades[msg_id].done

    # ---- signals and his messages -----------------------------------------
    def open(self, msg_id: int, sig: Signal, when: datetime) -> None:
        d = 1 if sig.direction == "BUY" else -1
        per_top = self.broker.calc_loss_per_lot(SYMBOL, sig.direction, sig.near, sig.sl)
        per_20 = self.broker.calc_loss_per_lot(SYMBOL, sig.direction, sig.entry, sig.sl)
        if not per_top or not per_20:
            logger.warning(f"fendi paper: can't price risky signal {msg_id}")
            return
        vpp = per_top / abs(sig.near - sig.sl)
        lots = max(0.01, math.floor((self.risk - TOP_LOTS * per_top) / per_20 * 100) / 100)
        p = PaperTrade(msg_id, sig.direction, sig.top, sig.bottom, sig.near, sig.sl, sig.tp,
                       when.isoformat(), vpp,
                       legs=[PaperLeg("top", sig.near, TOP_LOTS), PaperLeg("20", sig.entry, lots)])
        try:
            m1 = self.broker.get_ohlc(SYMBOL, "M1", 3)
            m5 = self.broker.get_ohlc(SYMBOL, "M5", 3)
            p.last_m1 = int(m1.index[-2].timestamp())
            p.last_m5 = int(m5.index[-2].timestamp())
        except Exception:  # noqa: BLE001
            pass
        px = self.broker.get_current_price(SYMBOL)
        here = px["ask"] if d == 1 else px["bid"]
        for g in p.legs:                       # already past an entry: filled at market
            if (here - g.price) * d <= 0:
                g.fill = here
                p.touched = True
        self.trades[msg_id] = p
        logger.info(f"fendi paper: risky {sig.direction} {sig.bottom:g}-{sig.top:g} SL {sig.sl:g} "
                    f"TP {sig.tp:g}: tracking on paper (0.01 @ {sig.near:g} + {lots:.2f} @ {sig.entry:g})")

    def levels(self, msg_id: int, sl: float | None, tp: float | None) -> None:
        p = self.trades.get(msg_id)
        if p is None or p.done:
            return
        d = p.d
        if sl is not None and (sl - (p.bottom if d == 1 else p.top)) * d <= 0:
            p.sl = sl
        if tp is not None and (tp - p.near) * d > 0:
            p.tp = tp

    def reply(self, msg_id: int, text: str, now: datetime) -> None:
        """His first follow-up to a risky signal."""
        p = self.trades.get(msg_id)
        if p is None or p.done or p.replied:
            return
        p.replied = True
        for g in p.legs:
            if g.fill is None:
                g.cancelled = True
        px = self.broker.get_current_price(SYMBOL)
        out = px["bid"] if p.d == 1 else px["ask"]
        kind = reply_kind(text)
        for g in self._open(p):
            if kind == "bad":
                g.exit = out
            elif (out - g.fill) * p.d > 0:
                g.be = True
        self._finish_if_done(p, "risk hit message" if kind == "bad" else "", now)

    # ---- every few seconds --------------------------------------------------
    def tick(self, now: datetime, m1: Any, m5: Any) -> None:
        if not any(not p.done for p in self.trades.values()):
            return
        px = self.broker.get_current_price(SYMBOL)
        bid, ask = float(px["bid"]), float(px["ask"])
        spread = ask - bid
        for p in list(self.trades.values()):
            if p.done:
                continue
            lo = hi = bid                       # bid prices seen since the last check
            closed_m1 = None
            if m1 is not None and len(m1) >= 2 and int(m1.index[-2].timestamp()) > p.last_m1:
                b = m1.iloc[-2]
                lo, hi = min(lo, float(b["low"])), max(hi, float(b["high"]))
                closed_m1 = (int(m1.index[-2].timestamp()), float(b["close"]))
                p.last_m1 = closed_m1[0]
            self._fills(p, lo, hi, spread, closed_m1)
            self._exits(p, lo, hi, spread, m5)
            if datetime.fromisoformat(p.posted) + PENDING_FOR < now:
                for g in p.legs:
                    if g.fill is None:
                        g.cancelled = True
            self._finish_if_done(p, "", now)

    def _fills(self, p: PaperTrade, lo: float, hi: float, spread: float, closed_m1) -> None:
        d = p.d
        for g in p.legs:
            if g.fill is not None or g.cancelled:
                continue
            reach = (lo + spread <= g.price) if d == 1 else (hi >= g.price)
            if reach:
                g.fill = g.price
                p.touched = True
                if not p.touch_bar and closed_m1:
                    p.touch_bar = closed_m1[0]
        # one visit only: an M1 close back out of his zone cancels the 20% order
        if p.touched and closed_m1 and closed_m1[0] >= p.touch_bar and (closed_m1[1] - p.near) * d > 0:
            for g in p.legs:
                if g.fill is None:
                    g.cancelled = True

    def _exits(self, p: PaperTrade, lo: float, hi: float, spread: float, m5: Any) -> None:
        d = p.d
        legs = self._open(p)
        if not legs:
            return
        # TP / backup SL / break even on the price seen (bid for buys, ask for sells)
        best = hi if d == 1 else lo + spread
        worst = lo if d == 1 else hi + spread
        for g in legs:
            if (best - p.tp) * d >= 0:
                g.exit = p.tp
            elif (worst - p.backup) * d <= 0:
                g.exit = p.backup
            elif g.be and (worst - g.fill) * d <= 0:
                g.exit = g.fill
        # his SL: a closed M5 candle that opened AND closed past it
        if m5 is not None and len(m5) >= 2 and int(m5.index[-2].timestamp()) > p.last_m5:
            b = m5.iloc[-2]
            p.last_m5 = int(m5.index[-2].timestamp())
            o, c = float(b["open"]), float(b["close"])
            if (p.sl - o) * d > 0 and (p.sl - c) * d > 0:
                for g in self._open(p):
                    if not g.be:
                        g.exit = c if d == 1 else c + spread

    def _open(self, p: PaperTrade) -> list[PaperLeg]:
        return [g for g in p.legs if g.fill is not None and g.exit is None]

    def _finish_if_done(self, p: PaperTrade, how: str, now: datetime) -> None:
        if self._open(p) or any(g.fill is None and not g.cancelled for g in p.legs):
            return
        p.done = True
        filled = [g for g in p.legs if g.fill is not None]
        pnl = sum(g.lots * (g.exit - g.fill) * p.d * p.vpp - g.lots * COMM_PER_LOT for g in filled)
        if not filled:
            p.how = "not filled"
        elif how:
            p.how = how
        else:
            ex = filled[0].exit
            p.how = ("TP" if abs(ex - p.tp) < 1e-6 else "break even" if all(g.be for g in filled)
                     else "backup SL" if abs(ex - p.backup) < 1e-6 else "his SL (M5 rule)")
        top = next(g for g in p.legs if g.name == "top")
        main = next(g for g in p.legs if g.name == "20")
        row = {"closed_uk": now.astimezone(timezone.utc).isoformat(timespec="minutes"),
               "msg_id": p.msg_id, "direction": p.direction, "zone": f"{p.bottom:g}-{p.top:g}",
               "sl": f"{p.sl:g}", "tp": f"{p.tp:g}",
               "top_fill": "" if top.fill is None else f"{top.fill:.2f}",
               "main_fill": "" if main.fill is None else f"{main.fill:.2f} x {main.lots:.2f}",
               "exit": "" if not filled else f"{filled[0].exit:.2f}", "how": p.how,
               "pnl_gbp": f"{pnl:.2f}"}
        self._write(row)
        n, total = self.totals()
        logger.info(f"fendi paper: risky {p.msg_id} {p.direction} {p.bottom:g}-{p.top:g} finished: "
                    f"{p.how}, £{pnl:+.2f} (paper risky so far: {n} trades, £{total:+.2f})")

    # ---- the paper log -------------------------------------------------------
    def _write(self, row: dict) -> None:
        path = self.folder / CSV_NAME
        self.folder.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

    def totals(self) -> tuple[int, float]:
        path = self.folder / CSV_NAME
        if not path.exists():
            return 0, 0.0
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("how") != "not filled"]
        return len(rows), sum(float(r["pnl_gbp"]) for r in rows)

"""Parsing Fendi's Telegram messages."""
from __future__ import annotations

import re
from dataclasses import dataclass

_PRICE = r"(\d{4}(?:\.\d+)?)"
_ZONE = re.compile(_PRICE + r"\s*-\s*" + _PRICE)
_SL = re.compile(r"\bSL\s*:?\s*" + _PRICE)
_TP1 = re.compile(r"\bTP1?\s*:?\s*" + _PRICE)
_RISKY = re.compile(r"RISK")
_BAD_REPLY = re.compile(r"RISK|FAIL|APOLOG")
_GOOD_REPLY = re.compile(r"RUNNING|TP1|TP 1|PIPS|PROFIT|💵|HIT")

DEPTH = 0.20          # whole position goes in 20% into his zone
TP_OPEN_PTS = 4.0     # TP when he leaves TP open: 4 pts past the zone edge


@dataclass(frozen=True)
class Signal:
    direction: str        # BUY / SELL
    top: float
    bottom: float
    sl: float
    tp1: float | None     # None = "TP open"
    risky: bool

    @property
    def near(self) -> float:
        """The zone edge price reaches first."""
        return self.top if self.direction == "BUY" else self.bottom

    @property
    def entry(self) -> float:
        d = 1 if self.direction == "BUY" else -1
        return round(self.near - d * DEPTH * (self.top - self.bottom), 2)

    @property
    def tp(self) -> float:
        d = 1 if self.direction == "BUY" else -1
        return self.tp1 if self.tp1 is not None else round(self.near + d * TP_OPEN_PTS, 2)


def parse_signal(text: str) -> Signal | None:
    """A Fendi signal ("Gold Sell 3700 - 3708 SL 3710 TP1 3696 ...") or None.
    Needs a direction, a zone and an SL on the right side of the zone."""
    u = (text or "").upper()
    if "BUY" in u and "SELL" not in u:
        d = "BUY"
    elif "SELL" in u and "BUY" not in u:
        d = "SELL"
    else:
        return None                      # both or neither: an update, not a signal
    if "RUNNING" in u or "TP1 HIT" in u:
        return None
    z, s = _ZONE.search(u), _SL.search(u)
    if not z or not s:
        return None
    a, b = float(z.group(1)), float(z.group(2))
    top, bottom, sl = max(a, b), min(a, b), float(s.group(1))
    if top - bottom <= 0 or top - bottom > 40:
        return None
    if (d == "BUY" and sl >= bottom) or (d == "SELL" and sl <= top):
        return None
    t = _TP1.search(u)
    tp1 = float(t.group(1)) if t else None
    if tp1 is not None and ((d == "BUY" and tp1 <= top) or (d == "SELL" and tp1 >= bottom)):
        tp1 = None
    return Signal(d, top, bottom, sl, tp1, bool(_RISKY.search(u)))


def reply_kind(text: str) -> str:
    """'bad' (risk hit / failed), 'good' (running / TP1 / pips) or 'other'."""
    u = (text or "").upper()
    if _BAD_REPLY.search(u):
        return "bad"
    if _GOOD_REPLY.search(u) or not u.strip():
        return "good"                     # empty = 💵-type message / sticker
    return "other"

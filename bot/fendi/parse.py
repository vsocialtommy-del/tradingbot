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
LINE_SL_PTS = 10.0    # one-price signal: stop 10 pts past his line until his SL arrives
# 22 Dec 2026 (Tommy): a plain SL is a hard stop on his number; when he writes
# M5 at all ("M5 Close", "(M5 Close)", "M5 Close below", "M5 Break and Close",
# or just "M5"), in the signal or edited in later, it is the M5 rule
M5_CLOSE = re.compile(r"\bM5\b(?:\W{0,3}(?:BREAK|AND|CLOS\w*|BELOW|ABOVE))*")
_ONE_PRICE = re.compile(r"(?<![\d.])" + _PRICE + r"(?![\d.])")


@dataclass(frozen=True)
class Signal:
    direction: str        # BUY / SELL
    top: float
    bottom: float
    sl: float
    tp1: float | None     # None = "TP open"
    risky: bool
    sl_given: bool = True  # False: he posted the zone first; SL = the zone's far edge for now
    line: bool = False     # one price only ("GOLD SELL 3610"): the whole entry goes on that line
    m5_close: bool = False  # he wrote "M5 close": out on the M5 rule, not a hard stop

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
    Needs a direction and a zone. 21 Dec 2026 (Tommy): he often posts the zone
    first ("Gold buy 3641-3633") and the SL / TP later, so with no SL the
    zone's far edge is the SL until his arrives. 22 Dec 2026: one price on its
    own ("GOLD SELL SLOWLY 3610") is his entry line; with no SL the stop is
    10 pts past it until his arrives."""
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
    line = False
    if z:
        a, b = float(z.group(1)), float(z.group(2))
        top, bottom = max(a, b), min(a, b)
        if top - bottom <= 0 or top - bottom > 40:
            return None
    else:
        # 22 Dec 2026 (Tommy): "GOLD SELL SLOWLY 3610" - one price is his entry line
        rest = _TP1.sub(" ", _SL.sub(" ", u))
        prices = _ONE_PRICE.findall(rest)
        if len(prices) != 1:
            return None
        top = bottom = float(prices[0])
        line = True
    sl_given = s is not None
    if s:
        sl = float(s.group(1))
    elif line:
        sl = top + LINE_SL_PTS if d == "SELL" else bottom - LINE_SL_PTS
    else:
        sl = bottom if d == "BUY" else top
    if sl_given and ((d == "BUY" and sl >= bottom) or (d == "SELL" and sl <= top)):
        return None
    t = _TP1.search(u)
    tp1 = float(t.group(1)) if t else None
    if tp1 is not None and ((d == "BUY" and tp1 <= top) or (d == "SELL" and tp1 >= bottom)):
        tp1 = None
    return Signal(d, top, bottom, sl, tp1, bool(_RISKY.search(u)), sl_given, line,
                  bool(M5_CLOSE.search(u)))


_UPDATE_WORDS = re.compile(r"RUNNING|PIPS|PROFIT|💵|HIT|RISK|FAIL|APOLOG|CLOSE")


_BARE = re.compile(r"^\s*(\d{4}(?:\.\d+)?)\s*$")


def parse_bare_price(text: str) -> float | None:
    """24 Dec 2026 (Tommy): a message that is only a price ("3657"). He
    sometimes posts the number first and adds "Gold Sell" a few seconds later."""
    m = _BARE.match(text or "")
    return float(m.group(1)) if m else None


def levels_only(text: str) -> bool:
    """A message that just gives his SL / TP ("SL 3631 TP1 3645"), not a
    running / risk-hit update."""
    sl, tp = parse_levels(text)
    u = M5_CLOSE.sub(" ", (text or "").upper())          # "SL 3604 (M5 close)" is still levels
    return (sl is not None or tp is not None) and not _UPDATE_WORDS.search(u)


def parse_levels(text: str) -> tuple[float | None, float | None]:
    """(SL, TP1) in a follow-up or an edit ("SL 3631 TP1 3645"); None = not there."""
    u = (text or "").upper()
    s, t = _SL.search(u), _TP1.search(u)
    return (float(s.group(1)) if s else None), (float(t.group(1)) if t else None)


def reply_kind(text: str) -> str:
    """'bad' (risk hit / failed), 'good' (running / TP1 / pips) or 'other'."""
    u = (text or "").upper()
    if _BAD_REPLY.search(u):
        return "bad"
    if _GOOD_REPLY.search(u) or not u.strip():
        return "good"                     # empty = 💵-type message / sticker
    return "other"

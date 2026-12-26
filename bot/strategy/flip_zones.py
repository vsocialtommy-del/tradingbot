"""Flip zones (Tommy, 26 Dec 2026): a bot M / W zone that failed becomes a
zone the other way.

A zone flips when, after it formed and broke structure (its own BOS: a close
past its foot),

1. price came back into it and built a small base INSIDE it: ``inner`` (3)
   candles in a row closing inside the zone, and then
2. it failed: a full candle (open AND close) beyond the far edge.

The flip zone is the same price band, the other direction, formed on that
failure candle. Its BOS level (and so its TP for the minimum checks) is the
lowest close (new SELL) / highest close (new BUY) between the old zone's leg
out and the failure, i.e. the swing the failure breaks. Everything after that
is the bot's normal code: BOS, freshness, H1 trend, SL, 2R TP, entries.

Zones price went straight through with no base inside lost money in the
12-month replay (M5: -£444 on 99 trades), so only the based kind is made.
On M5 the based kind barely paid (+£554 on 184 trades, -£57 without the best
3, drawdown doubled), so Claude FTMO uses it on its M15 zones only (+£787 on
57 trades, +£200 without the best 3)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from bot.strategy import vertex as V
from bot.strategy.pattern_detection import Pattern


def find_flip_zones(patterns: list[Pattern], df: pd.DataFrame, *, inner: int = 3,
                    look: int = 2000) -> list[Pattern]:
    """The flip zones of ``patterns`` (bot zones found on ``df``)."""
    if not patterns or len(df) < 3:
        return []
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    lo_ = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    idx = df.index
    n = len(df)
    out: list[Pattern] = []
    for p in patterns:
        if getattr(p, "is_flip", False):
            continue
        buy = p.direction == "BUY"
        top, bot = float(p.base.top), float(p.base.bottom)
        st = p.impulse_after.end_index + 1
        if st >= n:
            continue
        end = min(n, st + look)
        cs, os_ = c[st:end], o[st:end]
        inside = (cs >= bot) & (cs <= top)
        fail = ((os_ < bot) & (cs < bot)) if buy else ((os_ > top) & (cs > top))
        hit = np.flatnonzero(fail)
        if not len(hit):
            continue
        k0 = int(hit[0])                 # the first failure candle
        # Based: ``inner`` closes in a row inside the zone before it.
        if k0 < inner or not (np.convolve(inside[:k0].astype(np.int8),
                                          np.ones(inner, np.int8), "valid") >= inner).any():
            continue
        f = st + k0
        # A real bot zone: its own BOS (a close past its foot) before it failed.
        of = p.foot_index
        if of is not None and 0 <= of < n:
            seg = c[p.base.end_index + 1:f]
            if not len(seg) or (buy and not (seg > c[of]).any()) or (not buy and not (seg < c[of]).any()):
                continue
        d = "SELL" if buy else "BUY"
        a, b = st, f - 1                 # the base is candle f - 1; the swing is before it
        if b - a < 1:
            a = max(0, b - 3)
        if b <= a:
            continue
        foot = int(np.argmin(c[a:b]) + a) if d == "SELL" else int(np.argmax(c[a:b]) + a)
        q = V._pattern(d, idx, o, h, lo_, c, f - 1, f - 1, f - 1, f - 1, f, f, top, bot, foot)
        out.append(replace(q, is_flip=True))
    return out

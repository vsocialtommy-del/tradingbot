"""Clear BOS for M5 W / M zones (15 Dec 2026, Tommy).

A zone only trades once an M5 candle has CLOSED beyond the wick of the
bigger recent swing: walking back from the zone's BOS / TP point, small
pullbacks are skipped and the walk stops at the first bounce of at least
``frac`` x the zone height. TP is unchanged (still the near point).

Example (15 Dec 2026): SELL zone 3702.71-3708.13, TP point 3697.6, bigger
low 3691.36. A wick went under 3691.36 but no candle closed below it, so
under this rule that zone would not have traded.

12-month replay at £50 on FTMO prices (14 Nov 2025 - 13 Nov 2026), frac 1.0:
+£1,925 on 1,015 trades, worst drawdown -£1,708, vs +£1,735 on 1,066,
-£1,728. M5 W / M trades 113 for +£277 vs 171 for +£5.
"""

from __future__ import annotations

import pandas as pd

from bot.strategy.vertex import _zigzag_foot

FOOT_MAX_LOOKBACK = 120
WICK_BARS = 2


def clear_bos_level(zone, df: pd.DataFrame, frac: float) -> float | None:
    """The price an M5 close has to get beyond: the lowest low (SELL) /
    highest high (BUY) of the candles around the bigger swing. ``None``
    when the zone has no BOS point in ``df`` (rule doesn't apply)."""
    swing = getattr(zone, "broken_swing", None)
    if swing is None or df is None or swing.time not in df.index:
        return None
    sell = zone.direction == "SELL"
    closes = df["close"].to_numpy(float)
    f0 = int(df.index.get_loc(swing.time))
    height = float(zone.top) - float(zone.bottom)
    f1 = _zigzag_foot(closes, f0, sell, frac * height, FOOT_MAX_LOOKBACK)
    lo, hi = max(0, f1 - WICK_BARS), min(f0, f1 + WICK_BARS)
    if sell:
        return float(df["low"].iloc[lo:hi + 1].min())
    return float(df["high"].iloc[lo:hi + 1].max())


def closed_beyond(zone, df: pd.DataFrame, level: float, since: pd.Timestamp) -> bool:
    """True once a candle after ``since`` closed beyond ``level``."""
    i0 = int(df.index.searchsorted(since, side="right"))
    seg = df["close"].to_numpy(float)[i0:]
    if zone.direction == "SELL":
        return bool((seg < level).any())
    return bool((seg > level).any())

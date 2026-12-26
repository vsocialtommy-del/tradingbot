"""Candles as MT5 would hand them to the bot during the replay.

``get(tf, count)`` returns the last ``count`` candles with the LAST row
the candle still forming (as ``copy_rates_from_pos(..., 0, count)`` does
live): M1 from the M1 export, M5 from the M5 export, and the forming
candle built from the price path walked so far.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_mt5_bars(path: str) -> pd.DataFrame:
    """MT5 'Export bars' file (tab separated) → open/high/low/close/volume/
    spread (spread in price units), indexed by the broker time (labelled
    UTC, as the live bot sees MT5 candles)."""
    d = pd.read_csv(path, sep="\t")
    d.columns = [c.strip("<>").lower() for c in d.columns]
    idx = pd.to_datetime(d["date"] + " " + d["time"], format="%Y.%m.%d %H:%M:%S")
    out = pd.DataFrame({
        "open": d["open"].astype(float).values,
        "high": d["high"].astype(float).values,
        "low": d["low"].astype(float).values,
        "close": d["close"].astype(float).values,
        "volume": d["tickvol"].astype(float).values,
        "spread": d["spread"].astype(float).values * 0.01,
    }, index=pd.DatetimeIndex(idx).tz_localize("UTC"))
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out


class _Frame:
    def __init__(self, df: pd.DataFrame) -> None:
        self.index = df.index
        self.t = df.index.asi8
        self.o = df["open"].to_numpy(float)
        self.h = df["high"].to_numpy(float)
        self.l = df["low"].to_numpy(float)
        self.c = df["close"].to_numpy(float)
        self.v = df["volume"].to_numpy(float)


class Market:
    COLS = ["open", "high", "low", "close", "volume"]

    def __init__(self, m1: pd.DataFrame, m5: pd.DataFrame,
                 m15: pd.DataFrame | None = None) -> None:
        self.m1 = _Frame(m1)
        self.m5 = _Frame(m5)
        self.m15 = _Frame(m15) if m15 is not None else None
        self.k = 0                 # M1 candle forming now
        self.fo = self.fh = self.fl = self.fc = 0.0

    def start_minute(self, k: int, price: float) -> None:
        self.k = k
        self.fo = self.fh = self.fl = self.fc = float(price)

    def move(self, price: float) -> None:
        p = float(price)
        self.fc = p
        if p > self.fh:
            self.fh = p
        if p < self.fl:
            self.fl = p

    def _frame(self, f: _Frame, a: int, b: int, t_form: int, row: tuple) -> pd.DataFrame:
        a = max(0, a)
        data = {
            "open": np.append(f.o[a:b], row[0]),
            "high": np.append(f.h[a:b], row[1]),
            "low": np.append(f.l[a:b], row[2]),
            "close": np.append(f.c[a:b], row[3]),
            "volume": np.append(f.v[a:b], row[4]),
        }
        idx = f.index[a:b].append(pd.DatetimeIndex([pd.Timestamp(t_form, tz="UTC")]))
        return pd.DataFrame(data, index=idx)

    def get(self, tf: str, count: int) -> pd.DataFrame:
        k = self.k
        m1 = self.m1
        if tf == "M1":
            return self._frame(m1, k - (count - 1), k, int(m1.t[k]),
                               (self.fo, self.fh, self.fl, self.fc, 1.0))
        if tf == "M15" and self.m15 is not None:
            # 26 Dec 2026: M15 the same way (the M15 export, forming candle
            # from the M1 candles of its block).
            return self._higher(self.m15, 900, count)
        if tf == "M5":
            t_now = int(m1.t[k])
            block = t_now - t_now % (300 * 10**9)
            # M1 candles of this M5 block that have already closed.
            j = int(np.searchsorted(m1.t, block))
            o = m1.o[j] if j < k else self.fo
            hi = max([self.fh] + list(m1.h[j:k]))
            lo = min([self.fl] + list(m1.l[j:k]))
            b = int(np.searchsorted(self.m5.t, block))
            return self._frame(self.m5, b - (count - 1), b, block,
                               (o, hi, lo, self.fc, 1.0))
        raise ValueError(f"timeframe {tf} not in the replay")

    def _higher(self, f: _Frame, secs: int, count: int) -> pd.DataFrame:
        m1, k = self.m1, self.k
        t_now = int(m1.t[k])
        block = t_now - t_now % (secs * 10**9)
        j = int(np.searchsorted(m1.t, block))
        o = m1.o[j] if j < k else self.fo
        hi = max([self.fh] + list(m1.h[j:k]))
        lo = min([self.fl] + list(m1.l[j:k]))
        b = int(np.searchsorted(f.t, block))
        return self._frame(f, b - (count - 1), b, block, (o, hi, lo, self.fc, 1.0))

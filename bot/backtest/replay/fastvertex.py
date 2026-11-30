"""Remembered vertex candidates (a speed-up; same answer as the live code).

:func:`bot.strategy.vertex._raw_patterns` checks every candle of the
window for a vertex candidate. A candidate only reads the candles around
it: back to the foot of its leg in (at most ``foot_max_lookback`` +
leg + base candles) and forward through its leg out (``max_leg``
candles). So for a closed candle in the middle of the window, the answer
is the same every minute; only the indices shift as the window moves.

This remembers each candle's answer by its place in the full history and
only works out the candles near the two ends of the window (the front,
where the foot look-back is cut, and the end, where the forming candle
changes). ``check()`` compares it with the real function.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from bot.strategy import vertex as V

_REAL = V._raw_patterns


def _shift(p: Any, d: int) -> Any:
    """Copy of pattern ``p`` with every candle index moved by ``d``."""
    if d == 0:
        return p
    q = copy.copy(p)
    ib = copy.copy(p.impulse_before)
    object.__setattr__(ib, "start_index", ib.start_index + d)
    object.__setattr__(ib, "end_index", ib.end_index + d)
    b = copy.copy(p.base)
    object.__setattr__(b, "start_index", b.start_index + d)
    object.__setattr__(b, "end_index", b.end_index + d)
    ia = copy.copy(p.impulse_after)
    object.__setattr__(ia, "start_index", ia.start_index + d)
    object.__setattr__(ia, "end_index", ia.end_index + d)
    object.__setattr__(q, "impulse_before", ib)
    object.__setattr__(q, "base", b)
    object.__setattr__(q, "impulse_after", ia)
    if p.foot_index is not None:
        object.__setattr__(q, "foot_index", p.foot_index + d)
    return q


class RawMemo:
    def __init__(self, masters: dict[str, pd.DataFrame]) -> None:
        self.t = {k: df.index.asi8 for k, df in masters.items()}
        self.memo: dict[tuple, list] = {}
        self.hits = self.misses = 0

    def install(self) -> None:
        V._raw_patterns = self.raw

    def uninstall(self) -> None:
        V._raw_patterns = _REAL

    def _locate(self, df: pd.DataFrame) -> tuple[str, int] | None:
        n = len(df)
        if n < 3:
            return None
        ti = df.index.asi8
        for name, t in self.t.items():
            a = int(np.searchsorted(t, ti[0]))
            if a + n - 2 < len(t) and t[a] == ti[0] and t[a + 1] == ti[1] and t[a + n - 2] == ti[n - 2]:
                return name, a
        return None

    def raw(self, df: pd.DataFrame, cfg: Any, first_out: int = 0) -> list:
        n = len(df)
        if cfg.foot_zigzag_frac <= 0 or n < 400:
            return _REAL(df, cfg, first_out)
        loc = self._locate(df)
        if loc is None:
            return _REAL(df, cfg, first_out)
        name, a0 = loc
        lb = cfg.max_base + cfg.max_leg + cfg.foot_max_lookback + 10
        lo_s = max(first_out, lb, cfg.min_base + 1)
        hi_s = n - 2 - cfg.max_leg            # leg out never reads the last row
        if hi_s < lo_s:
            return _REAL(df, cfg, first_out)
        out: list = []
        start = max(first_out, cfg.min_base + 1)
        if lo_s > start:
            head = _REAL(df.iloc[:lo_s + cfg.max_leg + 1], cfg, first_out)
            out += [p for p in head if p.impulse_after.start_index < lo_s]
        key0 = (name, cfg)
        missing = [s for s in range(lo_s, hi_s + 1) if (key0, a0 + s) not in self.memo]
        if missing:
            self.misses += len(missing)
            # Work them out in runs of consecutive candles.
            runs: list[list[int]] = []
            for s in missing:
                if runs and s == runs[-1][-1] + 1:
                    runs[-1].append(s)
                else:
                    runs.append([s])
            for run in runs:
                s0, s1 = run[0], run[-1]
                a = s0 - lb
                sub = df.iloc[a:s1 + cfg.max_leg + 1]
                found = _REAL(sub, cfg, lb)
                bucket: dict[int, list] = {s: [] for s in run}
                for p in found:
                    s = p.impulse_after.start_index + a
                    if s in bucket:
                        bucket[s].append((p, s - a))     # (pattern, its out_start in sub)
                for s, lst in bucket.items():
                    self.memo[(key0, a0 + s)] = [(p, rel) for p, rel in lst]
        self.hits += (hi_s - lo_s + 1) - len(missing)
        for s in range(lo_s, hi_s + 1):
            for p, rel in self.memo[(key0, a0 + s)]:
                out.append(_shift(p, s - rel))
        tail = _REAL(df, cfg, hi_s + 1)
        out += tail
        return out


def check(memo: RawMemo, frames: list[tuple[pd.DataFrame, Any, int]]) -> int:
    """How many frames give a different answer from the real function."""
    bad = 0

    def sig(ps: list) -> list:
        return sorted((p.direction, p.base.start_index, p.base.end_index, p.impulse_before.start_index,
                       p.impulse_before.end_index, p.impulse_after.start_index,
                       p.impulse_after.end_index, p.foot_index, round(p.base.top, 5),
                       round(p.base.bottom, 5), p.formed_at.value,
                       round(p.impulse_before.largest_body, 6), round(p.impulse_after.range_size, 6))
                      for p in ps)
    for df, cfg, fo in frames:
        if sig(memo.raw(df, cfg, fo)) != sig(_REAL(df, cfg, fo)):
            bad += 1
    return bad


# --------------------------------------------------------------------------- #
# Two more loops done with numpy (same answers; checked in ``check_helpers``).
# --------------------------------------------------------------------------- #

def swings_np(v: np.ndarray, hi: bool, s: int) -> np.ndarray:
    """:func:`bot.strategy.fvg_v._swings` without the Python loop."""
    n = len(v)
    out = np.zeros(n, bool)
    if n < 2 * s + 1:
        return out
    win = np.lib.stride_tricks.sliding_window_view(v, 2 * s + 1)
    centre = v[s:n - s]
    if hi:
        out[s:n - s] = (centre == win.max(axis=1)) & (win.argmax(axis=1) == s)
    else:
        out[s:n - s] = (centre == win.min(axis=1)) & (win.argmin(axis=1) == s)
    return out


def make_find_bos(real: Any) -> Any:
    """:func:`bot.strategy.strong_point.find_bos` with the closing-price scan
    done by numpy (the swing / level part is the real code's)."""
    from bot.strategy.structure import Swing, detect_swings

    def find_bos(refined, df, *, swing_strength=2, swings=None, beyond_wick=False):
        pattern = refined.source_pattern
        base_start = pattern.base.start_index
        base_end = pattern.base.end_index
        want = "HIGH" if refined.direction == "BUY" else "LOW"
        foot = getattr(pattern, "foot_index", None)
        if not (foot is not None and 0 <= foot < len(df)):
            return real(refined, df, swing_strength=swing_strength, swings=swings,
                        beyond_wick=beyond_wick)
        ref = Swing(index=foot, time=df.index[foot], price=float(df["close"].iloc[foot]), kind=want)
        if not ref.index < base_start:
            return None
        level = ref.price
        if beyond_wick:
            lo = max(0, ref.index - swing_strength)
            hi = min(base_start - 1, ref.index + swing_strength)
            if hi < lo:
                lo = hi = ref.index
            level = (float(df["high"].iloc[lo:hi + 1].max()) if refined.direction == "BUY"
                     else float(df["low"].iloc[lo:hi + 1].min()))
        closes = df["close"].to_numpy()[base_end + 1:]
        hit = np.nonzero(closes > level if refined.direction == "BUY" else closes < level)[0]
        if not len(hit):
            return None
        return ref, base_end + 1 + int(hit[0])

    _ = detect_swings
    return find_bos

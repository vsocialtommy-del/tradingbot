"""Which minutes can possibly place a trade (a speed-up; it never decides
a trade).

The live bot re-scans its zones every candle. Over a year that is far
too slow to replay (about half a second a minute), and almost every scan
finds nothing to do: a trade can only be placed while price is AT a zone
or FVG setup that is live. This module works out, once, a SUPERSET of
those minutes from the whole history, using the same rules as the live
code but leaving out anything that would only make the set smaller:

* **M / W zones** (M1 and M5, :mod:`bot.strategy.vertex` /
  :mod:`bot.strategy.strong_point`): live from its BOS (the close past
  the foot of the leg in, past the wick for M1) until Fendi freshness
  kills it: price reaches 30 % of the zone height past the far edge, or
  touches the zone and then reaches its TP. An M1 zone also drops off
  when its base leaves the 5,000-candle window.
* **Human FVG setups** (M1 and M5, :mod:`bot.strategy.fvg_human`): a
  3-candle gap can only trade on the first touch of its middle, and only
  if a shift in structure (a lower high broken for a BUY, a higher low
  for a SELL) closed between the gap and that touch. The sweep, the
  spike-only and the TP checks are left out (superset).

A minute is "near" if its range (plus spread and a margin) reaches any
of those. The replay runs the bot's own zone scan only on near minutes
(and the bot itself only on near minutes or while it has something
open). Every other minute nothing can be placed, so the trades are the
same; ``scripts/backtest_plan.py --check`` proves it on a sample by
running the scan on every minute and comparing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bot.strategy.fvg_v import _swings
from bot.strategy.pipeline import StrategyPipelineConfig, vertex_config
from bot.strategy.vertex import detect_vertex_patterns

MARGIN = 0.6
"""Points of slack on every test (gap tolerance 0.5 + rounding)."""
SPREAD_MAX = 1.5
"""Ask can be this far above the bid in the test (wider than any spread
the bot trades into: max_spread is 0.50)."""
SL_FRAC = 0.3
TP_BUFFER = 0.3


@dataclass
class ZoneSpan:
    tf: str
    direction: str
    top: float
    bottom: float
    alive_from: pd.Timestamp
    alive_to: pd.Timestamp


def _patterns(df: pd.DataFrame, pcfg: StrategyPipelineConfig, chunk: int, overlap: int) -> list:
    """Vertex patterns over a long history, scanned in overlapping chunks
    (the detector is local), de-duplicated. Indices are ``df`` positions."""
    vcfg = vertex_config(pcfg)
    out: dict[tuple, tuple] = {}
    n = len(df)
    start = 0
    while start < n:
        end = min(n, start + chunk)
        off = max(0, start - overlap)
        for p in detect_vertex_patterns(df.iloc[off:end], vcfg):
            if p.foot_index is None:
                continue
            key = (p.direction, p.base.start_index + off, p.base.end_index + off)
            out[key] = (p.direction, float(p.base.top), float(p.base.bottom),
                        p.base.start_index + off, p.base.end_index + off,
                        p.impulse_after.end_index + off, p.foot_index + off)
        start = end
    return list(out.values())


def zone_spans(df: pd.DataFrame, pcfg: StrategyPipelineConfig, tf: str, *,
               window: int | None, from_time: pd.Timestamp) -> list[ZoneSpan]:
    """Live spans of every zone the detector can find on ``df``."""
    first = max(0, int(df.index.searchsorted(from_time)) - (window or 200_000) - 500)
    sub = df.iloc[first:]
    H = sub["high"].to_numpy(float)
    L = sub["low"].to_numpy(float)
    C = sub["close"].to_numpy(float)
    idx = sub.index
    n = len(sub)
    s = pcfg.bos_swing_strength
    lo_size, hi_size = pcfg.zone_min_size_points, pcfg.zone_max_size_points
    spans: list[ZoneSpan] = []
    for d, top, bot, bstart, bend, iae, foot in _patterns(sub, pcfg, chunk=20_000, overlap=3_000):
        h = top - bot
        if h <= 0 or h < lo_size - 1e-9 or h > hi_size + 1e-9:
            continue
        buy = d == "BUY"
        bos_price = C[foot]
        level = bos_price
        if pcfg.bos_close_beyond_wick:
            a = max(0, foot - s)
            b = min(bstart - 1, foot + s)
            if b < a:
                a = b = foot
            level = H[a:b + 1].max() if buy else L[a:b + 1].min()
        seg = C[bend + 1:]
        hit = np.nonzero(seg > level if buy else seg < level)[0]
        if not len(hit):
            continue
        bos = bend + 1 + int(hit[0])
        since = min(iae, bos)
        hs, ls = H[since + 1:], L[since + 1:]
        if buy:
            sl = np.nonzero(ls <= bot - SL_FRAC * h)[0]
            touch = np.nonzero(ls <= top)[0]
        else:
            sl = np.nonzero(hs >= top + SL_FRAC * h)[0]
            touch = np.nonzero(hs >= bot)[0]
        dead = n - 1
        if len(sl):
            dead = min(dead, since + 1 + int(sl[0]))
        if len(touch):
            k0 = int(touch[0])
            tp = np.nonzero(hs[k0:] >= bos_price - TP_BUFFER if buy
                            else ls[k0:] <= bos_price + TP_BUFFER)[0]
            if len(tp):
                dead = min(dead, since + 1 + k0 + int(tp[0]))
        if window is not None:
            dead = min(dead, bstart + window + 1)
        start_i = max(bos, iae)
        if dead < start_i:
            continue
        a_t, b_t = idx[start_i], idx[dead]
        if b_t < from_time:
            continue
        step = pd.Timedelta(minutes=5 if tf == "M5" else 1)
        spans.append(ZoneSpan(tf, d, top, bot, a_t - step, b_t + step))
    return spans


def _mss_bars(H: np.ndarray, L: np.ndarray, C: np.ndarray, buy: bool, s: int = 2) -> np.ndarray:
    """Bars where a shift in structure closes (the loop in
    :func:`bot.strategy.fvg_human.find_human_setups`, before its sweep /
    gap / based / TP checks)."""
    sw = _swings(H if buy else L, buy, s)
    last = prevk = None
    broken = True
    out = []
    for j in range(len(H)):
        k = j - s - 1
        if k >= 0 and sw[k]:
            prevk, last, broken = last, k, False
        if last is None or broken:
            continue
        lvl = H[last] if buy else L[last]
        if not ((buy and C[j] > lvl) or (not buy and C[j] < lvl)):
            continue
        broken = True
        if prevk is None:
            continue
        if (buy and not H[last] < H[prevk]) or (not buy and not L[last] > L[prevk]):
            continue
        out.append(j)
    return np.array(out, dtype=np.int64)


def fvg_touch_times(df: pd.DataFrame, *, from_time: pd.Timestamp, bar: pd.Timedelta,
                    window: int = 4000) -> list[tuple[pd.Timestamp, pd.Timestamp, float, str]]:
    """(touch bar start, touch bar end, gap bottom, gap top): the first
    touch of a gap's middle, for gaps with a shift in structure before it."""
    i0 = max(0, int(df.index.searchsorted(from_time)) - window - 10)
    sub = df.iloc[i0:]
    H = sub["high"].to_numpy(float)
    L = sub["low"].to_numpy(float)
    C = sub["close"].to_numpy(float)
    idx = sub.index
    mss = {True: _mss_bars(H, L, C, True), False: _mss_bars(H, L, C, False)}
    out = []
    n = len(sub)
    for i in range(n - 2):
        for buy in (True, False):
            if buy and not H[i] < L[i + 2]:
                continue
            if not buy and not L[i] > H[i + 2]:
                continue
            if buy:
                mid = (H[i] + L[i + 2]) / 2
                hit = np.nonzero(L[i + 3:] <= mid + MARGIN)[0]
            else:
                mid = (L[i] + H[i + 2]) / 2
                hit = np.nonzero(H[i + 3:] >= mid - MARGIN - SPREAD_MAX)[0]
            if not len(hit):
                continue
            t = i + 3 + int(hit[0])
            m = mss[buy]
            a = int(np.searchsorted(m, i))
            if a >= len(m) or m[a] >= t:
                continue          # no shift in structure before the touch
            if idx[t] < from_time:
                continue
            g_lo, g_hi = (H[i], L[i + 2]) if buy else (H[i + 2], L[i])
            out.append((idx[t], idx[t] + bar, float(g_lo), float(g_hi)))
    return out


def build_near(m1: pd.DataFrame, m1_spans: list[ZoneSpan], m5_spans: list[ZoneSpan],
               fvg1: list, fvg5: list, *, start: pd.Timestamp, end: pd.Timestamp,
               ) -> dict[str, pd.Series]:
    """Per M1 candle in [start, end):

    * ``m1z``: an M1 zone is in reach; ``fvg1``: an M1 FVG setup is;
    * ``m5z`` / ``fvg5``: the same for M5;
    * ``need_m5``: the M5 scan is needed (an M5 zone / FVG is in reach, or
      one is live and overlaps an M1 zone / FVG that is: the M5-priority
      rule drops M1 zones overlapping a fresh M5 zone)."""
    sub = m1.loc[start:end]
    t = sub.index.asi8
    lo = sub["low"].to_numpy(float)
    hi = sub["high"].to_numpy(float)
    n = len(sub)

    def span_ix(a: pd.Timestamp, b: pd.Timestamp) -> tuple[int, int]:
        return (int(np.searchsorted(t, pd.Timestamp(a).value)),
                int(np.searchsorted(t, pd.Timestamp(b).value)))

    def zones(spans: list[ZoneSpan]) -> tuple[np.ndarray, list]:
        near = np.zeros(n, bool)
        hits = []
        for z in spans:
            a, b = span_ix(z.alive_from, z.alive_to)
            if b <= a:
                continue
            m = (lo[a:b] <= z.top + MARGIN) & (hi[a:b] + SPREAD_MAX >= z.bottom - MARGIN)
            if m.any():
                near[a:b] |= m
                hits.append((a + np.flatnonzero(m), z.bottom, z.top))
        return near, hits

    def fvgs(items: list) -> tuple[np.ndarray, list]:
        near = np.zeros(n, bool)
        hits = []
        for ta, tb, g_lo, g_hi in items:
            a, b = span_ix(ta, tb)
            b = min(max(b, a + 1) + 1, n)
            if a >= n:
                continue
            near[a:b] = True
            hits.append((np.arange(a, b), g_lo, g_hi))
        return near, hits

    m1z, h1 = zones(m1_spans)
    m5z, _ = zones(m5_spans)
    f1, hf1 = fvgs(fvg1)
    f5, _ = fvgs(fvg5)
    need = m5z | f5
    # M5 zones live per candle (whether in reach or not), for the overlap test.
    alive5 = []
    for z in m5_spans:
        a, b = span_ix(z.alive_from, z.alive_to)
        if b > a:
            alive5.append((a, b, z.bottom, z.top))
    if alive5:
        A = np.array(alive5)
        for mins, bot_, top_ in h1 + hf1:
            ov = (A[:, 2] <= top_ + MARGIN) & (A[:, 3] >= bot_ - MARGIN)
            for a, b, _b, _t in A[ov]:
                sel = mins[(mins >= a) & (mins < b)]
                need[sel] = True
    ix = sub.index
    return {"m1z": pd.Series(m1z, index=ix), "fvg1": pd.Series(f1, index=ix),
            "m5z": pd.Series(m5z, index=ix), "fvg5": pd.Series(f5, index=ix),
            "need_m5": pd.Series(need, index=ix)}

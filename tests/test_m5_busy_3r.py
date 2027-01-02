"""1 Jan 2027 (Tommy): an M5 trade in a busy market (last 2 hours' range in the
top quarter of the past 20 days) gets its TP at 3R instead of 2R. Same SL, same
lots, M15 untouched."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from bot.profiles import build_profile
from tests.test_m5_tp_2r import _ready, _zone
from tests.test_main import _xautism, bot, make_ohlc, mock_mt5, mock_supabase  # noqa: F401


def _m5(n=20 * 288 + 60, calm=1.0, last=None):
    """M5 candles with a 'calm'-point range each, the last ``last`` candles wide."""
    idx = pd.date_range("2026-11-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(1)
    mid = 3000 + rng.normal(0, 0.3, n).cumsum() * 0.1
    half = np.full(n, calm / 2)
    if last:
        half[-(last + 1):-1] = 6.0          # the last closed candles are wide
    return pd.DataFrame({"open": mid, "high": mid + half, "low": mid - half, "close": mid}, index=idx)


def test_on_for_claude_ftmo_and_its_demo_copy() -> None:
    assert build_profile("m1", plan=True)[0].m5_busy_tp_r == 3.0
    assert build_profile("m5", plan=True)[0].m5_busy_tp_r == 3.0
    assert build_profile("m1")[0].m5_busy_tp_r is None


def test_busy_detection(bot) -> None:  # noqa: F811
    b, _ = bot
    b._plan_m5_df = _m5()
    assert b._m5_busy() is None                        # normal day
    b._plan_m5_df = _m5(last=24)
    now, thr = b._m5_busy()
    assert now > thr
    b._plan_m5_df = _m5(n=500, last=24)
    assert b._m5_busy() is None                        # not enough history
    b._plan_m5_df = None
    assert b._m5_busy() is None


@pytest.mark.parametrize("direction, tf, busy, placed_tp", [
    ("BUY", "M5", True, 1919.5),     # 3R: 1900 + 3 x 6.5
    ("SELL", "M5", True, 1880.5),
    ("BUY", "M5", False, 1913.0),    # calm: 2R as before
    ("BUY", "M15", True, 1913.0),    # M15 keeps 2R even when busy
])
def test_tp_3r_when_busy_on_m5(bot, mocker, direction, tf, busy, placed_tp) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, direction=direction, r=2.0)
    b.config = replace(b.config, m5_busy_tp_r=3.0)
    mocker.patch.object(b, "_m5_busy", return_value=(30.0, 20.0) if busy else None)
    assert b._try_place_setup(_zone(direction), make_ohlc(n=30), uuid4(),
                              bid=1899.9, ask=1900.1, timeframe=tf) is True
    assert place.call_args.kwargs["tp1_price"] == placed_tp
    assert place.call_args.kwargs["sl_price"] == (1893.5 if direction == "BUY" else 1906.5)


def test_off_keeps_2r(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, direction="BUY", r=2.0)
    b.config = replace(b.config, m5_busy_tp_r=None)
    mocker.patch.object(b, "_m5_busy", return_value=(30.0, 20.0))
    assert b._try_place_setup(_zone("BUY"), make_ohlc(n=30), uuid4(),
                              bid=1899.9, ask=1900.1, timeframe="M5") is True
    assert place.call_args.kwargs["tp1_price"] == 1913.0

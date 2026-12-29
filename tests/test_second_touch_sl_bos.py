"""29 Dec 2026 (Tommy): second touches get a 60% SL; freshness only counts
touches from the BOS on. Claude FTMO and its demo copy only."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as _NS
from uuid import uuid4

import pandas as pd

from bot.main import TradedZones
from bot.profiles import build_profile
from bot.strategy.strong_point import _fendi_used
from tests.test_main import bot, mock_mt5, mock_supabase  # noqa: F401


def _bars(rows):
    idx = pd.date_range("2026-12-28 05:00", periods=len(rows), freq="5min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


# The 28 Dec SELL zone 3609.63-3618.32, BOS 3585.31 (TP 3585.61).
SELL = _NS(direction="SELL", top=3618.32, bottom=3609.63)
LEG_OUT = (3612.0, 3612.5, 3600.0, 3601.0)
TOUCH = (3601.0, 3610.2, 3600.5, 3605.0)        # before the BOS
DOWN = (3605.0, 3605.2, 3584.0, 3584.5)         # closes past the BOS, reaches the TP
BACK = (3590.0, 3610.0, 3589.0, 3606.0)         # the first touch after the BOS


class TestTouchAfterBos:
    def test_touch_before_the_bos_then_tp_used_it_before(self):
        df = _bars([LEG_OUT, TOUCH, DOWN, BACK])
        assert _fendi_used(SELL, df, 0, 3585.31)

    def test_touch_before_the_bos_does_not_count_now(self):
        df = _bars([LEG_OUT, TOUCH, DOWN, BACK])
        assert not _fendi_used(SELL, df, 0, 3585.31, touch_after_bos=True)

    def test_a_trip_after_the_bos_still_uses_it(self):
        df = _bars([LEG_OUT, DOWN, BACK, DOWN])
        assert _fendi_used(SELL, df, 0, 3585.31, touch_after_bos=True)

    def test_sl_level_before_the_bos_still_kills_it(self):
        spike = (3605.0, 3622.0, 3604.0, 3606.0)   # 30% past the top
        df = _bars([LEG_OUT, spike, DOWN, BACK])
        assert _fendi_used(SELL, df, 0, 3585.31, touch_after_bos=True)

    def test_no_bos_yet_means_still_fresh(self):
        df = _bars([LEG_OUT, TOUCH])
        assert not _fendi_used(SELL, df, 0, 3585.31, touch_after_bos=True)


def test_profiles():
    for prof in (build_profile("m1", plan=True), build_profile("m5", plan=True)):
        cfg = prof[0]
        assert cfg.m5_second_touch_sl_pct == 0.6
        assert cfg.plan.m5_pipeline.fendi_touch_after_bos
        assert cfg.plan.m15_pipeline.fendi_touch_after_bos
    cfg, pipe = build_profile("m1")
    assert cfg.m5_second_touch_sl_pct is None and not pipe.fendi_touch_after_bos


def test_second_touch_gets_the_wider_stop(bot):  # noqa: F811
    b = bot[0]
    b.config = replace(b.config, m5_sl_zone_pct=0.4, m5_second_touch_sl_pct=0.6,
                       plan=build_profile("m1", plan=True)[0].plan)
    zone = _NS(direction="SELL", top=3618.32, bottom=3609.63)
    levels = _NS(sl=3620.93)
    first = b._m5_wide_sl(zone, levels, "M5")
    second = b._m5_wide_sl(zone, levels, "M5", second=True)
    assert round(first, 2) == round(3618.32 + 0.4 * (3618.32 - 3609.63), 2)
    assert round(second, 2) == round(3618.32 + 0.6 * (3618.32 - 3609.63), 2)
    assert b._m5_wide_sl(zone, levels, "M15", second=True) == first   # M15: no second touch rule
    t = TradedZones(2)
    z = uuid4()
    t.add(z)
    assert t.count.get(z, 0) == 1

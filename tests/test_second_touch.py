"""Second touch (Tommy, 26 Dec 2026): a zone whose first trade hit its TP gets
one more trade on its next return. Claude FTMO and its demo copy only."""

from __future__ import annotations

from types import SimpleNamespace as _NS
from uuid import uuid4

import pandas as pd

from bot.main import TradedZones
from bot.profiles import build_profile
from bot.strategy.strong_point import _fendi_used
from tests.test_main import bot, mock_mt5, mock_supabase  # noqa: F401


def _bars(rows):
    idx = pd.date_range("2026-12-26 10:00", periods=len(rows), freq="1min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


# A BUY zone 100-102 (SL level 99.4), BOS swing 110 (TP 109.7). Bar 0 is the BOS bar.
_BUY = _NS(direction="BUY", top=102.0, bottom=100.0)
_BOS = (108.0, 111.0, 107.5, 110.5)
_TOUCH = (106.0, 106.2, 101.5, 103.0)
_TO_TP = (103.0, 109.8, 102.8, 109.5)


class TestTwoTrips:
    def test_one_trip_leaves_it_fresh_with_two(self) -> None:
        df = _bars([_BOS, _TOUCH, _TO_TP])
        assert _fendi_used(_BUY, df, 0, 110.0)                    # the normal rule
        assert not _fendi_used(_BUY, df, 0, 110.0, tp_cycles=2)

    def test_second_trip_uses_it(self) -> None:
        df = _bars([_BOS, _TOUCH, _TO_TP, _TOUCH, _TO_TP])
        assert _fendi_used(_BUY, df, 0, 110.0, tp_cycles=2)

    def test_second_touch_without_tp_is_still_fresh(self) -> None:
        df = _bars([_BOS, _TOUCH, _TO_TP, _TOUCH, (103.0, 107.0, 102.9, 106.0)])
        assert not _fendi_used(_BUY, df, 0, 110.0, tp_cycles=2)

    def test_the_tp_bar_itself_is_not_a_second_touch(self) -> None:
        # One bar that touches and reaches the TP is one trip, not two.
        df = _bars([_BOS, (106.0, 109.9, 101.5, 109.5), (109.5, 112.0, 108.0, 111.0)])
        assert not _fendi_used(_BUY, df, 0, 110.0, tp_cycles=2)

    def test_sl_level_still_kills_it(self) -> None:
        df = _bars([_BOS, _TOUCH, _TO_TP, (106.0, 106.2, 99.3, 100.5)])
        assert _fendi_used(_BUY, df, 0, 110.0, tp_cycles=2)

    def test_sell_mirror(self) -> None:
        sell = _NS(direction="SELL", top=100.0, bottom=98.0)   # BOS 90, TP 90.3
        bos, touch, tp = (92.0, 92.5, 89.0, 89.5), (94.0, 98.5, 93.5, 97.0), (97.0, 97.2, 90.2, 90.5)
        assert not _fendi_used(sell, _bars([bos, touch, tp]), 0, 90.0, tp_cycles=2)
        assert _fendi_used(sell, _bars([bos, touch, tp, touch, tp]), 0, 90.0, tp_cycles=2)


class TestTradedZones:
    def test_limit_one_is_a_plain_set(self) -> None:
        z = uuid4()
        t = TradedZones(1)
        assert z not in t
        t.add(z)
        assert z in t

    def test_limit_two_needs_two_setups(self) -> None:
        z, other = uuid4(), uuid4()
        t = TradedZones(2)
        t.add(z)
        assert z not in t and other not in t
        t.add(z)
        assert z in t

    def test_use_up_ends_it_at_once(self) -> None:
        z = uuid4()
        t = TradedZones(2)
        t.use_up(z)
        assert z in t
        t.discard(z)
        assert z not in t

    def test_startup_counts_every_setup(self) -> None:
        z, once = uuid4(), uuid4()
        t = TradedZones(2, [z, once, z])
        assert z in t
        assert once not in t


def test_on_for_claude_ftmo_and_the_demo_copy_only(monkeypatch) -> None:
    for prof in (build_profile("m1", plan=True), build_profile("m5", plan=True)):
        assert prof[0].zone_trade_limit == 2
        assert prof[0].plan.m5_pipeline.fendi_tp_cycles == 2
    cfg, pipe = build_profile("m1")
    assert cfg.zone_trade_limit == 1 and pipe.fendi_tp_cycles == 1
    monkeypatch.setenv("M5_PLAN", "off")
    cfg, pipe = build_profile("m5")
    assert cfg.zone_trade_limit == 1 and pipe.fendi_tp_cycles == 1


def test_bot_uses_the_limit(bot) -> None:  # noqa: F811
    b = bot[0]
    assert isinstance(b._traded_zone_ids, TradedZones)
    assert b._traded_zone_ids.limit == b.config.zone_trade_limit

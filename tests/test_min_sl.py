"""Minimum stop (Tommy, 14 Dec 2026): Claude FTMO and its demo copy skip a
zone whose SL is under 4 pts from the entry, and never try it again."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest

from bot.profiles import build_profile
from bot.strategy.levels import TradeLevels
from tests.test_main import (  # noqa: F401
    _xautism,
    bot,
    make_ohlc,
    mock_mt5,
    mock_supabase,
)
from tests.test_order_manager import make_zone_for_test


def test_on_for_claude_ftmo_and_the_demo_copy_only(monkeypatch) -> None:
    assert build_profile("m1", plan=True)[0].min_sl_points == 4.0
    assert build_profile("m5", plan=True)[0].min_sl_points == 4.0
    assert build_profile("m1")[0].min_sl_points is None
    monkeypatch.setenv("M5_PLAN", "off")
    assert build_profile("m5")[0].min_sl_points is None


def _ready(b, mocker, *, sl: float, on: bool):
    _xautism(b)
    b.config = replace(
        b.config, h1_trend_ema_period=None, min_reward_frac=None,
        min_reward_frac_m1=None, tp_live_spread=False,
        min_sl_points=4.0 if on else None,
        direction_gate=replace(b.config.direction_gate, enabled=False),
    )
    mocker.patch("bot.main.count_bodies_through_zone", return_value=0)
    # BUY zone 1895-1900: entry 1900, TP1 1903.
    lv = TradeLevels(entry=1900.0, sl=sl, tp1=1903.0, sl_method="PCT_30")
    mocker.patch("bot.main.compute_levels", return_value=lv)
    return mocker.patch.object(b, "_place_xautism", return_value=True)


@pytest.mark.parametrize("sl, on, placed", [
    (1896.5, True, False),    # 3.5 pts: skipped
    (1896.01, True, False),   # 3.99 pts: skipped
    (1896.0, True, True),     # exactly 4 pts: traded
    (1893.5, True, True),     # 6.5 pts: traded
    (1896.5, False, True),    # check off: traded as before
])
def test_small_stop_is_skipped(bot, mocker, sl, on, placed) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, sl=sl, on=on)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    assert b._try_place_setup(zone, make_ohlc(n=30), uuid4(), bid=1899.8, ask=1900.0) is placed
    assert place.called is placed


def test_skipped_zone_is_not_tried_again(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, sl=1897.0, on=True)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    zid = uuid4()
    assert b._try_place_setup(zone, make_ohlc(n=30), zid, bid=1899.8, ask=1900.0) is False
    assert zid in b._small_stop_zone_ids
    levels = mocker.patch("bot.main.compute_levels")
    assert b._try_place_setup(zone, make_ohlc(n=30), zid, bid=1899.8, ask=1900.0) is False
    levels.assert_not_called()   # turned away before the levels are worked out
    place.assert_not_called()

"""Live-spread TP (Tommy, 11 Dec 2026): TP1 comes closer to the entry by the
spread at the moment the trade is placed, on buys and sells, Claude FTMO and
its demo copy."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest

from bot.main import tp_with_live_spread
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


def test_buy_tp_comes_down_and_sell_tp_comes_up() -> None:
    # 11 Dec 04:38 sell on FTMO: TP 3646.94 with a 0.50 spread -> 3647.44.
    assert tp_with_live_spread("SELL", 3646.94, 0.50) == 3647.44
    assert tp_with_live_spread("BUY", 3781.88, 0.45) == 3781.43
    assert tp_with_live_spread("BUY", 1902.0, -0.1) == 1902.0   # never pushed out


def test_on_for_claude_ftmo_and_the_demo_copy_only(monkeypatch) -> None:
    assert build_profile("m1", plan=True)[0].tp_live_spread is True
    assert build_profile("m5", plan=True)[0].tp_live_spread is True
    assert build_profile("m1")[0].tp_live_spread is False
    monkeypatch.setenv("M5_PLAN", "off")
    assert build_profile("m5")[0].tp_live_spread is False


def _ready(b, mocker, *, direction: str, tp: float, on: bool):
    _xautism(b)
    b.config = replace(
        b.config, h1_trend_ema_period=None, min_reward_frac=None,
        min_reward_frac_m1=None, tp_live_spread=on,
        direction_gate=replace(b.config.direction_gate, enabled=False),
    )
    mocker.patch("bot.main.count_bodies_through_zone", return_value=0)
    if direction == "BUY":   # BUY zone 1895-1900: entry 1900, SL 1893.5
        lv = TradeLevels(entry=1900.0, sl=1893.5, tp1=tp, sl_method="PCT_30")
    else:                    # SELL zone 1900-1905: entry 1900, SL 1906.5
        lv = TradeLevels(entry=1900.0, sl=1906.5, tp1=tp, sl_method="PCT_30")
    mocker.patch("bot.main.compute_levels", return_value=lv)
    return mocker.patch.object(b, "_place_xautism", return_value=True)


@pytest.mark.parametrize("direction, tp, on, placed_tp", [
    ("BUY", 1902.0, True, 1901.5),
    ("SELL", 1898.0, True, 1898.5),
    ("BUY", 1902.0, False, 1902.0),
    ("SELL", 1898.0, False, 1898.0),
])
def test_placed_tp_moves_by_the_spread(bot, mocker, direction, tp, on, placed_tp) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, direction=direction, tp=tp, on=on)
    if direction == "BUY":
        zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    else:
        zone = make_zone_for_test(direction="SELL", top=1905.0, bottom=1900.0)
    assert b._try_place_setup(zone, make_ohlc(n=30), uuid4(), bid=1899.8, ask=1900.3) is True
    assert place.call_args.kwargs["tp1_price"] == placed_tp


def test_moved_tp_must_still_cover_the_spread(bot, mocker) -> None:  # noqa: F811
    # 0.8 of reward, 0.5 spread: moved TP is 0.3 away, under the spread -> skip.
    b, _ = bot
    place = _ready(b, mocker, direction="BUY", tp=1900.8, on=True)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    assert b._try_place_setup(zone, make_ohlc(n=30), uuid4(), bid=1899.8, ask=1900.3) is False
    place.assert_not_called()

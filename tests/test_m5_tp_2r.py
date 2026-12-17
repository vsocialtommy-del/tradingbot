"""Claude FTMO and its demo copy: M5 W / M zones take TP1 at 2R (Tommy, 17 Dec 2026)."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest

from bot.profiles import build_profile
from bot.strategy.levels import TradeLevels
from tests.test_main import _xautism, bot, make_ohlc, mock_mt5, mock_supabase  # noqa: F401
from tests.test_order_manager import make_zone_for_test


def test_on_for_claude_ftmo_and_the_demo_copy_only(monkeypatch) -> None:
    assert build_profile("m1", plan=True)[0].m5_tp_r == 2.0
    assert build_profile("m5", plan=True)[0].m5_tp_r == 2.0
    assert build_profile("m1")[0].m5_tp_r is None
    monkeypatch.setenv("M5_PLAN", "off")
    assert build_profile("m5")[0].m5_tp_r is None


def _ready(b, mocker, *, direction: str, r):
    _xautism(b)
    b.config = replace(b.config, h1_trend_ema_period=None, min_reward_frac=0.3,
                       min_reward_frac_m1=None, tp_live_spread=False, m5_tp_r=r,
                       direction_gate=replace(b.config.direction_gate, enabled=False))
    mocker.patch("bot.main.count_bodies_through_zone", return_value=0)
    if direction == "BUY":   # entry 1900, SL 1893.5 (6.5 pts), BOS TP 1902
        lv = TradeLevels(entry=1900.0, sl=1893.5, tp1=1902.0, sl_method="PCT_30")
    else:                    # entry 1900, SL 1906.5, BOS TP 1898
        lv = TradeLevels(entry=1900.0, sl=1906.5, tp1=1898.0, sl_method="PCT_30")
    mocker.patch("bot.main.compute_levels", return_value=lv)
    return mocker.patch.object(b, "_place_xautism", return_value=True)


def _zone(direction):
    if direction == "BUY":
        return make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    return make_zone_for_test(direction="SELL", top=1905.0, bottom=1900.0)


@pytest.mark.parametrize("direction, tf, r, placed_tp", [
    ("BUY", "M5", 2.0, 1913.0),
    ("SELL", "M5", 2.0, 1887.0),
    ("BUY", "M1", 2.0, 1902.0),     # M1 zones keep the BOS TP
    ("BUY", "M5", None, 1902.0),    # off -> BOS TP
])
def test_m5_tp_at_2r(bot, mocker, direction, tf, r, placed_tp) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, direction=direction, r=r)
    assert b._try_place_setup(_zone(direction), make_ohlc(n=30), uuid4(),
                              bid=1899.9, ask=1900.1, timeframe=tf) is True
    assert place.call_args.kwargs["tp1_price"] == placed_tp


def test_minimum_reward_still_uses_the_bos_tp(bot, mocker) -> None:  # noqa: F811
    # BOS TP only 1 pt away for 6.5 pts of risk (under 0.3x): still skipped at 2R.
    b, _ = bot
    place = _ready(b, mocker, direction="BUY", r=2.0)
    from bot.strategy.levels import TradeLevels as TL
    mocker.patch("bot.main.compute_levels",
                 return_value=TL(entry=1900.0, sl=1893.5, tp1=1901.0, sl_method="PCT_30"))
    assert b._try_place_setup(_zone("BUY"), make_ohlc(n=30), uuid4(),
                              bid=1899.9, ask=1900.1, timeframe="M5") is False
    place.assert_not_called()

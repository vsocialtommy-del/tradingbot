"""Clear BOS for M5 W / M zones (Tommy, 15 Dec 2026): the zone waits until an
M5 candle closes beyond the wick of the bigger recent swing. TP unchanged."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd

from bot.profiles import build_profile
from bot.strategy.clear_bos import clear_bos_level, closed_beyond
from bot.strategy.levels import TradeLevels
from tests.test_main import (  # noqa: F401
    _xautism,
    bot,
    make_ohlc,
    mock_mt5,
    mock_supabase,
)
from tests.test_order_manager import make_zone_for_test


def _df(closes, lows=None, highs=None):
    idx = pd.date_range("2026-12-15 05:00", periods=len(closes), freq="5min", tz="UTC")
    lows = lows or [c - 0.5 for c in closes]
    highs = highs or [c + 0.5 for c in closes]
    return pd.DataFrame({"open": closes, "high": highs, "low": lows, "close": closes}, index=idx)


# SELL zone 3702-3707 (height 5). Price: a low at 3691 (index 1), a bounce of
# 6 (over 1 zone height) to 3697, a small dip to 3696 (the TP point, index 4)
# then up into the zone.
CLOSES = [3695.0, 3691.0, 3694.0, 3697.0, 3696.0, 3700.0, 3705.0, 3703.0, 3698.0]


def _sell_zone(df, foot_i=4):
    swing = SimpleNamespace(time=df.index[foot_i], price=float(df["close"].iloc[foot_i]))
    return SimpleNamespace(direction="SELL", top=3707.0, bottom=3702.0, broken_swing=swing)


def test_on_for_claude_ftmo_and_the_demo_copy_only(monkeypatch) -> None:
    assert build_profile("m1", plan=True)[0].m5_clear_bos_frac == 1.0
    assert build_profile("m5", plan=True)[0].m5_clear_bos_frac == 1.0
    assert build_profile("m1")[0].m5_clear_bos_frac is None
    monkeypatch.setenv("M5_PLAN", "off")
    assert build_profile("m5")[0].m5_clear_bos_frac is None


def test_level_is_the_wick_of_the_bigger_low() -> None:
    df = _df(CLOSES)
    # The walk back from 3696 skips nothing big until the 3691 low: wick 3690.5.
    assert clear_bos_level(_sell_zone(df), df, 1.0) == 3690.5


def test_small_bounce_frac_stops_at_the_near_point() -> None:
    df = _df(CLOSES)
    # A bounce of 0.2 zone heights (1 pt) stops the walk at 3696; the wick
    # is the lowest low of the 2 candles either side (3694 close, low 3693.5).
    assert clear_bos_level(_sell_zone(df), df, 0.2) == 3693.5


def test_no_bos_point_means_rule_does_not_apply() -> None:
    df = _df(CLOSES)
    z = SimpleNamespace(direction="SELL", top=3707.0, bottom=3702.0, broken_swing=None)
    assert clear_bos_level(z, df, 1.0) is None


def test_a_wick_through_is_not_a_close() -> None:
    df = _df(CLOSES + [3693.0], lows=[c - 0.5 for c in CLOSES] + [3689.0])
    z = _sell_zone(df)
    since = z.broken_swing.time
    assert not closed_beyond(z, df, 3690.5, since)       # wick to 3689, close 3693
    df2 = _df(CLOSES + [3693.0, 3690.0])
    assert closed_beyond(z, df2, 3690.5, since)           # close 3690 below 3690.5


def _ready(b, mocker):
    _xautism(b)
    b.config = replace(
        b.config, h1_trend_ema_period=None, min_reward_frac=None,
        min_reward_frac_m1=None, tp_live_spread=False, min_sl_points=None,
        m5_clear_bos_frac=1.0,
        direction_gate=replace(b.config.direction_gate, enabled=False),
    )
    mocker.patch("bot.main.count_bodies_through_zone", return_value=0)
    lv = TradeLevels(entry=1900.0, sl=1893.5, tp1=1903.0, sl_method="PCT_30")
    mocker.patch("bot.main.compute_levels", return_value=lv)
    return mocker.patch.object(b, "_place_xautism", return_value=True)


def test_m5_zone_waits_for_the_close_then_trades(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker)
    zid = uuid4()
    df = make_ohlc(n=30)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    zone = replace(zone, broken_swing=SimpleNamespace(time=df.index[5], price=1904.0))
    mocker.patch("bot.main.clear_bos_level", return_value=99999.0)
    assert b._try_place_setup(zone, df, zid, bid=1899.8, ask=1900.0, timeframe="M5") is False
    place.assert_not_called()
    assert zid in b._clear_bos                         # still waiting, re-checked later
    mocker.patch("bot.main.closed_beyond", return_value=True)
    assert b._try_place_setup(zone, df, zid, bid=1899.8, ask=1900.0, timeframe="M5") is True
    assert zid in b._clear_bos_ok


def test_m1_zones_are_not_affected(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker)
    level = mocker.patch("bot.main.clear_bos_level", return_value=99999.0)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    assert b._try_place_setup(zone, make_ohlc(n=30), uuid4(), bid=1899.8, ask=1900.0,
                              timeframe="M1") is True
    level.assert_not_called()
    assert place.called


def test_off_trades_m5_as_before(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker)
    b.config = replace(b.config, m5_clear_bos_frac=None)
    level = mocker.patch("bot.main.clear_bos_level", return_value=99999.0)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    assert b._try_place_setup(zone, make_ohlc(n=30), uuid4(), bid=1899.8, ask=1900.0,
                              timeframe="M5") is True
    level.assert_not_called()
    assert place.called


def test_tp_moves_to_the_clear_bos_line_when_on(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    _ready(b, mocker)
    b.config = replace(b.config, m5_clear_bos_tp=True)
    place = mocker.patch.object(b, "_place_xautism", return_value=True)
    df = make_ohlc(n=30)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    zone = replace(zone, broken_swing=SimpleNamespace(time=df.index[5], price=1903.3))
    mocker.patch("bot.main.clear_bos_level", return_value=1910.0)
    mocker.patch("bot.main.closed_beyond", return_value=True)
    zid = uuid4()
    assert b._try_place_setup(zone, df, zid, bid=1899.8, ask=1900.0, timeframe="M5") is True
    assert b._clear_bos_level[zid] == 1910.0
    assert place.call_args.kwargs["tp1_price"] == 1909.7   # 1910 less the 0.3 buffer


def test_tp_stays_on_the_near_point_when_off(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    _ready(b, mocker)
    place = mocker.patch.object(b, "_place_xautism", return_value=True)
    df = make_ohlc(n=30)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    zone = replace(zone, broken_swing=SimpleNamespace(time=df.index[5], price=1903.3))
    mocker.patch("bot.main.clear_bos_level", return_value=1910.0)
    mocker.patch("bot.main.closed_beyond", return_value=True)
    assert b._try_place_setup(zone, df, uuid4(), bid=1899.8, ask=1900.0, timeframe="M5") is True
    assert place.call_args.kwargs["tp1_price"] == 1903.0

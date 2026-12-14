"""4-hour range check (Tommy, 14 Dec 2026): no buys in the top 30% of the
last 4 hours' range, no sells in the bottom 30%. Read on every touch."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pandas as pd
import pytest

from bot.main import range_position
from bot.strategy.levels import TradeLevels
from tests.test_main import (  # noqa: F401
    _xautism,
    bot,
    make_ohlc,
    mock_mt5,
    mock_supabase,
)
from tests.test_order_manager import make_zone_for_test


def _candles(lows_highs, minutes: int = 10, end: str = "2026-12-14 12:00") -> pd.DataFrame:
    idx = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=len(lows_highs), freq=f"{minutes}min")
    lo = [a for a, _ in lows_highs]
    hi = [b for _, b in lows_highs]
    return pd.DataFrame({"open": lo, "high": hi, "low": lo, "close": hi, "volume": 1}, index=idx)


def test_position_in_the_range() -> None:
    # 4 h of 10-minute candles between 3700 and 3720, plus the forming one
    df = _candles([(3700, 3705)] + [(3705, 3715)] * 22 + [(3715, 3720), (3600, 3900)])
    assert range_position("BUY", df, 3716.0) == pytest.approx(0.8)    # near the high: bad for a buy
    assert range_position("BUY", df, 3705.0) == pytest.approx(0.25)
    assert range_position("SELL", df, 3703.0) == pytest.approx(0.85)  # near the low: bad for a sell
    assert range_position("SELL", df, 3716.0) == pytest.approx(0.2)


def test_forming_candle_and_older_candles_left_out() -> None:
    # a spike 5 h ago and the forming candle's wild range don't count
    df = _candles([(3500, 3990)] + [(3700, 3720)] * 30 + [(3000, 4000)], minutes=10)
    assert range_position("BUY", df, 3710.0) == pytest.approx(0.5)


def test_not_enough_candles_or_no_range() -> None:
    assert range_position("BUY", _candles([(1, 2), (1, 2)]), 1.5) is None
    assert range_position("BUY", _candles([(5, 5)] * 10), 5.0) is None


def _ready(b, mocker, on: bool):
    _xautism(b)
    b.config = replace(
        b.config, h1_trend_ema_period=None, min_reward_frac=None, min_reward_frac_m1=None,
        tp_live_spread=False, min_sl_points=None, max_range_pos=0.7 if on else None,
        direction_gate=replace(b.config.direction_gate, enabled=False),
    )
    mocker.patch("bot.main.count_bodies_through_zone", return_value=0)
    lv = TradeLevels(entry=1900.0, sl=1893.5, tp1=1903.0, sl_method="PCT_30")
    mocker.patch("bot.main.compute_levels", return_value=lv)
    return mocker.patch.object(b, "_place_xautism", return_value=True)


@pytest.mark.parametrize("pos, on, placed", [
    (0.8, True, False),    # top 20% for a buy: skipped
    (0.71, True, False),
    (0.7, True, True),     # exactly at the line: traded
    (0.3, True, True),
    (0.8, False, True),    # check off: traded as before
    (None, True, True),    # can't tell: traded
])
def test_buy_near_the_top_is_skipped(bot, mocker, pos, on, placed) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, on)
    mocker.patch("bot.main.range_position", return_value=pos)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    assert b._try_place_setup(zone, make_ohlc(n=30), uuid4(), bid=1899.8, ask=1900.0) is placed
    assert place.called is placed


def test_skipped_zone_can_trade_on_a_later_touch(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    place = _ready(b, mocker, True)
    rp = mocker.patch("bot.main.range_position", return_value=0.9)
    zone = make_zone_for_test(direction="BUY", top=1900.0, bottom=1895.0)
    zid = uuid4()
    assert b._try_place_setup(zone, make_ohlc(n=30), zid, bid=1899.8, ask=1900.0) is False
    rp.return_value = 0.4    # an hour later the range has moved
    assert b._try_place_setup(zone, make_ohlc(n=30), zid, bid=1899.8, ask=1900.0) is True
    assert place.call_count == 1

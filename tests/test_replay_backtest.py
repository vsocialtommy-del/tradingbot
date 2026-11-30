"""Replay backtest pieces (30 Nov 2026): simulated broker, FTMO costs,
profit-lock versions, and the speed-ups giving the same answers."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from bot.backtest.replay.broker import BrokerCosts, SimBroker
from bot.backtest.replay.fastvertex import swings_np
from bot.backtest.replay.report import lock_half, lock_half_then_50
from bot.execution.mt5_connector import MT5Error
from bot.strategy.fvg_v import _swings

T = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)


def _broker() -> SimBroker:
    b = SimBroker(ohlc=lambda tf, n: pd.DataFrame(), costs=BrokerCosts(ftmo_spread=0.44, gbpusd=1.32))
    b.tick(T, 3673.53, 0.10)
    return b


def test_market_sell_fills_at_bid_and_pays_ftmo_commission() -> None:
    b = _broker()
    t = b.place_market_order("XAUUSD", "SELL", 0.05, sl=3680.0, tp=3666.22, comment="bot:L1:s=aaaaaaaa")
    assert b.positions[t].price_open == 3673.53
    assert b.balance == pytest.approx(10_000 - 0.10)          # £2 a lot on the way in
    b.tick(T, 3666.22 - 0.44, 0.0)                             # ask reaches the TP
    assert t not in b.positions
    leg = b.legs[-1]
    assert leg.reason == "TP" and leg.close_price == pytest.approx(3666.22)
    # 7.31 points x 0.05 lots x $100 / 1.32 = £27.69, minus £0.10 out.
    assert leg.profit == pytest.approx(27.69, abs=0.01)
    assert b.balance == pytest.approx(10_000 - 0.10 + 27.69 - 0.10, abs=0.01)


def test_spread_is_at_least_ftmos() -> None:
    b = _broker()
    assert round(b.ask - b.bid, 2) == 0.44
    b.tick(T, 3673.0, 0.90)
    assert round(b.ask - b.bid, 2) == 0.90


def test_buy_stop_fills_on_the_ask_and_bad_stops_are_rejected() -> None:
    b = _broker()
    with pytest.raises(MT5Error):
        b.place_stop_order("XAUUSD", "BUY", 0.1, price=3670.0, sl=3660.0, tp=3690.0)
    t = b.place_stop_order("XAUUSD", "BUY", 0.1, price=3674.50, sl=3660.0, tp=3690.0)
    b.tick(T, 3674.0, 0.0)            # ask 3674.44: not yet
    assert t in b.orders
    b.tick(T, 3674.10, 0.0)           # ask 3674.54: filled
    assert t in b.positions and b.get_order_history_state(t) == "FILLED"
    with pytest.raises(MT5Error):
        b.modify_order(t, sl=3675.0)  # a buy's stop must be under the bid


def test_lock_versions() -> None:
    live, tommy = lock_half(80.0), lock_half_then_50(80.0, 100.0, 50.0)
    assert live(79.0) is None and tommy(79.0) is None
    assert live(80.0) == 40.0 and tommy(80.0) == 40.0
    assert live(100.0) == 50.0 and tommy(100.0) == 50.0
    assert live(152.09) == pytest.approx(76.045) and tommy(152.09) == pytest.approx(102.09)
    assert live(400.0) == 200.0 and tommy(400.0) == 350.0


def test_numpy_swings_match_the_live_loop() -> None:
    rng = np.random.default_rng(3)
    for _ in range(50):
        v = np.round(rng.normal(0, 1, 300).cumsum(), 1)    # rounding makes ties
        for hi in (True, False):
            for s in (2, 10):
                assert np.array_equal(_swings(v, hi, s), swings_np(v, hi, s))

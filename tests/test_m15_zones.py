"""M15 zones and flip zones on Claude FTMO (Tommy, 26 Dec 2026)."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pandas as pd
import pytest

import tests.test_main as TM
from bot.plan import PlanConfig, m15_settings
from bot.profiles import build_profile
from bot.strategy import vertex as V
from bot.strategy.flip_zones import find_flip_zones
from tests.test_main import (  # noqa: F401
    _PT,
    _make_validated_for_persistence,
    bot,
    make_ohlc,
    make_setup,
    mock_mt5,
    mock_supabase,
)

NOW = pd.Timestamp("2026-12-28 10:00", tz="UTC").to_pydatetime()


# --------------------------------------------------------------------- #
# Flip zones
# --------------------------------------------------------------------- #

def _frame(rows):
    idx = pd.date_range("2026-12-28 08:00", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def _buy_zone(df, foot=1):
    """A BUY (demand) zone 100-102: leg in down to the base (bar 2), leg out
    up from bar 3 to bar 4. Its BOS level is bar ``foot``'s close."""
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    return V._pattern("BUY", df.index, o, h, l, c, 1, 1, 2, 2, 3, 4, 102.0, 100.0, foot)


_LEAD = [(108.0, 108.5, 104.0, 104.5),   # 0
         (104.5, 105.0, 103.0, 106.0),   # 1  foot (close 106)
         (103.0, 103.2, 100.0, 101.0),   # 2  base
         (101.0, 105.0, 100.8, 104.8),   # 3  leg out
         (104.8, 108.0, 104.5, 107.5)]   # 4  leg out, closes past 106: the BOS
_INSIDE = [(103.0, 103.5, 100.5, 101.5), (101.5, 102.0, 100.6, 101.2), (101.2, 101.8, 100.4, 100.9)]
_FAIL = (99.5, 99.8, 97.0, 97.5)        # opens AND closes under 100


class TestFindFlipZones:
    def test_based_inside_then_failed_flips(self) -> None:
        df = _frame(_LEAD + [(107.5, 107.6, 103.0, 103.5)] + _INSIDE + [_FAIL, (97.5, 98.0, 96.0, 96.5)])
        (f,) = find_flip_zones([_buy_zone(df)], df)
        assert f.is_flip and f.direction == "SELL"
        assert (f.base.top, f.base.bottom) == (102.0, 100.0)
        assert f.impulse_after.start_index == 9          # the failure candle
        assert df["close"].iloc[f.foot_index] == min(df["close"].iloc[5:8])

    def test_straight_through_is_not_a_flip(self) -> None:
        df = _frame(_LEAD + [(107.5, 107.6, 103.0, 103.5), _FAIL, (97.5, 98.0, 96.0, 96.5)])
        assert find_flip_zones([_buy_zone(df)], df) == []

    def test_wick_through_is_not_a_failure(self) -> None:
        wick = (100.5, 100.8, 97.0, 100.2)               # closes back inside
        df = _frame(_LEAD + [(107.5, 107.6, 103.0, 103.5)] + _INSIDE + [wick, (100.2, 101.0, 100.1, 100.8)])
        assert find_flip_zones([_buy_zone(df)], df) == []

    def test_zone_without_its_own_bos_never_flips(self) -> None:
        df = _frame(_LEAD + [(107.5, 107.6, 103.0, 103.5)] + _INSIDE + [_FAIL, (97.5, 98.0, 96.0, 96.5)])
        assert find_flip_zones([_buy_zone(df, foot=4)], df) == []   # nothing closes past bar 4

    def test_a_flip_is_not_flipped_again(self) -> None:
        df = _frame(_LEAD + [(107.5, 107.6, 103.0, 103.5)] + _INSIDE + [_FAIL, (97.5, 98.0, 96.0, 96.5)])
        flips = find_flip_zones([_buy_zone(df)], df)
        assert find_flip_zones(flips, df) == []


# --------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------- #

def test_m15_settings_scale_the_m5_ones() -> None:
    pc = m15_settings(PlanConfig())
    k = pc.m15_scale
    assert pc.m15_zones and pc.m15_pipeline.flip_zones
    assert pc.m15_pipeline.zone_min_size_points == pytest.approx(pc.m5_pipeline.zone_min_size_points * k)
    assert pc.m15_pipeline.zone_max_size_points == pytest.approx(pc.m5_pipeline.zone_max_size_points * k)
    assert pc.m15_entries.runner_trail_points == pytest.approx(pc.m5_entries.runner_trail_points * k)
    assert pc.m15_entries.runner_keep_frac == pc.m5_entries.runner_keep_frac
    assert pc.m15_pipeline.fendi_tp_cycles == 1        # no second touch on M15
    assert not pc.m5_pipeline.flip_zones               # no flips on M5


def test_on_for_claude_ftmo_and_its_demo_copy_only(monkeypatch) -> None:
    for name in ("m1", "m5"):
        pc = build_profile(name, plan=True)[0].plan
        assert pc.m15_zones and pc.m15_pipeline.zone_min_size_points == pytest.approx(6.0 * 1.78)
    assert build_profile("m1")[0].plan is None
    assert not PlanConfig().m15_zones


# --------------------------------------------------------------------- #
# The bot
# --------------------------------------------------------------------- #

class TestM15InTheBot:
    def _plan_bot(self, bot, tmp_path):  # noqa: F811
        b, mgrs = TM.TestClaudesPlan._plan_bot(self, bot, tmp_path)
        pc = m15_settings(replace(b.config.plan, m15_ohlc_count=300, m15_fallback_count=100))
        b.config = replace(b.config, plan=pc, min_sl_points=4.0)
        return b, mgrs

    def _queue(self, b, tf):
        zid = uuid4()
        if tf in ("M5", "M15"):
            b._zone_tf[zid] = tf
        return _make_validated_for_persistence(_PT.DBR), zid

    def _setup(self, b, tf):
        s = make_setup()
        b._setup_tf[str(s.id)] = tf
        return s

    def test_m15_zones_found_on_m15_candles_and_tagged(self, bot, mocker, tmp_path) -> None:  # noqa: F811
        b, mgrs = self._plan_bot(bot, tmp_path)
        df1, df5, df15 = make_ohlc(n=60), make_ohlc(n=300), make_ohlc(n=300)
        b._latest_ohlc = df1
        mgrs["ohlc_provider"].get.side_effect = (
            lambda sym, tf, count: {"M5": df5, "M15": df15}.get(tf, df1))
        z5 = replace(_make_validated_for_persistence(_PT.RBD), top=1950.0, bottom=1948.0)
        z15 = replace(_make_validated_for_persistence(_PT.RBD), top=1970.0, bottom=1960.0)

        def pipeline(df, cfg, **kw):
            if cfg is b.config.plan.m15_pipeline:
                assert df is df15
                return [z15]
            return [z5] if cfg is b.config.plan.m5_pipeline else []

        mocker.patch("bot.main.run_strategy_pipeline", side_effect=pipeline)
        life = mocker.patch.object(b, "_run_zone_lifecycle")
        mocker.patch.object(b, "_persist_zone_if_new", side_effect=lambda z, timeframe=None: uuid4())
        b._detect_new_zones(NOW)
        pend = b._pending_pipeline_zones
        assert [z for z, _ in pend] == [z5, z15]
        assert [b._zone_tf[zid] for _, zid in pend] == ["M5", "M15"]
        assert {c.kwargs.get("only") for c in life.call_args_list} == {None, "M5", "M15"}

    def test_off_means_no_m15_scan(self, bot, mocker, tmp_path) -> None:  # noqa: F811
        b, mgrs = self._plan_bot(bot, tmp_path)
        b.config = replace(b.config, plan=replace(b.config.plan, m15_zones=False))
        assert b._plan_m15_candidates() == []
        mgrs["ohlc_provider"].get.assert_not_called()

    def test_m15_opens_beside_an_m5_trade(self, bot, mocker, tmp_path) -> None:  # noqa: F811
        b, mgrs = self._plan_bot(bot, tmp_path)
        b._latest_ohlc = make_ohlc(n=60)
        b._plan_m5_df, b._plan_m15_df = make_ohlc(n=300), make_ohlc(n=300)
        mgrs["position_tracker"].get_active_setups.return_value = [self._setup(b, "M5")]
        mocker.patch.object(b, "_plan_room_ok", return_value=True)
        b._pending_pipeline_zones = [self._queue(b, "M5"), self._queue(b, "M15")]
        place = mocker.patch.object(b, "_try_place_setup", return_value=False)
        b._try_place_pending(bid=1900.0, ask=1900.1)
        (call,) = place.call_args_list
        assert call.kwargs["timeframe"] == "M15" and call.args[1] is b._plan_m15_df

    def test_never_two_m15_trades(self, bot, mocker, tmp_path) -> None:  # noqa: F811
        b, mgrs = self._plan_bot(bot, tmp_path)
        b._latest_ohlc = make_ohlc(n=60)
        b._plan_m5_df, b._plan_m15_df = make_ohlc(n=300), make_ohlc(n=300)
        mgrs["position_tracker"].get_active_setups.return_value = [self._setup(b, "M15")]
        mocker.patch.object(b, "_plan_room_ok", return_value=True)
        b._pending_pipeline_zones = [self._queue(b, "M15"), self._queue(b, "M5")]
        place = mocker.patch.object(b, "_try_place_setup", return_value=False)
        b._try_place_pending(bid=1900.0, ask=1900.1)
        assert [c.kwargs["timeframe"] for c in place.call_args_list] == ["M5"]

    def test_m15_trades_use_scaled_settings(self, bot, tmp_path) -> None:  # noqa: F811
        b, _ = self._plan_bot(bot, tmp_path)
        k = b.config.plan.m15_scale
        assert b._min_sl_points("M15") == pytest.approx(4.0 * k)
        assert b._min_sl_points("M5") == 4.0
        lv = b._levels_cfg("M15")
        assert lv.swing_buffer_points == pytest.approx(b.config.levels.swing_buffer_points * k)
        assert lv.tp_spread_buffer == pytest.approx(b.config.levels.tp_spread_buffer * k)
        assert b._levels_cfg("M5") is b.config.levels
        s = self._setup(b, "M15")
        assert b._trail_for_setup(s) == pytest.approx(b.config.plan.m5_entries.runner_trail_points * k)
        assert b._zone_timeframe(self._queue(b, "M15")[1]) == "M15"
        assert b._risk_for("M15").risk_per_trade == b._risk_for("M5").risk_per_trade

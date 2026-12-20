"""Claude FTMO M5 stop 40% past the zone, TP kept at the 30% stop's 2R (20 Dec 2026)."""
from types import SimpleNamespace

from bot.main import Bot, BotLoopConfig
from bot.profiles import build_profile
from bot.strategy.levels import TradeLevels


def _zone(direction, top, bottom):
    return SimpleNamespace(direction=direction, top=top, bottom=bottom)


def _bot(pct, tf="M5"):
    b = Bot.__new__(Bot)
    b.config = BotLoopConfig(m5_sl_zone_pct=pct, ohlc_timeframe=tf)
    return b


def test_claude_ftmo_and_demo_copy_on_40pct_plain_bot_off():
    for name in ("m1", "m5"):
        cfg, _ = build_profile(name, plan=True)
        assert cfg.m5_sl_zone_pct == 0.40 and cfg.m5_tp_r == 2.0
    assert build_profile("m5")[0].m5_sl_zone_pct is None
    assert BotLoopConfig().m5_sl_zone_pct is None


def test_buy_stop_40pct_below():
    lv = TradeLevels(entry=110.0, sl=97.0, tp1=None, sl_method="PCT_30")   # zone 100-110, 30%
    assert _bot(0.4)._m5_wide_sl(_zone("BUY", 110.0, 100.0), lv, "M5") == 96.0


def test_sell_stop_40pct_above():
    lv = TradeLevels(entry=100.0, sl=113.0, tp1=None, sl_method="PCT_30")
    assert _bot(0.4)._m5_wide_sl(_zone("SELL", 110.0, 100.0), lv, "M5") == 114.0


def test_swing_push_already_further_is_kept():
    lv = TradeLevels(entry=110.0, sl=94.0, tp1=None, sl_method="SWING")
    assert _bot(0.4)._m5_wide_sl(_zone("BUY", 110.0, 100.0), lv, "M5") is None


def test_m1_zones_and_off_unchanged():
    lv = TradeLevels(entry=110.0, sl=97.0, tp1=None, sl_method="PCT_30")
    assert _bot(0.4)._m5_wide_sl(_zone("BUY", 110.0, 100.0), lv, "M1") is None
    assert _bot(None)._m5_wide_sl(_zone("BUY", 110.0, 100.0), lv, "M5") is None

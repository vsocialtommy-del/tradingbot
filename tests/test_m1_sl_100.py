"""M1 zones' SL a whole zone height past the far edge (Tommy, 17 Dec 2026)."""
from types import SimpleNamespace

import pandas as pd

from bot.main import Bot, BotLoopConfig
from bot.profiles import build_profile


def _zone(direction, top, bottom):
    return SimpleNamespace(direction=direction, top=top, bottom=bottom,
                           broken_swing=SimpleNamespace(price=bottom - 2.0 if direction == "SELL" else top + 2.0),
                           source_pattern=None)


def _bot(pct, tf="M1"):
    b = Bot.__new__(Bot)
    b.config = BotLoopConfig(m1_sl_zone_pct=pct, ohlc_timeframe=tf)
    return b


def test_claude_ftmo_and_demo_back_on_the_normal_m1_sl_with_4pt_zones():
    # 17 Dec 2026 evening: the 100% M1 SL came back out; M1 zones 4+ pts.
    for name in ("m1", "m5"):
        cfg, pipe = build_profile(name, plan=True)
        assert cfg.m1_sl_zone_pct is None
        assert pipe.zone_min_size_points == 4.0
        assert cfg.plan.m5_pipeline.zone_min_size_points == 6.0
    assert build_profile("m1")[1].zone_min_size_points == 1.0   # the plain M1 bot unchanged
    assert BotLoopConfig().m1_sl_zone_pct is None


def test_sell_sl_a_whole_zone_above():
    lv = _bot(1.0)._m1_wide_levels(_zone("SELL", 3676.07, 3672.25), pd.DataFrame(), "M1")
    assert lv.entry == 3672.25 and lv.sl == round(3676.07 + 3.82, 2)
    assert lv.tp1 is not None and lv.tp1 < lv.entry


def test_buy_sl_a_whole_zone_below():
    lv = _bot(1.0)._m1_wide_levels(_zone("BUY", 101.0, 99.0), pd.DataFrame(), None)
    assert lv.sl == 97.0 and lv.entry == 101.0


def test_m5_zones_and_off_unchanged():
    z = _zone("BUY", 101.0, 99.0)
    assert _bot(1.0)._m1_wide_levels(z, pd.DataFrame(), "M5") is None
    assert _bot(None)._m1_wide_levels(z, pd.DataFrame(), "M1") is None

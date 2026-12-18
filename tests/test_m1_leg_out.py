"""M1 zones need a leg out of the base of 1.5+ zone heights (Tommy, 18 Dec 2026)."""
from types import SimpleNamespace

from bot.main import Bot, BotLoopConfig
from bot.profiles import build_profile


def test_claude_ftmo_and_demo_need_1_5_leg_out():
    for name in ("m1", "m5"):
        cfg, _ = build_profile(name, plan=True)
        assert cfg.m1_min_leg_out == 1.5
    assert build_profile("m1")[0].m1_min_leg_out is None      # plain M1 bot unchanged
    assert BotLoopConfig().m1_min_leg_out is None


def _bot(min_leg):
    b = Bot.__new__(Bot)
    b.config = BotLoopConfig(m1_min_leg_out=min_leg, ohlc_timeframe="M1")
    b._fvg_levels_for = lambda zone: None
    return b


def _zone(leg_range, top=101.0, bottom=99.0):
    leg = SimpleNamespace(range_size=leg_range)
    return SimpleNamespace(direction="BUY", top=top, bottom=bottom,
                           source_pattern=SimpleNamespace(impulse_after=leg))


def test_weak_leg_out_is_flagged():
    assert _bot(1.5)._m1_weak_leg_out(_zone(2.5), "M1") == 1.25   # 2.5 / 2 pts


def test_strong_leg_out_passes():
    assert _bot(1.5)._m1_weak_leg_out(_zone(3.0), "M1") is None   # exactly 1.5


def test_m5_flipped_and_off_untouched():
    z = _zone(1.0)
    assert _bot(1.5)._m1_weak_leg_out(z, "M5") is None
    assert _bot(1.5)._m1_weak_leg_out(z, "M1", is_flipped_retrade=True) is None
    assert _bot(None)._m1_weak_leg_out(z, "M1") is None

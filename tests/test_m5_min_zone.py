"""Claude FTMO and its demo copy: M5 zones at least 6 pts tall (Tommy, 16 Dec 2026)."""

from __future__ import annotations

from bot.profiles import build_profile


def test_plan_m5_zones_need_6_points() -> None:
    for name in ("m1", "m5"):
        assert build_profile(name, plan=True)[0].plan.m5_pipeline.zone_min_size_points == 6.0


def test_plan_m1_zones_4pts() -> None:
    # 17 Dec 2026 evening: Claude FTMO's M1 zones at least 4 pts (was 1).
    assert build_profile("m1", plan=True)[1].zone_min_size_points == 4.0


def test_standalone_m5_bot_unchanged() -> None:
    assert build_profile("m5")[1].zone_min_size_points == 2.0

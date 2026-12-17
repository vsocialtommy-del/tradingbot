"""Claude FTMO and its demo copy: half risk only once £600 below the peak (Tommy, 17 Dec 2026)."""

from __future__ import annotations

from bot.plan import PlanConfig, drawdown_multiplier
from bot.profiles import build_profile


def test_claude_ftmo_breaker_is_half_at_600() -> None:
    for name in ("m1", "m5"):
        steps = build_profile(name, plan=True)[0].plan.drawdown_steps
        assert steps == ((600.0, 0.5),)
        assert drawdown_multiplier(10_000, 9_620, steps) == 1.0    # £380 below: full risk
        assert drawdown_multiplier(10_000, 9_400, steps) == 0.5    # £600 below: half
        assert drawdown_multiplier(10_000, 9_000, steps) == 0.5    # never quarter now


def test_plan_default_unchanged() -> None:
    assert PlanConfig().drawdown_steps == ((600.0, 0.25), (400.0, 0.5))

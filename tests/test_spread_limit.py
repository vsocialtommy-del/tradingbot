"""Both bots skip a new setup only above a 0.65 spread (7 Dec 2026)."""

from bot.profiles import build_profile
from bot.risk.xautism_risk import RiskConfig


def test_default_spread_limit_is_065() -> None:
    assert RiskConfig().max_spread == 0.65


def test_both_bots_use_065() -> None:
    for loop, _pipeline in (build_profile("m5"), build_profile("m1", plan=True)):
        assert loop.risk.max_spread == 0.65

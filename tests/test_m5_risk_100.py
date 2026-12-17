"""Claude FTMO and its demo copy: M5 trades risk £100, M1 trades £50 (Tommy, 17 Dec 2026)."""

from __future__ import annotations

from dataclasses import replace

from bot.plan import DrawdownBreaker, PlanConfig
from bot.profiles import build_profile
from tests.test_main import bot, mock_mt5, mock_supabase  # noqa: F401


def test_claude_ftmo_m5_risk_is_double() -> None:
    for name in ("m1", "m5"):
        cfg = build_profile(name, plan=True)[0]
        assert cfg.risk.risk_per_trade == 50.0
        assert cfg.plan.m5_risk_mult == 2.0
    assert PlanConfig().m5_risk_mult == 1.0


def _plan(b, tmp_path, mult=2.0):
    b.config = replace(b.config, plan=PlanConfig(m5_risk_mult=mult, state_file=str(tmp_path / "p.json")),
                       risk=replace(b.config.risk, risk_per_trade=50.0, risk_pct=None,
                                    max_daily_loss_pct=None))
    b._plan_breaker = DrawdownBreaker(tmp_path / "p.json", b.config.plan.drawdown_steps,
                                      refresh_seconds=0)


def test_m5_trade_risks_100_and_m1_50(bot, tmp_path, mocker) -> None:  # noqa: F811
    b, _ = bot
    _plan(b, tmp_path)
    mocker.patch.object(b._plan_breaker, "multiplier", return_value=1.0)
    assert b._risk_for("M5").risk_per_trade == 100.0
    assert b._risk_for("M1").risk_per_trade == 50.0


def test_drawdown_breaker_still_scales_the_m5_risk(bot, tmp_path, mocker) -> None:  # noqa: F811
    b, _ = bot
    _plan(b, tmp_path)
    mocker.patch.object(b._plan_breaker, "multiplier", return_value=0.25)
    assert b._risk_for("M5").risk_per_trade == 25.0
    assert b._risk_for("M1").risk_per_trade == 12.5


def test_room_check_uses_the_m5_risk(bot, tmp_path, mocker) -> None:  # noqa: F811
    # Day -£120 realised, nothing open: an M1 £50 fits (-£170), an M5 £100
    # doesn't (-£220 is past the -£200 dead stop).
    b, _ = bot
    _plan(b, tmp_path)
    mocker.patch.object(b._plan_breaker, "multiplier", return_value=1.0)
    daily = mocker.Mock(realised=-120.0)
    mocker.patch.object(b.daily_risk, "check", return_value=mocker.Mock(daily=daily))
    mocker.patch.object(b, "_open_loss_to_stops", return_value=0.0)
    assert b._plan_room_ok("M1") is True
    assert b._plan_room_ok("M5") is False

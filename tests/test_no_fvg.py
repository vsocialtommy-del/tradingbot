"""FVG off on Claude FTMO and its demo copy (Tommy, 16 Dec 2026): M / W zones only."""

from __future__ import annotations

from dataclasses import replace

from bot.plan import PlanConfig
from bot.profiles import build_profile
import tests.test_main as tm
from tests.test_main import _fvg, bot, make_ohlc, mock_mt5, mock_supabase  # noqa: F401


def test_fvg_off_on_claude_ftmo_and_the_demo_copy() -> None:
    assert build_profile("m1", plan=True)[0].plan.fvg_v is False
    assert build_profile("m5", plan=True)[0].plan.fvg_v is False


def test_fvg_code_kept_and_can_be_switched_back_on() -> None:
    p = PlanConfig()
    assert p.fvg_v and p.fvg_mode == "human"


def test_live_profile_finds_no_fvg_setups(bot, mocker, tmp_path) -> None:  # noqa: F811
    b, _ = tm.TestClaudesPlan._plan_bot(None, bot, tmp_path)
    b.config = replace(b.config, plan=build_profile("m1", plan=True)[0].plan)
    human = mocker.patch("bot.main.human_fvg_scan", return_value=[_fvg()])
    spam = mocker.patch("bot.main.fvg_scan", return_value=[_fvg()])
    assert b._fvg_candidates(make_ohlc(n=60), "M1") == []
    assert b._fvg_candidates(make_ohlc(n=60), "M5") == []
    human.assert_not_called()
    spam.assert_not_called()

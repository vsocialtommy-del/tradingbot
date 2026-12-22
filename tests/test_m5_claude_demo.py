"""9 Dec 2026: the M5 slot runs an exact copy of Claude FTMO on the M5 demo
account. Trading settings must match the real one exactly; only the
bookkeeping (dashboard card name, notifications, journal, peak file) differs."""

from __future__ import annotations

from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import MagicMock

from bot.main import Bot
from bot.profiles import build_profile

BOOKKEEPING = {"bot_name", "push_title", "dashboard_settings", "journal_label",
               "journal_since", "plan"}


def test_demo_copy_trades_exactly_like_claude_ftmo() -> None:
    real, real_pipe = build_profile("m1", plan=True)
    demo, demo_pipe = build_profile("m5", plan=True)
    assert demo_pipe == real_pipe
    for f in fields(real):
        if f.name not in BOOKKEEPING:
            assert getattr(demo, f.name) == getattr(real, f.name), f.name
    # the plan itself is identical apart from where its peak is stored
    assert replace(demo.plan, state_file=real.plan.state_file) == real.plan
    assert demo.risk.risk_per_trade == 50.0
    assert demo.no_new_trades_uk == ()                 # block removed 22 Dec 2026
    assert demo.min_reward_frac_m1 == 0.3


def test_demo_copy_bookkeeping() -> None:
    demo, _ = build_profile("m5", plan=True)
    assert demo.bot_name == "M5"                 # shows on the M5 dashboard card
    assert demo.push_title is None               # no phone notifications
    assert demo.dashboard_settings is False      # M5 card risk / trend ignored
    assert demo.journal_label == "CLAUDE DEMO"
    assert demo.plan.state_file == "logs/plan_state_m5.json"
    assert build_profile("m1", plan=True)[0].plan.state_file == "logs/plan_state.json"


def test_plain_m5_bot_still_available() -> None:
    m5, _ = build_profile("m5")
    assert m5.plan is None and m5.bot_name == "M5"
    assert m5.risk.risk_per_trade == 100.0


def test_dashboard_risk_and_trend_ignored_on_the_copy() -> None:
    demo, _ = build_profile("m5", plan=True)
    holder = SimpleNamespace(config=demo, supabase=MagicMock())
    Bot._refresh_live_risk(holder)
    holder.supabase.get_config_values.assert_not_called()
    assert holder.config is demo


def _run_main(mocker, monkeypatch, m5_plan):
    import sys

    import bot.main as main_mod
    if m5_plan is None:
        monkeypatch.delenv("M5_PLAN", raising=False)
    else:
        monkeypatch.setenv("M5_PLAN", m5_plan)
    mocker.patch.object(sys, "argv", ["bot.main", "--bot", "m5"])
    mocker.patch.object(main_mod, "load_dotenv")
    mocker.patch.object(main_mod, "_single_instance_lock", return_value=object())
    mocker.patch.object(main_mod.MT5Connector, "from_env", return_value=MagicMock())
    mocker.patch.object(main_mod.SupabaseLogger, "from_env", return_value=MagicMock())
    mocker.patch.object(main_mod.signal, "signal")
    bot_cls = mocker.patch.object(main_mod, "Bot")
    main_mod.main()
    return bot_cls.call_args.kwargs["config"]


def test_m5_slot_runs_the_copy_by_default(mocker, monkeypatch) -> None:
    cfg = _run_main(mocker, monkeypatch, None)
    assert cfg.plan is not None and cfg.journal_label == "CLAUDE DEMO"


def test_m5_plan_off_brings_the_m5_bot_back(mocker, monkeypatch) -> None:
    cfg = _run_main(mocker, monkeypatch, "off")
    assert cfg.plan is None and cfg.risk.risk_per_trade == 100.0

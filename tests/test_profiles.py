"""M5 / M1 bot profiles, % of balance risk and the ``--bot`` option."""

from __future__ import annotations

from dataclasses import replace

import sys
from unittest.mock import MagicMock

import pytest
from pytest_mock import MockerFixture

import bot.main as main_mod
from bot.main import Bot, BotLoopConfig
from bot.profiles import ENV_FILES, build_profile
from bot.risk.xautism_risk import RiskConfig, effective_risk
from bot.strategy.pipeline import StrategyPipelineConfig


class TestProfiles:
    def test_m5_is_the_current_bot_unchanged(self) -> None:
        cfg, pipe = build_profile("m5")
        base = BotLoopConfig()
        assert cfg.bot_name == "M5"
        assert cfg.ohlc_timeframe == "M5"
        # £100, 2 losses, -£300; 0.01-only losses don't count (16 Nov 2026)
        # 24 Nov 2026: max 3 trades a day, H1 trend, TP at least 0.3 x the SL
        assert cfg.risk == replace(base.risk, count_first_layer_only_losses=False, max_trades_per_day=3)
        assert (cfg.h1_trend_ema_period, cfg.min_reward_frac) == (50, 0.3)
        # 12 Nov 2026: trend read on M5 (its own chart), fresh H1 exception
        assert cfg.direction_gate.trend_timeframe == "5min"
        assert cfg.direction_gate.enabled is False           # filter off by default
        assert cfg.direction_gate.htf_timeframe == "1h"
        assert cfg.direction_gate.trend_rule == "bos"
        assert cfg.xautism_entries == base.xautism_entries  # 75/25, 4 pt trail
        assert cfg.xautism_entries.m5_close_exit is False   # 30% SL only (10 Nov 2026)
        assert pipe == replace(StrategyPipelineConfig(), zone_min_size_points=2.0, vertex_require_mw=True)
        assert pipe.vertex_min_base == 3                   # back to 3 (2 tried in PR #116)
        assert pipe.vertex_require_mw is True and pipe.vertex_mw_min_pull == 0.10   # 18 Nov 2026: no spikes
        assert pipe.zone_min_size_points == 2.0            # 17 Nov 2026 (was 3)
        assert pipe.bos_close_beyond_wick is False         # M5 keeps the standard BOS
        # 19 Nov 2026: looks back 100,000 M5 bars (about 17 months), was 5000
        assert cfg.ohlc_count == 100_000
        assert cfg.ohlc_fallback_count == 5000

    def test_m1_keeps_the_5000_bar_window(self) -> None:
        cfg, _ = build_profile("m1")
        assert cfg.ohlc_count == 5000   # about 3.5 days of M1

    def test_m1_settings(self) -> None:
        cfg, pipe = build_profile("m1")
        assert cfg.bot_name == "M1" and cfg.ohlc_timeframe == "M1"
        assert pipe.zone_min_size_points == 1.0
        assert pipe.bos_close_beyond_wick is True          # wick-close BOS, M1 only
        assert pipe.vertex_require_mw is True              # no spikes, M / W only (18 Nov 2026)
        assert cfg.risk.count_first_layer_only_losses is False   # 19 Nov 2026: 0.01-only losses don't count
        assert pipe.vertex_mw_min_pull == 0.10
        assert cfg.direction_gate.trend_timeframe == "1min"   # its own chart (12 Nov 2026)
        assert cfg.direction_gate.enabled is False           # filter off by default
        assert cfg.direction_gate.htf_timeframe == "15min"
        assert cfg.xautism_entries.runner_enabled
        assert cfg.xautism_entries.runner_keep_frac == 0.5
        assert cfg.xautism_entries.runner_trail_points == 2.0
        assert cfg.risk.risk_pct == 0.10
        assert cfg.risk.max_daily_loss_pct == 0.30
        assert cfg.risk.max_losses_per_day == 2
        assert cfg.risk.max_loss_streak == 4                 # 4 in a row (12 Nov 2026)
        assert cfg.xautism_entries.m5_close_exit is False   # 30% SL only
        # everything else is the same as the M5 bot
        base = BotLoopConfig()
        assert cfg.levels == base.levels
        assert cfg.enable_news_filter and cfg.enable_news_close
        assert cfg.max_simultaneous_setups == 1

    def test_unknown_bot(self) -> None:
        with pytest.raises(ValueError):
            build_profile("m15")

    def test_env_files(self) -> None:
        assert ENV_FILES == {"m5": ".env", "m1": ".env.m1"}


class TestPercentRisk:
    def test_fixed_pound_config_unchanged(self) -> None:
        cfg = RiskConfig()
        assert effective_risk(cfg, 12345.0) is cfg

    def test_percent_of_balance(self) -> None:
        cfg = RiskConfig(risk_pct=0.10, max_daily_loss_pct=0.30)
        eff = effective_risk(cfg, 1000.0)
        assert eff.risk_per_trade == pytest.approx(100.0)
        assert eff.max_daily_loss == pytest.approx(300.0)
        assert effective_risk(cfg, 2500.0).risk_per_trade == pytest.approx(250.0)

    def test_bot_uses_live_balance(self, mocker: MockerFixture) -> None:
        cfg, _ = build_profile("m1")
        mt5 = mocker.MagicMock()
        mt5.get_balance.return_value = 1500.0
        b = Bot.__new__(Bot)
        b.config, b.mt5 = cfg, mt5
        r = b._risk_now()
        assert r.risk_per_trade == pytest.approx(150.0)
        assert r.max_daily_loss == pytest.approx(450.0)

    def test_balance_failure_falls_back(self, mocker: MockerFixture) -> None:
        cfg, _ = build_profile("m1")
        mt5 = mocker.MagicMock()
        mt5.get_balance.side_effect = RuntimeError("no MT5")
        b = Bot.__new__(Bot)
        b.config, b.mt5 = cfg, mt5
        assert b._risk_now() is cfg.risk

    def test_m5_bot_never_asks_for_balance(self, mocker: MockerFixture) -> None:
        cfg, _ = build_profile("m5")
        mt5 = mocker.MagicMock()
        b = Bot.__new__(Bot)
        b.config, b.mt5 = cfg, mt5
        assert b._risk_now() is cfg.risk
        mt5.get_balance.assert_not_called()


class TestMainEntry:
    def _run(self, mocker: MockerFixture, argv: list[str]) -> MagicMock:
        mocker.patch.object(sys, "argv", ["bot.main", *argv])
        mocker.patch.object(main_mod.MT5Connector, "from_env", return_value=MagicMock())
        mocker.patch.object(main_mod.SupabaseLogger, "from_env", return_value=MagicMock())
        bot_cls = mocker.patch.object(main_mod, "Bot")
        mocker.patch.object(main_mod.signal, "signal")
        main_mod.main()
        return bot_cls

    def test_default_is_m5_with_env(self, mocker: MockerFixture) -> None:
        dot = mocker.patch.object(main_mod, "load_dotenv")
        bot_cls = self._run(mocker, [])
        dot.assert_called_once_with()
        assert bot_cls.call_args.kwargs["config"].bot_name == "M5"

    def test_m1_loads_env_m1(self, mocker: MockerFixture, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env.m1").write_text("MT5_LOGIN=1\n")
        dot = mocker.patch.object(main_mod, "load_dotenv")
        bot_cls = self._run(mocker, ["--bot", "m1"])
        assert str(dot.call_args.args[0]) == ".env.m1"
        assert dot.call_args.kwargs == {"override": True}
        kw = bot_cls.call_args.kwargs
        assert kw["config"].ohlc_timeframe == "M1"
        # Claude FTMO's M1 zones: at least 4 pts (17 Dec 2026).
        assert kw["strategy_pipeline_config"].zone_min_size_points == 4.0

    def test_m1_without_env_file_stops_with_a_clear_message(
        self, mocker: MockerFixture, tmp_path, monkeypatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        mocker.patch.object(sys, "argv", ["bot.main", "--bot", "m1"])
        with pytest.raises(SystemExit, match=r"\.env\.m1 not found"):
            main_mod.main()


class TestM1RiskSwitch:
    @pytest.mark.parametrize("text,pct,daily_pct", [("10%", 0.10, 0.30), ("5%", 0.05, 0.15), (" 5 % ", 0.05, 0.15)])
    def test_percent(self, text, pct, daily_pct) -> None:
        cfg, _ = build_profile("m1", text)
        assert cfg.risk.risk_pct == pytest.approx(pct)
        assert cfg.risk.max_daily_loss_pct == pytest.approx(daily_pct)
        assert cfg.risk.max_losses_per_day == 2

    @pytest.mark.parametrize("text", ["100", "£100"])
    def test_fixed_100_like_m5(self, text) -> None:
        cfg, _ = build_profile("m1", text)
        m5, _ = build_profile("m5")
        assert cfg.risk.risk_pct is None and cfg.risk.max_daily_loss_pct is None
        assert cfg.risk.risk_per_trade == 100.0
        assert cfg.risk.max_daily_loss == 300.0 == m5.risk.max_daily_loss
        assert cfg.risk.max_losses_per_day == 2
        # still the M1 bot otherwise
        assert cfg.ohlc_timeframe == "M1" and cfg.xautism_entries.runner_keep_frac == 0.5

    def test_default_is_10_percent(self) -> None:
        assert build_profile("m1")[0].risk.risk_pct == pytest.approx(0.10)

    @pytest.mark.parametrize("text", ["ten", "0%", "50%", "-5", ""])
    def test_bad_values(self, text) -> None:
        if text == "":
            assert build_profile("m1", text)[0].risk.risk_pct == pytest.approx(0.10)
            return
        with pytest.raises(ValueError, match="isn't valid"):
            build_profile("m1", text)

    def test_m5_refuses_the_switch(self) -> None:
        with pytest.raises(ValueError, match="M1 bot only"):
            build_profile("m5", "5%")


class TestRiskFromEnvAndCommand:
    def _run(self, mocker, argv, tmp_path, monkeypatch, env_text="MT5_LOGIN=1\n", plan="off"):
        # The classic M1 risk switches; Claude's plan (on by default since
        # 19 Nov 2026) is switched off here with M1_PLAN=off.
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("M1_PLAN", plan)
        (tmp_path / ".env.m1").write_text(env_text + f"M1_PLAN={plan}\n")
        mocker.patch.object(sys, "argv", ["bot.main", *argv])
        mocker.patch.object(main_mod.MT5Connector, "from_env", return_value=MagicMock())
        mocker.patch.object(main_mod.SupabaseLogger, "from_env", return_value=MagicMock())
        mocker.patch.object(main_mod.signal, "signal")
        bot_cls = mocker.patch.object(main_mod, "Bot")
        main_mod.main()
        return bot_cls.call_args.kwargs["config"].risk

    def test_risk_from_env_file(self, mocker, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("RISK", raising=False)
        r = self._run(mocker, ["--bot", "m1"], tmp_path, monkeypatch, "RISK=5%\n")
        assert r.risk_pct == pytest.approx(0.05)
        monkeypatch.delenv("RISK", raising=False)

    def test_command_overrides_env_file(self, mocker, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("RISK", raising=False)
        r = self._run(mocker, ["--bot", "m1", "--risk", "100"], tmp_path, monkeypatch, "RISK=5%\n")
        assert r.risk_pct is None and r.risk_per_trade == 100.0
        monkeypatch.delenv("RISK", raising=False)

    def test_bad_value_stops_with_message(self, mocker, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("RISK", raising=False)
        with pytest.raises(SystemExit, match="isn't valid"):
            self._run(mocker, ["--bot", "m1", "--risk", "lots"], tmp_path, monkeypatch)

    def test_plan_is_on_by_default_and_ignores_env_risk(self, mocker, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("RISK", raising=False)
        monkeypatch.delenv("M1_PLAN", raising=False)
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env.m1").write_text("RISK=5%\nMAX_LOSSES=4\n")
        mocker.patch.object(sys, "argv", ["bot.main", "--bot", "m1"])
        mocker.patch.object(main_mod.MT5Connector, "from_env", return_value=MagicMock())
        mocker.patch.object(main_mod.SupabaseLogger, "from_env", return_value=MagicMock())
        mocker.patch.object(main_mod.signal, "signal")
        bot_cls = mocker.patch.object(main_mod, "Bot")
        main_mod.main()
        cfg = bot_cls.call_args.kwargs["config"]
        assert cfg.plan is not None
        assert cfg.risk.risk_pct is None and cfg.risk.risk_per_trade == 50.0
        assert cfg.risk.max_daily_loss == 200.0 and cfg.risk.room_check is True
        assert cfg.risk.max_losses_per_day == 50 and cfg.risk.max_loss_streak is None
        monkeypatch.delenv("RISK", raising=False)
        monkeypatch.delenv("MAX_LOSSES", raising=False)

    def test_m5_with_risk_refused(self, mocker) -> None:
        mocker.patch.object(sys, "argv", ["bot.main", "--risk", "5%"])
        mocker.patch.object(main_mod, "load_dotenv")
        with pytest.raises(SystemExit, match="M1 bot only"):
            main_mod.main()


class TestM1MaxLosses:
    def test_default_two(self) -> None:
        cfg, _ = build_profile("m1", "1%")
        assert cfg.risk.max_losses_per_day == 2
        assert cfg.risk.max_daily_loss_pct == pytest.approx(0.03)

    @pytest.mark.parametrize("text,n", [("10", 10), (" 5 ", 5), (3, 3), ("1", 1)])
    def test_switch(self, text, n) -> None:
        cfg, _ = build_profile("m1", "1%", text)
        assert cfg.risk.max_losses_per_day == n
        # daily cap is one trade more than the losses allowed
        assert cfg.risk.max_daily_loss_pct == pytest.approx(0.01 * (n + 1))

    def test_fixed_amount_cap_scales(self) -> None:
        cfg, _ = build_profile("m1", "100", "10")
        assert cfg.risk.max_losses_per_day == 10
        assert cfg.risk.max_daily_loss == pytest.approx(1100.0)

    def test_empty_means_default(self) -> None:
        assert build_profile("m1", "1%", "")[0].risk.max_losses_per_day == 2

    @pytest.mark.parametrize("text", ["0", "51", "two", "2.5", "-1"])
    def test_bad_values(self, text) -> None:
        with pytest.raises(ValueError, match="MAX_LOSSES"):
            build_profile("m1", "1%", text)

    def test_m5_refuses(self) -> None:
        with pytest.raises(ValueError, match="M1 bot only"):
            build_profile("m5", None, "10")

    def test_from_env_file(self, mocker, tmp_path, monkeypatch) -> None:
        for k in ("RISK", "MAX_LOSSES"):
            monkeypatch.delenv(k, raising=False)
        r = TestRiskFromEnvAndCommand()._run(
            mocker, ["--bot", "m1"], tmp_path, monkeypatch, "RISK=1%\nMAX_LOSSES=10\n",
        )
        assert r.max_losses_per_day == 10
        for k in ("RISK", "MAX_LOSSES"):
            monkeypatch.delenv(k, raising=False)

    def test_command_overrides_env(self, mocker, tmp_path, monkeypatch) -> None:
        for k in ("RISK", "MAX_LOSSES"):
            monkeypatch.delenv(k, raising=False)
        r = TestRiskFromEnvAndCommand()._run(
            mocker, ["--bot", "m1", "--max-losses", "4"], tmp_path, monkeypatch,
            "MAX_LOSSES=10\n",
        )
        assert r.max_losses_per_day == 4
        for k in ("RISK", "MAX_LOSSES"):
            monkeypatch.delenv(k, raising=False)

    def test_bad_env_stops_with_message(self, mocker, tmp_path, monkeypatch) -> None:
        for k in ("RISK", "MAX_LOSSES"):
            monkeypatch.delenv(k, raising=False)
        with pytest.raises(SystemExit, match="MAX_LOSSES"):
            TestRiskFromEnvAndCommand()._run(
                mocker, ["--bot", "m1"], tmp_path, monkeypatch, "MAX_LOSSES=lots\n",
            )
        monkeypatch.delenv("MAX_LOSSES", raising=False)

    def test_m5_command_refused(self, mocker) -> None:
        mocker.patch.object(sys, "argv", ["bot.main", "--max-losses", "10"])
        mocker.patch.object(main_mod, "load_dotenv")
        with pytest.raises(SystemExit, match="M1 bot only"):
            main_mod.main()

    def test_m5_ignores_max_losses_env(self, mocker, monkeypatch) -> None:
        monkeypatch.setenv("MAX_LOSSES", "10")
        monkeypatch.setenv("M5_PLAN", "off")   # the plain M5 bot
        mocker.patch.object(sys, "argv", ["bot.main"])
        mocker.patch.object(main_mod, "load_dotenv")
        mocker.patch.object(main_mod.MT5Connector, "from_env", return_value=MagicMock())
        mocker.patch.object(main_mod.SupabaseLogger, "from_env", return_value=MagicMock())
        mocker.patch.object(main_mod.signal, "signal")
        bot_cls = mocker.patch.object(main_mod, "Bot")
        main_mod.main()
        assert bot_cls.call_args.kwargs["config"].risk.max_losses_per_day == 2



class TestTrendFilterSwitch:
    def test_parse(self) -> None:
        from bot.profiles import parse_trend_filter
        assert parse_trend_filter(None) == "off"
        assert parse_trend_filter("") == "off"
        assert parse_trend_filter(" Own ") == "own"
        assert parse_trend_filter("higher") == "higher"
        with pytest.raises(ValueError):
            parse_trend_filter("sideways")

    def test_timeframes_per_bot(self) -> None:
        from bot.profiles import trend_gate
        from bot.strategy.direction_gate import DirectionGateConfig
        g = DirectionGateConfig()
        assert (trend_gate(g, "M5", "own").trend_timeframe, trend_gate(g, "M5", "own").enabled) == ("5min", True)
        assert trend_gate(g, "M5", "higher").trend_timeframe == "15min"
        assert trend_gate(g, "M1", "own").trend_timeframe == "1min"
        assert trend_gate(g, "M1", "higher").trend_timeframe == "5min"
        off = trend_gate(g, "M1", "off")
        assert off.enabled is False and off.trend_timeframe == "1min"
        # the higher-timeframe zone exception is left alone
        assert trend_gate(g, "M5", "higher").htf_timeframe == g.htf_timeframe

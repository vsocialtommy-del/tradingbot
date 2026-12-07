"""Replay the live Claude FTMO bot over historical candles.

How a minute is replayed
------------------------
1. The M1 candle is walked as a price path (open → low → high → close for
   a green candle, open → high → low → close for a red one, in 0.05
   steps), spread over the 60 seconds.
2. Every step goes to the simulated broker (:mod:`.broker`): pending
   orders fill and broker SL / TP close positions exactly where price
   crosses them.
3. The bot (:class:`bot.main.Bot`, untouched) runs one loop iteration per
   simulated second, like the live 1 Hz loop: zone scan on a new candle,
   placement on touch, layer 2 stops, runner trail, risk rules, Friday
   flat.

Speed-ups that don't change a trade
-----------------------------------
* Minutes where nothing is open and price can't reach a live zone / FVG
  (:mod:`.prefilter`) are skipped; on minutes with something open but no
  zone in reach, the scan is skipped and the placement queue is empty.
* The M5 scan runs only on minutes where an M5 zone / FVG is in reach or
  overlaps an M1 zone that is (the M5-priority rule needs it).
* Zone lifecycle rows, the dashboard, the signals table, heartbeat and
  the chart snapshot are off: nothing in trading reads them.
* The swing list the pipeline builds for BOS checks is only worked out if
  something reads it (vertex zones use their own foot, so normally
  nothing does).

Not simulated: news blackouts (no history of the calendar), swap,
slippage beyond the 0.05 price step, the drawdown breaker and the profit
lock (both applied afterwards to the trade list, see :mod:`.report`, so
one run gives every lock variant).
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from loguru import logger

import bot.main as bot_main
import bot.strategy.pipeline as pipeline_mod
from bot.backtest.replay import clock as sim_clock
from bot.backtest.replay import fastvertex as fast
from bot.backtest.replay.broker import BrokerCosts, SimBroker
from bot.backtest.replay.fake_supabase import FakeSupabase
from bot.backtest.replay.fastvertex import RawMemo
from bot.backtest.replay.market import Market

NY = ZoneInfo("America/New_York")
STEP = 0.05


def broker_offset(t: pd.Timestamp) -> timedelta:
    """FTMO / MetaQuotes server clock: UTC+3 while New York is on summer
    time, UTC+2 otherwise (the day rolls at 17:00 New York)."""
    utc_guess = t.tz_convert(None).to_pydatetime(warn=False).replace(tzinfo=timezone.utc) - timedelta(hours=2)
    ny = utc_guess.astimezone(NY)
    return timedelta(hours=3) if ny.dst() else timedelta(hours=2)


class _LazySwings(list):
    """``detect_swings`` result worked out only when something reads it."""

    def __init__(self, df: pd.DataFrame, strength: int, real: Any) -> None:
        super().__init__()
        self._args = (df, strength, real)
        self._done = False

    def _load(self) -> None:
        if not self._done:
            df, strength, real = self._args
            super().extend(real(df, strength))
            self._done = True

    def __iter__(self):
        self._load()
        return super().__iter__()

    def __len__(self) -> int:
        self._load()
        return super().__len__()

    def __getitem__(self, i):
        self._load()
        return super().__getitem__(i)

    def __bool__(self) -> bool:
        self._load()
        return super().__len__() > 0


def _install_fast_helpers() -> None:
    """Numpy versions of three slow loops (same answers, see
    :mod:`.fastvertex` and ``scripts/backtest_plan.py --check``)."""
    import bot.strategy.fvg_human as fh
    import bot.strategy.fvg_v as fv
    import bot.strategy.strong_point as sp
    import bot.strategy.vertex as vx

    fv._swings = fast.swings_np
    fh._swings = fast.swings_np
    if not getattr(sp.find_bos, "_replay", False):
        f = fast.make_find_bos(sp.find_bos)
        f._replay = True  # type: ignore[attr-defined]
        sp.find_bos = f
    vx._shift_pattern = lambda p, off: fast._shift(p, -off)


def _path(o: float, h: float, l: float, c: float) -> list[float]:
    pts = [o, l, h, c] if c >= o else [o, h, l, c]
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        n = max(1, int(abs(b - a) / STEP))
        out.extend(np.linspace(a, b, n + 1)[1:].tolist())
    return out


@dataclass
class Flags:
    m1_zones: bool = False
    m1_fvg: bool = False
    m5: bool = False
    m5_fvg: bool = False

    @property
    def any(self) -> bool:
        return self.m1_zones or self.m1_fvg or self.m5


@dataclass
class ReplayResult:
    legs: list
    setups: dict[str, dict[str, Any]]
    stats: dict[str, Any] = field(default_factory=dict)


class Replay:
    def __init__(self, m1: pd.DataFrame, m5: pd.DataFrame, near: dict[str, pd.Series], *,
                 start: pd.Timestamp, end: pd.Timestamp, costs: BrokerCosts | None = None,
                 every_minute: bool = False, state_dir: str = "backtest_work",
                 live_rules: bool = False,
                 lock_schedule: list[tuple[pd.Timestamp, float | None]] | None = None) -> None:
        """``live_rules``: keep the profit lock and the drawdown breaker on,
        as live (for checking the replay against the real account; a year's
        test leaves them off and applies them afterwards, :mod:`.report`).
        ``lock_schedule``: (UTC time, lock start £) changes to make on the
        way, e.g. the 30 Nov 2026 move from +£100 to +£80."""
        self.live_rules = live_rules
        self.lock_schedule = sorted(lock_schedule or [])
        self.m1df, self.m5df = m1, m5
        self.start, self.end = start, end
        self.market = Market(m1, m5)
        self.near = near
        self.every_minute = every_minute
        self.flags = Flags()
        self.clock = sim_clock.SimClock((start - pd.Timedelta(hours=4)).to_pydatetime())
        sim_clock.install(self.clock)
        self.broker = SimBroker(ohlc=self.market.get, costs=costs or BrokerCosts())
        self.sb = FakeSupabase(lambda: self.clock.utc)
        self.state_dir = Path(state_dir)
        self.memo = RawMemo({"M1": m1, "M5": m5})
        self.memo.install()
        _install_fast_helpers()
        self.bot = self._build_bot()
        self.scans = {"m1": 0, "m5": 0}

    # ------------------------------------------------------------------ #

    def _build_bot(self) -> Any:
        from bot.profiles import build_profile

        cfg, pipe = build_profile("m1", plan=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        state = self.state_dir / "replay_plan_state.json"
        state.unlink(missing_ok=True)
        if self.live_rules:
            plan = replace(cfg.plan, state_file=str(state))
        else:
            plan = replace(cfg.plan, profit_lock_after=None, drawdown_steps=(),
                           state_file=str(state))
        cfg = replace(
            cfg, plan=plan, risk=bot_main.plan_risk(cfg.risk, plan),
            push_title=None, journal_since=None,
            enable_news_filter=False, enable_news_close=False, news_source="supabase",
        )
        bot = bot_main.Bot(self.broker, self.sb, cfg, strategy_pipeline_config=pipe)
        self._patch(bot)
        return bot

    def _patch(self, bot: Any) -> None:
        flags = self.flags
        replay = self
        noop = lambda *a, **k: None  # noqa: E731
        bot._run_dashboard_pass = noop
        bot._emit_heartbeat = noop
        bot._run_next_signal_pass = noop
        bot._run_zone_lifecycle = noop
        bot._sync_closed_trades = noop

        real_detect = bot._detect_new_zones
        real_m5 = bot._plan_m5_candidates

        def detect(now: datetime) -> None:
            if replay.every_minute or flags.any:
                real_detect(now)
            else:
                bot._pending_pipeline_zones = []
                bot._pending_flipped_zones = []

        def plan_m5() -> list:
            if replay.every_minute or flags.m5:
                replay.scans["m5"] += 1
                return real_m5()
            bot._plan_m5_pending = []
            bot._plan_m5_df = None
            return []

        bot._detect_new_zones = detect
        bot._plan_m5_candidates = plan_m5

        real_pipeline = bot_main.run_strategy_pipeline
        m1_cfg = bot.strategy_pipeline_config

        def pipeline(df: pd.DataFrame, config: Any = None, **kw: Any) -> list:
            if config is m1_cfg and not (replay.every_minute or flags.m1_zones):
                return []
            if config is m1_cfg:
                replay.scans["m1"] += 1
            return real_pipeline(df, config, **kw)

        bot_main.run_strategy_pipeline = pipeline

        real_fvg = bot_main.human_fvg_scan
        m1_fvg_cfg = bot.config.plan.fvg_human_m1

        def fvg(df: pd.DataFrame, cfg: Any, vcfg: Any) -> list:
            if replay.every_minute:
                return real_fvg(df, cfg, vcfg)
            if cfg is m1_fvg_cfg and not flags.m1_fvg:
                return []
            if cfg is not m1_fvg_cfg and not flags.m5_fvg:
                return []
            return real_fvg(df, cfg, vcfg)

        bot_main.human_fvg_scan = fvg

        real_swings = pipeline_mod.detect_swings
        pipeline_mod.detect_swings = lambda df, s: _LazySwings(df, s, real_swings)

    # ------------------------------------------------------------------ #

    def _active_setups(self) -> int:
        rows = self.sb._client.tables.get("setups", {})
        return sum(1 for r in rows.values() if r.get("status") in ("PENDING", "ACTIVE", "TP1_HIT"))

    def run(self, progress: int = 20_000) -> ReplayResult:
        m1 = self.m1df
        k0 = int(m1.index.searchsorted(self.start))
        k1 = int(m1.index.searchsorted(self.end))
        near = {name: s.reindex(m1.index[k0:k1], fill_value=False).to_numpy()
                for name, s in self.near.items()}
        t_all = m1.index
        o, h, l, c = (m1[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        sp = m1["spread"].to_numpy(float)

        # Start the bot on the first candle (initialize = connect, reconcile...).
        first = t_all[k0]
        off = broker_offset(first)
        self.clock.set((first - off).to_pydatetime())
        self.market.start_minute(k0, o[k0])
        self.broker.tick(first.to_pydatetime(), o[k0], sp[k0])
        self.bot.initialize()

        busy_tail = 0
        skipped = False
        last_iter = None
        wall = _time.monotonic()
        iters = active = 0
        for n, k in enumerate(range(k0, k1)):
            i = n
            self.flags.m1_zones = bool(near["m1z"][i])
            self.flags.m1_fvg = bool(near["fvg1"][i])
            self.flags.m5 = bool(near["need_m5"][i])
            self.flags.m5_fvg = bool(near["fvg5"][i])
            busy = self.broker.busy()
            if busy:
                busy_tail = 3
            elif busy_tail > 0:
                busy_tail -= 1
                if busy_tail == 0 and self._active_setups():
                    busy_tail = 1
            run_bot = self.every_minute or self.flags.any or busy or busy_tail > 0
            t = t_all[k]
            off = broker_offset(t)
            while self.lock_schedule and self.lock_schedule[0][0] <= t - off:
                _, after = self.lock_schedule.pop(0)
                self.bot.config = replace(
                    self.bot.config, risk=replace(self.bot.config.risk, giveback_after=after))
            pts = _path(o[k], h[k], l[k], c[k])
            self.market.start_minute(k, pts[0])
            if not run_bot:
                # Nothing open, nothing in reach: the broker still sees the
                # candle (no orders, so nothing can happen).
                self.broker.tick(t.to_pydatetime(), c[k], sp[k])
                skipped = True
                continue
            if skipped:
                # The bot last looked at the candles before the gap; give it
                # the latest ones so its broken-tick check compares the
                # price with a recent close (live it reads them every second).
                self.bot._latest_ohlc = self.market.get("M1", 3)
                skipped = False
            active += 1
            dt = 60.0 / len(pts)
            base = t.to_pydatetime()
            for j, p in enumerate(pts):
                bt = base + timedelta(seconds=j * dt)
                self.market.move(p)
                self.broker.tick(bt, p, sp[k])
                utc = bt - off
                if last_iter is not None and (utc - last_iter).total_seconds() < 1.0:
                    continue
                last_iter = utc
                self.clock.set(utc)
                self.bot.run_iteration(utc)
                iters += 1
            if progress and n % progress == 0:
                el = _time.monotonic() - wall
                logger.warning(
                    f"replay {t:%Y-%m-%d %H:%M}: {n}/{k1 - k0} minutes, {active} active, "
                    f"{iters} loops, scans m1={self.scans['m1']} m5={self.scans['m5']}, "
                    f"{len(self.broker.legs)} closes, balance {self.broker.balance:.2f}, "
                    f"{el / 60:.1f} min")
        return ReplayResult(self.broker.legs, self._setups(),
                            {"active_minutes": active, "loops": iters, **self.scans,
                             "balance": round(self.broker.balance, 2)})

    def _setups(self) -> dict[str, dict[str, Any]]:
        """Setup rows (key = first 8 of the id, as in the order comments)."""
        out = {}
        zones = self.sb._client.tables.get("zones", {})
        for sid, row in self.sb._client.tables.get("setups", {}).items():
            z = zones.get(str(row.get("zone_id")), {})
            ev = z.get("last_evaluation_result") or {}
            out[sid[:8]] = {
                "setup_id": sid, "status": row.get("status"),
                "direction": row.get("direction"),
                "tf": self.bot._setup_tf.get(sid) or ev.get("timeframe") or "M1",
                "kind": "FVG" if str(ev.get("kind") or "").upper() == "FVG" else "W/M",
                "zone_top": z.get("top"), "zone_bottom": z.get("bottom"),
                "entry": row.get("planned_layer1_price"), "sl": row.get("planned_sl_price"),
                "tp": row.get("planned_tp1_price"), "created_at": row.get("created_at"),
                "skip_reason": row.get("skip_reason"),
            }
        return out

"""Bot orchestrator — main loop entry point (Phase C completion).

Composes every Phase B + C module into a single while-loop that:

* Polls MT5 for the current tick (per iteration ~10 Hz)
* Fires entry triggers + checks TP1 (per iteration)
* Detects externally closed positions (every 30 s)
* Refreshes the live ``bot_config`` flags — kill switch + pause-until —
  every 30 s
* Fetches OHLC + runs the strategy pipeline (only on M5 candle close)
* Reconciles state with MT5 (every 5 min)
* Emits heartbeat logs (every 5 min)

Run with::

    python -m bot.main

Design decisions called out in the PR
-------------------------------------

1. **Class with ``run_iteration(now)`` factored from ``run()``.** The
   while-loop is a paper-thin wrapper that catches exceptions, sleeps,
   and re-enters. All real work is in ``run_iteration``, which takes
   ``now`` as a parameter so tests can drive it without faking time.

2. **Kill-switch + pause-until are the only LIVE configs.** Strategy
   parameters and per-manager configs are read once at startup. A
   parameter change in the dashboard requires a bot restart for v1 —
   simpler than per-iteration config diffing, and matches the operator
   workflow ("pause the bot, change params, restart"). Kill switch
   and the manual pause-until DO need to take effect mid-trade, so
   those are re-read every 30 s.

3. **Strategy pipeline is gated on M5 candle close.** Re-running the
   detector every 100 ms would be wasteful (the inputs only change on
   bar close) and could re-detect the same zone repeatedly mid-bar.
   We track the last bar's timestamp and only re-run when it
   advances. ``OHLCProvider`` has its own 30-s cache too.

4. **News / kill / daily-halt block new setups but don't force-close
   existing positions.** Force-closing winning runners just because a
   blackout window opened would be punitive. Operators close manually
   if they want to (mobile MT5 app, dashboard kill switch on the
   broker side). v1 keeps this behaviour minimal and predictable.

5. **Per-iteration top-level try/except with 5 s backoff.** A single
   transient error (network blip, Supabase hiccup) shouldn't crash the
   whole bot. Per-module code already handles its own errors
   gracefully where practical (news_filter, sl_manager, tp1_manager);
   the loop-level safety net catches anything that slipped through.

6. **Graceful shutdown via signal handlers.** SIGINT / SIGTERM flip a
   ``_stopped`` flag; the loop exits cleanly at the next iteration
   boundary, the MT5 connection is closed, and pending positions
   stay open on the broker side (we do not auto-close on shutdown —
   the operator's MT5 mobile app remains the manual override).

7. **Starting balance captured once at startup.** Daily halt uses the
   17:00 ET broker rollover; ``daily_halt`` module knows about that.
   For v1 we store one ``starting_balance`` at boot and never refresh
   it during the bot's run — the operator restarts the bot at
   rollover. v1.1 should re-read on rollover boundary (TODO in
   docstring of ``_check_daily_halt``).
"""

from __future__ import annotations

import csv
import os
import re
import signal
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
from dotenv import load_dotenv
from loguru import logger

from bot.data.ohlc_provider import OHLCProvider
from bot.execution.entry_trigger import EntryTrigger
from bot.execution.mt5_connector import MT5Connector
from bot.execution.order_manager import (
    OrderManagerConfig,
    place_layered_orders,
    place_xautism_orders,
)
from bot.execution.position_tracker import OPEN_TRADE_STATUSES, PositionTracker
from bot.exits.sl_manager import SLManager, SLManagerConfig
from bot.exits.tp_manager import TPManager
from bot.execution.layer2_stop import (
    Layer2StopManager,
    XautismEntryConfig,
    cancel_layer2_at_broker,
)
from bot.exits.m5_close_exit import run_m5_close_exit
from bot.strategy.clear_bos import clear_bos_level, closed_beyond
from bot.exits.runner_trail import RunnerTrailManager
from bot.plan import DrawdownBreaker, PlanConfig
from bot.exits.trailing_stop_manager import TrailingStopManager
from bot.exits.zone_exit_manager import ZoneExitManager
from bot.signals.next_signal_writer import NextSignalWriter
from bot.profiles import live_risk, parse_trend_filter, risk_label, trend_gate
from bot.dashboard.bridge import (
    DashboardBridge,
    ZoneView,
    build_closed_trades,
    calendar_day,
    pick_closest_zones,
    positions_missing_open,
)
from bot.journal.journal import LOCAL_DIR as JOURNAL_LOCAL_DIR
from bot.journal.journal import TradeJournal
from bot.notify.push import TradeNotifier
from bot.filters.forex_factory import ForexFactoryCalendar
from bot.filters.news_filter import NewsFilter, NewsFilterConfig
from bot.logging.supabase_logger import (
    Setup,
    SupabaseLogger,
    Zone,
    ZoneInput,
)
from bot.risk.daily_halt import DailyHaltConfig, check_daily_halt
from bot.risk.exposure_check import check_exposure, count_active_setups
from bot.risk.position_sizing import (
    SizingConfig,
    SizingMode,
    calculate_lot_size,
)
from bot.strategy.pattern_detection import (
    Base as _Base,
    Impulse as _Impulse,
    Pattern as _Pattern,
    PatternType as _PT,
)
from bot.strategy.strong_point import (
    StrongPointConfig,
    ValidatedZone,
    compute_sl_price,
)
from bot.strategy.direction_gate import DirectionGateConfig, check_direction, tf_label, trend_summary
from bot.strategy.h1_trend import allowed as h1_trend_allows
from bot.strategy.h1_trend import h1_ema_summary, h1_ema_trend
from bot.strategy.levels import LevelsConfig, TradeLevels, compute_levels
from bot.strategy.stacked import StackedConfig, StackedPlan, stacked_plan
from bot.risk.xautism_risk import (
    DailyRiskTracker,
    RiskConfig,
    effective_risk,
    split_lots,
)
from bot.strategy.pipeline import (
    StrategyPipelineConfig,
    run_strategy_pipeline,
    vertex_config,
)
from bot.strategy.vertex import VertexPatternCache
from bot.strategy.tp_target import find_nearest_local_peak
from bot.strategy.zone_marking import Zone as _ZoneShape
from bot.strategy.fvg_human import scan as human_fvg_scan
from bot.strategy.fvg_v import FvgSetup, scan as fvg_scan
from bot.strategy.zone_refinement import RefinedZone as _RefinedZone
from bot.strategy.zone_visibility import count_bodies_through_zone
from bot.visualization.zone_snapshot import ZoneSnapshotWriter
from bot.strategy.zone_lifecycle import (
    SKIP_NEW_SETUP_STATUSES,
    ZoneRef,
    check_consumption,
    check_flip,
    check_violation,
    flipped_zone_body_broken_since_flip,
    log_transition,
    zone_bounds_overlap,
)


MAX_SANE_SPREAD: float = 10.0
"""A gold spread wider than this (points) is a broken tick, not a market."""
MAX_TICK_JUMP_PCT: float = 0.015
"""A tick more than 1.5 % (~60 points) from the last M5 close is broken..."""
TICK_JUMP_ACCEPT_SECONDS: float = 300.0
"""...unless it holds that far away for 5 minutes (a real gap)."""

TRADED_SETUP_STATUSES: frozenset[str] = frozenset(
    {"PENDING", "ACTIVE", "TP1_HIT", "CLOSED", "STOPPED_OUT"}
)
"""Setup statuses that mean the bot really placed orders on a zone
(SKIPPED setups never placed anything, so they don't count)."""


def _zone_dead_at(zone: Any) -> datetime | None:
    """When an existing zone stopped being fresh (first touch, break or
    flip), or ``None`` if it is still live (CONFIRMED / ACTIVE)."""
    times = [
        t for t in (
            getattr(zone, "consumed_at", None),
            getattr(zone, "violated_at", None),
            getattr(zone, "flipped_at", None),
        )
        if t is not None
    ]
    return min(times) if times else None


def _base_formed_after(candidate: Any, dead_at: datetime) -> bool:
    """True iff the candidate's base started after ``dead_at``.

    The base begins on the bar after ``impulse_before`` ends, so an
    ``impulse_before.end_time`` strictly after ``dead_at`` means the
    whole base formed once the old zone was used. A tie (same bar) is
    treated as the same structure. Missing pattern data -> ``False``
    (keep the conservative block).
    """
    try:
        base_ref = pd.Timestamp(candidate.source_pattern.impulse_before.end_time)
        dead = pd.Timestamp(dead_at)
        if base_ref.tzinfo is None:
            base_ref = base_ref.tz_localize("UTC")
        if dead.tzinfo is None:
            dead = dead.tz_localize("UTC")
        return bool(base_ref > dead)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Config + state
# --------------------------------------------------------------------------- #


def tp_with_live_spread(direction: str, tp: float, spread: float) -> float:
    """TP1 moved closer to the entry by ``spread`` (11 Dec 2026): down for a
    buy, up for a sell."""
    spread = max(float(spread), 0.0)
    return round(tp - spread, 2) if direction == "BUY" else round(tp + spread, 2)


class TradedZones(set):
    """The traded-zone list with a limit (26 Dec 2026, second touch):
    ``zone_id in traded`` is True once the zone has had ``limit`` setups.
    ``add`` counts one setup. With limit 1 it's a plain set."""

    def __init__(self, limit: int = 1, zone_ids: Any = ()) -> None:
        super().__init__()
        self.limit = max(1, int(limit))
        self.count: dict[Any, int] = {}
        for z in zone_ids:
            self.add(z)

    def add(self, zone_id: Any) -> None:
        self.count[zone_id] = self.count.get(zone_id, 0) + 1
        if self.count[zone_id] >= self.limit:
            super().add(zone_id)

    def use_up(self, zone_id: Any) -> None:
        """Done for good now, whatever the count (a fill that gapped through)."""
        self.count[zone_id] = self.limit
        super().add(zone_id)

    def discard(self, zone_id: Any) -> None:
        self.count.pop(zone_id, None)
        super().discard(zone_id)

    def __contains__(self, zone_id: object) -> bool:
        return self.count.get(zone_id, 0) >= self.limit


@dataclass(frozen=True)
class BotLoopConfig:
    """Cadence + assembly knobs for the orchestrator."""

    symbol: str = "XAUUSD"
    main_loop_sleep_ms: int = 1000
    """Per-iteration sleep. 1000 ms = ~1 Hz.

    M5 trading doesn't need sub-second responsiveness — bars only
    change every 5 minutes. The pre-2026-05 default of 100 ms hammered
    Supabase at ~18 queries/sec (entry_trigger + tp1_manager loops
    each call ``get_active_setups()``), tripping Supabase's HTTP/2
    max-requests-per-connection limit (~10K) every ~14 minutes and
    cycling the connection with a noisy traceback. 1 Hz is plenty for
    Layer 2/3 trigger detection on M5; the worst-case fill delay
    (~1 s) is negligible vs spread + slippage."""

    config_refresh_seconds: int = 30
    detect_closed_seconds: int = 30
    reconcile_seconds: int = 300
    heartbeat_seconds: int = 300
    dashboard_status_seconds: float = 10.0
    """How often the bot writes its status row for the phone dashboard."""
    dashboard_trades_seconds: float = 60.0
    """How often closed positions are copied for the dashboard calendar."""
    dashboard_backfill_days: int = 60
    """How far back the calendar is filled on startup."""
    journal_since: datetime | None = None
    """Trade photo journal (26 Nov 2026): a picture of every trade that
    opened from this time on, 30 min after it closes. None = off."""
    journal_label: str = ""
    """Bot name printed on the pictures (e.g. "CLAUDE FTMO")."""
    dashboard_settings: bool = True
    """Take risk / max losses / trend filter from the dashboard (bot_config).
    False = keep the profile's own settings whatever the dashboard says
    (the M5 slot running the Claude FTMO copy, 9 Dec 2026). The on/off
    switch and pause still work either way."""
    journal_seconds: float = 20.0
    push_title: str | None = None
    """Phone notifications (29 Nov 2026): when set, every fully closed
    trade sends "TP / SL: £x" + today's total to the phones that turned
    them on in the dashboard, with this title. None = off."""

    max_simultaneous_setups: int = 1
    """Nov 2026 (XAUTISM): one trade at a time (was 3)."""
    daily_loss_limit_pct: float = 10.0
    risk: RiskConfig = field(default_factory=RiskConfig)
    """Fixed £ risk per trade, daily loss limit, two losses and done,
    spread filter. See :mod:`bot.risk.xautism_risk`."""
    ohlc_count: int = 5000
    """Number of M5 bars to pull per pipeline run. 5000 ≈ 17 trading
    days (about 3.5 weeks). A zone stays tradeable for as long as it is
    fresh (untouched since its BOS, not closed through), however old,
    as long as it is inside this window. Nov 2026: 1000 → 5000; the old
    3.5-day window dropped still-fresh zones the user trades manually.
    19 Nov 2026: the M5 bot sets 100,000 (about 17 months) in
    :mod:`bot.profiles`; the M1 bot keeps 5000."""
    ohlc_fallback_count: int = 5000
    """If MT5 refuses the full ``ohlc_count`` fetch (for example MT5's
    "Max bars in chart" is set lower), the bot falls back to this many
    bars and logs a warning, so it keeps trading on the old window
    instead of stopping."""

    direction_gate: DirectionGateConfig = field(default_factory=DirectionGateConfig)
    """M15 direction + fresh-H1-zone exception. See
    :mod:`bot.strategy.direction_gate`."""

    levels: LevelsConfig = field(default_factory=LevelsConfig)
    """Entry / SL / TP1 rules. See :mod:`bot.strategy.levels`."""

    xautism_entries: XautismEntryConfig = field(default_factory=XautismEntryConfig)
    """0.01 first touch + layer 2 broker stop at the zone edge, SL and TP
    held at the broker, M5 close exit. See :mod:`bot.execution.layer2_stop`."""

    stacked: StackedConfig = field(default_factory=StackedConfig)
    """Two-zone layering: 0.01 at the first zone, main size as a limit at
    a fresh zone just past it (M5 or M1, within 10 points), one SL 30 %
    past the outer zone. See :mod:`bot.strategy.stacked`."""

    # Legacy trade management (Nov 2026: switched off for XAUTISM, code
    # kept). Turn these back on together with
    # ``xautism_entries.enabled=False`` to run the old 3-layer model.
    enable_bot_managed_tp: bool = False
    """Per-layer bot-fired TPs with SL cascade to break even (PR #41)."""
    enable_zone_exit_be: bool = False
    """Zone-exit close + break even on body close out of zone (PR #47)."""
    enable_trailing_stop: bool = False
    """30 % activation trailing stop."""
    enable_zone_death_cancel: bool = False
    """Cancel WAITING layers once a candle body enters the zone (PR #48).
    Off for XAUTISM: price going into the zone is how layer 2 gets set
    up; the M5 close exit handles a zone that's been closed through."""

    enable_flip_trading: bool = False
    """Trade FLIPPED zones (SnD Flip, PR #38). Off by default: not part of
    the XAUTISM method for now. The lifecycle still records flips, and
    the code is kept so it can be switched back on later."""

    # Nov 2026: old-bot checks the XAUTISM backtest never had. Off so the
    # live bot trades exactly what the backtest traded. Code kept.
    enable_old_zone_dedup: bool = False
    """Old Supabase overlap dedup (PRs #56 / #59): blocked any zone that
    overlapped another saved zone. On startup it blocked nearly every
    fresh vertex zone. Replaced by the backtest's rule: never trade the
    same zone twice (``Bot._traded_zone_ids``)."""
    enable_news_filter: bool = True
    """Red folder USD news (Forex Factory): no new trades from 15 min
    before to 15 min after. Not in the backtest (no historical news)."""
    enable_news_close: bool = True
    """Close every open trade (and cancel a pending layer 2) when a
    news blackout starts, i.e. 15 min before the release."""
    friday_no_new_after: str | None = None
    """FTMO Standard (27 Nov 2026): no new trades on Friday from this UK
    time ("20:00"). None = off."""
    friday_close_at: str | None = None
    """...and close every open trade / cancel pending orders at this UK
    time ("21:45"), so nothing is held over the weekend. None = off."""
    no_new_trades_uk: tuple[tuple[str, str], ...] = ()
    """UK time windows with no new trades, e.g. (("13:00", "15:00"),),
    start included, end not. Open trades and their pending layers keep
    running; zones keep updating. Empty = off."""
    news_source: Literal["forexfactory", "supabase"] = "forexfactory"
    """Where news comes from: the bot downloads Forex Factory's weekly
    calendar itself, or the old Supabase ``news_events`` table."""
    enable_balance_pct_halt: bool = False
    """Old % of balance daily halt. XAUTISM uses the -£300 / 2 losses
    rule in ``risk`` instead."""
    plan: PlanConfig | None = None
    """Claude's plan (19 Nov 2026, M1 bot): also trade M5 zones, runner
    doesn't block, -£200 room-checked dead stop, drawdown breaker. See
    :mod:`bot.plan`. None = the bot as before."""
    h1_trend_ema_period: int | None = None
    """M5 W / M zones only trade with the H1 trend: last closed H1 close vs
    this EMA of H1 closes (:mod:`bot.strategy.h1_trend`). None = off. M5
    bot: 50 (24 Nov 2026)."""
    min_reward_frac: float | None = None
    """M5 W / M zones: skip the zone if the TP is closer to the entry than
    this share of the SL distance (0.3 = TP at least 30% of the risk
    away). None = off. M5 bot and Claude FTMO's M5 zones: 0.3 (24 Nov 2026)."""
    min_reward_frac_m1: float | None = None
    """The same for M1 W / M zones. None = off. Claude FTMO: 0.3 since
    8 Dec 2026 (was off until there was live data)."""
    min_sl_points: float | None = None
    """Minimum stop (14 Dec 2026, Tommy): skip a zone whose SL is closer to
    the entry than this many points. On a small stop the spread and stop
    slippage are a big share of the risk. 12-month backtest (£50): 2,222
    trades +£1,818, worst drawdown -£1,257, every quarter up, vs 3,398
    trades +£1,708, -£2,211. None = off. Claude FTMO (and its demo copy): 4."""
    m5_clear_bos_frac: float | None = None
    """Clear BOS for M5 W / M zones (15 Dec 2026, Tommy): the zone only
    trades once an M5 candle has closed beyond the wick of the bigger recent
    swing (first pullback of at least this many zone heights before the TP
    point). TP unchanged. 12-month replay (£50, FTMO prices): +£1,925 on
    1,015 trades, worst drawdown -£1,708, vs +£1,735 on 1,066, -£1,728.
    None = off. Claude FTMO (and its demo copy): 1.0."""
    m1_min_leg_out: float | None = None
    # 18 Dec 2026 (Tommy): M1 zones paused on Claude FTMO, M5 zones only.
    # PLAN_M1=on in the .env brings them back.
    m1_zones_paused: bool = False
    """M1 W / M zones only trade when the leg out of the base (the move that
    made the zone) is at least this many zone heights (18 Dec 2026, Tommy:
    "good moves out of the RBD / DBR"). None = off."""
    m5_second_touch_sl_pct: float | None = None
    """A zone's second trade on M5 (the second touch) gets its SL this share
    of the zone past the far edge instead of ``m5_sl_zone_pct`` (29 Dec
    2026, Tommy: second touches dig deeper). Same £ risk, so smaller lots;
    the TP doesn't move. 12-month replay, Claude FTMO, £100: 60% +£4,342 vs
    40% +£4,120, same worst drawdown (80% +£4,207). None = off."""
    m5_sl_zone_pct: float | None = None
    """M5 W / M zones' SL at least this share of the zone past the far edge
    (20 Dec 2026, Tommy: 0.40) instead of 30%. A swing push that already
    puts the stop further out is kept. The TP stays where the normal (30%)
    stop puts it (``m5_tp_r`` x the normal stop distance), and the minimum
    stop / reward checks use the normal stop too, so the same zones trade
    at the same TP; only the stop (and so the lot size) changes. None = off."""
    m5_steep_watch: int | None = None
    """Watch only, trades are NOT changed (22 Dec 2026, Tommy: "log trades
    where this happens but let's not change anything"). When price reaches an
    M5 W / M zone after this many or more of the last 12 closed M5 candles
    moved toward it (a steep approach), the zone is written to
    ``logs/steep_watch.csv`` so its result can be checked later. 4-year
    replay: those won 15% of the time vs 44%; last 12 months, skipping them
    would have made +£147 on 70 trades. None = off."""
    m1_sl_zone_pct: float | None = None
    """M1 W / M zones' SL this share of the zone past the far edge (17 Dec
    2026, Tommy: 1.0 = a whole zone height) instead of ``levels.sl_zone_pct``
    (30%, pushed past a nearby swing). Exactly that far, no swing push. The
    minimum stop and minimum reward checks still use the normal SL, so the
    same zones trade; only the stop (and so the lot size) changes.
    None = off."""
    zone_trade_limit: int = 1
    """Setups a zone can have before it's done (26 Dec 2026, Tommy, second
    touch). 1 = a zone is traded once, ever. 2 = a zone whose first trade
    hit its TP gets one more trade on its next return (with
    ``fendi_tp_cycles=2`` on the zones' pipeline, which keeps it fresh after
    one touch -> TP trip; a loss reaches its SL level and kills it).
    12-month replay, Claude FTMO, M5, £100: 109 trades +£3,165, worst
    drawdown -£481, 3 losing months vs 84 trades +£2,704, -£372, 3. The 26
    second-touch trades: 31% win, +£385. Claude FTMO: 2."""
    m5_busy_tp_r: float | None = None
    """1 Jan 2027 (Tommy): an M5 trade taken in a busy market gets its TP1
    at this R instead of ``m5_tp_r``. Busy = the last 2 hours' range (24
    closed M5 candles, high to low) is in the top quarter of every 2-hour
    range over the past 20 days. Same SL, same lots, M15 untouched.
    12-month replay, Claude FTMO, £100: +£7,048 vs +£6,390, worst drawdown
    -£685 both, worst day -£223 both, 3 losing months vs 4 (37 M5 trades
    got the 3R TP). On M5 and M15 both it lost (+£6,262: M15 snaps back
    before 3R). None = off."""
    m5_tp_r: float | None = None
    """M5 W / M zones' TP1 at this many times the SL distance from the entry
    (17 Dec 2026, Tommy), instead of the BOS level. The minimum reward
    check still uses the BOS TP, so the same zones trade; the 25% runner
    is unchanged. 12-month replay, M5 6 pt zones only, £100 a trade, FTMO
    prices: 2R +£2,594 (57 trades, 45.6% win, worst drawdown -£461, passes
    the FTMO 10k by 25 Feb 2026) vs the BOS TP +£768 (68.4%, -£259, never
    reaches +£1,000). None = off (TP at the BOS). Claude FTMO (and its
    demo copy): 2.0."""
    tp_live_spread: bool = False
    """Live-spread TP (11 Dec 2026, Tommy): move TP1 closer to the entry by
    the spread at the moment the trade is placed, on buys and sells, on top
    of the usual 0.3 buffer before the BOS. A sell's TP closes on the ask
    (one spread above the chart), so on FTMO's ~0.5 spread a sell needed
    price to go past the BOS to fill; 11 Dec 04:38 sell missed TP on FTMO
    while the same trade hit on the demo. Claude FTMO (and its demo copy):
    on."""
    ohlc_timeframe: Literal["M1", "M5"] = "M5"
    """Entry timeframe: zones, the close exit and the layer logic all run
    on these bars. ``M5`` for the M5 bot, ``M1`` for the M1 bot
    (:mod:`bot.profiles`)."""
    bot_name: str = "M5"
    """Shown in the startup log so you can tell the two bots apart."""
    error_backoff_seconds: float = 5.0


@dataclass
class BotState:
    """Mutable per-run state."""

    starting_balance: float | None = None
    last_config_refresh: datetime | None = None
    last_detect_closed: datetime | None = None
    last_reconcile: datetime | None = None
    last_heartbeat: datetime | None = None
    last_dashboard_status: datetime | None = None
    last_dashboard_trades: datetime | None = None
    last_m5_bar_time: pd.Timestamp | None = None
    kill_switch: bool = False
    pause_until: datetime | None = None
    fired_layer_count: int = 0
    tp1_count: int = 0
    last_exit_bar_time: pd.Timestamp | None = None
    placed_setup_count: int = 0
    iteration_count: int = 0


# --------------------------------------------------------------------------- #
# Bot
# --------------------------------------------------------------------------- #


class Bot:
    """The orchestrator. Owns every manager and the runtime state."""

    def __init__(
        self,
        mt5: MT5Connector,
        supabase: SupabaseLogger,
        config: BotLoopConfig | None = None,
        *,
        order_manager_config: OrderManagerConfig | None = None,
        sl_manager_config: SLManagerConfig | None = None,
        news_filter_config: NewsFilterConfig | None = None,
        strategy_pipeline_config: StrategyPipelineConfig | None = None,
        sizing_config: SizingConfig | None = None,
        daily_halt_config: DailyHaltConfig | None = None,
    ) -> None:
        self.mt5 = mt5
        self.supabase = supabase
        self.config = config or BotLoopConfig()

        # Per-manager configs — startup-time snapshot from bot_config.
        self.order_manager_config = order_manager_config or OrderManagerConfig()
        self.sl_manager_config = sl_manager_config or SLManagerConfig()
        self.news_filter_config = news_filter_config or NewsFilterConfig(
            blackout_before_minutes=15, blackout_after_minutes=15,
            impact_threshold="HIGH", currencies=("USD",),
        )
        self.strategy_pipeline_config = (
            strategy_pipeline_config or StrategyPipelineConfig()
        )
        self.sizing_config = sizing_config or SizingConfig()
        self.daily_halt_config = daily_halt_config or DailyHaltConfig()

        # Managers.
        self.position_tracker = PositionTracker(mt5, supabase)
        self.ohlc_provider = OHLCProvider(mt5)
        self.tp_manager = TPManager(mt5, supabase, self.position_tracker)
        self.zone_exit_manager = ZoneExitManager(
            mt5, supabase, self.position_tracker,
        )
        self.trailing_stop_manager = TrailingStopManager(
            mt5, supabase, self.position_tracker,
        )
        # PR #51: dashboard signal writer. Updates the ``signals`` table
        # on every M5 close so the Vercel-hosted dashboard can show
        # the closest BUY + SELL zones the bot is currently watching.
        # Failures here NEVER affect trading — the writer is wrapped
        # again at the call site.
        self.next_signal_writer = NextSignalWriter(supabase)
        # PR #49: zone visualization on the MT5 chart via a CSV
        # sidecar file the MQL5 EA reads. No-op if MT5_FILES_DIR is
        # unset (e.g. dev machines without MT5).
        self.zone_snapshot_writer = ZoneSnapshotWriter(
            os.environ.get("MT5_FILES_DIR"),
        )
        self.sl_manager = SLManager(
            mt5, supabase, config=self.sl_manager_config,
        )
        self.entry_trigger = EntryTrigger(
            mt5, supabase, self.position_tracker,
        )
        self.layer2_stop_manager = Layer2StopManager(
            mt5, supabase, self.position_tracker,
            self.config.xautism_entries, symbol=self.config.symbol,
        )
        self.runner_trail = RunnerTrailManager(
            mt5, self.position_tracker,
            self.config.xautism_entries, symbol=self.config.symbol,
        )
        self.daily_risk = DailyRiskTracker(mt5, symbol=self.config.symbol)
        # Claude's plan (M1 bot): M5 zones alongside M1, per-timeframe runner.
        self._zone_tf: dict[UUID, str] = {}
        self._setup_tf: dict[str, str] = {}
        self._plan_m5_df: pd.DataFrame | None = None
        self._plan_m5_pending: list[tuple[ValidatedZone, UUID]] = []
        self._plan_m5_cache: VertexPatternCache | None = None
        # 26 Dec 2026: M15 zones (``plan.m15_zones``), same as the M5 ones.
        self._plan_m15_df: pd.DataFrame | None = None
        self._plan_m15_pending: list[tuple[ValidatedZone, UUID]] = []
        self._plan_m15_cache: VertexPatternCache | None = None
        # FVG setups (human FVG, or the FVG spam bot): the levels of the FVG zones found on
        # the last scan, per timeframe, by zone key.
        self._fvg_levels: dict[str, dict[tuple, TradeLevels]] = {"M1": {}, "M5": {}}
        self._plan_breaker: DrawdownBreaker | None = None
        if self.config.plan is not None:
            self._plan_breaker = DrawdownBreaker(
                self.config.plan.state_file, self.config.plan.drawdown_steps,
            )
            self.runner_trail.trail_for = self._trail_for_setup
        # Phone dashboard (Nov 2026): status / calendar / live settings.
        self.dashboard = DashboardBridge(supabase, self.config.bot_name)
        self.notifier: TradeNotifier | None = None
        if self.config.push_title and supabase is not None:
            self.notifier = TradeNotifier(
                supabase, title=self.config.push_title, started=datetime.now(timezone.utc),
                key_path=Path(__file__).resolve().parents[1] / "keys"
                / f"push_vapid_{self.config.bot_name}.pem",
            )
            self.notifier.publish_key()
        self.journal: TradeJournal | None = None
        if self.config.journal_since is not None and supabase is not None:
            self.journal = TradeJournal(
                supabase, bot=self.config.bot_name,
                bot_label=self.config.journal_label or f"{self.config.bot_name} BOT",
                symbol=self.config.symbol, since=self.config.journal_since,
                default_tf=self.config.ohlc_timeframe,
                ema_period=self.config.h1_trend_ema_period or 50,
                local_dir=JOURNAL_LOCAL_DIR,
            )
        self._base_risk = self.config.risk
        self._live_risk_raw: tuple[Any, Any] = (None, None)
        self._trend_filter = "on" if self.config.direction_gate.enabled else "off"
        self._trend_filter_raw: Any = None
        self._deferred_seen: dict[tuple[str, float, float], float] = {}
        # Last "deferred" reason logged per zone, so a zone waiting for
        # price is logged once (plus a reminder every 10 min), not every
        # second. The every-second lines were 99.9% of the log and pushed
        # anything older than about a day out of the rotation.
        self._defer_logged: dict[tuple[str, float, float], tuple[str, float]] = {}
        self._started_at = datetime.now(timezone.utc)
        self._version = _git_version()
        if self.config.news_source == "forexfactory":
            self.news_source = ForexFactoryCalendar()
            self.news_filter = NewsFilter(
                self.news_source, config=self.news_filter_config,  # type: ignore[arg-type]
                warn_when_empty=False,
            )
        else:
            self.news_source = None
            self.news_filter = NewsFilter(
                supabase, config=self.news_filter_config,
            )
        self._news_closed: set[UUID] = set()
        self._weekend_closed: set[UUID] = set()
        self._weekend_logged: int = 0

        self.state = BotState()
        self._stopped = False

        # Idempotency cache for log_zone. Key is
        # ``ZoneKey = (direction, top_2dp, bottom_2dp, formed_at_iso)``.
        # Value is the persisted zone row's UUID, so callers can FK to
        # it without re-querying. Populated on first detection and
        # rehydrated from DB on Bot.initialize() so a restart doesn't
        # cause duplicate rows. 2-decimal-place rounding matches the
        # ``NUMERIC(10,2)`` precision of ``zones.top`` / ``zones.bottom``
        # — avoids cache misses from float jitter.
        self._persisted_zone_keys: dict[
            tuple[str, float, float, str], UUID
        ] = {}

        # PR #44: pending zones awaiting their first price retest.
        # Populated on M5 close by ``_detect_new_zones``; iterated on
        # every tick by ``_try_place_pending``. Entries pop on
        # successful placement; otherwise survive until the next M5
        # close refreshes the list (whatever the new pipeline output
        # plus current FLIPPED rows produce).
        # Stacked layering: fresh zones that can act as the OUTER zone,
        # refreshed on every M5 close. M1 zones only live here.
        self._stack_candidates: list[tuple[str, ValidatedZone]] = []
        # Outer zones already used by a placed stacked setup — never
        # opened as their own setup.
        self._stacked_outer_keys: set[tuple[str, float, float]] = set()

        self._pending_pipeline_zones: list[tuple[ValidatedZone, UUID]] = []
        self._pending_flipped_zones:  list[tuple[ValidatedZone, UUID]] = []

        # Zones the bot has placed a setup on. Same rule as the
        # backtest's ``traded_keys``: a zone is traded once, ever
        # (``zone_trade_limit`` times with the second touch, 26 Dec 2026).
        # Hydrated from Supabase on startup.
        self._traded_zone_ids: set[UUID] = TradedZones(self.config.zone_trade_limit)
        self._low_reward_zone_ids: set[UUID] = set()
        """Zones skipped for a TP too close to the entry: their TP, entry
        and SL don't change, so they are never tried again (as backtested)."""
        self._small_stop_zone_ids: set[UUID] = set()
        """Zones skipped for a stop under ``min_sl_points``: their entry and
        SL don't change, so they are never tried again (as backtested)."""
        self._clear_bos: dict[UUID, tuple[float | None, pd.Timestamp | None]] = {}
        """M5 zones waiting for a clear BOS: (level, last candle checked).
        A level of None means the rule doesn't apply to that zone."""
        self._clear_bos_ok: set[UUID] = set()
        self._h1_skip_logged: dict[UUID, str] = {}
        self._steep_logged: set[UUID] = set()
        self._spread_skip_logged: dict[UUID, str] = {}
        self._last_bad_tick_log: datetime | None = None
        self._jump_since: datetime | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def initialize(self) -> None:
        """Connect to MT5, capture starting balance, reconcile."""
        # ~3.5 days of M5 history at the default. Logged so the
        # operator can confirm at restart without grepping config.
        bar_minutes = 1 if self.config.ohlc_timeframe == "M1" else 5
        logger.info(
            f"=== {self.config.bot_name} bot === "
            f"OHLC fetch window: {self.config.ohlc_count} "
            f"{self.config.ohlc_timeframe} bars per pipeline run "
            f"(~{self.config.ohlc_count * bar_minutes / 60 / 24:.1f} days history)"
        )
        rc, xc = self.config.risk, self.config.xautism_entries
        risk_txt = (
            f"{rc.risk_pct * 100:.0f}% of balance per trade"
            if rc.risk_pct is not None else f"£{rc.risk_per_trade:.0f} per trade"
        )
        if self.config.plan is not None and self.config.plan.m5_risk_mult != 1.0:
            risk_txt += f" (M5 trades x{self.config.plan.m5_risk_mult:g})"
        logger.info(
            f"{self.config.bot_name} bot settings: {risk_txt}, max "
            f"{rc.max_losses_per_day} losses a day, runner "
            + (f"{(1 - xc.runner_keep_frac) * 100:.0f}% at TP1 / "
               f"{xc.runner_keep_frac * 100:.0f}% trails {xc.runner_trail_points:g} pts"
               if xc.runner_enabled else "off")
            + f", candle close exit {'on' if xc.m5_close_exit else 'off (30% SL only)'}"
            + (f", max {rc.max_trades_per_day} trades a day" if rc.max_trades_per_day else "")
            + (f", M5 zones with the H1 trend ({self.config.h1_trend_ema_period} EMA)"
               if self.config.h1_trend_ema_period else "")
            + (f", M5 zones' TP at least {self.config.min_reward_frac:g} x the SL distance"
               if self.config.min_reward_frac else "")
            + (f", M1 zones' TP at least {self.config.min_reward_frac_m1:g} x the SL distance"
               if self.config.min_reward_frac_m1 else "")
            + (f", M5 zones' TP at {self.config.m5_tp_r:g}R" if self.config.m5_tp_r else "")
            + (f" ({self.config.m5_busy_tp_r:g}R in a busy market)" if self.config.m5_busy_tp_r else "")
            + (f", M1 zones' SL {self.config.m1_sl_zone_pct:.0%} of the zone past it"
               if self.config.m1_sl_zone_pct is not None else "")
            + (", TP moved closer by the live spread" if self.config.tp_live_spread else "")
            + (f", SL at least {self.config.min_sl_points:g} pts" if self.config.min_sl_points else "")
            + (f", M5 zones need a clear BOS ({self.config.m5_clear_bos_frac:g} zone heights)"
               if self.config.m5_clear_bos_frac else "")
        )
        if self.config.plan is not None:
            pc = self.config.plan
            logger.info(
                f"Claude's plan ON: M1 zones "
                f"{'PAUSED (M5 only)' if self.config.m1_zones_paused else f'({self.config.ohlc_count} M1 bars)'} + M5 zones "
                f"({pc.m5_ohlc_count} M5 bars); M5 runner "
                f"{(1 - pc.m5_entries.runner_keep_frac) * 100:.0f}/{pc.m5_entries.runner_keep_frac * 100:.0f} "
                f"{pc.m5_entries.runner_trail_points:g} pt trail; one trade at a time"
                f"{', a risk-free runner does not block' if pc.runner_frees_slot else ''}; "
                f"-£{pc.daily_stop:.0f} dead stop with room check; "
                + (f"profit lock: after +£{pc.profit_lock_after:.0f}, stop at "
                   f"{pc.profit_lock_keep * 100:.0f}% of the day's best; "
                   if pc.profit_lock_after is not None else "")
                + "drawdown breaker "
                + ", ".join(f"x{m:g} at -£{b:.0f}" for b, m in sorted(pc.drawdown_steps))
            )
        self.mt5.connect()
        try:
            self.state.starting_balance = self.mt5.get_balance()
            logger.info(
                f"bot startup: balance=${self.state.starting_balance:.2f}"
            )
        except Exception:
            logger.exception(
                "bot startup: get_balance failed; daily halt will be inactive "
                "until first successful balance read"
            )
        try:
            recon = self.position_tracker.reconcile_with_mt5()
            logger.info(
                f"bot startup reconcile: matched={recon.matched_count} "
                f"ghost={len(recon.ghost_tickets)} "
                f"lost={len(recon.lost_trade_ids)}"
            )
        except Exception:
            logger.exception("bot startup: reconcile failed; continuing")

        # Rehydrate the persisted-zone idempotency cache from DB so a
        # restart doesn't insert duplicate rows for zones that already
        # exist. Includes terminal states (FLIPPED) — they still have
        # a row, so a re-detection of the same physical zone (very
        # unlikely but possible) wouldn't re-insert.
        try:
            self._hydrate_persisted_zone_cache()
        except Exception:
            logger.exception(
                "bot startup: zone-cache hydration failed; will run with "
                "an empty cache (may re-insert duplicates until lifecycle "
                "scanner reconciles)"
            )

        try:
            self._close_stale_setups()
        except Exception:
            logger.exception("bot startup: stale setup check failed; continuing")

        try:
            self._hydrate_traded_zone_ids()
        except Exception:
            logger.exception(
                "bot startup: traded-zone hydration failed; zones traded "
                "before this restart could be traded again"
            )

        if self.config.enable_news_filter and self.news_source is not None:
            try:
                self.news_source.refresh(force=True)
                nxt = [
                    e for e in self.news_source.events
                    if e.currency == "USD" and e.impact_level == "HIGH"
                    and e.event_time >= datetime.now(timezone.utc)
                ]
                if nxt:
                    e = nxt[0]
                    logger.info(
                        f"news: next USD red folder: {e.title} at "
                        f"{e.event_time:%a %d %b %H:%M} UTC"
                    )
            except Exception:
                logger.exception("bot startup: news calendar load failed")

        now = datetime.now(timezone.utc)
        self.state.last_reconcile = now
        self._refresh_runtime_config(now)
        self._sync_closed_trades(now, days=self.config.dashboard_backfill_days)

    def _hydrate_persisted_zone_cache(self) -> None:
        """Load every existing zone row → key cache.

        One query, all statuses. Allows the bot to crash + restart
        without re-inserting zones it already persisted.
        """
        existing = self.supabase.get_zones_by_status(
            ["CONFIRMED", "ACTIVE", "CONSUMED", "VIOLATED", "FLIPPED"],
        )
        for z in existing:
            key = _zone_key_from_row(z.direction, z.top, z.bottom, z.formed_at)
            self._persisted_zone_keys[key] = z.id
        logger.info(
            f"bot startup: hydrated zone cache from DB "
            f"({len(self._persisted_zone_keys)} existing zones)"
        )

    def _bad_tick_reason(
        self, bid: float, ask: float, now: datetime | None = None,
    ) -> str | None:
        """Why a tick can't be trusted, or None if it looks fine.

        A price far from the last M5 close is ignored until it has held
        for ``TICK_JUMP_ACCEPT_SECONDS`` (a real gap, e.g. after the
        weekend, keeps the price there; a broken tick doesn't)."""
        if not (bid > 0 and ask > 0):
            return "zero / negative price"
        if ask < bid:
            return "ask below bid"
        if ask - bid > MAX_SANE_SPREAD:
            return f"spread {ask - bid:.2f} > {MAX_SANE_SPREAD}"
        df = getattr(self, "_latest_ohlc", None)
        if df is not None and len(df):
            last = float(df["close"].iloc[-1])
            if last > 0 and abs(bid - last) / last > MAX_TICK_JUMP_PCT:
                now = now or datetime.now(timezone.utc)
                if self._jump_since is None:
                    self._jump_since = now
                if _elapsed(self._jump_since, now) < TICK_JUMP_ACCEPT_SECONDS:
                    return (
                        f"{abs(bid - last):.2f} away from the last M5 close "
                        f"{last:.2f}"
                    )
                return None  # held long enough: a real gap
        self._jump_since = None
        return None

    def _hydrate_traded_zone_ids(self) -> None:
        """Every zone that already had a setup placed on it."""
        setups = self.supabase.get_setups_by_status(list(TRADED_SETUP_STATUSES))
        self._traded_zone_ids = TradedZones(
            self.config.zone_trade_limit, [s.zone_id for s in setups or []],
        )
        logger.info(
            f"bot startup: {len(self._traded_zone_ids)} zones already traded"
        )

    def _close_stale_setups(self) -> None:
        """Open setups with nothing live at the broker are leftovers
        (e.g. from an old account). They'd count against the one-trade
        limit forever, so mark them SKIPPED.

        Live = a trade row that's FILLED / PARTIALLY_CLOSED, or one whose
        ticket is a pending order on MT5 right now.
        """
        try:
            pending_tickets = {
                int(o["ticket"]) for o in (self.mt5.get_pending_orders() or [])
            }
        except Exception:
            logger.exception(
                "stale setups: get_pending_orders failed; skipping the check"
            )
            return
        for setup in self.supabase.get_setups_by_status(
            ["PENDING", "ACTIVE", "TP1_HIT"],
        ):
            trades = self.supabase.get_trades_for_setup(setup.id)
            live = any(
                t.status in ("FILLED", "PARTIALLY_CLOSED")
                or (t.mt5_ticket is not None and int(t.mt5_ticket) in pending_tickets)
                for t in trades
            )
            if live:
                continue
            new_status = "SKIPPED" if setup.status == "PENDING" else "CLOSED"
            try:
                self.position_tracker.update_setup_status(
                    setup.id, new_status,  # type: ignore[arg-type]
                    skip_reason="STALE_ON_STARTUP",
                )
                logger.warning(
                    f"stale setup {setup.id} ({setup.status} {setup.direction} "
                    f"created {setup.created_at}) has nothing live at the "
                    f"broker; marked {new_status}"
                )
            except Exception:
                logger.exception(f"stale setups: failed to close {setup.id}")

    def shutdown(self) -> None:
        """Best-effort disconnect. Idempotent. Never raises."""
        try:
            self.mt5.disconnect()
        except Exception:
            logger.exception("shutdown: MT5 disconnect failed (non-fatal)")

    def stop(self) -> None:
        """Flag the loop to exit at the next iteration boundary."""
        logger.info("stop signal received")
        self._stopped = True

    # ------------------------------------------------------------------ #
    # Loop
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        """Drive the main loop until ``stop()`` is called.

        ``initialize()`` is inside the try/finally so the MT5 disconnect
        in ``shutdown()`` always runs, even if startup itself failed
        partway (e.g. balance read OK but reconcile blew up).
        """
        sleep_sec = self.config.main_loop_sleep_ms / 1000.0
        try:
            self.initialize()
            while not self._stopped:
                now = datetime.now(timezone.utc)
                try:
                    self.run_iteration(now)
                except Exception:
                    logger.exception(
                        f"main loop iteration failed; "
                        f"backoff {self.config.error_backoff_seconds}s"
                    )
                    time.sleep(self.config.error_backoff_seconds)
                    continue
                time.sleep(sleep_sec)
        finally:
            self.shutdown()

    def run_iteration(self, now: datetime) -> None:
        """Single loop iteration. Testable independently of timing."""
        self.state.iteration_count += 1

        # 1. Live config refresh (kill switch + pause-until).
        if self._should_refresh_config(now):
            self._refresh_runtime_config(now)

        # 2. Current price.
        try:
            tick = self.mt5.get_current_price(self.config.symbol)
            bid = float(tick["bid"])
            ask = float(tick["ask"])
        except Exception:
            logger.exception("main loop: get_current_price failed")
            return

        # 2a. Ignore broken ticks (5 Nov 2026: at the 23:00 reopen MT5
        # gave a price that put the bot "inside" buy zones 100+ points
        # below the market; every order was rejected). Nothing that
        # reacts to price runs on a tick like that.
        bad = self._bad_tick_reason(bid, ask, now)
        if bad is not None:
            if (
                self._last_bad_tick_log is None
                or _elapsed(self._last_bad_tick_log, now) >= 60.0
            ):
                logger.warning(f"ignoring bad tick bid={bid} ask={ask}: {bad}")
                self._last_bad_tick_log = now
            return

        # 3. Per-tick: entry triggers + per-layer TP checks.
        try:
            fired = self.entry_trigger.check_live(bid, ask)
            self.state.fired_layer_count += len(fired)
        except Exception:
            logger.exception("main loop: entry_trigger.check_live failed")

        # 3a. XAUTISM layer 2: place / track / cancel the broker stop.
        if self.config.xautism_entries.enabled:
            try:
                for ev in self.layer2_stop_manager.check_live(
                    bid, ask, self.config.xautism_entries,
                ) or []:
                    if ev.action == "PLACED":
                        self.daily_risk.register(ev.ticket, ev.setup_id)
            except Exception:
                logger.exception("main loop: layer2_stop.check_live failed")

        # 3a-ii. 75/25 runner: at TP1 close 75%, trail the rest
        # (bot.exits.runner_trail). Runs even while paused / news-blocked.
        if (
            self.config.xautism_entries.enabled
            and self.config.xautism_entries.runner_enabled
        ):
            try:
                self.runner_trail.check_live(bid, ask, self.config.xautism_entries)
            except Exception:
                logger.exception("main loop: runner_trail.check_live failed")

        # 3b. M5 close exit (runs even while news / halt block new setups).
        if (
            self.config.xautism_entries.enabled
            and self.config.xautism_entries.m5_close_exit
        ):
            try:
                self._run_m5_close_exit_pass()
            except Exception:
                logger.exception("main loop: m5 close exit pass raised")

        for setup in self._safe_get_active_setups():
            if not self.config.enable_bot_managed_tp:
                # XAUTISM: TP sits at the broker on every layer.
                break
            if setup.status != "ACTIVE":
                # PENDING: Layer 1 not yet filled. TP1_HIT: legacy state
                # from the pre-PR-41 cascade — no new transitions to it,
                # but old rows still need skipping.
                continue
            try:
                closures = self.tp_manager.check(setup, bid, ask)
            except Exception:
                logger.exception(
                    f"main loop: tp_manager.check failed for setup {setup.id}"
                )
                continue
            for close in closures:
                self.state.tp1_count += 1
                logger.info(
                    f"TP{close.layer_number} fired: setup={close.setup_id} "
                    f"close_price={close.close_price} "
                    f"cascaded_sl={close.cascaded_sl}"
                )
                if close.needs_next_tp_recompute:
                    self._maybe_recompute_next_tp(setup, close.layer_number)

        # 4. Detect externally-closed positions (cadenced).
        if self._should_detect_closed(now):
            for setup in self._safe_get_active_setups():
                try:
                    self.position_tracker.detect_closed_positions(setup)
                except Exception:
                    logger.exception(
                        f"main loop: detect_closed_positions failed for "
                        f"{setup.id}"
                    )
            self.state.last_detect_closed = now

        # 5. New-setup detection (gated by halt + news + kill + M5 close).
        # News first: it also closes open trades, paused or not.
        news_check = None
        if self.config.enable_news_filter:
            try:
                news_check = self.news_filter.check(now)
            except Exception:
                logger.exception("main loop: news check raised")
            if news_check is not None and news_check.is_blocked:
                if self.config.enable_news_close:
                    self._run_news_close(news_check.block_reason or "news")
            else:
                self._news_closed.clear()

        # Friday flat (FTMO Standard): no new trades late Friday, then
        # close everything before the weekend break.
        weekend = self._friday_phase(now)
        if weekend >= 2:
            self._run_news_close("weekend: flat before Friday close",
                                 close_reason="MANUAL_CLOSE", tag="WEEKEND_CLOSE",
                                 done=self._weekend_closed)
        elif weekend == 0:
            self._weekend_closed.clear()
        if weekend != self._weekend_logged:
            if weekend == 1:
                logger.info(f"weekend: no new trades from Friday {self.config.friday_no_new_after} UK")
            elif weekend == 2:
                logger.info(f"weekend: closing everything at Friday {self.config.friday_close_at} UK")
            self._weekend_logged = weekend

        placement_blocked = weekend >= 1
        quiet = self._quiet_window(now)
        if quiet != getattr(self, "_quiet_logged", None):
            if quiet:
                logger.info(f"pause: no new trades {quiet[0]}-{quiet[1]} UK (open trades keep running)")
            elif getattr(self, "_quiet_logged", None):
                logger.info("pause: over, new trades allowed again")
            self._quiet_logged = quiet
        placement_blocked = placement_blocked or quiet is not None
        paused = self._is_paused(now)
        if True:  # zones keep updating while switched off; only placement stops
            daily_halt_result = (
                self._check_daily_halt(now)
                if self.config.enable_balance_pct_halt else _NotHalted()
            )
            placement_blocked = placement_blocked or daily_halt_result.is_halted or bool(
                news_check is not None and news_check.is_blocked
            )
            if paused:
                placement_blocked = True  # switched off: no new trades
            # XAUTISM risk gates: daily £ loss + two losses and done.
            # Zone detection keeps running; only new trades are blocked.
            if self._xautism_risk_on():
                verdict = self.daily_risk.check(now, self._risk_now())
                if verdict.blocked:
                    placement_blocked = True
                    logger.debug(f"new trades blocked: {verdict.reason}")

            if daily_halt_result.is_halted:
                logger.debug(
                    f"new setups blocked: daily halt "
                    f"(drawdown {daily_halt_result.current_drawdown_pct:.2f}%, "
                    f"threshold {daily_halt_result.threshold_pct:.2f}%)"
                )
            elif self._has_new_m5_close(now):
                # Zones keep being found during a news blackout; only
                # new trades are blocked (placement_blocked above).
                self._detect_new_zones(now)
                # PR #47: zone-exit BE on the same M5 close. Runs AFTER
                # detection so freshly-CONSUMED zones (this bar's
                # lifecycle pass inside _detect_new_zones) are already
                # accounted for. Setups still ACTIVE here are the ones
                # whose body-close-out-of-zone should fire.
                if self.config.enable_zone_exit_be:
                    self._run_zone_exit_pass(bid=bid, ask=ask)
                # Trailing-stop pass: locks in progressive profit on
                # L1-only setups. Runs AFTER zone-exit so the
                # comparison is against the (possibly just-BE'd) SL,
                # and only tightens further when the 30 % activation
                # threshold is reached.
                if self.config.enable_trailing_stop:
                    self._run_trailing_stop_pass(bid=bid, ask=ask)
                # PR #51: refresh the dashboard signal snapshot.
                # Strictly operator-facing — wrapped so any failure
                # is logged and the trading loop continues.
                self._run_next_signal_pass(bid=bid, ask=ask)

        # 5a. PR #48: per-tick zone-death pass — cancel WAITING layers
        # on active setups whose zones have been obscured (≥1 candle
        # bodied through since formation). Runs every tick, but the
        # underlying body-cross count only changes on M5 close (the
        # df we use is the post-M5-close snapshot), so per-tick is
        # cheap repeated work that catches state changes promptly.
        if self.config.enable_zone_death_cancel:
            try:
                self._run_zone_death_pass()
            except Exception:
                logger.exception("main loop: _run_zone_death_pass raised")

        # 5b. Per-tick placement check (PR #44). Runs AFTER M5-close
        # detection so the same iteration that detects a zone can
        # also place a setup on it if price is already at the zone.
        # On subsequent ticks (1 Hz) this still runs, catching mid-
        # bar wicks before the next M5 close's lifecycle scan
        # consumes the zone.
        if not placement_blocked:
            try:
                self._try_place_pending(bid=bid, ask=ask)
            except Exception:
                logger.exception("main loop: _try_place_pending raised")

        # 6. Reconcile (cadenced).
        if self._should_reconcile(now):
            try:
                self.position_tracker.reconcile_with_mt5()
            except Exception:
                logger.exception("main loop: reconcile_with_mt5 failed")
            self.state.last_reconcile = now

        # 7. Heartbeat.
        if self._should_heartbeat(now):
            self._emit_heartbeat(now)
            self.state.last_heartbeat = now

        # 8. Phone dashboard (never affects trading).
        self._run_dashboard_pass(now, bid=bid, ask=ask)

    # ------------------------------------------------------------------ #
    # Cadence helpers
    # ------------------------------------------------------------------ #

    def _should_refresh_config(self, now: datetime) -> bool:
        return _elapsed(self.state.last_config_refresh, now) >= (
            self.config.config_refresh_seconds
        )

    def _should_detect_closed(self, now: datetime) -> bool:
        return _elapsed(self.state.last_detect_closed, now) >= (
            self.config.detect_closed_seconds
        )

    def _should_reconcile(self, now: datetime) -> bool:
        return _elapsed(self.state.last_reconcile, now) >= (
            self.config.reconcile_seconds
        )

    def _should_heartbeat(self, now: datetime) -> bool:
        return _elapsed(self.state.last_heartbeat, now) >= (
            self.config.heartbeat_seconds
        )

    # ------------------------------------------------------------------ #
    # Pause / halt / runtime config
    # ------------------------------------------------------------------ #

    def _refresh_runtime_config(self, now: datetime) -> None:
        """Re-read kill_switch + pause_until from bot_config. Best-effort."""
        try:
            self.state.kill_switch = bool(
                self.supabase.check_bot_config("kill_switch")
            )
        except Exception:
            logger.exception(
                "config refresh: kill_switch read failed (using last value)"
            )

        try:
            raw = self.supabase.check_bot_config("pause_until")
            self.state.pause_until = _parse_pause_until(raw)
        except Exception:
            logger.exception(
                "config refresh: pause_until read failed (using last value)"
            )

        self._refresh_live_risk()
        self.state.last_config_refresh = now

    def _refresh_live_risk(self) -> None:
        """Risk / max losses set on the dashboard (bot_config ``risk`` and
        ``max_losses``; null = the bot's own setting). A bad value is
        logged and ignored, the last good settings stay."""
        if not self.config.dashboard_settings:
            return
        try:
            vals = self.supabase.get_config_values(["risk", "max_losses", "trend_filter"])
        except Exception:
            logger.debug("config refresh: dashboard risk settings not readable")
            return
        self._apply_trend_filter(vals.get("trend_filter"))
        raw = (vals.get("risk"), vals.get("max_losses"))
        if raw == getattr(self, "_live_risk_raw", (None, None)):
            return
        try:
            new = live_risk(self._base_risk, *raw)
        except ValueError as exc:
            logger.warning(f"dashboard risk setting ignored: {exc}")
            self._live_risk_raw = raw
            return
        self._live_risk_raw = raw
        if self.config.plan is not None:
            new = plan_risk(new, self.config.plan)
        if new != self.config.risk:
            self.config = replace(self.config, risk=new)
            self.daily_risk.invalidate()
            logger.info(
                f"risk settings now: {risk_label(new)} per trade, "
                f"max {new.max_losses_per_day} losses a day"
                + (" (from the dashboard)" if raw != (None, None) else " (bot default)")
            )

    def _apply_trend_filter(self, raw: Any) -> None:
        """Dashboard trend filter (bot_config ``trend_filter``): "off"
        (default), "own" (the bot's own chart) or "higher" (one step up)."""
        if raw == self._trend_filter_raw or self.config.bot_name not in ("M5", "M1"):
            return
        self._trend_filter_raw = raw
        try:
            mode = parse_trend_filter(raw)
        except ValueError as exc:
            logger.warning(f"dashboard trend filter ignored: {exc}")
            return
        if mode == self._trend_filter:
            return
        self._trend_filter = mode
        self.config = replace(
            self.config,
            direction_gate=trend_gate(self.config.direction_gate, self.config.bot_name, mode),
        )
        gate = self.config.direction_gate
        logger.info(
            "trend filter now: "
            + ("off (trend shown on the dashboard only)" if mode == "off"
               else f"on, {tf_label(gate.trend_timeframe)} trend with fresh "
                    f"{tf_label(gate.htf_timeframe)} zones allowed")
            + ("" if raw not in (None, "") else " (bot default)")
        )

    def _is_paused(self, now: datetime) -> bool:
        """True iff kill_switch is on or ``now`` is before pause_until."""
        if self.state.kill_switch:
            return True
        if self.state.pause_until is not None:
            return now < self.state.pause_until
        return False

    def _check_daily_halt(self, now: datetime):
        """Daily halt guard.

        TODO v1.1: re-read ``starting_balance`` on the 17:00 ET rollover
        boundary so the same bot run survives multiple trading days.
        """
        starting = self.state.starting_balance
        if starting is None:
            try:
                self.state.starting_balance = self.mt5.get_balance()
                starting = self.state.starting_balance
            except Exception:
                logger.exception(
                    "daily halt: get_balance failed; treating as not halted"
                )
                return _NotHalted()

        try:
            current = self.mt5.get_balance()
        except Exception:
            logger.exception(
                "daily halt: get_balance failed; treating as not halted"
            )
            return _NotHalted()

        return check_daily_halt(
            starting_balance=starting,
            current_balance=current,
            config=self.daily_halt_config,
            now=now,
        )

    # ------------------------------------------------------------------ #
    # Strategy / new setups
    # ------------------------------------------------------------------ #

    def _get_main_ohlc(self) -> pd.DataFrame:
        """The bot's own-timeframe bars (``ohlc_count`` of them).

        If MT5 won't give that many (e.g. "Max bars in chart" is set
        lower than ``ohlc_count``), fall back to ``ohlc_fallback_count``
        so the bot keeps trading, and warn once. The first good fetch
        logs how far back the history actually reaches."""
        cfg = self.config
        return self._get_ohlc_with_fallback(
            cfg.ohlc_timeframe, cfg.ohlc_count, cfg.ohlc_fallback_count, "main",
        )

    def _get_ohlc_with_fallback(
        self, timeframe: str, count: int, fallback: int, key: str,
    ) -> pd.DataFrame:
        cfg = self.config
        fell = getattr(self, "_ohlc_fell_back_set", None)
        if fell is None:
            fell = self._ohlc_fell_back_set = set()
        if getattr(self, "_ohlc_fell_back", False):   # older attribute name
            fell.add("main")
        if key in fell:
            count = min(count, fallback)
        try:
            df = self.ohlc_provider.get(cfg.symbol, timeframe, count)
        except Exception:
            if count <= fallback:
                raise
            logger.warning(
                f"MT5 wouldn't give {count} {timeframe} bars; "
                f"falling back to {fallback}. To see further "
                f"back, set MT5 Tools > Options > Charts > Max bars in chart "
                f"to {count} or more (or Unlimited) and restart the bot"
            )
            fell.add(key)
            if key == "main":
                self._ohlc_fell_back = True
            count = fallback
            df = self.ohlc_provider.get(cfg.symbol, timeframe, count)
        logged = getattr(self, "_logged_history_set", None)
        if logged is None:
            logged = self._logged_history_set = set()
        if len(df) and key not in logged:
            logged.add(key)
            self._logged_history = True
            logger.info(
                f"history: asked MT5 for {count} {timeframe} bars, "
                f"got {len(df)}, back to {df.index[0]:%Y-%m-%d %H:%M}"
            )
        return df

    def _has_new_m5_close(self, now: datetime) -> bool:
        """True iff the most recent M5 bar's timestamp has advanced.

        Side effect: fetches OHLC and stores it on the bot for re-use
        within this iteration. We use the cache via OHLCProvider so
        repeated reads are cheap; the gating is mainly to avoid
        re-running the strategy pipeline on every tick.
        """
        try:
            df = self._get_main_ohlc()
        except Exception:
            logger.exception("main loop: OHLC fetch failed")
            return False

        if len(df) == 0:
            return False
        latest = df.index[-1]
        if (
            self.state.last_m5_bar_time is None
            or latest > self.state.last_m5_bar_time
        ):
            self.state.last_m5_bar_time = latest
            self._latest_ohlc = df  # type: ignore[attr-defined]
            return True
        return False

    def _detect_new_zones(self, now: datetime) -> None:
        """M5-close detection pass: lifecycle scan + pattern detection
        + persistence + pending-list refresh.

        Per PR #44, placement does **not** happen here. Instead the
        candidates are stored on ``self._pending_pipeline_zones`` /
        ``self._pending_flipped_zones`` and the per-tick
        :meth:`_try_place_pending` decides when to fire them. That
        change means a wick into a zone fires placement immediately
        (1 Hz latency) instead of waiting for the next M5 close —
        which used to race against the lifecycle scanner's
        consumption check and lose every time.
        """
        df: pd.DataFrame | None = getattr(self, "_latest_ohlc", None)
        if df is None:
            return

        # Lifecycle pass first: consumption / violation / flip on the
        # just-closed M5 bar, BEFORE detecting new Strong Points. This
        # ensures the dedup pre-flight in _try_place_setup sees the
        # freshly-CONSUMED state from this bar.
        # 19 Nov 2026: with the M5 bot's long history the lifecycle (which
        # only looks at the last candle, plus recent structure for a flip)
        # gets the recent window, so a flip check never re-reads 17 months.
        recent = self.config.ohlc_fallback_count
        long_history = len(df) > recent
        try:
            self._run_zone_lifecycle(df.iloc[-recent:] if long_history else df)
        except Exception:
            logger.exception("main loop: zone lifecycle pass raised")
            # Continue — pattern detection isn't impacted by lifecycle errors.

        try:
            t0 = time.monotonic()
            if long_history and self.strategy_pipeline_config.pattern_detector == "vertex":
                vcfg = vertex_config(self.strategy_pipeline_config)
                cache = getattr(self, "_vertex_cache", None)
                if cache is None or cache.cfg != vcfg:
                    cache = self._vertex_cache = VertexPatternCache(vcfg)
                # Only the newest candles are re-scanned; same zones as a
                # full scan (see VertexPatternCache).
                zones = run_strategy_pipeline(
                    df, self.strategy_pipeline_config, patterns=cache.patterns(df),
                )
            else:
                zones = run_strategy_pipeline(df, self.strategy_pipeline_config)
            secs = time.monotonic() - t0
            if not getattr(self, "_logged_scan_time", False) or secs > 10:
                self._logged_scan_time = True
                logger.info(
                    f"zone scan: {len(df)} bars in {secs:.1f}s, "
                    f"{len(zones)} zones"
                )
        except Exception:
            logger.exception("main loop: strategy pipeline raised")
            return

        try:
            self._refresh_stack_candidates(zones)
        except Exception:
            logger.exception("stacked: candidate refresh raised; no stacking this bar")
            self._stack_candidates = []

        # Persist every tradeable zone to Supabase. Each zone gets
        # exactly one row, regardless of how many times it's
        # re-detected in subsequent pipeline runs (idempotency via
        # ``_persisted_zone_keys`` cache). This populates the data
        # trail the lifecycle scanner and dedup pre-flight rely on.
        zone_ids: dict[int, UUID] = {}
        # 19 Nov 2026: beyond the recent window only zones the bot could
        # actually trade (fresh, with a BOS) are saved. Saving every old,
        # long-dead zone from 17 months of history flooded the database and
        # stalled the lifecycle (PR #110 / #111).
        recent_start = df.index[-recent] if long_history else None
        for zone in zones:
            if not zone.refined_zone.is_tradeable:
                continue
            if (recent_start is not None and not zone.is_strong_point
                    and pd.Timestamp(zone.formed_at) < recent_start):
                continue
            zid = self._persist_zone_if_new(zone)
            if zid is not None:
                zone_ids[id(zone)] = zid

        # SnD Flip side path (PR #38): load FLIPPED zones from DB.
        flipped_candidates = (
            self._load_flipped_candidates(df)
            if self.config.enable_flip_trading else []
        )

        # Refresh the per-tick placement queues. Each tuple is
        # (zone_view, zone_id). ``_try_place_pending`` pops entries
        # on successful placement; what remains rolls into the next
        # M5 close where this method runs again and rebuilds.
        new_pipeline_pending: list[tuple[ValidatedZone, UUID]] = []
        for zone in zones:
            if not zone.is_strong_point:
                # Body-broken zones persisted but not traded; lifecycle
                # transitions will catch up on subsequent bars.
                continue
            zid = zone_ids.get(id(zone))
            if zid is None:
                logger.warning(
                    "skipping placement: zone wasn't persisted "
                    f"({zone.direction} {zone.bottom:.2f}-{zone.top:.2f})"
                )
                continue
            new_pipeline_pending.append((zone, zid))

        if self.config.plan is not None:
            # FVG setups on M1 (human FVG, 23 Nov 2026), alongside the M / W zones.
            new_pipeline_pending += self._fvg_candidates(df, "M1")
            # Claude's plan: M5 zones first (the backtest checked M5 then M1).
            m5_cands = self._plan_m5_candidates() + self._plan_m15_candidates()
            if self.config.plan.m5_priority:
                # 19 Nov 2026: an M1 zone that overlaps a fresh M5 zone is
                # traded as the M5 trade (M5 SL / TP / runner), not as M1.
                fresh5 = [z5 for z5, _ in self._plan_m5_pending]
                new_pipeline_pending = [
                    (z, zid) for z, zid in new_pipeline_pending
                    if not any(_zones_overlap(z, z5) for z5 in fresh5)
                ]
            new_pipeline_pending = m5_cands + new_pipeline_pending
        self._pending_pipeline_zones = new_pipeline_pending
        self._pending_flipped_zones = list(flipped_candidates)
        if self._pending_pipeline_zones or self._pending_flipped_zones:
            logger.debug(
                f"M5 close: pending placement queue refreshed — "
                f"{len(self._pending_pipeline_zones)} pipeline, "
                f"{len(self._pending_flipped_zones)} flipped"
            )

        # PR #49: refresh MT5 chart visualization snapshot. No-op if
        # MT5_FILES_DIR isn't set. Wrapped in try/except — viz failure
        # must NEVER affect the trading loop.
        if self.zone_snapshot_writer.enabled:
            try:
                self._refresh_chart_zone_snapshot(df)
            except Exception:
                logger.exception(
                    "zone snapshot write raised; visualization will "
                    "be stale until the next M5 close"
                )

    # ------------------------------------------------------------------ #
    # Claude's plan (19 Nov 2026): M5 zones on the M1 bot
    # ------------------------------------------------------------------ #

    def _plan_m5_candidates(self) -> list[tuple[ValidatedZone, UUID]]:
        """Fresh M5 zones (M5 bot rules, 100,000 M5 candles) to trade
        alongside the M1 zones. Re-scanned when a new M5 candle appears;
        in between the last scan's zones are reused. Each one is saved
        (tagged "M5") and remembered as an M5 zone for placement."""
        return self._plan_tf_candidates("M5")

    def _plan_m15_candidates(self) -> list[tuple[ValidatedZone, UUID]]:
        """Fresh M15 zones (26 Dec 2026, Tommy): the M5 rules on M15 candles
        with the point sizes scaled up (``plan.m15_scale``), plus flip
        zones. Saved tagged "M15". Off unless ``plan.m15_zones``."""
        plan = self.config.plan
        if plan is None or not plan.m15_zones:
            return []
        return self._plan_tf_candidates("M15")

    def _plan_tf_candidates(self, tf: str) -> list[tuple[ValidatedZone, UUID]]:
        plan = self.config.plan
        if plan is None:
            return []
        m15 = tf == "M15"
        pipe = plan.m15_pipeline if m15 else plan.m5_pipeline
        count = plan.m15_ohlc_count if m15 else plan.m5_ohlc_count
        fallback = plan.m15_fallback_count if m15 else plan.m5_fallback_count
        name = "m15" if m15 else "m5"
        try:
            dft = self._get_ohlc_with_fallback(tf, count, fallback, f"plan_{name}")
        except Exception:
            logger.exception(f"plan: {tf} OHLC fetch failed; using the last {tf} zones")
            dft = None
        prev = getattr(self, f"_plan_{name}_df")
        if dft is not None and len(dft) and (prev is None or dft.index[-1] != prev.index[-1]):
            recent = fallback
            try:
                self._run_zone_lifecycle(dft.iloc[-recent:] if len(dft) > recent else dft, only=tf)
            except Exception:
                logger.exception(f"plan: {tf} zone lifecycle pass raised")
            try:
                t0 = time.monotonic()
                pats = None
                if len(dft) > recent and pipe.pattern_detector == "vertex":
                    vcfg = vertex_config(pipe)
                    cache = getattr(self, f"_plan_{name}_cache")
                    if cache is None or cache.cfg != vcfg:
                        cache = VertexPatternCache(vcfg)
                        setattr(self, f"_plan_{name}_cache", cache)
                    pats = cache.patterns(dft)
                zones = (run_strategy_pipeline(dft, pipe, patterns=pats)
                         if pats is not None else run_strategy_pipeline(dft, pipe))
                secs = time.monotonic() - t0
                if not getattr(self, f"_logged_{name}_scan", False) or secs > 10:
                    setattr(self, f"_logged_{name}_scan", True)
                    logger.info(f"plan: {tf} zone scan {len(dft)} bars in {secs:.1f}s, {len(zones)} zones")
            except Exception:
                logger.exception(f"plan: {tf} strategy pipeline raised; using the last {tf} zones")
            else:
                pending: list[tuple[ValidatedZone, UUID]] = []
                for z in zones:
                    if not (z.is_strong_point and z.refined_zone.is_tradeable):
                        continue
                    zid = self._persist_zone_if_new(z, timeframe=tf)
                    if zid is None:
                        continue
                    self._zone_tf[zid] = tf
                    pending.append((z, zid))
                if not m15:
                    # FVG setups on M5 (human FVG, 23 Nov 2026).
                    pending += self._fvg_candidates(dft, "M5")
                setattr(self, f"_plan_{name}_pending", pending)
                setattr(self, f"_plan_{name}_df", dft)
        return [(z, zid) for z, zid in getattr(self, f"_plan_{name}_pending")
                if zid not in self._traded_zone_ids]

    def _m5_busy(self, bars: int = 24, days: int = 20, q: float = 0.75) -> tuple[float, float] | None:
        """(range now, busy threshold) when the last ``bars`` closed M5
        candles' high-to-low range is above the ``q`` quantile of every such
        range over the past ``days`` days, else None (1 Jan 2027)."""
        df = getattr(self, "_plan_m5_df", None)
        if df is None or len(df) < bars + 5 * 288 + 1:
            return None
        d = df.iloc[:-1].tail(days * 288 + bars)          # closed candles only
        rng = (d["high"].rolling(bars).max() - d["low"].rolling(bars).min()).dropna()
        if len(rng) < 5 * 288:
            return None
        now, thr = float(rng.iloc[-1]), float(rng.quantile(q))
        return (now, thr) if now > thr else None

    def _plan_df(self, tf: str | None) -> pd.DataFrame | None:
        """The candles a Claude's plan M5 / M15 zone was found on."""
        return self._plan_m15_df if tf == "M15" else self._plan_m5_df

    def _levels_cfg(self, tf: str | None) -> LevelsConfig:
        """SL / TP settings for a zone on ``tf``: M15 zones get the point
        sizes scaled by ``plan.m15_scale`` (26 Dec 2026)."""
        cfg = self.config.levels
        plan = self.config.plan
        if tf == "M15" and plan is not None:
            k = plan.m15_scale
            cfg = replace(cfg, swing_buffer_points=cfg.swing_buffer_points * k,
                          tp_spread_buffer=cfg.tp_spread_buffer * k)
        return cfg

    def _min_sl_points(self, tf: str | None) -> float | None:
        """``min_sl_points``, scaled by ``plan.m15_scale`` for M15 zones."""
        v = self.config.min_sl_points
        plan = self.config.plan
        if v and tf == "M15" and plan is not None:
            return v * plan.m15_scale
        return v

    def _is_plan_tf(self, tf: str | None) -> bool:
        """An M5 or M15 zone of Claude's plan: the M5 bot's trade rules."""
        return self.config.plan is not None and tf in PLAN_TFS

    def _fvg_candidates(self, df: pd.DataFrame, tf: str) -> list[tuple[ValidatedZone, UUID]]:
        """Claude FTMO FVG setups that are live now on ``tf`` ("M1" or
        "M5"): the human FVG (23 Nov 2026, :mod:`bot.strategy.fvg_human`)
        or, with ``fvg_mode="spam"``, the FVG spam bot's spike / V BOS +
        FVG (:mod:`bot.strategy.fvg_v`). ``df``'s last row is the candle
        still forming. Each FVG is saved as a zone (tagged ``kind: FVG``)
        and its entry / SL / TP remembered for placement."""
        plan = self.config.plan
        if plan is None or not plan.fvg_v or df is None or len(df) < 2:
            return []
        pcfg = plan.m5_pipeline if tf == "M5" else self.strategy_pipeline_config
        tag = "M5" if tf == "M5" else None
        try:
            if plan.fvg_mode == "spam":
                fcfg = plan.fvg_m5 if tf == "M5" else plan.fvg_m1
                setups = fvg_scan(df, fcfg, vertex_config(pcfg))
            else:
                hcfg = plan.fvg_human_m5 if tf == "M5" else plan.fvg_human_m1
                setups = human_fvg_scan(df, hcfg, vertex_config(pcfg))
        except Exception:
            logger.exception(f"fvg: {tf} scan raised; no FVG setups this candle")
            return []
        levels: dict[tuple, TradeLevels] = {}
        out: list[tuple[ValidatedZone, UUID]] = []
        for s in setups:
            z = _fvg_zone_as_validated(s)
            levels[_zone_key_from_validated(z)] = TradeLevels(
                entry=s.entry, sl=s.sl, tp1=s.tp, sl_method="FVG",
            )
            zid = self._persist_zone_if_new(z, timeframe=tag, kind="FVG")
            if zid is None or zid in self._traded_zone_ids:
                continue
            if tag == "M5":
                self._zone_tf[zid] = "M5"
            out.append((z, zid))
        self._fvg_levels[tf] = levels
        if out:
            logger.debug(
                f"fvg: {len(out)} {tf} {plan.fvg_mode} FVG setup(s) waiting: "
                + ", ".join(f"{z.direction} {z.bottom:.2f}-{z.top:.2f}" for z, _ in out)
            )
        return out

    def _fvg_levels_for(self, zone: Any) -> TradeLevels | None:
        """Entry / SL / TP of an FVG zone, or None for a normal zone."""
        key = _zone_key_from_validated(zone)
        for lv in self._fvg_levels.values():
            if key in lv:
                return lv[key]
        return None

    def _plan_room_ok(self, timeframe: str | None = None) -> bool:
        """Claude's plan, a second trade beside an open one: the day's
        realised P&L, plus every open position and waiting order going to
        its stop, minus the new trade's risk, must stay inside the
        -£200 dead stop. Errs on the side of no trade."""
        plan = self.config.plan
        if plan is None:
            return True
        risk = self._risk_for(timeframe)
        try:
            v = self.daily_risk.check(datetime.now(timezone.utc), risk)
            realised = float(v.daily.realised) if v.daily is not None else 0.0
            at_stop = self._open_loss_to_stops()
        except Exception:
            logger.exception("plan: room check failed; no second trade")
            return False
        worst = realised - at_stop - risk.risk_per_trade
        if worst < -plan.daily_stop:
            logger.info(
                f"plan: no second trade, realised {realised:.2f} - open risk "
                f"{at_stop:.2f} - new {risk.risk_per_trade:.2f} = {worst:.2f} "
                f"past -{plan.daily_stop:.0f}"
            )
            return False
        return True

    def _open_loss_to_stops(self) -> float:
        """What the bot's open positions and waiting orders lose if they all
        go to their stop (account currency, >= 0). A stop at breakeven or
        better counts as 0."""
        sym = self.config.symbol
        total = 0.0
        items = [(p, p.get("type"), p.get("volume")) for p in self.mt5.get_open_positions(sym)]
        items += [(o, o.get("type"), o.get("volume_current") or o.get("volume_initial"))
                  for o in self.mt5.get_pending_orders(sym)]
        for row, typ, vol in items:
            direction = "BUY" if typ in (0, 2, 4, 6) else "SELL"
            entry = float(row.get("price_open") or 0.0)
            sl = float(row.get("sl") or 0.0)
            if not vol or not entry:
                continue
            if not sl:
                total += self.config.risk.risk_per_trade   # no stop: assume a full loss
                continue
            if (direction == "BUY" and sl >= entry) or (direction == "SELL" and sl <= entry):
                continue
            total += float(vol) * self._loss_per_lot(direction, entry, sl)
        return total

    def _zone_timeframe(self, zone_id: UUID | None) -> str:
        """"M5" for a Claude's plan M5 zone, else the bot's own timeframe."""
        tf = self._zone_tf.get(zone_id) if zone_id is not None else None
        if tf in PLAN_TFS:
            return tf
        return self.config.ohlc_timeframe

    def _setup_timeframe(self, setup: Any) -> str:
        """Which timeframe a setup's zone came from (remembered at
        placement; after a restart read from the zone row's tag)."""
        key = str(setup.id)
        tf = self._setup_tf.get(key)
        if tf is not None:
            return tf
        zid = getattr(setup, "zone_id", None)
        if zid is not None and self._zone_tf.get(zid) in PLAN_TFS:
            tf = self._zone_tf[zid]
        elif zid is not None:
            try:
                row = self.supabase.get_zone_by_id(zid)
            except Exception:
                logger.exception(f"plan: zone lookup failed for setup {key[:8]}")
                return self.config.ohlc_timeframe
            tf = _zone_tag(row) or self.config.ohlc_timeframe
        else:
            tf = self.config.ohlc_timeframe
        self._setup_tf[key] = tf
        return tf

    def _trail_for_setup(self, setup: Any) -> float:
        plan = self.config.plan
        if plan is not None:
            tf = self._setup_timeframe(setup)
            if tf == "M15":
                return plan.m15_entries.runner_trail_points
            if tf == "M5":
                return plan.m5_entries.runner_trail_points
        return self.config.xautism_entries.runner_trail_points

    def _refresh_stack_candidates(self, m5_zones: list[ValidatedZone]) -> None:
        """Fresh M5 zones (+ M1 zones) that can be the outer zone of a
        stacked setup."""
        cfg = self.config.stacked
        if not (cfg.enabled and self.config.xautism_entries.enabled):
            self._stack_candidates = []
            return
        cands: list[tuple[str, ValidatedZone]] = [
            ("M5", z) for z in m5_zones
            if z.is_strong_point and z.refined_zone.is_tradeable
        ]
        if cfg.use_m1_zones:
            try:
                df_m1 = self.ohlc_provider.get(
                    self.config.symbol, "M1", cfg.m1_ohlc_count,
                )
                m1_zones = run_strategy_pipeline(
                    df_m1, self.strategy_pipeline_config,
                )
                cands.extend(
                    ("M1", z) for z in m1_zones
                    if z.is_strong_point and z.refined_zone.is_tradeable
                )
            except Exception:
                logger.exception("stacked: M1 zone scan failed; M5 outer zones only")
        self._stack_candidates = cands

    def _refresh_chart_zone_snapshot(self, df: pd.DataFrame) -> None:
        """Pull renderable zones from Supabase + push to the CSV file.

        Renderable = CONFIRMED / ACTIVE / FLIPPED (CONSUMED / VIOLATED
        are dead and would clutter the chart). Distance, age, and
        visibility filters are applied inside the writer.
        """
        try:
            zones = self.supabase.get_zones_by_status(
                ["CONFIRMED", "ACTIVE", "FLIPPED"],
            )
        except Exception:
            logger.warning(
                "zone snapshot: get_zones_by_status failed; skipping "
                "this refresh"
            )
            return
        if len(df) == 0:
            return
        current_price = float(df.iloc[-1]["close"])
        self.zone_snapshot_writer.write(
            zones, current_price=current_price, df=df,
        )

    def _run_zone_exit_pass(self, *, bid: float, ask: float) -> None:
        """PR #47 + PR #52: per-setup body-close-out-of-zone BE trigger.

        Runs on every M5 close. For each ACTIVE setup, the manager
        checks whether the last N M5 bars (N = ``confirmation_candles``,
        default 2 per PR #52) have all body-closed past L1 in the
        profit direction (BUY: close > zone.top; SELL: close <
        zone.bottom). Two consecutive bars sustained outside the zone
        is much harder to fake than one — filters out the liquidity
        grabs / stop hunts / news spikes the single-bar version used
        to BE on prematurely. On fire:

        * Close the shallowest still-FILLED layer at the current
          bid/ask (``close_reason='ZONE_EXIT'``).
        * Modify SL to entry on every remaining FILLED layer.
        * Cancel every still-WAITING layer
          (``close_reason='ZONE_EXIT_CANCELLED'``).

        Special case: if only one layer is FILLED, BE-only (no close).
        Idempotent — the manager detects an already-BE'd setup from
        live trade state, so re-firing on subsequent closes is a no-op.
        """
        df: pd.DataFrame | None = getattr(self, "_latest_ohlc", None)
        if df is None or len(df) == 0:
            return
        # Pass the last several closes; the manager picks the trailing
        # N it needs based on its config. Slicing the last 10 is plenty
        # (we only ever look at the last ~3 in practice).
        recent_closes = [
            float(c) for c in df["close"].iloc[-10:].tolist()
        ]

        for setup in self._safe_get_active_setups():
            if setup.status != "ACTIVE":
                continue
            try:
                result = self.zone_exit_manager.check(
                    setup, recent_closes=recent_closes,
                    bid=bid, ask=ask,
                )
            except Exception:
                logger.exception(
                    f"main loop: zone_exit_manager.check failed for "
                    f"setup {setup.id}"
                )
                continue
            if result is None:
                continue
            logger.info(
                f"ZONE_EXIT fired: setup={result.setup_id} "
                f"close={result.close_price} "
                f"closed_layer={result.closed_layer} "
                f"be_layers={result.be_layer_count} "
                f"cancelled_waiting={result.cancelled_waiting_count}"
                + (f" error={result.error}" if result.error else "")
            )

    def _run_trailing_stop_pass(self, *, bid: float, ask: float) -> None:
        """Trailing-stop SL on L1-only setups.

        Runs on every M5 close right after the zone-exit pass. For
        each ACTIVE setup where Layer 1 is the ONLY filled layer, the
        manager checks whether current profit has crossed the
        activation threshold (default 30 % of distance to TP1) and,
        if so, tightens the SL to lock in a fraction of the profit
        (default 50 %). Multi-layer setups are skipped here — the
        TP-cascade (PR #41) and zone-exit (PR #47) own those.

        The manager is idempotent and monotonic: re-firing on a
        setup whose SL is already at-or-better than the trailing
        calc produces no broker call. If profit retraces, the SL
        does NOT move back — only ever tightens.
        """
        for setup in self._safe_get_active_setups():
            if setup.status != "ACTIVE":
                continue
            try:
                result = self.trailing_stop_manager.check(
                    setup, bid=bid, ask=ask,
                )
            except Exception:
                logger.exception(
                    f"main loop: trailing_stop_manager.check failed for "
                    f"setup {setup.id}"
                )
                continue
            if result is None:
                continue
            logger.info(
                f"TRAILING_STOP moved: setup={result.setup_id} "
                f"trade={result.trade_id} "
                f"old_sl={result.old_sl} new_sl={result.new_sl} "
                f"price={result.current_price} "
                f"profit={result.current_profit:.2f}"
                + (f" error={result.error}" if result.error else "")
            )

    def _run_next_signal_pass(self, *, bid: float, ask: float) -> None:
        """PR #51: refresh the dashboard signal snapshot.

        Computes the closest pending BUY + SELL zone the bot is
        watching and writes them to ``signals`` so the Vercel
        dashboard can render them. The writer itself wraps every
        Supabase / strategy call in a try/except; this outer
        try/except is a defensive belt — under no circumstances
        may a dashboard refresh affect the trading loop.
        """
        df: pd.DataFrame | None = getattr(self, "_latest_ohlc", None)
        if df is None or len(df) == 0:
            return
        try:
            outcome = self.next_signal_writer.write(df, bid=bid, ask=ask)
        except Exception:
            logger.exception(
                "next-signal writer raised; dashboard will be stale "
                "until the next M5 close"
            )
            return
        logger.debug(
            f"next-signal: BUY={outcome.get('BUY')} "
            f"SELL={outcome.get('SELL')}"
        )

    def _quiet_window(self, now: datetime) -> tuple[str, str] | None:
        """The ``no_new_trades_uk`` window ``now`` is in (UK clock), or None."""
        windows = self.config.no_new_trades_uk
        if not windows:
            return None
        hm = now.astimezone(ZoneInfo("Europe/London")).strftime("%H:%M")
        for start, end in windows:
            if start <= hm < end:
                return (start, end)
        return None

    def _friday_phase(self, now: datetime) -> int:
        """0 = normal, 1 = Friday no-new-trades window, 2 = Friday close
        time reached (UK clock)."""
        a, b = self.config.friday_no_new_after, self.config.friday_close_at
        if a is None and b is None:
            return 0
        uk = now.astimezone(ZoneInfo("Europe/London"))
        if uk.weekday() != 4:
            return 0
        hm = uk.strftime("%H:%M")
        if b is not None and hm >= b:
            return 2
        if a is not None and hm >= a:
            return 1
        return 0

    def _run_news_close(self, reason: str, *, close_reason: str = "NEWS_CLOSE",
                        tag: str = "NEWS_CLOSE", done: set[UUID] | None = None) -> None:
        """News blackout started: close every open bot trade at market
        and cancel pending layer 2 stops (``close_reason='NEWS_CLOSE'``).
        Each setup once per blackout; retried next tick if a close
        failed (the broker SL still protects it meanwhile). Also used for
        the Friday close (``tag='WEEKEND_CLOSE'``)."""
        done = self._news_closed if done is None else done
        for setup in self._safe_get_active_setups():
            if setup.id in done:
                continue
            ok = True
            closed = cancelled = 0
            for trade in self.position_tracker.get_trades_for_setup(setup.id):
                if trade.status in OPEN_TRADE_STATUSES and trade.mt5_ticket is not None:
                    try:
                        self.mt5.close_position(trade.mt5_ticket)
                    except Exception:
                        ok = False
                        logger.exception(
                            f"news close: close of {trade.mt5_ticket} failed "
                            f"(setup {setup.id}); will retry"
                        )
                        continue
                    self.position_tracker.update_trade_status(
                        trade.id, "CLOSED", close_reason=close_reason,  # type: ignore[arg-type]
                    )
                    closed += 1
                elif trade.status == "WAITING":
                    cancel_layer2_at_broker(self.mt5, trade)
                    self.position_tracker.update_trade_status(
                        trade.id, "CANCELLED", close_reason=close_reason,  # type: ignore[arg-type]
                    )
                    cancelled += 1
            if ok:
                done.add(setup.id)
            logger.warning(
                f"{tag}: setup={setup.id} {setup.direction}: closed "
                f"{closed}, cancelled {cancelled} ({reason})"
            )

    def _run_m5_close_exit_pass(self) -> None:
        """XAUTISM: close everything on a setup once an M5 candle closes
        beyond the far edge of its zone. Once per closed bar."""
        setups = [s for s in self._safe_get_active_setups() if s.status == "ACTIVE"]
        if not setups:
            return
        try:
            df = self._get_main_ohlc()
        except Exception:
            logger.exception("m5 close exit: OHLC fetch failed")
            return
        if len(df) < 2:
            return
        # Last row is the forming bar; the one before it just closed.
        bar_time = df.index[-2]
        if (
            self.state.last_exit_bar_time is not None
            and bar_time <= self.state.last_exit_bar_time
        ):
            return
        self.state.last_exit_bar_time = bar_time
        bar = df.iloc[-2]
        for setup in setups:
            # planned_layer3_price is the far edge of the setup: the
            # zone's own far edge, or the OUTER zone's on a stacked setup
            # (price closing past the first zone on its way to the outer
            # zone is the plan, not an exit).
            edge = float(setup.planned_layer1_price)
            far = float(setup.planned_layer3_price)
            run_m5_close_exit(
                setup, bar, bar_time,
                zone_top=max(edge, far),
                zone_bottom=min(edge, far),
                mt5=self.mt5,
                tracker=self.position_tracker,
            )

    def _run_zone_death_pass(self) -> None:
        """PR #48: per-tick zone-visibility check for ACTIVE setups.

        Scans every ACTIVE setup. For each, resolves its zone bounds
        + formation timestamp and runs the visibility count. If 1+
        candles have bodied through the zone since formation, the
        zone is dead — cancel every still-WAITING layer with
        ``close_reason='ZONE_DEAD_CANCELLED'``.

        FILLED layers are left untouched here. They have their own
        protection paths:
        * PR #47's zone-exit BE fires on body-close out of zone
          (M5 close), closing the shallowest filled layer and BE'ing
          the rest.
        * Their original SL still protects against runaway losses.
        * TP1/TP2/TP3 still fire if reached.

        The visibility check is read-only on Supabase except for the
        cancellation update_trade_status calls; the body-cross count
        is a pure function on the in-memory df.
        """
        df: pd.DataFrame | None = getattr(self, "_latest_ohlc", None)
        if df is None or len(df) == 0:
            return

        for setup in self._safe_get_active_setups():
            if setup.status != "ACTIVE":
                continue

            # Resolve the zone for this setup. zone_id is the FK on
            # the setup row; the zone carries the canonical
            # top/bottom/formed_at the visibility check needs. If the
            # read fails (transient Supabase issue), skip this setup
            # — next tick re-evaluates.
            try:
                zone_row = self.supabase.get_zone_by_id(setup.zone_id)
            except Exception:
                logger.exception(
                    f"zone-death pass: get_zone_by_id failed for "
                    f"setup={setup.id} zone={setup.zone_id}"
                )
                continue
            if zone_row is None:
                logger.warning(
                    f"zone-death pass: zone {setup.zone_id} not found "
                    f"for setup {setup.id}; skipping"
                )
                continue

            bodies = count_bodies_through_zone(
                df,
                zone_top=float(zone_row.top),
                zone_bottom=float(zone_row.bottom),
                since_time=pd.Timestamp(zone_row.formed_at),
            )
            if bodies < 1:
                continue  # zone still visible — nothing to do

            # Zone is obscured. Cancel all WAITING layers on this setup.
            try:
                trades = self.supabase.get_trades_for_setup(setup.id)
            except Exception:
                logger.exception(
                    f"zone-death pass: get_trades_for_setup failed for "
                    f"setup={setup.id}"
                )
                continue
            waiting = [t for t in trades if t.status == "WAITING"]
            if not waiting:
                continue  # nothing to cancel; FILLED layers protected
                          # by other paths

            for trade in waiting:
                cancel_layer2_at_broker(self.mt5, trade)
                try:
                    self.position_tracker.update_trade_status(
                        trade.id,
                        "CANCELLED",
                        close_reason="ZONE_DEAD_CANCELLED",
                    )
                except Exception:
                    logger.exception(
                        f"zone-death pass: WAITING layer "
                        f"{trade.layer_number} cancel failed "
                        f"for setup {setup.id}"
                    )
                    continue
            logger.info(
                f"ZONE_DEAD_CANCELLED: setup={setup.id} "
                f"zone={zone_row.direction} "
                f"{float(zone_row.bottom):.2f}-{float(zone_row.top):.2f} "
                f"({bodies} bodies through since "
                f"formed_at={zone_row.formed_at}); "
                f"cancelled {len(waiting)} WAITING layer(s)"
            )

    def _try_place_pending(self, *, bid: float, ask: float) -> None:
        """Per-tick placement check (PR #44).

        Iterates the pending pipeline + flipped queues against the
        current tick. For each entry, runs the existing
        :meth:`_try_place_setup` — its price-vs-zone gate (PR #40)
        decides whether to actually fire. Successful placements pop
        from the queue so the next tick doesn't re-attempt.

        Heavy strategy work (pattern detection, persistence,
        lifecycle scan) stays on M5 close in
        :meth:`_detect_new_zones` — only the cheap "is price at this
        zone yet?" check runs here.
        """
        if not self._pending_pipeline_zones and not self._pending_flipped_zones:
            return

        df: pd.DataFrame | None = getattr(self, "_latest_ohlc", None)
        if df is None:
            return

        # Exposure cap.
        try:
            active_setups = self.position_tracker.get_active_setups()
        except Exception:
            logger.exception("main loop: get_active_setups failed")
            return
        plan = self.config.plan
        if plan is not None and plan.runner_frees_slot:
            # Claude's plan: a risk-free runner (TP1 hit, stop at breakeven
            # or better) doesn't block a new trade.
            free = self.runner_trail.started
            active_setups = [s for s in active_setups if getattr(s, "id", None) not in free]
        active_count = count_active_setups(active_setups)
        # Claude's plan, M5 priority (19 Nov 2026): what's open, by timeframe.
        busy_tfs: list[str] = []
        if plan is not None and plan.m5_priority:
            busy_tfs = [
                self._setup_timeframe(s) for s in active_setups
                if _setup_status(s) in ("ACTIVE", "PENDING")
            ]

        for source_label, queue in (
            ("pipeline", self._pending_pipeline_zones),
            ("flipped",  self._pending_flipped_zones),
        ):
            is_flipped_retrade = source_label == "flipped"
            # Iterate over a copy so we can mutate the underlying list.
            remaining: list[tuple[ValidatedZone, UUID]] = []
            for zone, zid in queue:
                if zid in self._traded_zone_ids:
                    # Used while queued (e.g. a fill that gapped through it).
                    continue
                if plan is not None and plan.m5_priority and not is_flipped_retrade:
                    # An M5 trade can open beside an M1 trade (never two M5);
                    # an M1 trade only when nothing else is open.
                    tf_c = self._zone_timeframe(zid)
                    # 26 Dec 2026: M15 has its own slot (one M5 + one M15 at once).
                    ok = (tf_c not in busy_tfs) if tf_c in PLAN_TFS else not busy_tfs
                    if not ok:
                        remaining.append((zone, zid))
                        continue
                    if (tf_c in PLAN_TFS and plan.m5_risk_mult > 1.0
                            and self.daily_risk.check(datetime.now(timezone.utc),
                                                      self._risk_for(tf_c)).blocked):
                        # The bigger M5 risk must still fit inside the dead stop.
                        remaining.append((zone, zid))
                        continue
                    if busy_tfs and not self._plan_room_ok(tf_c):
                        remaining.append((zone, zid))
                        continue
                    exp_ok = True
                else:
                    exp_ok = check_exposure(
                        active_count=active_count,
                        max_simultaneous=self.config.max_simultaneous_setups,
                        with_candidate=True,
                    ).can_open_new
                if not exp_ok:
                    # Out of exposure — leave this and everything
                    # after in the queue for a future tick.
                    remaining.append((zone, zid))
                    remaining.extend(queue[queue.index((zone, zid)) + 1:])
                    break
                tf = self._zone_timeframe(zid) if not is_flipped_retrade else None
                zone_df = df
                if tf in PLAN_TFS and self.config.plan is not None:
                    zone_df = self._plan_df(tf)
                    if zone_df is None:
                        remaining.append((zone, zid))
                        continue
                if self._try_place_setup(
                    zone, zone_df, zid,
                    bid=bid, ask=ask,
                    is_flipped_retrade=is_flipped_retrade,
                    timeframe=tf,
                ):
                    self._traded_zone_ids.add(zid)
                    active_count += 1
                    if plan is not None and plan.m5_priority:
                        busy_tfs.append(tf or self.config.ohlc_timeframe)
                    self.state.placed_setup_count += 1
                    logger.info(
                        f"setup placed from source={source_label} "
                        f"zone_id={zid}"
                    )
                    # Don't keep this entry on the queue.
                    continue
                # Placement didn't fire (gate deferred, dedup blocked,
                # SL/TP/lot rejected). Keep on the queue for next tick.
                remaining.append((zone, zid))
            if source_label == "pipeline":
                self._pending_pipeline_zones = remaining
            else:
                self._pending_flipped_zones = remaining

    def _persist_zone_if_new(
        self, zone: ValidatedZone, *, timeframe: str | None = None,
        kind: str | None = None,
    ) -> UUID | None:
        """Insert the zone row (status=CONFIRMED) if not already cached.

        Returns the row UUID on success or cache hit; ``None`` on
        Supabase failure (the zone is skipped for this iteration; a
        later detection will retry).
        """
        key = _zone_key_from_validated(zone)
        cached = self._persisted_zone_keys.get(key)
        if cached is not None:
            return cached
        try:
            zone_row = self.supabase.log_zone(_zone_to_input(zone, timeframe=timeframe, kind=kind))
            zone_id = UUID(str(zone_row["id"]))
        except Exception:
            logger.exception(
                f"log_zone failed for {zone.direction} "
                f"{zone.bottom:.2f}-{zone.top:.2f}; will retry next iteration"
            )
            return None
        self._persisted_zone_keys[key] = zone_id
        logger.info(
            f"zone persisted: id={zone_id} {zone.direction} "
            f"{zone.bottom:.2f}-{zone.top:.2f} formed_at={zone.formed_at}"
        )
        return zone_id

    # ------------------------------------------------------------------ #
    # SnD Flip trade side path (PR #38)
    # ------------------------------------------------------------------ #

    def _load_flipped_candidates(
        self, df: pd.DataFrame,
    ) -> list[tuple[ValidatedZone, UUID]]:
        """Load FLIPPED zones from DB and project each into a tradeable view.

        Each returned tuple is ``(synthesised_validated_zone, zone_id)``
        — the zone is already persisted (status=FLIPPED), so we don't
        re-insert; we just need its UUID to FK the setup to.

        Zones that have body-closed past the wrong side of the flipped
        direction since their ``flipped_at`` are filtered out — the
        flip premise has been broken, no trade.
        """
        try:
            flipped_zones = self.supabase.get_zones_by_status(["FLIPPED"])
        except Exception:
            logger.exception(
                "flipped trade detection: get_zones_by_status(['FLIPPED']) failed"
            )
            return []

        candidates: list[tuple[ValidatedZone, UUID]] = []
        for fz in flipped_zones:
            if fz.flipped_direction is None or fz.flipped_at is None:
                logger.warning(
                    f"flipped zone {fz.id} missing flipped_direction/flipped_at; "
                    f"DB CHECK should prevent this — skipping"
                )
                continue
            if flipped_zone_body_broken_since_flip(
                zone_top=float(fz.top),
                zone_bottom=float(fz.bottom),
                flipped_direction=fz.flipped_direction,
                flipped_at=pd.Timestamp(fz.flipped_at),
                df=df,
            ):
                logger.info(
                    f"flipped zone {fz.id} skipped: body-broken since flip"
                )
                continue
            view = _flipped_zone_as_validated(fz)
            candidates.append((view, fz.id))

        if candidates:
            logger.debug(
                f"flipped trade detection: {len(candidates)} candidate(s) "
                f"after body-break filter"
            )
        return candidates

    def _run_zone_lifecycle(self, df: pd.DataFrame, *, only: str | None = None) -> None:
        """Apply consumption / violation / flip detection to the last bar.

        Operates on the most recently closed M5 bar (``df.iloc[-1]``).
        Loads all non-terminal zones once per bar; transitions each in
        priority order (consumption → violation → flip) and persists
        the result. CONSUMED is fill-agnostic per design decision Q1.
        FLIP recomputes structure from the current df (option B from
        the design doc) so the BoS target reflects today's structure,
        not the swing recorded at zone formation.

        PR #58: FLIPPED zones now also undergo the consumption check
        (using ``flipped_direction`` to determine the retest side).
        Previously a wick into a flipped zone left it in FLIPPED
        status indefinitely — the dashboard kept advertising it as
        tradeable and the placement queue kept trying to fire on it
        even though the institutional liquidity that defined the
        flipped opportunity had already been triggered. Now the
        first wick correctly transitions FLIPPED → CONSUMED.
        Violation / re-flip transitions are NOT applied to already-
        flipped zones — the loader's body-broken-since-flip filter
        handles those cases by excluding them from the queue, and a
        flipped-zone re-flip isn't a state the strategy currently
        models.
        """
        if len(df) == 0:
            return
        last = df.iloc[-1]
        bar_high = float(last["high"])
        bar_low = float(last["low"])
        bar_close = float(last["close"])

        # Pull non-terminal zones we might transition. PR #58 adds
        # FLIPPED to the list so wicks into flipped zones get
        # transitioned to CONSUMED.
        try:
            zones = self.supabase.get_zones_by_status(
                ["CONFIRMED", "ACTIVE", "CONSUMED", "VIOLATED", "FLIPPED"],
            )
        except Exception:
            logger.exception("zone lifecycle: get_zones_by_status failed")
            return

        if self.config.plan is not None:
            # Claude's plan: M5 zones are checked on M5 candles, M1 zones
            # on M1 candles (``only`` = "M5" for the M5 pass, "M15" for M15).
            if only in PLAN_TFS:
                zones = [z for z in zones if _zone_tag(z) == only]
            else:
                zones = [z for z in zones if _zone_tag(z) not in PLAN_TFS]
        for z in zones:
            # PR #58: FLIPPED zones get their own narrow consumption-
            # only path. The retest direction is ``flipped_direction``,
            # not the original ``direction``. Once consumed, no further
            # transitions run (a flipped zone re-flipping isn't a
            # state the strategy models).
            if z.status == "FLIPPED":
                if z.flipped_direction is None:
                    # DB CHECK should prevent this — defensive skip.
                    continue
                flipped_ref = ZoneRef(
                    direction=z.flipped_direction,
                    top=float(z.top),
                    bottom=float(z.bottom),
                )
                if check_consumption(
                    flipped_ref, bar_high=bar_high, bar_low=bar_low,
                ):
                    self._safe_update_zone_status(z, "CONSUMED")
                continue

            ref = ZoneRef(
                direction=z.direction,
                top=float(z.top),
                bottom=float(z.bottom),
            )

            # 1. Consumption — any touch consumes (Q1). Only zones not
            # already CONSUMED/VIOLATED can transition here. CONSUMED
            # zones move on to the violation check below.
            if z.status in ("CONFIRMED", "ACTIVE"):
                if check_consumption(ref, bar_high=bar_high, bar_low=bar_low):
                    self._safe_update_zone_status(z, "CONSUMED")
                    # Status changed in this iteration; refresh local
                    # view so subsequent checks see the new state.
                    z = z.model_copy(update={"status": "CONSUMED"})

            # 2. Violation — body close past the wrong-side bound.
            # Reachable from CONFIRMED (gap-through), ACTIVE (rare),
            # or CONSUMED (the common path: touch then break).
            if z.status in ("CONFIRMED", "ACTIVE", "CONSUMED"):
                if check_violation(ref, bar_close=bar_close):
                    self._safe_update_zone_status(z, "VIOLATED")
                    z = z.model_copy(update={"status": "VIOLATED"})

            # 3. Flip — only meaningful on VIOLATED zones. The flip
            # detector scans forward from the violation bar; here the
            # violation just happened, so violation_index = last bar.
            if z.status == "VIOLATED":
                violation_index = len(df) - 1
                flip = check_flip(ref, df, violation_index)
                if flip.flipped:
                    self._safe_update_zone_status(
                        z, "FLIPPED",
                        flipped_direction=flip.new_direction,
                    )

    def _safe_update_zone_status(
        self,
        zone: Zone,
        new_status: str,
        *,
        flipped_direction: str | None = None,
    ) -> None:
        """Persist a zone transition; log + swallow on failure.

        Single zone's failure shouldn't poison the rest of the loop.
        Also logs the transition at INFO so the operator can see the
        full lifecycle in bot_logs / loguru output.
        """
        try:
            self.supabase.update_zone_status(
                zone.id,
                new_status,  # type: ignore[arg-type]
                flipped_direction=flipped_direction,  # type: ignore[arg-type]
            )
            log_transition(
                str(zone.id), zone.status, new_status,  # type: ignore[arg-type]
            )
        except Exception:
            logger.exception(
                f"zone lifecycle: update_zone_status failed for {zone.id} "
                f"({zone.status} → {new_status})"
            )

    def _has_clear_bos(self, zone: ValidatedZone, df: pd.DataFrame, zone_id: UUID) -> bool:
        """Clear BOS (15 Dec 2026, Tommy): an M5 W / M zone waits until an
        M5 candle has closed beyond the wick of the bigger recent swing.
        The zone stays queued and is checked again on each new candle."""
        if zone_id in self._clear_bos_ok:
            return True
        if df is None or len(df) == 0:
            return True
        if zone_id not in self._clear_bos:
            level = clear_bos_level(zone, df, self.config.m5_clear_bos_frac)
            since = zone.broken_swing.time if level is not None else None
            self._clear_bos[zone_id] = (level, since)
            if level is not None:
                logger.info(
                    f"clear BOS: {zone.direction} zone {zone.bottom:.2f}-{zone.top:.2f} "
                    f"needs an M5 close {'below' if zone.direction == 'SELL' else 'above'} "
                    f"{level:.2f}"
                )
        level, since = self._clear_bos[zone_id]
        if level is None:
            self._clear_bos_ok.add(zone_id)
            return True
        if closed_beyond(zone, df, level, since):
            self._clear_bos_ok.add(zone_id)
            self._clear_bos.pop(zone_id, None)
            logger.info(
                f"clear BOS: {zone.direction} zone {zone.bottom:.2f}-{zone.top:.2f} "
                f"M5 closed beyond {level:.2f}, zone can trade"
            )
            return True
        self._clear_bos[zone_id] = (level, df.index[-1])
        return False

    def _m5_wide_sl(self, zone: ValidatedZone, levels: TradeLevels,
                    timeframe: str | None, second: bool = False) -> float | None:
        """The wider M5 stop (``m5_sl_zone_pct`` past the far edge, never
        closer than ``levels.sl``), or None when off / not an M5 zone / it
        wouldn't move the stop. A zone's second trade on M5 uses
        ``m5_second_touch_sl_pct`` when set (29 Dec 2026)."""
        pct = self.config.m5_sl_zone_pct
        if second and timeframe == "M5" and self.config.m5_second_touch_sl_pct is not None:
            pct = self.config.m5_second_touch_sl_pct
        if pct is None or (timeframe or self.config.ohlc_timeframe) not in PLAN_TFS:
            return None
        h = float(zone.top) - float(zone.bottom)
        if zone.direction == "BUY":
            sl = round(min(float(zone.bottom) - pct * h, float(levels.sl)), 2)
        else:
            sl = round(max(float(zone.top) + pct * h, float(levels.sl)), 2)
        return None if sl == float(levels.sl) else sl

    def _m1_wide_levels(self, zone: ValidatedZone, df: pd.DataFrame,
                        timeframe: str | None) -> TradeLevels | None:
        """Levels with the M1 SL ``m1_sl_zone_pct`` past the zone, or None
        when that's off / not an M1 zone."""
        pct = self.config.m1_sl_zone_pct
        if pct is None or not self.config.levels.enabled:
            return None
        if (timeframe or self.config.ohlc_timeframe) != "M1":
            return None
        # Exactly ``pct`` past the zone (no swing push), as backtested.
        return compute_levels(zone, df, replace(self.config.levels, sl_zone_pct=pct,
                                                swing_adjust=False))

    def _m1_weak_leg_out(self, zone: ValidatedZone, timeframe: str | None,
                         is_flipped_retrade: bool = False) -> float | None:
        """The leg out in zone heights when an M1 W / M zone's is below
        ``m1_min_leg_out`` (so it shouldn't trade), else None."""
        if self.config.m1_min_leg_out is None or is_flipped_retrade:
            return None
        if (timeframe or self.config.ohlc_timeframe) != "M1":
            return None
        if self._fvg_levels_for(zone) is not None:
            return None
        leg = getattr(getattr(zone, "source_pattern", None), "impulse_after", None)
        height = float(zone.top) - float(zone.bottom)
        if leg is None or height <= 0:
            return None
        out = float(leg.range_size) / height
        return out if out < self.config.m1_min_leg_out else None

    def _try_place_setup(
        self, zone: ValidatedZone, ohlc_df: pd.DataFrame, zone_id: UUID,
        *,
        bid: float, ask: float,
        is_flipped_retrade: bool = False,
        timeframe: str | None = None,
    ) -> bool:
        """Compute SL + TP1 + lot size, validate, place orders.

        ``zone_id`` is supplied by the caller — the zone row was already
        inserted (or looked up from cache) by ``_persist_zone_if_new``
        before we got here. Setup row FKs to it.

        ``bid`` / ``ask`` are the current tick prices, used by the
        price-vs-zone gate to skip setups when price hasn't reached
        the planned Layer 1 entry yet. (Bug 2 fix.)

        ``is_flipped_retrade`` flags the SnD Flip side path (PR #45):
        the candidate comes from a status='FLIPPED' zone whose
        ``flipped_direction`` is being traded. Dedup is skipped for
        these because the dedup re-trade guard reliably trips on the
        previously-violated counter-direction zone at the same price
        band (which is what the original demand/supply broke to form),
        even though that's not the same physical zone. The flipped
        path has its own safety guard
        (``flipped_zone_body_broken_since_flip``) plus the FLIPPED →
        ACTIVE transition that pops the zone off the flipped queue
        after placement.

        Returns True iff ``order_manager.place_layered_orders`` reported
        ``PLACED`` (not FAILED, not SKIPPED-via-gap).
        """
        # Claude's plan: an M5 zone uses the M5 bot's zone settings.
        pcfg = self.strategy_pipeline_config
        if timeframe == "M5" and self.config.plan is not None:
            pcfg = self.config.plan.m5_pipeline
        elif timeframe == "M15" and self.config.plan is not None:
            pcfg = self.config.plan.m15_pipeline
        # 0. Dedup — skip if a CONFIRMED/ACTIVE/CONSUMED/VIOLATED/FLIPPED
        # zone with overlapping bounds already exists (within the
        # freshness window). PR #59 added CONFIRMED + ACTIVE to the
        # check; previously only the dead-zone statuses blocked, so
        # the bot could fire multiple setups on the same band when
        # the pipeline kept re-detecting the same structural zone
        # across consecutive M5 closes with shifting ``formed_at``.
        # ``zone_id`` is excluded from the overlap scan so the
        # candidate doesn't dedup against itself.
        if not is_flipped_retrade and zone_id in self._traded_zone_ids:
            logger.info(
                f"new setup skipped: zone {zone.direction} "
                f"{zone.bottom:.2f}-{zone.top:.2f} already traded"
            )
            return False
        if zone_id in self._low_reward_zone_ids or zone_id in self._small_stop_zone_ids:
            return False
        if self.config.m1_zones_paused and timeframe == "M1":
            if zone_id not in self._low_reward_zone_ids:
                self._low_reward_zone_ids.add(zone_id)
                logger.info(
                    f"new setup skipped: {zone.direction} M1 zone {zone.bottom:.2f}-"
                    f"{zone.top:.2f} (M1 zones paused, M5 only)"
                )
            return False
        weak_out = self._m1_weak_leg_out(zone, timeframe, is_flipped_retrade)
        if weak_out is not None:
            self._low_reward_zone_ids.add(zone_id)
            logger.info(
                f"new setup skipped: {zone.direction} M1 zone {zone.bottom:.2f}-"
                f"{zone.top:.2f} leg out only {weak_out:.2f} zone heights "
                f"(needs {self.config.m1_min_leg_out:g})"
            )
            return False
        if (timeframe in PLAN_TFS and self.config.m5_clear_bos_frac
                and not self._has_clear_bos(zone, ohlc_df, zone_id)):
            return False
        fvg_levels = self._fvg_levels_for(zone)
        if (
            not is_flipped_retrade
            and fvg_levels is None
            and self.config.enable_old_zone_dedup
            and self._zone_already_used(zone, candidate_zone_id=zone_id)
        ):
            logger.info(
                f"new setup skipped: zone {zone.direction} "
                f"{zone.bottom:.2f}-{zone.top:.2f} overlaps an existing "
                f"recent zone"
            )
            return False

        # 0-stacked: this zone is already the outer half of a placed
        # stacked setup; its layer 2 limit covers it.
        if _stack_key(zone) in self._stacked_outer_keys:
            logger.info(
                f"new setup skipped: {zone.direction} zone "
                f"{zone.bottom:.2f}-{zone.top:.2f} is the outer zone of a "
                f"stacked setup"
            )
            return False

        # 0a. PR #48: zone-visibility gate (pipeline path only).
        # Refuse to place a fresh setup if any candle since formation
        # has bodied through the zone — the zone has been obscured /
        # is no longer respected by price. The flipped path keeps its
        # own existing safety guard
        # (``flipped_zone_body_broken_since_flip``) so we skip this
        # check for flipped retrades.
        # 23 Nov 2026: with Fendi freshness bodies closing into the zone
        # don't kill it (the pipeline's freshness rule decides).
        fendi = getattr(self.strategy_pipeline_config, "freshness", "first_touch") == "fendi"
        if not is_flipped_retrade and not fendi:
            bodies = count_bodies_through_zone(
                ohlc_df,
                zone_top=zone.top,
                zone_bottom=zone.bottom,
                since_time=pd.Timestamp(zone.formed_at),
            )
            if bodies >= 1:
                logger.info(
                    f"new setup skipped: zone {zone.direction} "
                    f"{zone.bottom:.2f}-{zone.top:.2f} is obscured "
                    f"({bodies} candle(s) bodied through since "
                    f"formed_at={zone.formed_at})"
                )
                return False

        # 0b. Price-vs-zone gate (Bug 2 fix). Don't place Layer 1 as a
        # market order if current price hasn't reached the zone yet —
        # we'd fill at the wrong price (potentially many points away
        # from the planned Layer 1 entry). Skip this iteration; the
        # next M5 close re-evaluates.
        #
        # * BUY  Layer 1 = zone.top.  Fires when price drops in from
        #        above → bid must be ≤ zone.top.
        # * SELL Layer 1 = zone.bottom. Fires when price rises in from
        #        below → ask must be ≥ zone.bottom.
        #
        # Overshoot (23 Nov 2026): price already past the FAR edge (BUY ask
        # under zone.bottom, SELL bid over zone.top, beyond the gap
        # tolerance). A market order would fill outside the zone and be
        # closed straight away by ``_detect_gap_through`` (paying the
        # spread), so don't fire: wait for price to come back in.
        tol = self.order_manager_config.gap_tolerance_dollars
        if (zone.direction == "BUY" and ask < zone.bottom - tol) or (
            zone.direction == "SELL" and bid > zone.top + tol
        ):
            self._note_waiting_zone(zone)
            far = (f"ask {ask:.2f} below zone.bottom" if zone.direction == "BUY"
                   else f"bid {bid:.2f} above zone.top")
            self._log_defer(
                zone, "gap",
                f"new setup deferred: {zone.direction} zone {zone.bottom:.2f}-"
                f"{zone.top:.2f}, current {far} (past the far side); "
                f"not firing into a gap",
            )
            return False
        if zone.direction == "BUY" and bid > zone.top:
            self._note_waiting_zone(zone)
            self._log_defer(
                zone, "retest",
                f"new setup deferred: BUY zone {zone.bottom:.2f}-"
                f"{zone.top:.2f}, current bid {bid:.2f} above zone.top; "
                f"waiting for price to retest",
            )
            return False
        if zone.direction == "SELL" and ask < zone.bottom:
            self._note_waiting_zone(zone)
            self._log_defer(
                zone, "retest",
                f"new setup deferred: SELL zone {zone.bottom:.2f}-"
                f"{zone.top:.2f}, current ask {ask:.2f} below zone.bottom; "
                f"waiting for price to retest",
            )
            return False

        # 0b2. Spread filter (Nov 2026): don't open into a wide spread.
        if self._xautism_risk_on():
            spread = ask - bid
            if spread > self.config.risk.max_spread:
                logger.info(
                    f"new setup deferred: spread {spread:.2f} > "
                    f"{self.config.risk.max_spread:.2f} ({zone.direction} zone "
                    f"{zone.bottom:.2f}-{zone.top:.2f}, bid {bid:.2f} ask {ask:.2f})"
                )
                return False

        # 0c. Direction gate (Nov 2026): with the trend on the bot's own
        # chart (M5 bot: M5, M1 bot: M1, since 12 Nov 2026), or against it
        # only when the zone sits inside / touches a fresh higher-timeframe
        # zone in the same direction (H1 / M15). Runs after the price gate so it's only computed
        # when price is actually at the zone.
        if self.config.direction_gate.enabled:
            decision = check_direction(
                direction=zone.direction,
                zone_bottom=float(zone.bottom),
                zone_top=float(zone.top),
                # Closed candles only: the last row is still forming, and
                # the trend only changes on a candle CLOSE.
                df_m5=ohlc_df.iloc[:-1] if len(ohlc_df) > 1 else ohlc_df,
                config=self.config.direction_gate,
                pipeline_cfg=pcfg,
            )
            if not decision.allowed:
                logger.info(
                    f"new setup skipped: {zone.direction} zone "
                    f"{zone.bottom:.2f}-{zone.top:.2f} {decision.reason}"
                )
                return False
            logger.info(
                f"direction gate passed: {zone.direction} zone "
                f"{zone.bottom:.2f}-{zone.top:.2f} {decision.reason}"
            )

        # 0d. H1 trend (24 Nov 2026, M5 bot): M5 W / M zones only trade with
        # the H1 trend (last closed H1 close vs its 50 EMA).
        period = self.config.h1_trend_ema_period
        if (period and fvg_levels is None
                and (timeframe or self.config.ohlc_timeframe) in PLAN_TFS):
            trend = h1_ema_trend(ohlc_df.iloc[:-1] if len(ohlc_df) > 1 else ohlc_df, period)
            if not h1_trend_allows(zone.direction, trend):
                msg = (f"new setup skipped: {zone.direction} zone "
                       f"{zone.bottom:.2f}-{zone.top:.2f} against the H1 trend "
                       f"({trend}, {period} EMA)")
                if self._h1_skip_logged.get(zone_id) != msg:
                    self._h1_skip_logged[zone_id] = msg
                    logger.info(msg)
                return False

        # 0e. Steep approach WATCH (22 Dec 2026): price charging into an M5
        # zone (9+ of the last 12 closed M5 candles moving toward it). Logged
        # only; the trade carries on exactly as before.
        steep = self.config.m5_steep_watch
        if (steep and fvg_levels is None and zone_id not in self._steep_logged
                and (timeframe or self.config.ohlc_timeframe) == "M5"):
            try:
                n = steep_approach_count(ohlc_df, zone.direction)
                if n is not None and n >= steep:
                    self._steep_logged.add(zone_id)
                    log_steep_watch(self.config, zone, zone_id, n, bid, ask)
            except Exception:  # noqa: BLE001 - watching must never stop a trade
                logger.exception("steep watch: logging failed")

        # 1. SL — zone-bound formula (loosened-rules PR).
        sp_cfg = StrongPointConfig(
            sl_buffer_points=self.sl_manager_config.sl_buffer_points,
        )
        sl_price = compute_sl_price(zone, sp_cfg)

        entry_price = zone.top if zone.direction == "BUY" else zone.bottom

        # 1a. XAUTISM levels (Nov 2026): SL 30% of the zone past the far
        # edge, pushed beyond a swing that sits just past it; TP1 at the
        # zone's first BOS less a spread buffer.
        levels: TradeLevels | None = None
        if fvg_levels is not None:
            # FVG: the entry / SL / TP worked out when the FVG was found
            # (human: middle of the gap, past the sweep, next liquidity).
            levels = fvg_levels
        elif self.config.levels.enabled:
            levels = compute_levels(zone, ohlc_df, self._levels_cfg(timeframe))
        # The normal (30%) SL: the minimum stop / reward checks use it even
        # when M1 zones take a wider stop (m1_sl_zone_pct).
        check_sl: float | None = None
        if levels is not None and fvg_levels is None:
            wide = self._m1_wide_levels(zone, ohlc_df, timeframe)
            if wide is not None:
                check_sl = levels.sl
                logger.info(
                    f"M1 SL at {self.config.m1_sl_zone_pct:.0%} of the zone: "
                    f"{levels.sl:.2f} -> {wide.sl:.2f}"
                )
                levels = wide
            second = (isinstance(self._traded_zone_ids, TradedZones)
                      and self._traded_zone_ids.count.get(zone_id, 0) >= 1)
            wide5 = self._m5_wide_sl(zone, levels, timeframe, second)
            if wide5 is not None:
                check_sl = levels.sl
                pct_used = (self.config.m5_second_touch_sl_pct
                            if second and timeframe == "M5" and self.config.m5_second_touch_sl_pct
                            else self.config.m5_sl_zone_pct)
                logger.info(
                    f"M5 SL at {pct_used:.0%} of the zone{' (second touch)' if second else ''}: "
                    f"{levels.sl:.2f} -> {wide5:.2f} (TP stays at the {levels.sl:.2f} stop's)"
                )
                levels = replace(levels, sl=wide5)
        if levels is not None:
            sl_price = levels.sl
            entry_price = levels.entry
            logger.info(
                f"levels: {zone.direction} entry={levels.entry:.2f} "
                f"sl={levels.sl:.2f} ({levels.sl_method}"
                f"{'' if levels.swing_price is None else f' swing {levels.swing_price:.2f}'}) "
                f"tp1={levels.tp1}"
            )
        # 1b. Stacked (Nov 2026): fresh zone just past this one → split
        # the layers across both, one SL 30 % past the outer zone.
        stack: StackedPlan | None = None
        if (
            self.config.xautism_entries.enabled
            and self.config.stacked.enabled
            and not is_flipped_retrade
        ):
            stack = stacked_plan(zone, self._stack_candidates, self.config.stacked)
            if stack is not None:
                sl_price = stack.sl
                check_sl = None
                logger.info(
                    f"stacked: {zone.direction} {zone.bottom:.2f}-{zone.top:.2f} "
                    f"+ {stack.outer_timeframe} zone "
                    f"{stack.outer_bottom:.2f}-{stack.outer_top:.2f} "
                    f"(gap {stack.gap_points:.2f}); layer 2 limit "
                    f"@ {stack.outer_entry:.2f}, sl={stack.sl:.2f}"
                )

        sl_validation = self.sl_manager.validate_sl_distance(
            entry_price=entry_price,
            sl_price=sl_price,
            direction=zone.direction,
        )
        if not sl_validation.is_valid:
            logger.warning(
                f"new setup skipped: SL validation failed — "
                f"{sl_validation.error}"
            )
            return False
        # 1b. Minimum stop (14 Dec 2026, Tommy): skip a zone whose SL is
        # under ``min_sl_points`` from the entry. Live 24 Nov - 14 Dec: stops
        # under 4 pts won 39% on FTMO (-£91); a year's backtest kept the
        # profit and cut the worst drawdown from -£2,211 to -£1,257.
        min_sl = self._min_sl_points(timeframe)
        if min_sl:
            sl_pts = abs(float(entry_price) - float(sl_price if check_sl is None else check_sl))
            if sl_pts < min_sl:
                self._small_stop_zone_ids.add(zone_id)
                logger.info(
                    f"new setup skipped: {zone.direction} zone "
                    f"{zone.bottom:.2f}-{zone.top:.2f} SL {float(sl_price):.2f} only "
                    f"{sl_pts:.2f} pts from entry {float(entry_price):.2f} "
                    f"(needs {min_sl:g})"
                )
                return False

        # 2. TP chain (PR #41): TP1 from L1 entry, TP2 from TP1, TP3
        # from TP2. TP1 is required — skip the setup if no peak. TP2
        # / TP3 are best-effort; NULLs are recomputed by tp_manager
        # at the previous layer's TP hit. Q-B decision: a layer with
        # no TP rides on the cascaded SL until external close.
        lookback = pcfg.tp1_local_peak_lookback_bars
        if levels is not None and levels.tp1 is not None:
            tp1_price = levels.tp1
        else:
            # No BOS level on the zone (e.g. flipped zones, or levels
            # disabled): fall back to the nearest local peak / low.
            tp1_price = find_nearest_local_peak(
                ohlc_df,
                entry_price=entry_price,
                direction=zone.direction,
                lookback_bars=lookback,
            )
        if tp1_price is None:
            logger.info(
                f"new setup skipped: no local "
                f"{'peak' if zone.direction == 'BUY' else 'low'} "
                f"within {lookback} "
                f"bars {'above' if zone.direction == 'BUY' else 'below'} "
                f"entry {entry_price:.2f}"
            )
            return False
        # 2b. Minimum reward (24 Nov 2026): skip a W / M zone whose TP is
        # closer to the entry than ``min_reward_frac`` (M5 zones) /
        # ``min_reward_frac_m1`` (M1 zones) of the SL distance.
        # 26 Dec 2026: not for a flip zone, whose BOS (the old zone breaking)
        # sits right by the zone; it trades the 2R TP.
        is_flip = bool(getattr(getattr(zone.refined_zone, "source_pattern", None), "is_flip", False))
        frac = None if is_flip else (self.config.min_reward_frac_m1
                if (timeframe or self.config.ohlc_timeframe) == "M1"
                else self.config.min_reward_frac)
        if frac and fvg_levels is None:
            reward = abs(tp1_price - entry_price)
            risk_pts = abs(entry_price - (sl_price if check_sl is None else check_sl))
            if reward < frac * risk_pts:
                self._low_reward_zone_ids.add(zone_id)
                logger.info(
                    f"new setup skipped: {zone.direction} zone "
                    f"{zone.bottom:.2f}-{zone.top:.2f} TP {tp1_price:.2f} only "
                    f"{reward:.2f} pts from entry {entry_price:.2f} for "
                    f"{risk_pts:.2f} pts of risk (needs {frac:g} x)"
                )
                return False
        # 2b1. M5 TP at a multiple of the risk (17 Dec 2026, Tommy): after the
        # minimum reward check (which still uses the BOS TP), M5 W / M zones
        # take TP1 at ``m5_tp_r`` x the SL distance from the entry.
        if (self.config.m5_tp_r and fvg_levels is None
                and (timeframe or self.config.ohlc_timeframe) in PLAN_TFS):
            # The normal stop's distance (check_sl when the M5 stop is wider,
            # 20 Dec 2026), so a wider stop doesn't push the TP further out.
            risk_pts = abs(float(entry_price) - float(sl_price if check_sl is None else check_sl))
            d = 1 if zone.direction == "BUY" else -1
            tp_r, why = self.config.m5_tp_r, ""
            if self.config.m5_busy_tp_r and (timeframe or self.config.ohlc_timeframe) == "M5":
                busy = self._m5_busy()
                if busy is not None:
                    tp_r = self.config.m5_busy_tp_r
                    why = (f" (busy market: last 2 h range {busy[0]:.2f} > "
                           f"{busy[1]:.2f}, the top quarter of the past 20 days)")
            new_tp = round(float(entry_price) + d * tp_r * risk_pts, 2)
            logger.info(
                f"M5 TP at {tp_r:g}R{why}: {float(tp1_price):.2f} -> {new_tp:.2f}"
            )
            tp1_price = new_tp
        # 2b2. Live-spread TP (11 Dec 2026, Tommy): bring TP1 closer by the
        # spread right now, buys and sells, so the broker's spread can't
        # stop it filling at the level price usually turns at. The minimum
        # reward check above still uses the BOS-based TP, so the same
        # zones get traded; the spread check below uses the moved TP, so a
        # win still covers the spread.
        if self.config.tp_live_spread:
            spread_now = max(float(ask) - float(bid), 0.0)
            moved = tp_with_live_spread(zone.direction, float(tp1_price), spread_now)
            logger.info(
                f"TP moved closer by the {spread_now:.2f} spread: "
                f"{float(tp1_price):.2f} -> {moved:.2f}"
            )
            tp1_price = moved
        # 2c. Bug fix (26 Nov 2026): never place a trade whose TP1 can't
        # cover the spread. On FTMO (~0.4 spread) an M1 sell was placed at
        # 3572.19 with TP1 3572.20, on the wrong side of the entry, so even
        # a "win" lost money. Not remembered: if the spread narrows, the
        # zone can still trade.
        spread = max(float(ask) - float(bid), 0.0)
        reward = (float(tp1_price) - float(entry_price) if zone.direction == "BUY"
                  else float(entry_price) - float(tp1_price))
        if reward < spread:
            msg = (f"new setup skipped: {zone.direction} zone "
                   f"{zone.bottom:.2f}-{zone.top:.2f} TP {float(tp1_price):.2f} is "
                   f"{reward:+.2f} pts from entry {float(entry_price):.2f}, doesn't cover "
                   f"the {spread:.2f} spread")
            if self._spread_skip_logged.get(zone_id) != msg:
                self._spread_skip_logged[zone_id] = msg
                logger.info(msg)
            return False
        if self.config.xautism_entries.enabled:
            return self._place_xautism(
                zone, zone_id, entry_price=entry_price,
                sl_price=sl_price, tp1_price=tp1_price, stack=stack,
                timeframe=timeframe,
            )

        tp2_price = find_nearest_local_peak(
            ohlc_df,
            entry_price=tp1_price,
            direction=zone.direction,
            lookback_bars=lookback,
        )
        tp3_price = (
            find_nearest_local_peak(
                ohlc_df,
                entry_price=tp2_price,
                direction=zone.direction,
                lookback_bars=lookback,
            ) if tp2_price is not None else None
        )

        # 3. Lot size.
        try:
            balance = self.mt5.get_balance()
        except Exception:
            logger.exception("new setup: get_balance failed; skipping zone")
            return False
        lot_result = calculate_lot_size(
            balance=balance,
            entry_price=entry_price,
            sl_price=sl_price,
            config=self.sizing_config,
        )
        if lot_result.lot_size <= 0:
            logger.warning(
                f"new setup skipped: zero lot size ({lot_result.reason})"
            )
            return False

        # 4. Place orders. (Zone row already persisted by
        # ``_persist_zone_if_new``; ``zone_id`` was passed in.)
        try:
            result = place_layered_orders(
                zone, zone_id,
                lot_size=lot_result.lot_size,
                sl_price=sl_price,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp3_price=tp3_price,
                mt5=self.mt5,
                supabase=self.supabase,
                tracker=self.position_tracker,
                config=self.order_manager_config,
            )
        except Exception:
            logger.exception("new setup: place_layered_orders raised")
            return False

        if result.status == "PLACED":
            # New setup written to Supabase via order_manager — that
            # path bypasses position_tracker, so the active-setups
            # cache won't see the new row until its TTL expires.
            # Invalidate now so entry_trigger picks it up on the next
            # tick rather than waiting up to 5 s.
            self.position_tracker.invalidate_active_setups_cache()
            logger.info(
                f"new setup placed: id={result.setup_id} "
                f"direction={zone.direction} "
                f"layer1_ticket={result.layer_1_ticket} "
                f"sl={result.sl_price} tp1={result.tp1_price}"
            )
            return True
        logger.warning(
            f"new setup not placed: status={result.status} "
            f"errors={result.error_messages}"
        )
        return False

    def _xautism_risk_on(self) -> bool:
        return self.config.risk.enabled and self.config.xautism_entries.enabled

    def _loss_per_lot(self, direction: str, entry: float, sl: float) -> float:
        """Account-currency loss for 1.0 lot entry→SL (broker-priced,
        falling back to $100 per point per lot on gold)."""
        try:
            v = self.mt5.calc_loss_per_lot(self.config.symbol, direction, entry, sl)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        except Exception:
            logger.exception("sizing: calc_loss_per_lot failed; using USD fallback")
        return abs(entry - sl) * 100.0

    def _risk_now(self) -> RiskConfig:
        """The risk settings in £ right now. Fixed-£ (M5 bot) is returned
        as is; % of balance (M1 bot) is worked out from the live balance."""
        cfg = self.config.risk
        if cfg.risk_pct is not None or cfg.max_daily_loss_pct is not None:
            try:
                balance = self.mt5.get_balance()
            except Exception:
                logger.exception("risk: get_balance failed; using fixed £ settings")
            else:
                cfg = effective_risk(cfg, balance)
        breaker = getattr(self, "_plan_breaker", None)
        if self.config.plan is not None and breaker is not None:
            mult = breaker.multiplier(self.mt5)
            if mult != 1.0:
                cfg = replace(cfg, risk_per_trade=cfg.risk_per_trade * mult)
        return cfg

    def _risk_for(self, timeframe: str | None) -> RiskConfig:
        """``_risk_now`` for a trade on this timeframe: Claude's plan M5
        trades risk ``plan.m5_risk_mult`` times the £ per trade."""
        cfg = self._risk_now()
        plan = self.config.plan
        if plan is not None and timeframe in PLAN_TFS and plan.m5_risk_mult != 1.0:
            cfg = replace(cfg, risk_per_trade=cfg.risk_per_trade * plan.m5_risk_mult)
        return cfg

    def _place_xautism(
        self, zone: ValidatedZone, zone_id: UUID, *,
        entry_price: float, sl_price: float, tp1_price: float,
        stack: StackedPlan | None = None,
        timeframe: str | None = None,
    ) -> bool:
        """0.01 first touch now; the rest as a layer 2 broker stop (or,
        stacked, a limit at the outer zone)."""
        xc = self.config.xautism_entries
        if timeframe == "M5" and self.config.plan is not None:
            # Claude's plan: M5 trades get the M5 runner (75/25, 4 pt trail).
            xc = self.config.plan.m5_entries
        elif timeframe == "M15" and self.config.plan is not None:
            # 26 Dec 2026: M15 trades, the same runner with scaled points.
            xc = self.config.plan.m15_entries
        # Stacked: the main size goes in at the outer zone.
        layer2_entry = stack.outer_entry if stack is not None else entry_price
        layer2_lots: float | None = None
        if self.config.risk.enabled:
            risk_cfg = self._risk_for(timeframe)
            lots = split_lots(
                risk=risk_cfg.risk_per_trade,
                layer1_entry=entry_price,
                layer2_entry=layer2_entry,
                sl=sl_price,
                loss_per_lot=lambda e, sl, d=zone.direction: self._loss_per_lot(d, e, sl),
                first_touch_lots=xc.first_touch_lots,
                lot_step=self.config.risk.lot_step,
                max_lot=self.config.risk.max_lot,
            )
            layer2_lots = lots.layer2
            total_lots = round(lots.layer1 + lots.layer2, 2)
            logger.info(
                f"sizing: risk {risk_cfg.risk_per_trade:.0f} → "
                f"L1 {lots.layer1} + L2 {lots.layer2} lots "
                f"(actual risk {lots.risk:.2f})"
            )
        else:
            try:
                balance = self.mt5.get_balance()
            except Exception:
                logger.exception("new setup: get_balance failed; skipping zone")
                return False
            lot_result = calculate_lot_size(
                balance=balance,
                entry_price=layer2_entry,
                sl_price=sl_price,
                config=self.sizing_config,
            )
            if lot_result.lot_size <= 0:
                logger.warning(
                    f"new setup skipped: zero lot size ({lot_result.reason})"
                )
                return False
            total_lots = lot_result.lot_size
        try:
            result = place_xautism_orders(
                zone, zone_id,
                total_lots=total_lots,
                layer2_lots=layer2_lots,
                runner_keep_frac=xc.runner_keep_frac if xc.runner_enabled else None,
                sl_price=sl_price,
                tp1_price=tp1_price,
                first_touch_lots=xc.first_touch_lots,
                lot_step=xc.lot_step,
                stacked=stack,
                mt5=self.mt5,
                supabase=self.supabase,
                tracker=self.position_tracker,
                config=self.order_manager_config,
            )
        except Exception:
            logger.exception("new setup: place_xautism_orders raised")
            return False
        if result.status == "PLACED":
            self.position_tracker.invalidate_active_setups_cache()
            self.daily_risk.register(result.layer_1_ticket, result.setup_id)
            self.daily_risk.invalidate()
            if timeframe and result.setup_id is not None:
                self._setup_tf[str(result.setup_id)] = timeframe
            if stack is not None:
                self._stacked_outer_keys.add((
                    zone.direction,
                    round(stack.outer_top, 2),
                    round(stack.outer_bottom, 2),
                ))
            logger.info(
                f"new XAUTISM setup placed: id={result.setup_id} "
                + (f"tf={timeframe} " if self.config.plan is not None and timeframe else "")
                + f"direction={zone.direction} "
                f"layer1_ticket={result.layer_1_ticket} "
                f"sl={result.sl_price} tp1={result.tp1_price}"
            )
            return True
        logger.warning(
            f"new setup not placed: status={result.status} "
            f"errors={result.error_messages}"
        )
        if any("GAP_THROUGH" in str(e) for e in (result.error_messages or [])):
            # 23 Nov 2026: a fill that gapped through the zone uses the zone
            # up. Retrying would open and close again every tick (19 times
            # in 27 s on Claude FTMO), paying the spread each time.
            # 26 Dec 2026: no second touch on it either.
            if isinstance(self._traded_zone_ids, TradedZones):
                self._traded_zone_ids.use_up(zone_id)
            else:
                self._traded_zone_ids.add(zone_id)
            logger.warning(
                f"zone {zone_id} used: Layer 1 gapped through it; not retrying"
            )
        return False

    # ------------------------------------------------------------------ #
    # Per-layer TP recompute (PR #41, Q-C: only when NULL)
    # ------------------------------------------------------------------ #

    def _maybe_recompute_next_tp(
        self, setup: Setup, closed_layer_number: int,
    ) -> None:
        """Recompute ``planned_tp{N+1}_price`` if NULL on the setup row.

        Called by the main loop after ``tp_manager`` reports a layer
        close with ``needs_next_tp_recompute=True``. Reference price
        for the search is the **just-closed layer's TP**, so the new
        peak is guaranteed to be strictly above (BUY) / below (SELL)
        the previous one. If no peak exists in the current df, the
        slot stays NULL and the corresponding layer rides on the
        cascaded SL until external close (Q-B decision).
        """
        if closed_layer_number >= 3:
            return  # no TP4

        next_layer = closed_layer_number + 1
        # Reference = the layer that just closed at its TP price.
        if closed_layer_number == 1:
            reference = float(setup.planned_tp1_price)
        elif closed_layer_number == 2:
            if setup.planned_tp2_price is None:
                # Defensive: TP2 was the layer that fired, so it
                # should be set. Nothing to recompute against.
                return
            reference = float(setup.planned_tp2_price)
        else:  # closed_layer_number == 3 (handled above)
            return

        df: pd.DataFrame | None = getattr(self, "_latest_ohlc", None)
        if df is None or len(df) == 0:
            logger.warning(
                f"tp recompute: no OHLC available for setup {setup.id}"
            )
            return

        new_tp = find_nearest_local_peak(
            df,
            entry_price=reference,
            direction=setup.direction,
            lookback_bars=self.strategy_pipeline_config.tp1_local_peak_lookback_bars,
        )
        if new_tp is None:
            logger.info(
                f"tp recompute: no local "
                f"{'peak' if setup.direction == 'BUY' else 'low'} "
                f"above reference {reference:.2f} for setup {setup.id} "
                f"layer {next_layer} — layer rides cascaded SL"
            )
            return

        field = f"planned_tp{next_layer}_price"
        try:
            self.supabase.update_setup(setup.id, **{field: Decimal(str(new_tp))})
            logger.info(
                f"tp recompute: setup={setup.id} {field}={new_tp:.2f} "
                f"(reference={reference:.2f})"
            )
        except Exception:
            logger.exception(
                f"tp recompute: persist failed for setup {setup.id} {field}"
            )

    # ------------------------------------------------------------------ #
    # Heartbeat / observability
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Phone dashboard (Nov 2026)
    # ------------------------------------------------------------------ #

    def _log_defer(self, zone: ValidatedZone, reason: str, msg: str) -> None:
        """Log a 'new setup deferred' line once per zone and reason, then
        again only every 10 min while it keeps waiting."""
        logged = getattr(self, "_defer_logged", None)
        if logged is None:
            logged = self._defer_logged = {}
        key = (zone.direction, round(float(zone.top), 2), round(float(zone.bottom), 2))
        now = time.monotonic()
        last = logged.get(key)
        if last is not None and last[0] == reason and now - last[1] < 600.0:
            return
        if len(logged) > 500:
            logged.clear()
        logged[key] = (reason, now)
        logger.info(msg)

    def _note_waiting_zone(self, zone: ValidatedZone) -> None:
        """A zone that passed every check and is waiting for price."""
        seen = getattr(self, "_deferred_seen", None)
        if seen is not None:
            seen[(zone.direction, round(float(zone.top), 2),
                  round(float(zone.bottom), 2))] = time.monotonic()

    def _waiting_zone_views(self, bid: float, ask: float) -> list[ZoneView]:
        """Zones on the queue that were 'waiting for price' in the last
        15 s (obscured / skipped ones never get marked)."""
        df: pd.DataFrame | None = getattr(self, "_latest_ohlc", None)
        seen = getattr(self, "_deferred_seen", {})
        cutoff = time.monotonic() - 15.0
        views: list[ZoneView] = []
        for zone, _zid in list(self._pending_pipeline_zones):
            zdf = df
            if self.config.plan is not None and self._zone_timeframe(_zid) in PLAN_TFS:
                zdf = self._plan_df(self._zone_timeframe(_zid))
            key = (zone.direction, round(float(zone.top), 2), round(float(zone.bottom), 2))
            if seen.get(key, 0.0) < cutoff:
                continue
            buy = zone.direction == "BUY"
            entry = float(zone.top) if buy else float(zone.bottom)
            sl = tp1 = None
            if zdf is not None and len(zdf):
                try:
                    lv = self._fvg_levels_for(zone) or (
                        self._m1_wide_levels(zone, zdf, self._zone_timeframe(_zid))
                        or compute_levels(zone, zdf, self._levels_cfg(self._zone_timeframe(_zid))))
                    entry, sl, tp1 = lv.entry, lv.sl, lv.tp1
                except Exception:
                    pass
            dist = (bid - entry) if buy else (entry - ask)
            views.append(ZoneView(zone.direction, float(zone.top), float(zone.bottom),
                                  entry, sl, tp1, max(dist, 0.0)))
        return views

    def _dashboard_trend(self) -> dict[str, Any] | None:
        """The trend badge. With the H1 trend on (24 Nov 2026, both bots)
        it shows the H1 50 EMA trend that filters M5 zones; otherwise the
        direction gate's reading. Recomputed once per new candle."""
        period = self.config.h1_trend_ema_period
        if period:
            df = (self._plan_m5_df if self.config.plan is not None
                  and getattr(self, "_plan_m5_df", None) is not None
                  else getattr(self, "_latest_ohlc", None))
            if df is None or len(df) == 0:
                return None
            key = ("h1", df.index[-1], period)
            cached = getattr(self, "_trend_cache", None)
            if cached is not None and cached[0] == key:
                return cached[1]
            try:
                summary = h1_ema_summary(df.iloc[:-1] if len(df) > 1 else df, period)
            except Exception:  # noqa: BLE001
                logger.debug("dashboard: H1 trend summary failed")
                return None
            offset = getattr(getattr(self, "daily_risk", None), "offset", None)
            if summary.get("since") and isinstance(offset, timedelta):
                summary["since"] = (pd.Timestamp(summary["since"]) - offset).isoformat()
            summary["filter"] = "h1"
            summary["applies_to"] = "M5 zones"
            self._trend_cache = (key, summary)
            return summary
        df = getattr(self, "_latest_ohlc", None)
        if df is None or len(df) == 0:
            return None
        # Worked out even with the filter off, so the badge still shows
        # what the bot reads (info only).
        gate = replace(self.config.direction_gate, enabled=True)
        key = (df.index[-1], gate.trend_timeframe, getattr(self, "_trend_filter", "on"))
        cached = getattr(self, "_trend_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            # Closed candles only (the last row is still forming).
            summary = trend_summary(df.iloc[:-1] if len(df) > 1 else df, gate)
        except Exception:  # noqa: BLE001
            logger.debug("dashboard: trend summary failed")
            return None
        # Candle times are broker time; the dashboard wants real (UTC) time.
        offset = getattr(getattr(self, "daily_risk", None), "offset", None)
        if summary.get("since") and isinstance(offset, timedelta):
            summary["since"] = (pd.Timestamp(summary["since"]) - offset).isoformat()
        summary["filter"] = getattr(self, "_trend_filter", "on")
        self._trend_cache = (key, summary)
        return summary

    def _dashboard_status(self, now: datetime, bid: float, ask: float) -> dict[str, Any]:
        data: dict[str, Any] = {
            "bot": self.config.bot_name,
            "timeframe": self.config.ohlc_timeframe,
            "version": getattr(self, "_version", None),
            "started_at": getattr(self, "_started_at", now).isoformat(),
            "pid": os.getpid(),
            "trading_enabled": not self.state.kill_switch,
            "paused_until": None if self.state.pause_until is None
            else self.state.pause_until.isoformat(),
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "spread": round(ask - bid, 2),
        }
        risk = self.config.risk
        data["settings"] = {
            "risk": risk_label(risk),
            "risk_is_pct": risk.risk_pct is not None,
            "max_losses": risk.max_losses_per_day,
            "max_loss_streak": risk.max_loss_streak,
            "from_dashboard": getattr(self, "_live_risk_raw", (None, None)) != (None, None),
            "runner": f"{int(round((1 - self.config.xautism_entries.runner_keep_frac) * 100))}/"
                      f"{int(round(self.config.xautism_entries.runner_keep_frac * 100))}, "
                      f"{self.config.xautism_entries.runner_trail_points:g} pt trail",
        }
        if self.config.plan is not None:
            pc = self.config.plan
            breaker = self._plan_breaker
            data["plan"] = {
                "name": "Claude's plan",
                "zones": "M5 + M1",
                "daily_stop": pc.daily_stop,
                "drawdown_peak": breaker.peak if breaker is not None else None,
                "m5_runner": f"{int(round((1 - pc.m5_entries.runner_keep_frac) * 100))}/"
                             f"{int(round(pc.m5_entries.runner_keep_frac * 100))}, "
                             f"{pc.m5_entries.runner_trail_points:g} pt trail",
            }
        try:
            acct = self.mt5.get_account_info()
            data["account"] = {
                "login": acct.get("login"),
                "server": acct.get("server"),
                "currency": acct.get("currency"),
                "balance": round(float(acct.get("balance", 0.0)), 2),
                "equity": round(float(acct.get("equity", 0.0)), 2),
            }
        except Exception:
            data["account"] = None
        verdict = getattr(self.daily_risk, "last", None)
        daily = verdict.daily if verdict is not None else None
        data["today"] = None if daily is None else {
            "trading_day": calendar_day(now).isoformat(),
            "realised": daily.realised,
            "floating": daily.floating,
            "trades": daily.closed_trades,
            "wins": daily.winning_trades,
            "losses": daily.losing_trades,
            "loss_streak": daily.loss_streak,
            "blocked": bool(verdict.blocked),
            "blocked_reason": verdict.reason,
        }
        try:
            positions = self.mt5.get_open_positions(symbol=self.config.symbol)
        except Exception:
            positions = []
        data["open_positions"] = [
            {
                "ticket": p.get("ticket"),
                "direction": "BUY" if p.get("type") == 0 else "SELL",
                "volume": p.get("volume"),
                "entry": round(float(p.get("price_open", 0.0)), 2),
                "sl": round(float(p.get("sl", 0.0) or 0.0), 2) or None,
                "tp": round(float(p.get("tp", 0.0) or 0.0), 2) or None,
                "profit": round(float(p.get("profit", 0.0)), 2),
            }
            for p in positions
        ]
        data["trend"] = self._dashboard_trend()
        buy, sell = pick_closest_zones(self._waiting_zone_views(bid, ask))
        data["next_buy"] = None if buy is None else buy.as_dict()
        data["next_sell"] = None if sell is None else sell.as_dict()
        return data

    def _sync_closed_trades(self, now: datetime, *, days: float = 2.0) -> None:
        """Copy closed positions from MT5 history for the calendar.

        Deal times are broker server time, so nothing is sent until the
        server clock offset is known (a 2 hour error put evening trades
        on the next day). The first successful sync is the backfill."""
        if not hasattr(self, "dashboard"):
            return
        try:
            if not self.daily_risk.refresh_offset(now):
                logger.debug("dashboard: broker clock not known yet; calendar sync waits")
                return
            if not getattr(self, "_calendar_backfilled", False):
                days = max(days, float(self.config.dashboard_backfill_days))
            offset = self.daily_risk.offset
            since = now - timedelta(days=days) + offset
            deals = self.mt5.get_deals(since, now + timedelta(days=1))
            # A trade held longer than the window (a weekend hold) closes
            # inside it but opened before it: fetch its opening deal by
            # position id, or the calendar never shows that trade.
            seen = {d.get("ticket") for d in deals}
            for pos in positions_missing_open(deals):
                for d in self.mt5.get_position_deals(pos):
                    if d.get("ticket") not in seen:
                        deals.append(d)
                        seen.add(d.get("ticket"))
            rows = build_closed_trades(
                deals, bot=self.config.bot_name, magic=self.mt5.magic,
                server_offset=offset, known=self.daily_risk.known,
            )
        except Exception:
            logger.exception("dashboard: reading MT5 history failed (trading not affected)")
            return
        login = getattr(self.mt5, "_login", None)
        self.dashboard.sync_trades(rows, account=login if isinstance(login, int) else None)
        if self.journal is not None:
            self.journal.note_rows(rows, login if isinstance(login, int) else None)
        if self.notifier is not None:
            self._notify_closed(rows, now)
        if self.dashboard.available:
            self._calendar_backfilled = True

    def _notify_closed(self, rows: list[dict[str, Any]], now: datetime | None = None) -> None:
        """Phone notification for each trade that has fully closed: none
        of its positions or pending orders left in MT5."""
        try:
            open_keys: set[str] = set()
            for p in self.mt5.get_open_positions(symbol=self.config.symbol):
                m = re.search(r"s=([0-9a-f]{8})", str(p.get("comment") or ""))
                if m:
                    open_keys.add(m.group(1))
            for o in self.mt5.get_pending_orders(symbol=self.config.symbol):
                m = re.search(r"s=([0-9a-f]{8})", str(o.get("comment") or ""))
                if m:
                    open_keys.add(m.group(1))
            when = now or datetime.now(timezone.utc)
            self.notifier.note(rows, open_keys, lambda: self._day_total_now(when))  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            logger.exception("push: checking closed trades failed (trading not affected)")

    def _day_total_now(self, now: datetime) -> float | None:
        """Today's closed P&L read fresh from MT5 (not the cached risk
        check, which can be minutes old and miss the trade that just
        closed)."""
        self.daily_risk.invalidate()
        daily = self.daily_risk.check(now, self._risk_now()).daily
        return None if daily is None else float(daily.realised)

    def _run_dashboard_pass(self, now: datetime, *, bid: float, ask: float) -> None:
        if not hasattr(self, "dashboard"):
            return
        try:
            if _elapsed(self.state.last_dashboard_status, now) >= self.config.dashboard_status_seconds:
                self.state.last_dashboard_status = now
                self.dashboard.write_status(self._dashboard_status(now, bid, ask), now)
            if _elapsed(self.state.last_dashboard_trades, now) >= self.config.dashboard_trades_seconds:
                self.state.last_dashboard_trades = now
                self._sync_closed_trades(now)
            if (self.journal is not None
                    and _elapsed(getattr(self, "_last_journal", None), now) >= self.config.journal_seconds):
                self._last_journal = now
                self.journal.step(
                    now, lambda tf, n: self.mt5.get_ohlc(self.config.symbol, tf, n),
                    getattr(self.daily_risk, "offset", None),
                )
                self.journal.sync_reviews()
        except Exception:
            logger.exception("dashboard pass failed (trading not affected)")

    def _emit_heartbeat(self, now: datetime) -> None:
        try:
            balance = self.mt5.get_balance()
        except Exception:
            balance = float("nan")
        active = self._safe_get_active_setups()
        msg = (
            f"heartbeat: balance={balance:.2f} active_setups={len(active)} "
            f"layers_fired={self.state.fired_layer_count} "
            f"tp1_hits={self.state.tp1_count} "
            f"placed={self.state.placed_setup_count} "
            f"iters={self.state.iteration_count} "
            f"paused={self._is_paused(now)}"
        )
        logger.info(msg)
        try:
            self.supabase.log_event(
                "INFO",
                "heartbeat",
                context={
                    "balance": balance,
                    "active_setups": len(active),
                    "layers_fired": self.state.fired_layer_count,
                    "tp1_hits": self.state.tp1_count,
                    "placed_setups": self.state.placed_setup_count,
                    "iterations": self.state.iteration_count,
                    "paused": self._is_paused(now),
                },
            )
        except Exception:
            logger.exception("heartbeat: bot_logs write failed (non-fatal)")

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _zone_already_used(
        self,
        candidate: ValidatedZone,
        *,
        candidate_zone_id: UUID | None = None,
    ) -> bool:
        """True iff a *recent* overlapping zone already exists in the DB.

        Best-effort: if the lookup fails we let the setup proceed
        (logging the error). Better to occasionally re-trade than to
        miss real entries because of a Supabase blip.

        PR #56: applies ``zone_freshness_hours`` to the dedup lookup
        — burnt zones older than the window stop blocking new setups
        in their price band.

        PR #59: extends the dedup status set to include CONFIRMED and
        ACTIVE in addition to the dead-zone statuses (CONSUMED /
        VIOLATED / FLIPPED). Previously the pipeline could detect the
        same structural zone on consecutive M5 closes with shifting
        ``formed_at`` (the impulse_after's end bar moves as new bars
        accumulate), producing multiple CONFIRMED rows with identical
        bounds and different UUIDs. Dedup didn't catch them because
        it only checked dead statuses → the bot fired a fresh setup
        on every duplicate. Operator-observed: 17 SELL trades on the
        same 4477-4486 band in 7 hours. ``candidate_zone_id`` is
        passed so the candidate doesn't dedup against its own row
        (which is in DB with status CONFIRMED at this point).
        """
        try:
            existing = self.supabase.get_zones_by_status(
                ["CONFIRMED", "ACTIVE", "CONSUMED", "VIOLATED", "FLIPPED"],
            )
        except Exception:
            logger.exception(
                "dedup: get_zones_by_status failed; proceeding without dedup"
            )
            return False

        cutoff: datetime | None = None
        freshness_hours = self.strategy_pipeline_config.zone_freshness_hours
        if freshness_hours > 0:
            # Default: only zones from within the freshness window
            # can block placement. Set freshness_hours <= 0 to disable
            # (restores the pre-PR-#56 "any age blocks" rule).
            cutoff = datetime.now(tz=timezone.utc) - timedelta(
                hours=freshness_hours,
            )

        candidate_ref = ZoneRef(
            direction=candidate.direction,
            top=float(candidate.top),
            bottom=float(candidate.bottom),
        )
        for z in existing:
            # PR #59: self-exclude. The candidate's own zone row is
            # already persisted (status CONFIRMED) at this point, so
            # without this check every candidate would dedup against
            # itself and skip placement.
            if candidate_zone_id is not None and z.id == candidate_zone_id:
                continue
            if cutoff is not None and z.created_at < cutoff:
                continue
            existing_ref = ZoneRef(
                direction=z.direction,
                top=float(z.top),
                bottom=float(z.bottom),
            )
            if not zone_bounds_overlap(candidate_ref, existing_ref):
                continue
            # A used / broken zone only blocks re-detections of the
            # SAME structure. If the candidate's base formed after the
            # old zone died, it is a new zone with its own base, BOS
            # and first retest, and must be allowed through even
            # though it sits in the same price band.
            dead_at = _zone_dead_at(z)
            if dead_at is not None and _base_formed_after(candidate, dead_at):
                logger.info(
                    "dedup: candidate {}-{} overlaps dead zone {} but its "
                    "base formed after that zone died ({}); allowing as "
                    "a new structure",
                    candidate.bottom, candidate.top, z.id, dead_at,
                )
                continue
            return True
        return False

    def _safe_get_active_setups(self) -> list[Setup]:
        """Read the active-setups list; return ``[]`` on any failure.

        Transient httpx errors (e.g. Supabase cycling the HTTP/2
        connection at its 10K-request limit) are logged briefly at
        WARN level — the next iteration will reconnect. Unexpected
        exceptions still get the full traceback so genuine bugs
        surface.
        """
        try:
            return self.position_tracker.get_active_setups()
        except httpx.RequestError as e:
            # Transport-layer (connection cycled, timeout, network
            # blip). Recoverable. Don't dump the full traceback every
            # ~15 min as the HTTP/2 connection rotates.
            logger.warning(
                "get_active_setups: transient transport error "
                "({}: {}); returning empty, next iteration will reconnect",
                type(e).__name__, e,
            )
            return []
        except Exception:
            logger.exception("get_active_setups failed; returning empty")
            return []


# --------------------------------------------------------------------------- #
# Module-level helpers
# --------------------------------------------------------------------------- #


ALREADY_RUNNING_EXIT = 75  # the supervisor knows this one: "close the old window"


def _single_instance_lock(bot: str, folder: str = "logs"):
    """Hold ``logs/<bot>.lock`` for the life of the process.

    Returns the open file (keep a reference) or None if another process
    has it. The OS drops the lock when the process ends, even on a crash,
    so a stale file never blocks a restart."""
    from pathlib import Path

    try:
        Path(folder).mkdir(exist_ok=True)
        fh = open(Path(folder) / f"{bot}.lock", "a+")
    except OSError:
        return object()  # can't make the file: don't block trading over it
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def _git_version() -> str | None:
    """Short git commit the bot is running (shown on the dashboard)."""
    try:
        import subprocess
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _elapsed(last: datetime | None, now: datetime) -> float:
    """Seconds since ``last``; ``inf`` when ``last`` is None."""
    if last is None:
        return float("inf")
    return (now - last).total_seconds()


def _parse_pause_until(raw: object) -> datetime | None:
    """Parse the ``pause_until`` JSONB value into a UTC datetime or None."""
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    return None


def _stack_key(zone: Any) -> tuple[str, float, float]:
    return (zone.direction, round(float(zone.top), 2), round(float(zone.bottom), 2))


def steep_approach_count(df: pd.DataFrame, direction: str, n: int = 12) -> int | None:
    """How many of the last ``n`` CLOSED candles moved toward a zone: down
    candles for a BUY zone, up candles for a SELL zone. ``df``'s last row is
    the candle still forming. None if there aren't ``n`` closed candles."""
    closed = df.iloc[:-1] if len(df) > 1 else df
    if len(closed) < n:
        return None
    last = closed.iloc[-n:]
    body = last["close"].to_numpy() - last["open"].to_numpy()
    return int((body < 0).sum()) if direction == "BUY" else int((body > 0).sum())


STEEP_WATCH_CSV = Path("logs") / "steep_watch.csv"


def log_steep_watch(config: Any, zone: Any, zone_id: Any, n: int, bid: float, ask: float,
                    path: Path | None = None) -> None:
    """One line per steep-approach zone (watch only, 22 Dec 2026)."""
    path = path or STEEP_WATCH_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time_utc", "bot", "zone_id", "direction", "zone_bottom", "zone_top",
                        "candles_into_zone_of_12", "bid", "ask"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), config.bot_name, str(zone_id),
                    zone.direction, f"{float(zone.bottom):.2f}", f"{float(zone.top):.2f}", n,
                    f"{bid:.2f}", f"{ask:.2f}"])
    logger.info(f"steep watch: {zone.direction} zone {float(zone.bottom):.2f}-{float(zone.top):.2f}, "
                f"{n} of the last 12 M5 candles moved into it (logged only, trade unchanged)")


def _zone_key_from_validated(
    zone: ValidatedZone,
) -> tuple[str, float, float, str]:
    """Idempotency key for an in-memory ``ValidatedZone``.

    Matches the natural composite key on the ``zones`` table:
    ``(direction, top, bottom, formed_at)``. Top / bottom are rounded
    to 2 decimal places to match the ``NUMERIC(10,2)`` DB precision
    — pipeline re-runs may produce float-equal-but-not-identical
    values for the same physical zone, so unrounded comparisons would
    miss cache hits.
    """
    return (
        zone.direction,
        round(float(zone.top), 2),
        round(float(zone.bottom), 2),
        zone.formed_at.isoformat(),
    )


def _zone_key_from_row(
    direction: str, top: Any, bottom: Any, formed_at: datetime,
) -> tuple[str, float, float, str]:
    """Idempotency key for a DB row (from :class:`Zone` read model).

    Symmetric with :func:`_zone_key_from_validated`. ``top`` and
    ``bottom`` arrive as ``Decimal`` from Supabase; ``formed_at`` as
    a ``datetime``. Both get normalised the same way as the in-memory
    side so cache hits work across the boundary.
    """
    return (
        direction,
        round(float(top), 2),
        round(float(bottom), 2),
        formed_at.isoformat(),
    )


def _zone_to_input(
    zone: ValidatedZone, *, timeframe: str | None = None, kind: str | None = None,
) -> ZoneInput:
    """Project an in-memory zone into the ``zones`` table insert payload.

    v1 only handles Strong Point setups → ``zone_type=STRONG_POINT``.
    ``pattern_type`` persists the real S&D code (RBR / DBD / DBR /
    RBD) so demo-trading analytics can compare continuation vs
    reversal patterns. The CHECK constraint accepts these codes
    as of migration 006.
    """
    return ZoneInput(
        symbol="XAUUSD",
        direction=zone.direction,
        zone_type="STRONG_POINT",
        pattern_type=zone.source_pattern.pattern_type.value,
        top=Decimal(str(zone.top)),
        bottom=Decimal(str(zone.bottom)),
        approach_count=0,            # Imbalance-only field; 0 in v1
        qualified_imbalance_at=None,  # Imbalance-only field; None in v1
        formed_at=zone.formed_at.to_pydatetime(),
        # Claude's plan: M5 zones on the M1 bot's account are tagged so the
        # lifecycle and the runner know their timeframe.
        # FVG zones carry kind "FVG" (20 Nov 2026).
        last_evaluation_result=(
            {k: v for k, v in (("timeframe", timeframe), ("kind", kind)) if v} or None
        ),
    )


def _zones_overlap(a: Any, b: Any) -> bool:
    """Same direction and the price ranges touch or overlap."""
    return (a.direction == b.direction
            and float(a.bottom) <= float(b.top) and float(b.bottom) <= float(a.top))


def _setup_status(setup: Any) -> str | None:
    if isinstance(setup, dict):
        return setup.get("status")
    return getattr(setup, "status", None)


PLAN_TFS = ("M5", "M15")
"""Claude's plan timeframes traded with the M5 bot's rules (M15 since 26 Dec 2026)."""


def _zone_tag(zone_row: Any) -> str | None:
    """The timeframe tag stored on a zone row ("M5" for Claude's plan M5
    zones), or None for an untagged (own-timeframe) zone."""
    ev = getattr(zone_row, "last_evaluation_result", None)
    if isinstance(ev, dict):
        tf = ev.get("timeframe")
        return str(tf) if tf else None
    return None


def plan_risk(risk: RiskConfig, plan: PlanConfig) -> RiskConfig:
    """Claude's plan risk rules over whatever £ risk is set: -£200 hard
    daily stop with the room check, no loss count, no streak stop. The day
    starts at 00:00 Prague time (23:00 UK) like FTMO's daily loss, so a
    -£200 evening can't run on into a fresh bot day at 22:00 UK and add up
    to more than FTMO's 3% (24 Nov 2026)."""
    return replace(
        risk, max_daily_loss=plan.daily_stop, room_check=True,
        max_losses_per_day=50, max_loss_streak=None,
        max_daily_loss_pct=None, day_reset="ftmo",
        giveback_after=plan.profit_lock_after, giveback_keep=plan.profit_lock_keep,
    )


def _flipped_zone_as_validated(zone_row: Any) -> ValidatedZone:
    """Synthesise a tradeable ``ValidatedZone`` view of a FLIPPED zone row.

    The SnD Flip side path (PR #38) trades flipped zones in their
    ``flipped_direction`` without a fresh pattern detection. We need a
    ValidatedZone-shaped object to feed ``_try_place_setup`` —
    everything in the placement path reads only ``direction``, ``top``,
    ``bottom``, ``refined_zone.is_tradeable``, and ``is_strong_point``.
    Other fields are stubbed.

    Pattern fields aren't read by the placement code (``_zone_to_input``
    would read ``source_pattern.pattern_type.value``, but that's only
    called from ``_persist_zone_if_new`` — which we skip for already-
    persisted flipped zones). The stub Pattern is built to be
    internally consistent anyway.

    ``formed_at`` is set to ``flipped_at`` (per Q3 lock-in) — the
    moment the new direction came into existence.
    """
    direction = zone_row.flipped_direction
    flipped_at = zone_row.flipped_at
    if direction is None or flipped_at is None:
        raise ValueError(
            f"zone {zone_row.id} is not properly FLIPPED "
            f"(missing flipped_direction or flipped_at)"
        )

    ts = pd.Timestamp(flipped_at)
    top = float(zone_row.top)
    bottom = float(zone_row.bottom)
    # Keep the original pattern_type from the DB row — historical
    # truth ("this position formed as an RBR demand"), even though the
    # flipped trade goes in the opposite direction. Not read by the
    # placement path; kept for traceability.
    pt = _PT(zone_row.pattern_type)
    impulse_dir = "RALLY" if direction == "BUY" else "DROP"
    impulse = _Impulse(
        direction=impulse_dir,
        start_index=0, end_index=0,
        start_time=ts, end_time=ts,
        range_size=0.0, largest_body=0.0, candle_count=1,
    )
    base = _Base(
        start_index=0, end_index=0, candle_count=1,
        top=top, bottom=bottom,
        range_size=top - bottom, largest_body=0.0,
    )
    pattern = _Pattern(
        pattern_type=pt,
        impulse_before=impulse, base=base, impulse_after=impulse,
        direction=direction,
        formed_at=ts,
    )
    zone_shape = _ZoneShape(
        direction=direction,
        top=top, bottom=bottom,
        formed_at=ts, source_pattern=pattern,
    )
    refined = _RefinedZone(
        direction=direction,
        top=top, bottom=bottom,
        formed_at=ts, source_pattern=pattern,
        is_tradeable=True,
        rejection_reason=None,
        original_zone=zone_shape,
    )
    return ValidatedZone(
        direction=direction,
        top=top, bottom=bottom,
        formed_at=ts, source_pattern=pattern,
        refined_zone=refined,
        is_strong_point=True,
        validation_failures=[],
        broken_swing=None, broken_at=None, sl_anchor_swing=None,
    )


def _fvg_zone_as_validated(s: FvgSetup) -> ValidatedZone:
    """A tradeable ``ValidatedZone`` view of an FVG setup: the
    FVG is the zone (top / bottom), formed when the BOS (or FVG candle 3)
    closed. Pattern fields are stubbed (DBR for a buy, RBD for a sell) so
    the zone row can be saved."""
    direction = s.direction
    ts = pd.Timestamp(s.formed_at)
    top, bottom = float(s.fvg_top), float(s.fvg_bottom)
    impulse = _Impulse(
        direction="RALLY" if direction == "BUY" else "DROP",
        start_index=0, end_index=0, start_time=ts, end_time=ts,
        range_size=0.0, largest_body=0.0, candle_count=1,
    )
    base = _Base(
        start_index=0, end_index=0, candle_count=1,
        top=top, bottom=bottom, range_size=top - bottom, largest_body=0.0,
    )
    pattern = _Pattern(
        pattern_type=_PT.DBR if direction == "BUY" else _PT.RBD,
        impulse_before=impulse, base=base, impulse_after=impulse,
        direction=direction, formed_at=ts,
    )
    shape = _ZoneShape(direction=direction, top=top, bottom=bottom,
                       formed_at=ts, source_pattern=pattern)
    refined = _RefinedZone(
        direction=direction, top=top, bottom=bottom, formed_at=ts,
        source_pattern=pattern, is_tradeable=True, rejection_reason=None,
        original_zone=shape,
    )
    return ValidatedZone(
        direction=direction, top=top, bottom=bottom, formed_at=ts,
        source_pattern=pattern, refined_zone=refined, is_strong_point=True,
        validation_failures=[], broken_swing=None, broken_at=None,
        sl_anchor_swing=None,
    )


@dataclass(frozen=True)
class _NotHalted:
    """Tiny stand-in for DailyHaltResult when balance can't be read.

    Avoids the daily-halt module's stricter input requirements when we
    only need ``is_halted=False`` to fall through. Mirrors just enough
    of the public surface (``is_halted`` + the two fields the debug
    logger formats) for the call sites here.
    """

    is_halted: bool = False
    current_drawdown_pct: float = 0.0
    threshold_pct: float = 0.0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    """``python -m bot.main`` entry point.

    Loads ``.env`` from the current working directory (or any parent)
    BEFORE constructing the Bot, so ``MT5Connector.from_env()`` and
    ``SupabaseLogger.from_env()`` see the env vars. dotenv discovery
    walks upward to the filesystem root so running from a sub-
    directory still works.

    ``load_dotenv()`` is a no-op when no ``.env`` is found — env
    vars from the shell still take precedence (override=False by
    default), which is the right behaviour for CI / Docker / VPS
    where vars come from the orchestration layer.
    """
    import argparse
    from pathlib import Path

    from bot.profiles import ENV_FILES, build_profile

    parser = argparse.ArgumentParser(prog="python -m bot.main")
    parser.add_argument(
        "--bot", choices=sorted(ENV_FILES), default="m5",
        help="which bot to run: m5 (default, uses .env) or m1 (uses .env.m1)",
    )
    parser.add_argument(
        "--risk", default=None,
        help="M1 bot only: 10%%, 5%% or 100 (overrides RISK= in .env.m1)",
    )
    parser.add_argument(
        "--max-losses", default=None,
        help="M1 bot only: losing trades a day before it stops (overrides MAX_LOSSES= in .env.m1)",
    )
    args = parser.parse_args()

    env_file = ENV_FILES[args.bot]
    if args.bot == "m5":
        load_dotenv()
    else:
        path = Path(env_file)
        if not path.exists():
            raise SystemExit(
                f"{env_file} not found in {Path.cwd()}. Copy {env_file}.example "
                f"to {env_file} and fill in the {args.bot.upper()} bot's MT5 and "
                "Supabase details."
            )
        load_dotenv(path, override=True)
    if args.bot == "m5":
        if args.risk is not None:
            raise SystemExit("--risk is for the M1 bot only; the M5 bot stays at £100 a trade.")
        if args.max_losses is not None:
            raise SystemExit("--max-losses is for the M1 bot only; the M5 bot stays at 2 losses a day.")
        risk = None
        max_losses = None
    else:
        risk = args.risk or os.environ.get("RISK") or None
        max_losses = args.max_losses or os.environ.get("MAX_LOSSES") or None
    try:
        # 9 Dec 2026: the M5 slot runs an exact copy of Claude FTMO on the
        # M5 demo account (M5_PLAN=off in .env brings the M5 bot back).
        plan_on = os.environ.get(
            "M1_PLAN" if args.bot == "m1" else "M5_PLAN", "on",
        ).strip().lower() not in ("off", "0", "no", "false")
        if plan_on:
            risk = None
            max_losses = None
        loop_config, pipeline_config = build_profile(args.bot, risk, max_losses, plan=plan_on)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    # One copy of each bot at a time: two would double every trade.
    lock = _single_instance_lock(args.bot)
    if lock is None:
        logger.error(
            f"The {args.bot.upper()} bot is already running (another window or "
            "start_bots.bat). Close that one first; not starting a second copy."
        )
        raise SystemExit(ALREADY_RUNNING_EXIT)
    # 9 Dec 2026: a line that keeps repeating (e.g. every second while the
    # WiFi is down) is shown once every 10 min instead, in the window and
    # the file. 8 hours offline had made 1.2 GB per log file.
    from bot.logging.repeat_limit import RepeatLimiter
    try:
        logger.remove(0)
        logger.add(sys.stderr, level=os.environ.get("LOGURU_LEVEL", "DEBUG"),
                   filter=RepeatLimiter())
    except ValueError:
        pass
    # Log file (INFO and up) next to the code, one per bot: a new file
    # each midnight, zipped, kept 14 days so a fortnight of trades can be
    # checked against the backtest.
    try:
        logger.add(
            f"logs/{args.bot}.log", level="INFO", rotation="00:00",
            retention="14 days", compression="zip", enqueue=True, encoding="utf-8",
            filter=RepeatLimiter(),
        )
    except Exception:
        logger.warning("could not open the log file; logging to the window only")
    # 18 Dec 2026 (Tommy): the M5 slot (CLAUDE DEMO) trades Fendi's
    # non-risky Telegram signals instead of copying Claude FTMO. M5_MODE=claude
    # in .env brings the Claude FTMO copy back.
    if args.bot == "m5" and os.environ.get("M5_MODE", "fendi").strip().lower() == "fendi":
        from bot.fendi.run import run as run_fendi
        run_fendi()
        return
    bot = Bot(
        mt5=MT5Connector.from_env(),
        supabase=SupabaseLogger.from_env(),
        config=loop_config,
        strategy_pipeline_config=pipeline_config,
    )

    def _handle_signal(signum: int, frame: object) -> None:
        logger.info(f"signal {signum} received; requesting graceful stop")
        bot.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    if hasattr(signal, "SIGBREAK"):  # Windows: how the supervisor stops a bot
        signal.signal(signal.SIGBREAK, _handle_signal)

    bot.run()


if __name__ == "__main__":
    main()

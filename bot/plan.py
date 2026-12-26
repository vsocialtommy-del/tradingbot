"""Claude's plan (19 Nov 2026): one bot trading M5 AND M1 zones.

Real M / W zones (20 Nov 2026): both timeframes use Tommy's M / W rule,
the W / M on the line chart (see :func:`bot.strategy.vertex.is_real_mw`).

Runs on the M1 bot's account (``--bot m1``). Backtested 28 Jul - 13 Nov
2026 (3 months) as the merged bot.

* **Zones**: M1 zones exactly as the M1 bot (1 pt min, wick-close BOS,
  real M / W only, 5,000 M1 candles) PLUS M5 zones exactly as the M5 bot
  (2 pt min, normal BOS, real M / W only, 100,000 M5 candles ≈ 17 months).
  Each zone keeps its own timeframe's BOS / TP and its own runner:
  M5 75/25 with a 4 pt trail, M1 50/50 with a 2 pt trail.
* **M5 priority** (19 Nov 2026): an M5 trade can open beside an open M1
  trade; an M1 trade only when nothing else is open. An M1 zone that
  overlaps a fresh M5 zone is traded as M5. A risk-free runner (TP1 hit,
  stop at breakeven or better) doesn't block anything.
* Vertex minimum 3 candles on both timeframes (a 2-candle minimum for
  M5 zones was tried on 19 Nov 2026 and taken back the same evening).
* **Risk**: £50 a trade on both. A -£200 dead stop for the day with a
  room check: no trade opens if the day's P&L minus that trade's risk
  would go below -£200. No losses-a-day count, no losses-in-a-row stop,
  no profit target.
* **Profit lock** (25 Nov 2026): once the day's closed P&L reaches
  +£100, no new trades if it falls back to half the day's best. Open
  trades keep running.
* **Human FVG** (23 Nov 2026): also trades one FVG per shift in
  structure: a sweep of obvious liquidity, the first BOS against the
  trend (a lower high broken for a BUY), then the first gap in that
  move. Entry the middle of the gap, SL 0.5 past the sweep, TP the
  next liquidity (the swing before the broken one). Same £50, runners,
  slots and risk rules as the zones. See :mod:`bot.strategy.fvg_human`.
  The spike / V FVG it replaced (20 Nov 2026, every BOS + FVG) is kept
  as the "FVG spam bot": ``fvg_mode="spam"``, see
  :mod:`bot.strategy.fvg_v`.
* **Drawdown breaker**: half risk once the balance is £400 below its
  peak, a quarter at £600 below. The peak counts from when the plan
  started on this account (stored in ``logs/plan_state.json``), not the
  account's all-time high.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from bot.execution.layer2_stop import XautismEntryConfig
from bot.strategy.fvg_human import HumanFvgConfig
from bot.strategy.fvg_v import FvgVConfig
from bot.strategy.pipeline import StrategyPipelineConfig


@dataclass(frozen=True)
class PlanConfig:
    m5_ohlc_count: int = 100_000
    """M5 candles scanned for M5 zones (about 17 months)."""
    m5_fallback_count: int = 5000
    m5_pipeline: StrategyPipelineConfig = field(default_factory=lambda: StrategyPipelineConfig(
        zone_min_size_points=2.0, vertex_require_mw=True,
    ))
    """Same zone rules as the live M5 bot."""
    m5_entries: XautismEntryConfig = field(default_factory=lambda: XautismEntryConfig(
        runner_keep_frac=0.25, runner_trail_points=4.0, m5_close_exit=False,
    ))
    """M5 trades: 75% at TP1, 25% trails 4 pts (as the M5 bot)."""
    m15_zones: bool = False
    """26 Dec 2026 (Tommy): also trade M15 W / M zones, with the M5 zones'
    trade rules (SL 40% past, 2R TP, runner, H1 trend, minimum checks) and
    their own slot (one M5 and one M15 trade can be open at once). The
    point sizes (zone min / max, buffers, minimum stop, runner trail) are
    the M5 ones times ``m15_scale``. Profiles set ``m15_pipeline`` /
    ``m15_entries`` with :func:`m15_settings`."""
    m15_scale: float = 1.78
    """M15 candle range / M5 candle range on gold (30-day medians 1.73-1.81
    over the last 12 months)."""
    m15_ohlc_count: int = 35_000
    """M15 candles scanned for M15 zones (about the same 17 months as M5)."""
    m15_fallback_count: int = 2000
    m15_pipeline: StrategyPipelineConfig = field(default_factory=StrategyPipelineConfig)
    m15_entries: XautismEntryConfig = field(default_factory=XautismEntryConfig)
    m5_risk_mult: float = 1.0
    """M5 trades risk this many times the bot's £ per trade (17 Dec 2026,
    Tommy: 2.0 = M5 £100 while M1 stays £50). The drawdown breaker still
    scales it, and the -£200 dead stop's room check uses the bigger M5 risk."""
    daily_stop: float = 200.0
    profit_lock_after: float | None = 80.0
    """25 Nov 2026 (Tommy): once the day's closed P&L (after commission)
    reaches +£80 (was +£100 until 30 Nov 2026), no new trades if it falls back to half the day's best
    (best +£80 stops at +£40, +£100 at +£50, +£200 at +£100). Open
    trades keep running; starts again at 23:00 UK. None = off.
    12-month backtest at +£100 (£50, demo costs): +£20,533 vs +£21,872
    without, 27 days stopped, no day that reached +£200 was cut short."""
    profit_lock_keep: float = 0.5
    runner_frees_slot: bool = True
    m5_priority: bool = True
    """19 Nov 2026: an M5 trade can open beside an open M1 trade (never two
    M5); an M1 trade only when nothing else is open (risk-free runners
    aside). An M1 zone that overlaps a fresh M5 zone is traded as the M5
    trade. A second trade only opens if the day's realised P&L, plus every
    open position and waiting order going to its stop, minus the new
    trade's risk, stays inside the dead stop."""
    fvg_v: bool = True
    """Trade FVG setups on both timeframes as well as the zones (the kind
    is ``fvg_mode``). Only when the move came from a spike / V, never a
    base: a W / M is left to the normal zone rules."""
    fvg_mode: Literal["human", "spam"] = "human"
    """23 Nov 2026: "human" (see :mod:`bot.strategy.fvg_human`), one FVG
    per shift in structure after a sweep, entry the middle of the gap.
    "spam" is the FVG spam bot (20-23 Nov 2026, :mod:`bot.strategy.fvg_v`):
    every spike / V BOS + FVG, entry the near edge, TP the BOS line."""
    fvg_human_m5: HumanFvgConfig = field(default_factory=HumanFvgConfig)
    fvg_human_m1: HumanFvgConfig = field(default_factory=HumanFvgConfig)
    """Human FVG on both timeframes: SL 0.5 past the sweep, TP the next
    liquidity, entry the middle of the gap."""
    fvg_m5: FvgVConfig = field(default_factory=lambda: FvgVConfig(sl_mode="low"))
    """FVG spam bot, M5: SL 0.5 past the low / high of the move, TP the BOS line."""
    fvg_m1: FvgVConfig = field(default_factory=lambda: FvgVConfig(sl_mode="candle1"))
    """FVG spam bot, M1: SL 0.5 past candle 1 of the FVG, TP the BOS line."""
    drawdown_steps: tuple[tuple[float, float], ...] = ((600.0, 0.25), (400.0, 0.5))
    """(£ below peak, risk multiplier), biggest drawdown first."""
    state_file: str = "logs/plan_state.json"


def drawdown_multiplier(peak: float, balance: float,
                        steps: tuple[tuple[float, float], ...]) -> float:
    dd = peak - balance
    for below, mult in steps:
        if dd >= below:
            return mult
    return 1.0


class DrawdownBreaker:
    """Tracks the balance peak since the plan started on this account and
    gives the risk multiplier (1, 0.5 or 0.25). File-backed so a restart
    keeps the peak; a different account login starts fresh."""

    def __init__(self, path: str | Path, steps: tuple[tuple[float, float], ...],
                 *, refresh_seconds: float = 30.0) -> None:
        self._path = Path(path)
        self._steps = steps
        self._refresh = refresh_seconds
        self._state: dict[str, Any] | None = None
        self._checked = 0.0
        self._mult = 1.0

    def _load(self) -> dict[str, Any]:
        try:
            return json.loads(self._path.read_text())
        except Exception:
            return {}

    def _save(self, state: dict[str, Any]) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(state))
        except Exception:
            logger.exception("plan: couldn't save the drawdown peak")

    def update(self, login: Any, balance: float) -> float:
        """Record ``balance`` for ``login``; return the risk multiplier."""
        if self._state is None:
            self._state = self._load()
        st = self._state
        if str(st.get("login")) != str(login) or "peak" not in st:
            st = self._state = {"login": login, "start_balance": balance, "peak": balance}
            self._save(st)
            logger.info(f"plan: drawdown breaker starts from balance {balance:.2f} (account {login})")
        elif balance > float(st["peak"]):
            st["peak"] = balance
            self._save(st)
        mult = drawdown_multiplier(float(st["peak"]), balance, self._steps)
        if mult != self._mult:
            logger.info(
                f"plan: balance {balance:.2f} is {float(st['peak']) - balance:.2f} below the "
                f"peak {float(st['peak']):.2f}, risk x{mult:g}"
            )
        self._mult = mult
        return mult

    def multiplier(self, mt5: Any) -> float:
        """Cached for ``refresh_seconds``; keeps the last value on errors."""
        now = time.monotonic()
        if self._checked and now - self._checked < self._refresh:
            return self._mult
        self._checked = now
        try:
            info = mt5.get_account_info()
            return self.update(info.get("login"), float(info["balance"]))
        except Exception:
            logger.exception("plan: drawdown check failed; keeping the last risk multiplier")
            return self._mult

    @property
    def peak(self) -> float | None:
        if not self._state:
            return None
        return float(self._state.get("peak")) if "peak" in self._state else None


def m15_settings(pc: PlanConfig, *, flips: bool = True) -> PlanConfig:
    """``pc`` with M15 zones on: the M5 pipeline / entries with every point
    size times ``pc.m15_scale``, plus flip zones (26 Dec 2026). The second
    touch stays M5 only (M15: 4 trades in 12 months, -£35)."""
    k = pc.m15_scale
    p5, e5 = pc.m5_pipeline, pc.m5_entries
    pipe = replace(p5, zone_min_size_points=p5.zone_min_size_points * k,
                   zone_max_size_points=p5.zone_max_size_points * k,
                   sl_buffer_points=p5.sl_buffer_points * k,
                   fendi_tp_cycles=1, flip_zones=flips)
    entries = replace(e5, runner_trail_points=e5.runner_trail_points * k,
                      runner_trail_step=e5.runner_trail_step * k,
                      layer2_min_distance=e5.layer2_min_distance * k)
    return replace(pc, m15_zones=True, m15_pipeline=pipe, m15_entries=entries)

"""Strategy detection pipeline — loosened entry rules (May 2026).

Stitches the per-stage modules into a single ``run_strategy_pipeline``
the bot loop calls.

The previous break-and-close Strong Point gate is gone; zones are
tradeable on the first retest once they pass the size filter and
haven't been body-broken since formation. TP1 is computed by the
orchestrator (``main._try_place_setup``) via
:mod:`bot.strategy.tp_target` so it can skip zones without a
qualifying peak before committing to order placement.

::

    OHLC df ─► detect_patterns (impulse → base → RBR/DBD/DBR/RBD)
            ─► mark_zone (wick envelope of base)            per pattern
            ─► refine_zone (size filter)                    per pattern
            ─► validate_strong_point (passthrough + body-break safety)
            ─► [ValidatedZone, …]  (only is_strong_point=True returned)

Design decisions
----------------

1. **No structure analysis here.** The old break-target swing lookup
   is removed. Structure is still computed elsewhere (the lifecycle
   FLIP detector in ``main._run_zone_lifecycle``), but not as part of
   the per-pattern strategy pipeline. That drops one
   :func:`analyze_structure` call per M5 close.

2. **Per-pattern try/except.** A single malformed pattern shouldn't
   nuke the batch.

3. **Imbalance not called.** Same as before — deferred to setup #4.

4. **Only tradeable zones returned.** Patterns whose validator
   returned ``is_strong_point=False`` (size-filter reject or
   body-broken pre-retest) are filtered out at this layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
from loguru import logger

from bot.strategy.vertex import VertexConfig, detect_vertex_patterns
from bot.strategy.pattern_detection import (
    PatternConfig,
    detect_patterns,
)
from bot.strategy.strong_point import (
    StrongPointConfig,
    ValidatedZone,
    validate_strong_point,
)
from bot.strategy.structure import detect_swings
from bot.strategy.zone_marking import mark_zone
from bot.strategy.zone_refinement import (
    RefinementConfig,
    refine_zone,
)


@dataclass(frozen=True)
class StrategyPipelineConfig:
    """Aggregate of all per-stage tunables. Defaults mirror per-module defaults."""

    # Pattern detection (S&D). Strict thresholds — reverted from
    # PR #44 (impulse_atr_multiple_min, base_range_to_impulse_ratio_max)
    # and PR #46 (impulse_body_to_range_ratio_min) by PR #64.
    #
    # Why the revert: PR #44/#46 loosened detection to catch zones
    # the strict thresholds rejected. In production this turned out
    # to mark "DBDs" inside continuous impulse legs — no real base,
    # just a 1-3 bar hesitation in a trend. Operator's chart review
    # confirmed: no visible base where the bot was marking zones.
    # These junk patterns were briefly masked by the pipeline's natural
    # re-detection filter (pre-PR-#55), then exposed by PR #55's DB
    # loader; PR #63 reverted PR #55, but the underlying detection
    # is still producing junk that the lifecycle scanner then
    # flips into tradeable BUY/SELL signals.
    #
    # Strict-mode defaults restored here:
    #   * impulse_body_to_range_ratio_min = 0.6
    #     Impulse candle bodies must cover ≥60% of the bar range.
    #     Filters out wick-dominated bars (pin bars / dojis) that
    #     the loose detection happily counted as impulse.
    #   * impulse_atr_multiple_min = 1.0
    #     Impulse range must be ≥1× ATR(14). Filters out small-range
    #     bars in low-volatility periods.
    #   * base_range_to_impulse_ratio_max = 0.6
    #     Base range must be ≤60% of the impulse range. Enforces the
    #     "tight consolidation" S&D premise; loose 1.0 allowed bases
    #     as wide as the impulse, which isn't a base — it's another
    #     impulse-class candle.
    #
    # Trade-off: 3-5× fewer signals than the loose mode. The
    # ``TestStrictModeBaseline`` regression class in
    # ``bot.strategy.pattern_detection`` captures the strict
    # behaviour these defaults restore.
    impulse_body_to_range_ratio_min: float = 0.6  # PR #64: 0.0 → 0.6
    impulse_atr_multiple_min: float = 1.0  # PR #64: 0.7 → 1.0
    atr_period: int = 14
    max_impulse_run_candles: int = 5
    min_base_candles: int = 1
    max_base_candles: int = 5
    base_range_to_impulse_ratio_max: float = 0.6  # PR #64: 1.0 → 0.6
    base_max_body_to_impulse_body_ratio: float = 0.4
    pattern_lookback_bars: int = 50

    # Zone size filter
    zone_min_size_points: float = 3.0  # Nov 2026: 5 → 3 (real zones are often 3-5 pts)
    zone_max_size_points: float = 80.0

    # Strong Point (loosened — only the SL buffer matters now)
    sl_buffer_points: float = 17.5

    # XAUTISM zone rules (see StrongPointConfig for details).
    allowed_pattern_types: tuple[str, ...] = ("DBR", "RBD")
    pattern_detector: str = "vertex"
    """``vertex`` (default, Nov 2026) = M / W vertex zones, see
    :mod:`bot.strategy.vertex`. ``classic`` = the old ERC leg /
    small-candle base detector (kept, switch back by setting this)."""
    vertex_min_base: int = 3
    vertex_max_base: int = 8
    vertex_max_leg: int = 5
    vertex_exit_frac: float = 0.5
    vertex_leg_min_frac: float = 1.0
    """Leg out (and leg in, unless ``vertex_leg_in_min_frac``) must move at
    least this many zone heights on the line chart."""
    vertex_leg_in_min_frac: float | None = 0.5
    """23 Nov 2026 (Tommy): the leg in only has to move half a zone height
    (the leg out still a full one). His 3611.47-3621.94 M5 buy that day had
    a 10.43 pt leg in for a 10.47 pt zone and was missed. 3-month backtest
    (14 Aug - 13 Nov 2026, Claude FTMO): +£4,301 vs +£2,663, drawdown -£415
    vs -£504. None = same as ``vertex_leg_min_frac``."""
    vertex_foot_zigzag_frac: float = 0.25
    """Zigzag foot: ignore pullbacks whose bounce is under 25 % of the zone
    height when finding the BOS / TP level. 0 = old first-dip foot.
    23 Nov 2026: tried 1.0 (walk back to the 'real' swing, PR #126) and put
    back the same night: on the M5 bot it pushed the TP / BOS too far away
    (12-month M5 bot backtest at £50: -£538 with it, +£358 without)."""
    vertex_require_mw: bool = True
    """Only real M / W zones: the W / M on the line chart (closes), box wick to wick (see :func:`bot.strategy.vertex.is_real_mw`).
    Tommy's standard zone rule for every bot and timeframe (20 Nov 2026)."""
    vertex_mw_min_pull: float = 0.10
    """M / W middle top / dip must be at least this share of the zone height."""
    vertex_mw_max_apart: float = 0.5
    """The two bottoms / tops may be at most this share of the zone height apart."""
    vertex_mw_leg_in_end_counts: bool = True
    """23 Nov 2026: the last leg-in candle's close can be the first top /
    bottom of the M / W (see :class:`bot.strategy.vertex.VertexConfig`)."""
    require_bos: bool = True
    bos_swing_strength: int = 2
    bos_close_beyond_wick: bool = False
    """BOS must close beyond the swing's wick (M1 bot, 12 Nov 2026)."""
    freshness: Literal["first_touch", "fendi"] = "fendi"
    """23 Nov 2026, both bots: Fendi freshness. A zone stays tradeable after
    touches until price reaches its SL level or touches it and then
    reaches its TP; bodies closing into it don't kill it. ``"first_touch"``
    is the old rule (``require_fresh_since_bos`` / ``used_once_left`` and
    the body checks). See :class:`bot.strategy.strong_point.StrongPointConfig`."""
    flip_zones: bool = False
    """Add flip zones (26 Dec 2026, :mod:`bot.strategy.flip_zones`): an M / W
    zone that based inside and then failed, traded the other way."""
    fendi_touch_after_bos: bool = False
    """Fendi freshness counts touches from the BOS on (29 Dec 2026). See
    :class:`bot.strategy.strong_point.StrongPointConfig`."""
    fendi_tp_cycles: int = 1
    """Touch -> TP trips that use a zone up under Fendi freshness (26 Dec
    2026, second touch). See :class:`bot.strategy.strong_point.StrongPointConfig`."""
    require_fresh_since_bos: bool = True
    used_once_left: bool = True
    """Zone used once price has left it and come back, even before the
    BOS (Tommy's freshness rule, 13 Nov 2026, both bots). First-touch
    freshness only."""

    # TP1 target — read by ``main`` when computing TP1 for each zone.
    # Kept on the pipeline config so the operator only tunes one config
    # object even though :func:`run_strategy_pipeline` doesn't consume
    # this field directly.
    tp1_local_peak_lookback_bars: int = 50

    # PR #56 (partial): zone freshness window for the dedup pre-flight.
    #
    # ``Bot._zone_already_used`` only blocks new setups on overlapping
    # CONSUMED / VIOLATED / FLIPPED zones whose ``created_at`` is
    # within the last ``zone_freshness_hours``. Older "burnt" zones
    # don't block fresh patterns.
    #
    # Solves the production graveyard problem (87 dead zones
    # accumulated over 8 days blocking every fresh pattern in a
    # 250-point band) without permanently turning off dedup. The
    # 6-hour default treats "more than one session ago" as ancient
    # history.
    #
    # PR #56's loader half (``_load_confirmed_candidates`` freshness)
    # was removed when PR #55 was reverted — the bot is back to
    # acting on pipeline-fresh detections only.
    #
    # Tunable: smaller = more aggressive re-engagement; larger = more
    # respect for recent dead zones. Set to 0 to disable (restores
    # the pre-PR-#56 "any age" behaviour).
    zone_freshness_hours: float = 6.0

    # PR #60: zone is strict wick-to-wick of the base candles only.
    # No extension into bordering impulse bars by default.
    #
    # History: PR #57 introduced a symmetric N-bar extension to catch
    # rejection wicks on the border bars. That over-extended zones —
    # for a BUY (RBR) the impulse_before bar's high is the rally's
    # peak, pulling ``top`` way up; for a SELL (RBD) the impulse_after
    # bar's low is the drop's trough, pulling ``bottom`` way down.
    # Real-world example: a BUY zone marked 4476.60-4514.54 ($37.94
    # wide) when the actual rejection was ~$10-15 — the rally peak
    # got swept in as if it were the zone.
    #
    # ``mark_zone`` retains the ``wick_extend_bars`` kwarg as an
    # opt-in. When > 0 it is **direction-aware**: BUY widens only
    # ``bottom`` (lower rejection wicks), SELL widens only ``top``
    # (upper rejection wicks). The opposite side stays at base. The
    # default is ``0`` — strict base-only.
    zone_wick_extend_bars: int = 0


def vertex_config(cfg: StrategyPipelineConfig) -> VertexConfig:
    """The vertex detector settings that go with a pipeline config."""
    return VertexConfig(
        min_base=cfg.vertex_min_base, max_base=cfg.vertex_max_base,
        max_leg=cfg.vertex_max_leg, exit_frac=cfg.vertex_exit_frac,
        leg_min_frac=cfg.vertex_leg_min_frac,
        leg_in_min_frac=cfg.vertex_leg_in_min_frac,
        foot_zigzag_frac=cfg.vertex_foot_zigzag_frac,
        require_mw=cfg.vertex_require_mw,
        mw_min_pull=cfg.vertex_mw_min_pull,
        mw_max_apart=cfg.vertex_mw_max_apart,
        mw_leg_in_end_counts=cfg.vertex_mw_leg_in_end_counts,
    )


def run_strategy_pipeline(
    df: pd.DataFrame,
    config: StrategyPipelineConfig | None = None,
    *,
    patterns: list | None = None,
) -> list[ValidatedZone]:
    """Run all strategy stages; return tradeable zones."""
    cfg = config or StrategyPipelineConfig()

    pattern_cfg = PatternConfig(
        impulse_body_to_range_ratio_min=cfg.impulse_body_to_range_ratio_min,
        impulse_atr_multiple_min=cfg.impulse_atr_multiple_min,
        atr_period=cfg.atr_period,
        max_impulse_run_candles=cfg.max_impulse_run_candles,
        min_base_candles=cfg.min_base_candles,
        max_base_candles=cfg.max_base_candles,
        base_range_to_impulse_ratio_max=cfg.base_range_to_impulse_ratio_max,
        base_max_body_to_impulse_body_ratio=cfg.base_max_body_to_impulse_body_ratio,
        lookback_bars=cfg.pattern_lookback_bars,
    )
    if patterns is not None:
        # Pre-detected patterns (backtest cache); indices are df-relative.
        wick_extend = 0 if cfg.pattern_detector == "vertex" else cfg.zone_wick_extend_bars
    elif cfg.pattern_detector == "vertex":
        patterns = detect_vertex_patterns(df, vertex_config(cfg))
        wick_extend = 0   # vertex zones are exactly wick to wick
    else:
        patterns = detect_patterns(df, pattern_cfg)
        wick_extend = cfg.zone_wick_extend_bars
    if cfg.flip_zones and patterns:
        from bot.strategy.flip_zones import find_flip_zones
        patterns = list(patterns) + find_flip_zones(patterns, df)

    refinement_cfg = RefinementConfig(
        zone_min_size_points=cfg.zone_min_size_points,
        zone_max_size_points=cfg.zone_max_size_points,
    )
    sp_cfg = StrongPointConfig(
        sl_buffer_points=cfg.sl_buffer_points,
        allowed_pattern_types=cfg.allowed_pattern_types,
        require_bos=cfg.require_bos,
        bos_swing_strength=cfg.bos_swing_strength,
        bos_close_beyond_wick=cfg.bos_close_beyond_wick,
        require_fresh_since_bos=cfg.require_fresh_since_bos,
        used_once_left=cfg.used_once_left,
        freshness=cfg.freshness,
        fendi_tp_cycles=cfg.fendi_tp_cycles,
        fendi_touch_after_bos=cfg.fendi_touch_after_bos,
    )

    # Swings are needed by every pattern's BOS check; compute them once.
    swings = (
        detect_swings(df, cfg.bos_swing_strength)
        if cfg.require_bos and patterns else []
    )

    validated: list[ValidatedZone] = []
    for pattern in patterns:
        try:
            zone = mark_zone(
                pattern, df,
                wick_extend_bars=wick_extend,
            )
            refined = refine_zone(zone, df, refinement_cfg)
            vz = validate_strong_point(refined, df, sp_cfg, swings=swings)
            # Return every validated zone (tradeable or not). The caller
            # decides what to do with each — main.py persists the
            # is_tradeable=True subset and only attempts placement on
            # is_strong_point=True. Non-tradeable zones are still useful
            # for downstream callers (debug / backtest diagnostics).
            validated.append(vz)
        except Exception:
            logger.exception(
                "strategy pipeline: per-pattern error; skipping and continuing"
            )
            continue

    logger.debug(
        "strategy pipeline: {} patterns → {} validated zones "
        "({} tradeable, {} strong point)",
        len(patterns), len(validated),
        sum(1 for v in validated if v.refined_zone.is_tradeable),
        sum(1 for v in validated if v.is_strong_point),
    )
    return validated

"""Strong Point gate — loosened entry rules (May 2026 refinement).

Background
----------
Earlier versions required a **break-and-close** confirmation before a
zone became tradeable: a body close past the nearest opposite-side
structural swing. That waited for a "Strong Point" structural signal
before letting a setup fire. It also pinned SL to a structural swing
(``sl_anchor_swing``).

The user has loosened both rules: trade on the **first retest** of any
fresh size-filter-passing zone, with SL pinned to the zone bound
itself plus a fixed buffer. The TP1 target moves out of this module
into :mod:`bot.strategy.tp_target` (nearest local peak/low).

What this module now does
-------------------------

1. :func:`validate_strong_point` is a **passthrough** that returns
   ``is_strong_point=True`` for every zone whose size filter passed
   (:attr:`RefinedZone.is_tradeable`), **except** when the zone has
   already been body-closed past in the wrong direction since
   pattern formation. That last check is a minimal safety net:
   ``zones`` rows that have transitioned to VIOLATED are caught by
   the dedup pre-flight (PR #35), but a freshly-detected pattern
   may have been broken between formation and detection without
   ever being persisted — the lifecycle system can't catch that.

2. :func:`compute_sl_price` derives SL straight from the zone bound:
   ``zone.bottom - sl_buffer_points`` for BUY, mirror for SELL.

What this module does NOT do
----------------------------
- It does not consume :class:`~bot.strategy.structure.Swing` lists
  any more — the BoS target / SL anchor logic is gone.
- It does not compute TP1 — that lives in
  :mod:`bot.strategy.tp_target` so the orchestrator can decide
  whether a fresh zone has a tradeable TP1 before committing to
  order placement.

``ValidatedZone`` shape
-----------------------
Kept stable for downstream type-stability — ``broken_swing``,
``broken_at``, and ``sl_anchor_swing`` are all permanently ``None``
in the loosened flow but the fields stay on the dataclass so a
future tightening doesn't churn the schema. ``validation_failures``
now carries at most one of ``NOT_TRADEABLE`` or
``ZONE_VIOLATED_BEFORE_RETEST``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

from bot.strategy.pattern_detection import Pattern
from bot.strategy.structure import Swing, detect_swings
from bot.strategy.zone_marking import Direction
from bot.strategy.zone_refinement import RefinedZone


ValidationFailure = Literal[
    "NOT_TRADEABLE",
    "ZONE_VIOLATED_BEFORE_RETEST",
    "PATTERN_NOT_ALLOWED",
    "NO_BOS",
    "ZONE_USED_SINCE_BOS",
    "ZONE_REENTERED_BEFORE_BOS",
]


@dataclass(frozen=True)
class StrongPointConfig:
    """Tunables for the (now minimal) Strong Point gate."""

    sl_buffer_points: float = 17.5
    """Buffer in price units below the zone bottom (BUY) or above the
    zone top (SELL). Applied directly to the zone bound — no swing
    anchor. Spec wording: '$17.50 below the zone for BUY' (mirror SELL).
    """

    # ---- XAUTISM zone rules (Nov 2026) ----------------------------------
    allowed_pattern_types: tuple[str, ...] = ("DBR", "RBD")
    """Only reversal bases are traded. RBR / DBD continuation bases are
    weaker and rejected with ``PATTERN_NOT_ALLOWED``. Pass all four to
    restore the old behaviour."""

    require_bos: bool = True
    """The move out of the base must body-close past the last swing
    before the base (swing HIGH for a DBR, swing LOW for an RBD). That
    swing is stored on ``broken_swing`` and is the TP1 level; the
    breaking bar's time is ``broken_at`` (the zone's birth)."""

    bos_swing_strength: int = 2
    bos_close_beyond_wick: bool = False
    """Tommy's stricter BOS (M1 bot since 12 Nov 2026): the move out must
    CLOSE beyond the wick of the swing before the base (the highest high
    around a swing HIGH, lowest low around a swing LOW), not just beyond
    its close. TP1 stays at the same swing."""
    """Swing pivot strength on closes (the line-chart W / M points)."""

    freshness: Literal["first_touch", "fendi"] = "first_touch"
    """``"fendi"`` (Tommy, 23 Nov 2026, both bots): a zone is NOT used up
    by touches or by bodies closing into / through it. After the BOS it
    stays tradeable until price reaches its SL level (30 % of the zone
    height past the far edge) or touches it and then reaches its TP (the
    BOS swing, 0.3 early) without a trade. A zone that has been traded is
    still done for good (the bot's traded-zone list). ``require_fresh_since_bos``,
    ``used_once_left`` and the body checks are the ``"first_touch"`` rules."""
    fendi_tp_cycles: int = 1
    """Fendi freshness only (26 Dec 2026, Tommy, second touch): how many
    touch -> TP trips use a zone up. 1 = the first trip uses it (the rule
    since 23 Nov). 2 = a zone that was touched and went to its TP stays
    tradeable for one more return; the second trip (or its SL level) uses it."""
    fendi_touch_after_bos: bool = False
    """29 Dec 2026 (Tommy): Fendi freshness only counts touches from the BOS
    on (a touch before it was before the zone was a zone)."""
    require_fresh_since_bos: bool = True
    used_once_left: bool = True
    """Tommy's freshness rule (13 Nov 2026, both bots): once a candle has
    opened AND closed fully outside the zone, any later touch (even a
    wick, even before the BOS) uses the zone up for good. A later BOS
    doesn't make it fresh again."""
    """Only the first retest is traded: if any bar after the BOS bar has
    already traded into the zone edge (BUY: low <= top, SELL:
    high >= bottom) the zone is used (``ZONE_USED_SINCE_BOS``). Bars
    between the base and the BOS don't count. A near miss that never
    reaches the edge leaves the zone fresh."""


@dataclass(frozen=True)
class ValidatedZone:
    """Output of :func:`validate_strong_point`.

    Field surface kept stable across the methodology change so
    downstream consumers (``order_manager``, ``main.py``, dashboard)
    don't need to fork their typing. In the loosened flow,
    ``broken_swing`` / ``broken_at`` / ``sl_anchor_swing`` are always
    ``None``.
    """

    direction: Direction
    top: float
    bottom: float
    formed_at: pd.Timestamp
    source_pattern: Pattern
    refined_zone: RefinedZone

    is_strong_point: bool
    validation_failures: list[ValidationFailure]

    broken_swing: Swing | None
    """Always ``None`` in the loosened flow. Kept for shape stability."""

    broken_at: pd.Timestamp | None
    """Always ``None`` in the loosened flow."""

    sl_anchor_swing: Swing | None
    """Always ``None`` in the loosened flow. SL is zone-bound based;
    see :func:`compute_sl_price`."""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def validate_strong_point(
    refined: RefinedZone,
    df: pd.DataFrame,
    config: StrongPointConfig | None = None,
    *,
    swings: list[Swing] | None = None,
) -> ValidatedZone:
    """Decide whether ``refined`` is currently tradeable.

    Two gates only:

    1. Size filter (delegated to :func:`refine_zone` upstream).
    2. Body-break safety: if any bar **after** pattern formation has
       already body-closed past the wrong-side zone bound, the zone
       is dead and we won't enter on retest. This is the minimal
       protection against trading "obviously broken" zones whose
       persisted state hasn't been written yet (so the lifecycle
       dedup can't catch them).

    No break-and-close confirmation. No SL anchor lookup. No swing
    list. Pure pass / fail.
    """
    cfg = config or StrongPointConfig()
    failures: list[ValidationFailure] = []

    if not refined.is_tradeable:
        failures.append("NOT_TRADEABLE")
        return _build_unvalidated(refined, failures)

    ptype = _pattern_code(refined.source_pattern)
    if ptype not in cfg.allowed_pattern_types:
        failures.append("PATTERN_NOT_ALLOWED")
        return _build_unvalidated(refined, failures)

    fendi = cfg.freshness == "fendi"
    if not fendi and _zone_body_broken_since_formation(refined, df):
        failures.append("ZONE_VIOLATED_BEFORE_RETEST")
        return _build_unvalidated(refined, failures)

    broken_swing: Swing | None = None
    broken_at: pd.Timestamp | None = None
    if cfg.require_bos:
        bos = find_bos(
            refined, df, swing_strength=cfg.bos_swing_strength, swings=swings,
            beyond_wick=cfg.bos_close_beyond_wick,
        )
        if bos is None:
            failures.append("NO_BOS")
            return _build_unvalidated(refined, failures)
        broken_swing, bos_idx = bos
        broken_at = df.index[bos_idx]
        if fendi:
            # From the end of the leg out, not the BOS: a touch before the
            # BOS that then went on to the TP has used the zone too.
            since = min(refined.source_pattern.impulse_after.end_index, bos_idx)
            if _fendi_used(refined, df, since, float(broken_swing.price),
                           tp_cycles=cfg.fendi_tp_cycles,
                           touch_after_bos=cfg.fendi_touch_after_bos):
                failures.append("ZONE_USED_SINCE_BOS")
                return _build_unvalidated(refined, failures)
        elif cfg.require_fresh_since_bos and _zone_touched_after(
            refined, df, bos_idx,
        ):
            failures.append("ZONE_USED_SINCE_BOS")
            return _build_unvalidated(refined, failures)
        if not fendi and cfg.used_once_left and _reentered_after_leaving(refined, df, bos_idx):
            failures.append("ZONE_REENTERED_BEFORE_BOS")
            return _build_unvalidated(refined, failures)

    logger.debug(
        "Strong Point (passthrough): {} zone {:.2f}-{:.2f} tradeable",
        refined.direction, refined.bottom, refined.top,
    )
    return ValidatedZone(
        direction=refined.direction,
        top=refined.top,
        bottom=refined.bottom,
        formed_at=refined.formed_at,
        source_pattern=refined.source_pattern,
        refined_zone=refined,
        is_strong_point=True,
        validation_failures=[],
        broken_swing=broken_swing,
        broken_at=broken_at,
        sl_anchor_swing=None,
    )


def find_bos(
    refined: RefinedZone,
    df: pd.DataFrame,
    *,
    swing_strength: int = 2,
    swings: list[Swing] | None = None,
    beyond_wick: bool = False,
) -> tuple[Swing, int] | None:
    """Find the first break of structure out of the base.

    The reference is the **last swing before the base** on closes (the
    line-chart point the move into the base came from):

    * BUY (DBR): last swing HIGH before ``base.start_index``; BOS is the
      first bar after the base whose close is above it.
    * SELL (RBD): last swing LOW before the base; BOS is the first bar
      after the base whose close is below it.

    Returns ``(swing, bos_bar_index)`` or ``None`` when there is no
    reference swing or the level has not been broken yet.
    """
    pattern = refined.source_pattern
    base_start = pattern.base.start_index
    base_end = pattern.base.end_index
    want = "HIGH" if refined.direction == "BUY" else "LOW"
    foot = getattr(pattern, "foot_index", None)
    if foot is not None and 0 <= foot < len(df):
        # Vertex pattern: the BOS level is the foot of the leg in.
        all_swings = [Swing(index=foot, time=df.index[foot],
                            price=float(df["close"].iloc[foot]), kind=want)]
    else:
        all_swings = swings if swings is not None else detect_swings(df, swing_strength)
    before = [
        sw for sw in all_swings
        if sw.kind == want and sw.index < base_start
    ]
    if not before:
        return None
    ref = before[-1]
    level = ref.price
    if beyond_wick:
        # The wick of that swing: highest high / lowest low of the bars
        # around it, never reaching into the base.
        lo = max(0, ref.index - swing_strength)
        hi = min(base_start - 1, ref.index + swing_strength)
        if hi < lo:
            lo = hi = ref.index
        level = (float(df["high"].iloc[lo:hi + 1].max()) if refined.direction == "BUY"
                 else float(df["low"].iloc[lo:hi + 1].min()))
    closes = df["close"].to_numpy()
    for i in range(base_end + 1, len(df)):
        c = float(closes[i])
        if refined.direction == "BUY" and c > level:
            return ref, i
        if refined.direction == "SELL" and c < level:
            return ref, i
    return None


def compute_sl_price(
    validated: ValidatedZone, config: StrongPointConfig | None = None,
) -> float:
    """SL = zone bound ± buffer.

    * BUY:  ``zone.bottom - sl_buffer_points``
    * SELL: ``zone.top    + sl_buffer_points``

    The previous swing-anchor variant is gone — under the loosened
    rules the zone bound is the structural reference.
    """
    cfg = config or StrongPointConfig()
    if validated.direction == "BUY":
        return float(validated.bottom - cfg.sl_buffer_points)
    return float(validated.top + cfg.sl_buffer_points)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _zone_body_broken_since_formation(
    refined: RefinedZone, df: pd.DataFrame,
) -> bool:
    """True iff any bar after the pattern body-closed past the wrong side.

    For BUY: bar's close < zone.bottom (any bar).
    For SELL: bar's close > zone.top.

    Body-close only — a wick poking through doesn't count, matching
    the lifecycle module's :func:`zone_lifecycle.check_violation`
    convention. The scan begins one bar after
    ``pattern.impulse_after.end_index`` (the zone's formation bar);
    the formation bar itself can't be a "broken since formation"
    candidate by definition.
    """
    pattern_end_idx = refined.source_pattern.impulse_after.end_index
    n = len(df)
    if pattern_end_idx + 1 >= n:
        return False
    closes = df["close"].to_numpy()
    for i in range(pattern_end_idx + 1, n):
        bar_close = float(closes[i])
        if refined.direction == "BUY" and bar_close < refined.bottom:
            return True
        if refined.direction == "SELL" and bar_close > refined.top:
            return True
    return False


def _zone_touched_after(
    refined: RefinedZone, df: pd.DataFrame, bos_idx: int,
) -> bool:
    """True iff any bar after ``bos_idx`` traded into the zone edge."""
    if bos_idx + 1 >= len(df):
        return False
    if refined.direction == "BUY":
        lows = df["low"].to_numpy()[bos_idx + 1:]
        return bool((lows <= refined.top).any())
    highs = df["high"].to_numpy()[bos_idx + 1:]
    return bool((highs >= refined.bottom).any())


def _fendi_used(
    refined: RefinedZone, df: pd.DataFrame, since_idx: int, bos_price: float,
    *, sl_frac: float = 0.3, tp_buffer: float = 0.3, tp_cycles: int = 1,
    touch_after_bos: bool = False,
) -> bool:
    """Fendi freshness (23 Nov 2026): True iff, after bar ``since_idx``
    (the end of the zone's leg out), price reached the zone's SL level
    (``sl_frac`` of the zone height past the far edge), or touched the
    zone and later reached its TP (the BOS swing, ``tp_buffer`` early),
    whether that touch came before or after the BOS. Touches that don't go
    on to the TP leave the zone fresh.

    ``tp_cycles`` (26 Dec 2026, second touch): how many touch -> TP trips
    it takes. With 2 a trip counts, then the next touch after that TP
    starts the second one.

    ``touch_after_bos`` (29 Dec 2026, Tommy): touch -> TP trips only count
    from the BOS (the first close past ``bos_price``); a touch before it was
    before the zone was a zone. The SL level still counts from the leg out."""
    if since_idx + 1 >= len(df):
        return False
    top, bottom = float(refined.top), float(refined.bottom)
    h = top - bottom
    highs = df["high"].to_numpy()[since_idx + 1:]
    lows = df["low"].to_numpy()[since_idx + 1:]
    buy = refined.direction == "BUY"
    if buy and (lows <= bottom - sl_frac * h).any():
        return True
    if not buy and (highs >= top + sl_frac * h).any():
        return True
    touch = (lows <= top) if buy else (highs >= bottom)
    tp = (highs >= bos_price - tp_buffer) if buy else (lows <= bos_price + tp_buffer)
    i, trips = 0, 0
    if touch_after_bos:
        closes = df["close"].to_numpy()[since_idx + 1:]
        brk = np.flatnonzero(closes > bos_price) if buy else np.flatnonzero(closes < bos_price)
        if not len(brk):
            return False
        i = int(brk[0]) + 1                  # from the bar after the BOS close
    while i < len(highs):
        t = np.nonzero(touch[i:])[0]
        if not len(t):
            return False
        t0 = i + int(t[0])
        u = np.nonzero(tp[t0:])[0]
        if not len(u):
            return False
        trips += 1
        if trips >= tp_cycles:
            return True
        i = t0 + int(u[0]) + 1
    return False


def _reentered_after_leaving(
    refined: RefinedZone, df: pd.DataFrame, bos_idx: int,
) -> bool:
    """True iff, between the base and the BOS, price left the zone (a
    candle opened AND closed fully outside it) and then came back into it
    (SELL: high >= bottom, BUY: low <= top). Touches after the BOS are
    the normal ``_zone_touched_after`` check."""
    base_end = refined.source_pattern.base.end_index
    end = min(bos_idx, len(df) - 1)
    if end <= base_end + 1:
        return False
    o = df["open"].to_numpy()[base_end + 1:end + 1]
    c = df["close"].to_numpy()[base_end + 1:end + 1]
    if refined.direction == "SELL":
        out = np.nonzero((o < refined.bottom) & (c < refined.bottom))[0]
        if not len(out):
            return False
        highs = df["high"].to_numpy()[base_end + 2 + out[0]:end + 1]
        return bool((highs >= refined.bottom).any())
    out = np.nonzero((o > refined.top) & (c > refined.top))[0]
    if not len(out):
        return False
    lows = df["low"].to_numpy()[base_end + 2 + out[0]:end + 1]
    return bool((lows <= refined.top).any())


def _pattern_code(pattern: Pattern) -> str:
    pt = getattr(pattern, "pattern_type", None)
    return str(getattr(pt, "value", pt))


def _build_unvalidated(
    refined: RefinedZone,
    failures: list[ValidationFailure],
) -> ValidatedZone:
    """ValidatedZone for any non-success path."""
    return ValidatedZone(
        direction=refined.direction,
        top=refined.top,
        bottom=refined.bottom,
        formed_at=refined.formed_at,
        source_pattern=refined.source_pattern,
        refined_zone=refined,
        is_strong_point=False,
        validation_failures=failures,
        broken_swing=None,
        broken_at=None,
        sl_anchor_swing=None,
    )

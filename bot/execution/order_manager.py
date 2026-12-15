"""Order manager — places Layer 1 (market) + writes WAITING rows for L2/L3.

**Strategy change (May 2026):** Layers 2 and 3 are no longer placed at
the broker as pending limit orders. They're tracked in Supabase as
``WAITING`` trade rows; the :mod:`bot.execution.entry_trigger` module
fires them as market orders when the live tick reaches each layer's
trigger price.

**TP1 refinement (May 2026, loosened-rules PR):** TP1 is now computed
in the strategy/orchestrator layer (see
:mod:`bot.strategy.tp_target`) and passed in as the ``tp1_price``
argument. The previous BOS_LEVEL / FIXED_DISTANCE machinery is gone
along with the break-and-close Strong Point gate that produced
``broken_swing``. The caller is expected to have already decided
whether a tradeable TP1 exists; ``place_layered_orders`` just
records it.

Why bot-managed instead of broker-pending:

* Real-time control of each entry decision — easier to skip if the
  setup invalidates between layers.
* Cleaner backtest path (same trigger logic on historical data as on
  live ticks).
* The bot can apply gating rules (news filter, exposure cap) right
  before each layer fires, not just at setup creation.

Pipeline order
--------------
::

    1. Compute layer prices (always doable, no I/O)
    2. Pre-checks (input validation, zone tradeable, SL sane)
    3. log_setup → Supabase (status=PENDING) ............ side effect #1
    4. place_market_order → MT5 (Layer 1) ............... side effect #2
    5. Resolve filled price; gap-through check
    6. log_trade for Layer 1 (FILLED) ................... side effect #3
    7. log_trade for Layers 2 + 3 (WAITING, no ticket)... side effects #4, #5

Failures degrade ``OrderPlacementResult.status``:

    PLACED   Layer 1 placed + all 3 trade rows written
    SKIPPED  Layer 1 placed but gap-through detected; Layer 1 closed
    FAILED   pre-checks failed OR Layer 1 itself failed

Design decisions
----------------

1. **Supabase before MT5.** Setup tracked even on MT5 failure;
   ``setup_id`` available to tag MT5 orders via ``comment``.

2. **No TP on the MT5 order.** Spec Section 6.1 needs a 50% close at
   TP1, which MT5's TP closes 100%. TP1 is bot-managed by
   ``tp1_manager``. Only SL on the broker side as a backstop.

3. **L2/L3 trade rows have ``mt5_ticket=None`` and ``entry_price=None``.**
   They get populated when ``entry_trigger`` fires the layers.

4. **TP1 is supplied, not computed.** Hoisting TP1 out of
   ``order_manager`` lets the orchestrator reject zones with no
   tradeable peak before any DB write or broker call — same shape
   as the SL-distance gate.

5. **Comment format**: ``bot:L1:s={first 8 chars of setup_id}`` — fits
   MT5's 31-char limit. Only Layer 1 gets a broker comment;
   ``entry_trigger`` writes its own comments when it fires L2/L3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal
from uuid import UUID

from loguru import logger

from bot.execution.mt5_connector import MT5Connector
from bot.execution.position_tracker import PositionTracker
from bot.logging.supabase_logger import (
    SetupInput,
    SupabaseLogger,
    TradeInput,
)
from bot.strategy.stacked import StackedPlan
from bot.strategy.strong_point import ValidatedZone

PlacementStatus = Literal["PLACED", "FAILED", "SKIPPED"]


@dataclass(frozen=True)
class OrderManagerConfig:
    symbol: str = "XAUUSD"

    # Gap-through tolerance in *price units*. Layer 1's filled price
    # must not be more than this much past the far zone edge. Default
    # 5 points = $0.05 (XAUUSD's smallest price increment).
    gap_tolerance_dollars: float = 0.05


@dataclass(frozen=True)
class OrderPlacementResult:
    setup_id: UUID | None
    layer_1_ticket: int | None  # broker ticket for Layer 1
    layer_2_trade_id: UUID | None  # Supabase row UUID for the WAITING L2 row
    layer_3_trade_id: UUID | None  # Supabase row UUID for the WAITING L3 row
    layer_1_filled_price: float | None
    sl_price: float
    tp1_price: float
    status: PlacementStatus
    error_messages: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def place_layered_orders(
    zone: ValidatedZone,
    zone_id: UUID,
    lot_size: float,
    sl_price: float,
    tp1_price: float,
    *,
    tp2_price: float | None = None,
    tp3_price: float | None = None,
    mt5: MT5Connector,
    supabase: SupabaseLogger,
    tracker: PositionTracker,
    config: OrderManagerConfig | None = None,
) -> OrderPlacementResult:
    """Place Layer 1 + write Supabase rows for Layers 2/3 (status=WAITING).

    Layers 2 and 3 are NOT sent to the broker. ``entry_trigger`` fires
    them as market orders when the live tick reaches their trigger price.

    Per-layer TPs (PR #41): ``tp1_price`` is required; ``tp2_price`` /
    ``tp3_price`` are best-effort at creation. NULL slots are
    recomputed by ``tp_manager`` against current bars when the
    previous layer's TP fires.

    On a successful PLACED outcome (Layer 1 filled + no gap-through),
    the setup is transitioned PENDING → ACTIVE via ``tracker``. This
    is the activation hook ``entry_trigger`` and ``tp_manager`` both
    rely on — without it (the pre-2026-05 state), Layers 2/3 never
    fire and TP management never runs. SKIPPED / FAILED outcomes do
    NOT promote the setup; it stays PENDING (and the cascade-cancel
    path eventually marks it SKIPPED).

    ``tp1_price`` is supplied by the caller (see
    :mod:`bot.strategy.tp_target`). Pre-checks reject obviously
    insane values (zero, wrong side of entry) but do not enforce a
    minimum distance or R:R ratio.
    """
    cfg = config or OrderManagerConfig()
    errors: list[str] = []

    # 1. Compute layer prices (TP1 already supplied).
    layer_1_price, layer_2_price, layer_3_price = (
        _compute_layer_prices(zone)
    )

    # 2. Pre-checks.
    pre_check_error = _validate_inputs(zone, lot_size, sl_price, tp1_price)
    if pre_check_error is not None:
        errors.append(pre_check_error)
        logger.warning(f"order_manager pre-check failed: {pre_check_error}")
        return _failed_result(sl_price, tp1_price, errors)

    # 3. Create setup record.
    #
    # v1 only handles Strong Point setups → entry_mode hardcoded.
    # When Imbalance (setup #4) lands, we'll add a discriminator field
    # on the validated zone (e.g. an ``is_imbalance`` flag emitted by
    # a future ImbalanceZone validator) and dispatch here.
    entry_mode = "STRONG_POINT_FIRST_TOUCH"
    try:
        setup_row = supabase.log_setup(SetupInput(
            zone_id=zone_id,
            direction=zone.direction,
            entry_mode=entry_mode,
            planned_layer1_price=Decimal(str(layer_1_price)),
            planned_layer2_price=Decimal(str(layer_2_price)),
            planned_layer3_price=Decimal(str(layer_3_price)),
            planned_sl_price=Decimal(str(sl_price)),
            planned_tp1_price=Decimal(str(tp1_price)),
            planned_tp2_price=(
                Decimal(str(tp2_price)) if tp2_price is not None else None
            ),
            planned_tp3_price=(
                Decimal(str(tp3_price)) if tp3_price is not None else None
            ),
            status="PENDING",
        ))
        setup_id = UUID(str(setup_row["id"]))
    except Exception as e:
        errors.append(f"Supabase log_setup failed: {e}")
        logger.exception("order_manager: setup creation failed; aborting")
        return _failed_result(sl_price, tp1_price, errors)

    setup_id_short = str(setup_id)[:8]

    # 4. Place Layer 1 (market).
    try:
        layer_1_ticket = mt5.place_market_order(
            symbol=cfg.symbol,
            direction=zone.direction,
            lot_size=lot_size,
            sl=sl_price,
            tp=None,  # bot-managed; see module docstring.
            comment=f"bot:L1:s={setup_id_short}",
        )
    except Exception as e:
        errors.append(f"Layer 1 market order failed: {e}")
        logger.exception("order_manager: Layer 1 placement failed")
        _try_log_event(
            supabase, "ERROR",
            "Layer 1 placement failed",
            context={"error": str(e)},
            setup_id=setup_id,
        )
        return _failed_result(sl_price, tp1_price, errors, setup_id=setup_id)

    # 5. Resolve filled price + gap-through check.
    layer_1_filled_price = _resolve_filled_price(
        mt5, cfg.symbol, layer_1_ticket
    )
    if layer_1_filled_price is not None:
        gap = _detect_gap_through(
            zone, layer_1_filled_price, cfg.gap_tolerance_dollars
        )
        if gap is not None:
            try:
                mt5.close_position(layer_1_ticket)
            except Exception as e:
                errors.append(f"failed to close Layer 1 after gap: {e}")
                logger.exception("order_manager: close-on-gap failed")
            errors.append(gap)
            _try_log_event(
                supabase, "WARN", "Setup skipped: gap through zone",
                context={
                    "filled_price": layer_1_filled_price,
                    "zone_top": zone.top,
                    "zone_bottom": zone.bottom,
                    "tolerance": cfg.gap_tolerance_dollars,
                },
                setup_id=setup_id,
            )
            return OrderPlacementResult(
                setup_id=setup_id,
                layer_1_ticket=layer_1_ticket,
                layer_2_trade_id=None,
                layer_3_trade_id=None,
                layer_1_filled_price=layer_1_filled_price,
                sl_price=sl_price,
                tp1_price=tp1_price,
                status="SKIPPED",
                error_messages=errors,
            )

    # 6. Write trade records: Layer 1 FILLED, Layers 2/3 WAITING.
    layer_2_trade_id, layer_3_trade_id = _write_trade_rows(
        supabase=supabase,
        setup_id=setup_id,
        zone=zone,
        lot_size=lot_size,
        sl_price=sl_price,
        layer_1_ticket=layer_1_ticket,
        layer_1_filled_price=layer_1_filled_price,
        errors=errors,
    )

    # 7. Promote setup PENDING → ACTIVE. Layer 1 is on the broker and
    # the trade row is FILLED — the setup is "activated" and the
    # downstream managers (entry_trigger for Layers 2/3, tp1_manager
    # for TP1) gate on ``status == "ACTIVE"``. Without this hop those
    # managers silently skip the setup and Layers 2/3 + TP1 never
    # fire. (Bug 0 fix.)
    try:
        tracker.update_setup_status(setup_id, "ACTIVE")
    except Exception:
        errors.append(
            "Setup PENDING → ACTIVE transition failed; Layer 1 is on "
            "the broker but Layers 2/3 + TP1 won't fire until status "
            "is corrected. Reconciliation needed."
        )
        logger.exception(
            f"order_manager: failed to promote setup {setup_id} to ACTIVE"
        )

    return OrderPlacementResult(
        setup_id=setup_id,
        layer_1_ticket=layer_1_ticket,
        layer_2_trade_id=layer_2_trade_id,
        layer_3_trade_id=layer_3_trade_id,
        layer_1_filled_price=layer_1_filled_price,
        sl_price=sl_price,
        tp1_price=tp1_price,
        status="PLACED",
        error_messages=errors,
    )


def place_xautism_orders(
    zone: ValidatedZone,
    zone_id: UUID,
    total_lots: float,
    sl_price: float,
    tp1_price: float,
    *,
    first_touch_lots: float = 0.01,
    lot_step: float = 0.01,
    stacked: StackedPlan | None = None,
    layer2_lots: float | None = None,
    runner_keep_frac: float | None = None,
    broker_sl: float | None = None,
    mt5: MT5Connector,
    supabase: SupabaseLogger,
    tracker: PositionTracker,
    config: OrderManagerConfig | None = None,
) -> OrderPlacementResult:
    """XAUTISM entry model (Nov 2026, step 6).

    ``broker_sl`` (15 Dec 2026, M5 candle exit): the stop actually sent to
    the broker and stored on the trade rows (0.0 = no stop at the broker).
    ``sl_price`` is still the planned stop the size and checks use.

    ``runner_keep_frac`` (75/25 runner, e.g. 0.25): that share of the
    whole position keeps running past TP1 with a trailing stop
    (:mod:`bot.exits.runner_trail`). Layer 1 then has **no broker TP**
    (the bot closes it at TP1, or trails it if layer 2 never filled) and
    layer 2 is split into the main part (broker TP) and a runner part
    stored as layer 3 (same stop price, no TP). If the runner share rounds
    down to 0 lots, layer 2 stays in one piece with its TP.

    * Layer 1: ``first_touch_lots`` (0.01) as a market order the moment
      price touches the zone edge. SL **and TP1 sit at the broker**.
    * Layer 2: the rest of ``total_lots``, written as a WAITING row with
      ``order_type='STOP'``. :mod:`bot.execution.layer2_stop` places it
      at the broker as a BUY STOP at the zone top (SELL STOP at the
      bottom) once price is far enough inside the zone, so it fills as
      price comes back out. Same SL and TP as layer 1.
    * No layer 3.

    Planned prices on the setup row: layer 1 and layer 2 = the entry
    edge, layer 3 = the far edge (kept for reference; no L3 trade).
    """
    cfg = config or OrderManagerConfig()
    errors: list[str] = []

    edge = zone.top if zone.direction == "BUY" else zone.bottom
    far_edge = zone.bottom if zone.direction == "BUY" else zone.top
    layer2_price = edge
    layer2_type = "STOP"
    if stacked is not None:
        layer2_price = stacked.outer_entry
        layer2_type = "LIMIT"
        far_edge = stacked.outer_far_edge

    pre_check_error = _validate_inputs(zone, total_lots, sl_price, tp1_price)
    if pre_check_error is not None:
        errors.append(pre_check_error)
        logger.warning(f"order_manager pre-check failed: {pre_check_error}")
        return _failed_result(sl_price, tp1_price, errors)

    l1_lots = min(first_touch_lots, total_lots)
    l2_lots = (
        _floor_lots(layer2_lots, lot_step) if layer2_lots is not None
        else _floor_lots(total_lots - l1_lots, lot_step)
    )
    runner = runner_keep_frac is not None and runner_keep_frac > 0
    runner_lots = 0.0
    if runner and l2_lots > 0:
        runner_lots = _floor_lots((l1_lots + l2_lots) * float(runner_keep_frac), lot_step)
        if runner_lots >= l2_lots:
            runner_lots = 0.0  # too small to split; keep layer 2 whole
    l2_main_lots = round(l2_lots - runner_lots, 2)
    l1_broker_tp = None if runner else tp1_price

    try:
        setup_row = supabase.log_setup(SetupInput(
            zone_id=zone_id,
            direction=zone.direction,
            entry_mode="STRONG_POINT_FIRST_TOUCH",
            planned_layer1_price=Decimal(str(edge)),
            planned_layer2_price=Decimal(str(layer2_price)),
            planned_layer3_price=Decimal(str(far_edge)),
            planned_sl_price=Decimal(str(sl_price)),
            planned_tp1_price=Decimal(str(tp1_price)),
            status="PENDING",
        ))
        setup_id = UUID(str(setup_row["id"]))
    except Exception as e:
        errors.append(f"Supabase log_setup failed: {e}")
        logger.exception("order_manager: setup creation failed; aborting")
        return _failed_result(sl_price, tp1_price, errors)

    setup_id_short = str(setup_id)[:8]

    try:
        layer_1_ticket = mt5.place_market_order(
            symbol=cfg.symbol,
            direction=zone.direction,
            lot_size=l1_lots,
            sl=sl_price if broker_sl is None else broker_sl,
            # Broker-held TP, except in runner mode where the bot closes
            # layer 1 at TP1 (or trails it when it's the only layer in).
            tp=l1_broker_tp,
            comment=f"bot:L1:s={setup_id_short}",
        )
    except Exception as e:
        errors.append(f"Layer 1 market order failed: {e}")
        logger.exception("order_manager: Layer 1 placement failed")
        _try_log_event(
            supabase, "ERROR", "Layer 1 placement failed",
            context={"error": str(e)}, setup_id=setup_id,
        )
        # Nothing reached the broker: close the setup off so it can't
        # count against the one-trade limit (5 Nov 2026: 8 rejected
        # setups stayed PENDING and blocked the bot all night).
        _skip_setup(tracker, setup_id, f"L1_REJECTED: {e}")
        return _failed_result(sl_price, tp1_price, errors, setup_id=setup_id)

    layer_1_filled_price = _resolve_filled_price(mt5, cfg.symbol, layer_1_ticket)
    if layer_1_filled_price is not None:
        gap = _detect_gap_through(
            zone, layer_1_filled_price, cfg.gap_tolerance_dollars
        )
        if gap is not None:
            try:
                mt5.close_position(layer_1_ticket)
            except Exception as e:
                errors.append(f"failed to close Layer 1 after gap: {e}")
                logger.exception("order_manager: close-on-gap failed")
            errors.append(gap)
            _try_log_event(
                supabase, "WARN", "Setup skipped: gap through zone",
                context={
                    "filled_price": layer_1_filled_price,
                    "zone_top": zone.top,
                    "zone_bottom": zone.bottom,
                    "tolerance": cfg.gap_tolerance_dollars,
                },
                setup_id=setup_id,
            )
            _skip_setup(tracker, setup_id, "GAP_THROUGH")
            return OrderPlacementResult(
                setup_id=setup_id,
                layer_1_ticket=layer_1_ticket,
                layer_2_trade_id=None,
                layer_3_trade_id=None,
                layer_1_filled_price=layer_1_filled_price,
                sl_price=sl_price,
                tp1_price=tp1_price,
                status="SKIPPED",
                error_messages=errors,
            )

    try:
        supabase.log_trade(TradeInput(
            setup_id=setup_id,
            layer_number=1,
            direction=zone.direction,
            order_type="MARKET",
            mt5_ticket=layer_1_ticket,
            entry_price=(
                Decimal(str(layer_1_filled_price))
                if layer_1_filled_price is not None else None
            ),
            lot_size=Decimal(str(l1_lots)),
            sl_price=Decimal(str(sl_price if broker_sl is None else broker_sl)),
            tp_price=Decimal(str(tp1_price)),
            status="FILLED",
        ))
    except Exception as e:
        errors.append(f"Layer 1 trade row write failed: {e}")
        logger.exception(
            "order_manager: Layer 1 trade row write failed — "
            "broker has the order but Supabase doesn't; reconciliation needed"
        )

    layer_2_trade_id: UUID | None = None
    layer_3_trade_id: UUID | None = None
    if l2_main_lots > 0:
        try:
            row = supabase.log_trade(TradeInput(
                setup_id=setup_id,
                layer_number=2,
                direction=zone.direction,
                order_type=layer2_type,  # type: ignore[arg-type]
                mt5_ticket=None,
                entry_price=None,
                lot_size=Decimal(str(l2_main_lots)),
                sl_price=Decimal(str(sl_price if broker_sl is None else broker_sl)),
                tp_price=Decimal(str(tp1_price)),
                status="WAITING",
            ))
            layer_2_trade_id = UUID(str(row["id"]))
        except Exception as e:
            errors.append(f"Layer 2 {layer2_type} trade row failed: {e}")
            logger.exception("order_manager: Layer 2 row write failed")
    if runner_lots > 0:
        # 75/25 runner part of layer 2: same stop price, no broker TP.
        try:
            row = supabase.log_trade(TradeInput(
                setup_id=setup_id,
                layer_number=3,
                direction=zone.direction,
                order_type=layer2_type,  # type: ignore[arg-type]
                mt5_ticket=None,
                entry_price=None,
                lot_size=Decimal(str(runner_lots)),
                sl_price=Decimal(str(sl_price if broker_sl is None else broker_sl)),
                tp_price=None,
                status="WAITING",
            ))
            layer_3_trade_id = UUID(str(row["id"]))
        except Exception as e:
            errors.append(f"Runner {layer2_type} trade row failed: {e}")
            logger.exception("order_manager: runner row write failed")

    try:
        tracker.update_setup_status(setup_id, "ACTIVE")
    except Exception:
        errors.append(
            "Setup PENDING → ACTIVE transition failed; layer 2 won't be "
            "placed until status is corrected. Reconciliation needed."
        )
        logger.exception(
            f"order_manager: failed to promote setup {setup_id} to ACTIVE"
        )

    logger.info(
        f"XAUTISM setup {setup_id_short}: L1 {l1_lots} lots @ market "
        f"(edge {edge}), L2 {l2_main_lots} lots {layer2_type} @ {layer2_price} "
        + (f"+ runner {runner_lots} lots " if runner_lots > 0 else "")
        + f"pending{' (stacked)' if stacked else ''}, "
        f"sl={sl_price} tp={tp1_price}"
        + (" (runner mode: 75% at TP1, rest trails)" if runner else "")
    )
    return OrderPlacementResult(
        setup_id=setup_id,
        layer_1_ticket=layer_1_ticket,
        layer_2_trade_id=layer_2_trade_id,
        layer_3_trade_id=layer_3_trade_id,
        layer_1_filled_price=layer_1_filled_price,
        sl_price=sl_price,
        tp1_price=tp1_price,
        status="PLACED",
        error_messages=errors,
    )


def _floor_lots(value: float, step: float) -> float:
    """Floor to the lot step, guarding float noise (0.03 - 0.01 = 0.0199..)."""
    if value <= 0:
        return 0.0
    n = int(value / step + 1e-9)
    return round(n * step, 2)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _compute_layer_prices(
    zone: ValidatedZone,
) -> tuple[float, float, float]:
    """Return (layer_1_price, layer_2_price, layer_3_price).

    BUY: L1=zone.top, L2=midpoint, L3=zone.bottom. SELL: mirror.
    """
    midpoint = (zone.top + zone.bottom) / 2.0
    if zone.direction == "BUY":
        return zone.top, midpoint, zone.bottom
    return zone.bottom, midpoint, zone.top


def _validate_inputs(
    zone: ValidatedZone, lot_size: float, sl_price: float,
    tp1_price: float,
) -> str | None:
    if not zone.refined_zone.is_tradeable:
        return f"zone not tradeable: {zone.refined_zone.rejection_reason}"
    if not zone.is_strong_point:
        return "zone is not a Strong Point"
    if lot_size <= 0:
        return f"invalid lot_size: {lot_size}"
    if zone.direction == "BUY" and sl_price >= zone.top:
        return (
            f"SL ({sl_price}) must be below zone.top ({zone.top}) for BUY"
        )
    if zone.direction == "SELL" and sl_price <= zone.bottom:
        return (
            f"SL ({sl_price}) must be above zone.bottom ({zone.bottom}) for SELL"
        )
    # TP1 must be on the favourable side of Layer 1's entry.
    if zone.direction == "BUY" and tp1_price <= zone.top:
        return (
            f"TP1 ({tp1_price}) must be above zone.top ({zone.top}) for BUY"
        )
    if zone.direction == "SELL" and tp1_price >= zone.bottom:
        return (
            f"TP1 ({tp1_price}) must be below zone.bottom "
            f"({zone.bottom}) for SELL"
        )
    return None


def _resolve_filled_price(
    mt5: MT5Connector, symbol: str, ticket: int
) -> float | None:
    try:
        positions = mt5.get_open_positions(symbol=symbol)
    except Exception:
        logger.exception("order_manager: get_open_positions failed")
        return None
    for p in positions:
        if p.get("ticket") == ticket:
            price = p.get("price_open")
            if price is not None:
                return float(price)
    return None


def _detect_gap_through(
    zone: ValidatedZone, filled_price: float, tolerance: float
) -> str | None:
    """Error message if fill is past the far zone edge by > tolerance."""
    if zone.direction == "BUY":
        threshold = zone.bottom - tolerance
        if filled_price < threshold:
            return (
                f"GAP_THROUGH_ZONE: filled at {filled_price} below "
                f"zone.bottom={zone.bottom} - tolerance={tolerance}"
            )
    else:  # SELL
        threshold = zone.top + tolerance
        if filled_price > threshold:
            return (
                f"GAP_THROUGH_ZONE: filled at {filled_price} above "
                f"zone.top={zone.top} + tolerance={tolerance}"
            )
    return None


def _write_trade_rows(
    *,
    supabase: SupabaseLogger,
    setup_id: UUID,
    zone: ValidatedZone,
    lot_size: float,
    sl_price: float,
    layer_1_ticket: int,
    layer_1_filled_price: float | None,
    errors: list[str],
) -> tuple[UUID | None, UUID | None]:
    """Write all three trade rows. Best-effort.

    Returns (layer_2_trade_id, layer_3_trade_id). Either may be None
    if its insert failed — Layer 1 errors are logged but don't fail
    the whole call (Layer 1 is already on the broker; its row is
    repairable).
    """
    layer_2_trade_id: UUID | None = None
    layer_3_trade_id: UUID | None = None

    # Layer 1: FILLED with broker ticket and entry price.
    try:
        supabase.log_trade(TradeInput(
            setup_id=setup_id,
            layer_number=1,
            direction=zone.direction,
            order_type="MARKET",
            mt5_ticket=layer_1_ticket,
            entry_price=(
                Decimal(str(layer_1_filled_price))
                if layer_1_filled_price is not None else None
            ),
            lot_size=Decimal(str(lot_size)),
            sl_price=Decimal(str(sl_price)),
            tp_price=None,
            status="FILLED",
        ))
    except Exception as e:
        errors.append(f"Layer 1 trade row write failed: {e}")
        logger.exception(
            "order_manager: Layer 1 trade row write failed — "
            "broker has the order but Supabase doesn't; reconciliation needed"
        )

    # Layer 2: WAITING — entry_trigger will fire it.
    for layer_num in (2, 3):
        try:
            row = supabase.log_trade(TradeInput(
                setup_id=setup_id,
                layer_number=layer_num,
                direction=zone.direction,
                order_type="MARKET",  # all bot-fired layers are market orders
                mt5_ticket=None,
                entry_price=None,
                lot_size=Decimal(str(lot_size)),
                sl_price=Decimal(str(sl_price)),
                tp_price=None,
                status="WAITING",
            ))
            trade_id = UUID(str(row["id"]))
            if layer_num == 2:
                layer_2_trade_id = trade_id
            else:
                layer_3_trade_id = trade_id
        except Exception as e:
            errors.append(f"Layer {layer_num} WAITING trade row failed: {e}")
            logger.exception(
                f"order_manager: Layer {layer_num} WAITING row write failed"
            )

    return layer_2_trade_id, layer_3_trade_id


def _try_log_event(
    supabase: SupabaseLogger,
    level: str,
    message: str,
    *,
    context: dict,
    setup_id: UUID,
) -> None:
    """Best-effort bot_logs write — never raises."""
    try:
        supabase.log_event(
            level=level,  # type: ignore[arg-type]
            message=message,
            context=context,
            setup_id=setup_id,
        )
    except Exception:
        logger.exception("order_manager: log_event failed (non-fatal)")


def _skip_setup(tracker: PositionTracker, setup_id: UUID, reason: str) -> None:
    """Best-effort PENDING -> SKIPPED for a setup whose layer 1 never
    stayed open. Never raises."""
    try:
        tracker.update_setup_status(setup_id, "SKIPPED", skip_reason=reason[:200])
    except Exception:
        logger.exception(f"order_manager: could not mark setup {setup_id} SKIPPED")


def _failed_result(
    sl_price: float,
    tp1_price: float,
    errors: list[str],
    *,
    setup_id: UUID | None = None,
) -> OrderPlacementResult:
    return OrderPlacementResult(
        setup_id=setup_id,
        layer_1_ticket=None,
        layer_2_trade_id=None,
        layer_3_trade_id=None,
        layer_1_filled_price=None,
        sl_price=sl_price,
        tp1_price=tp1_price,
        status="FAILED",
        error_messages=list(errors),
    )

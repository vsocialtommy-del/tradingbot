"""Tommy's 23 Nov 2026 sell zone (MT5 M1 candles, broker time 17:50-18:58):
the M's first top is the close of the last leg-in candle. The BOS / TP is
the swing the leg in came from (3671.05); the 'real swing' version (3670.11,
PR #126) was put back the same night."""

from __future__ import annotations

import pandas as pd
from loguru import logger

from bot.profiles import build_profile
from bot.strategy.levels import LevelsConfig, compute_levels
from bot.strategy.pipeline import run_strategy_pipeline

ROWS = [
    (3667.15, 3672.73, 3666.82, 3671.22),
    (3671.22, 3671.85, 3669.15, 3670.89),
    (3670.90, 3671.74, 3668.90, 3669.39),
    (3669.36, 3670.33, 3668.76, 3669.47),
    (3669.54, 3669.97, 3667.79, 3667.95),
    (3667.87, 3669.24, 3666.86, 3668.42),
    (3668.46, 3669.95, 3667.30, 3667.86),
    (3667.86, 3668.71, 3667.13, 3667.26),
    (3667.22, 3670.00, 3666.92, 3669.29),
    (3669.33, 3670.04, 3667.96, 3669.11),
    (3669.10, 3675.55, 3668.40, 3674.64),
    (3674.65, 3674.66, 3672.01, 3672.42),
    (3672.42, 3674.37, 3670.82, 3672.74),
    (3672.79, 3673.06, 3668.57, 3668.64),
    (3668.80, 3669.40, 3665.80, 3666.25),
    (3666.14, 3668.43, 3666.14, 3667.63),
    (3667.77, 3668.83, 3665.78, 3665.96),
    (3665.94, 3668.52, 3665.57, 3667.90),
    (3667.88, 3668.46, 3667.09, 3667.58),
    (3667.48, 3668.64, 3665.66, 3668.60),
    (3668.58, 3669.29, 3666.29, 3667.54),
    (3667.52, 3668.41, 3666.09, 3667.97),
    (3667.94, 3672.82, 3667.46, 3672.65),
    (3672.65, 3672.91, 3670.74, 3671.46),
    (3671.46, 3671.74, 3669.96, 3670.16),
    (3670.23, 3670.40, 3667.71, 3670.32),
    (3670.27, 3671.37, 3668.99, 3668.99),
    (3669.01, 3672.42, 3669.01, 3671.67),
    (3671.69, 3672.34, 3670.79, 3672.01),
    (3671.94, 3675.60, 3671.39, 3675.41),
    (3675.42, 3676.10, 3673.81, 3673.90),
    (3673.77, 3673.91, 3668.66, 3670.11),
    (3670.14, 3672.26, 3670.14, 3670.57),
    (3670.57, 3671.10, 3668.96, 3670.30),
    (3670.49, 3672.09, 3670.41, 3670.92),
    (3670.95, 3672.12, 3669.18, 3672.05),
    (3672.05, 3672.68, 3671.25, 3671.99),
    (3672.01, 3672.30, 3670.57, 3671.05),
    (3670.96, 3673.40, 3670.68, 3672.86),
    (3672.84, 3675.14, 3671.97, 3674.79),
    (3674.79, 3675.67, 3673.72, 3674.46),
    (3674.42, 3675.16, 3673.56, 3673.92),
    (3673.92, 3674.49, 3672.73, 3673.86),
    (3673.87, 3674.18, 3673.24, 3674.01),
    (3673.99, 3675.35, 3673.36, 3674.16),
    (3674.15, 3675.27, 3673.43, 3674.42),
    (3674.44, 3674.62, 3670.62, 3671.27),
    (3671.27, 3671.43, 3668.35, 3669.13),
    (3669.06, 3669.35, 3666.06, 3666.52),
    (3666.74, 3667.07, 3664.21, 3664.68),
    (3664.72, 3665.50, 3662.81, 3663.25),
    (3663.25, 3663.25, 3660.62, 3660.62),
    (3660.65, 3661.92, 3658.48, 3660.11),
    (3659.89, 3663.12, 3659.27, 3661.74),
    (3662.04, 3662.89, 3660.90, 3662.35),
    (3662.35, 3662.35, 3658.33, 3659.85),
    (3659.81, 3660.86, 3657.37, 3657.43),
    (3657.40, 3661.76, 3657.36, 3661.22),
    (3661.20, 3663.58, 3660.96, 3661.55),
    (3661.51, 3662.45, 3660.88, 3660.96),
    (3660.92, 3662.08, 3660.46, 3661.85),
    (3661.86, 3664.12, 3661.62, 3663.07),
    (3663.04, 3663.41, 3661.82, 3661.82),
    (3661.78, 3663.42, 3661.68, 3663.32),
    (3663.33, 3664.47, 3662.59, 3664.45),
    (3664.43, 3667.91, 3664.31, 3667.63),
    (3667.41, 3668.68, 3666.74, 3668.40),
    (3668.51, 3669.70, 3668.01, 3669.70),
    (3669.70, 3670.99, 3668.96, 3670.70),
]


def _df() -> pd.DataFrame:
    idx = pd.date_range("2026-11-23 17:50", periods=len(ROWS), freq="1min", tz="UTC")
    return pd.DataFrame(ROWS, columns=["open", "high", "low", "close"], index=idx)


def _sells(cfg):
    logger.disable("bot")
    try:
        return [z for z in run_strategy_pipeline(_df(), cfg)
                if z.direction == "SELL" and z.is_strong_point]
    finally:
        logger.enable("bot")


def test_the_m_is_found() -> None:
    # Plain M1 bot rules: Claude FTMO's M1 zones need 4+ pts since 17 Dec
    # 2026 and this zone is 2.9 pts; the M rule under test is the same.
    cfg = build_profile("m1")[1]
    (z,) = _sells(cfg)
    assert (z.bottom, z.top) == (3672.73, 3675.67)        # the vertex, wick to wick
    assert z.broken_swing.price == 3671.05                 # the swing the leg in came from
    lv = compute_levels(z, _df(), LevelsConfig())
    assert (lv.entry, lv.tp1) == (3672.73, 3671.35)        # entry = lowest point of the M


def test_old_m_rule_missed_it_and_the_real_swing_option() -> None:
    from dataclasses import replace
    # Plain M1 bot rules: Claude FTMO's M1 zones need 4+ pts since 17 Dec
    # 2026 and this zone is 2.9 pts; the M rule under test is the same.
    cfg = build_profile("m1")[1]
    assert _sells(replace(cfg, vertex_mw_leg_in_end_counts=False)) == []
    (z,) = _sells(replace(cfg, vertex_foot_zigzag_frac=1.0))
    assert z.broken_swing.price == 3670.11                 # the 'real swing' (off by default)


# --------------------------------------------------------------------------- #
# The 3611.47-3621.94 M5 buy the same day (broker time 14:30-16:20, M5): its
# leg in moved 10.43 pts for a 10.47 pt zone. The leg in now only has to move
# half a zone height.
# --------------------------------------------------------------------------- #

ROWS_M5 = [
    (3614.83, 3618.14, 3613.14, 3618.10),
    (3618.09, 3623.12, 3618.09, 3621.31),
    (3621.32, 3621.37, 3617.14, 3618.15),
    (3618.16, 3618.55, 3612.96, 3615.81),
    (3615.83, 3617.37, 3613.14, 3615.51),
    (3615.51, 3619.33, 3614.30, 3617.10),
    (3617.13, 3622.67, 3614.25, 3616.57),
    (3616.57, 3622.50, 3614.49, 3622.00),
    (3622.10, 3625.56, 3618.12, 3621.32),
    (3621.32, 3623.80, 3618.68, 3623.33),
    (3623.67, 3627.71, 3622.23, 3626.88),
    (3626.98, 3631.88, 3626.33, 3626.94),
    (3626.95, 3627.48, 3619.18, 3619.56),
    (3619.54, 3622.46, 3616.02, 3616.45),
    (3616.45, 3621.94, 3614.66, 3618.45),
    (3618.61, 3620.62, 3614.24, 3615.43),
    (3615.60, 3616.56, 3611.47, 3615.19),
    (3615.17, 3659.91, 3615.17, 3654.42),
    (3654.31, 3665.99, 3645.95, 3659.96),
    (3659.96, 3665.81, 3652.85, 3656.56),
    (3656.52, 3667.85, 3653.14, 3667.05),
    (3667.09, 3670.65, 3662.91, 3667.98),
    (3667.89, 3684.74, 3665.80, 3684.13),
]


def _df5() -> pd.DataFrame:
    idx = pd.date_range("2026-11-23 14:30", periods=len(ROWS_M5), freq="5min", tz="UTC")
    return pd.DataFrame(ROWS_M5, columns=["open", "high", "low", "close"], index=idx)


def _buys(cfg):
    logger.disable("bot")
    try:
        return [z for z in run_strategy_pipeline(_df5(), cfg)
                if z.direction == "BUY" and z.is_strong_point]
    finally:
        logger.enable("bot")


def test_m5_buy_with_a_small_leg_in_is_found_on_both_bots() -> None:
    from bot.plan import PlanConfig
    for cfg in (build_profile("m5")[1], PlanConfig().m5_pipeline):
        assert cfg.vertex_leg_in_min_frac == 0.5
        (z,) = _buys(cfg)
        assert (z.bottom, z.top) == (3611.47, 3621.94)
        assert z.broken_swing.price == 3626.88
        assert compute_levels(z, _df5(), LevelsConfig()).entry == 3621.94


def test_m5_buy_missed_with_the_full_zone_leg_in_rule() -> None:
    from dataclasses import replace
    assert _buys(replace(build_profile("m5")[1], vertex_leg_in_min_frac=None)) == []

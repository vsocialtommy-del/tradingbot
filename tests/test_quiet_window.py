"""FTMO bot: no new trades 13:00-15:00 UK (Tommy, 8 Dec 2026). Open
trades keep running. The M5 demo bot is unchanged."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from bot.profiles import build_profile
from tests.test_main import (  # noqa: F401
    _xautism,
    bot,
    mock_mt5,
    mock_supabase,
)


def _on(b):
    _xautism(b)
    b.config = replace(b.config, no_new_trades_uk=(("13:00", "15:00"),))


@pytest.mark.parametrize("when, inside", [
    (datetime(2026, 12, 8, 12, 59, tzinfo=UTC), False),
    (datetime(2026, 12, 8, 13, 0, tzinfo=UTC), True),
    (datetime(2026, 12, 8, 14, 59, tzinfo=UTC), True),
    (datetime(2026, 12, 8, 15, 0, tzinfo=UTC), False),
    (datetime(2026, 6, 9, 12, 30, tzinfo=UTC), True),   # summer: 13:30 BST
    (datetime(2026, 6, 9, 14, 0, tzinfo=UTC), False),   # summer: 15:00 BST
])
def test_window_uses_uk_time(bot, when, inside) -> None:  # noqa: F811
    b, _ = bot
    _on(b)
    assert (b._quiet_window(when) is not None) == inside


def test_off_by_default(bot) -> None:  # noqa: F811
    b, _ = bot
    assert b._quiet_window(datetime(2026, 12, 8, 13, 30, tzinfo=UTC)) is None


def test_no_new_trades_in_window(bot, mocker) -> None:  # noqa: F811
    b, _ = bot
    _on(b)
    now = datetime(2026, 12, 8, 13, 30, tzinfo=UTC)
    b.state.last_config_refresh = now
    mocker.patch("bot.main.run_strategy_pipeline", return_value=[])
    pending = mocker.patch.object(b, "_try_place_pending")
    b.run_iteration(now)
    pending.assert_not_called()


def test_open_trades_not_closed(bot, mock_mt5, mocker) -> None:  # noqa: F811
    b, _ = bot
    _on(b)
    now = datetime(2026, 12, 8, 13, 0, tzinfo=UTC)
    b.state.last_config_refresh = now
    mocker.patch("bot.main.run_strategy_pipeline", return_value=[])
    b.run_iteration(now)
    mock_mt5.close_position.assert_not_called()


def test_block_removed_22_dec_2026() -> None:
    """Tommy removed Claude FTMO's 13:00-15:00 block (22 Dec 2026); the
    window code stays for when it goes back on."""
    assert build_profile("m1", plan=True)[0].no_new_trades_uk == ()
    assert build_profile("m5")[0].no_new_trades_uk == ()

"""Trade review on the dashboard (Tommy, 16 Dec 2026): the bot copies his
yes / no / unknown answers to logs/journal/<bot>/<account>/reviews.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from bot.journal.journal import TradeJournal


class SB:
    def __init__(self, rows=None, exc=None):
        self.rows, self.exc, self.calls = rows or [], exc, 0

    def trade_reviews(self, bot):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.rows


def _j(sb, tmp_path: Path | None):
    return TradeJournal(sb, bot="M1", bot_label="CLAUDE FTMO", symbol="XAUUSD",
                        since=datetime(2026, 11, 24, tzinfo=timezone.utc), default_tf="M1",
                        local_dir=tmp_path)


ROWS = [
    {"account": 540334604, "setup_key": "e5f22ad2", "verdict": "no", "reasons": ["Not an M/W"],
     "note": "FVG, wanted an M", "updated_at": "2026-12-16T07:30:00+00:00"},
    {"account": 540334604, "setup_key": "f34fb5d4", "verdict": "no", "reasons": ["Flat W/M"],
     "note": "", "updated_at": "2026-12-16T07:31:00+00:00"},
    {"account": 540334604, "setup_key": "c8076e7f", "verdict": "yes", "reasons": [],
     "note": "", "updated_at": "2026-12-16T07:32:00+00:00"},
]


def test_reviews_saved_per_account(tmp_path) -> None:
    j = _j(SB(ROWS), tmp_path)
    assert j.sync_reviews() == 3
    data = json.loads((tmp_path / "M1" / "540334604" / "reviews.json").read_text())
    assert data["f34fb5d4"] == {"verdict": "no", "reasons": ["Flat W/M"], "note": "",
                                "updated_at": "2026-12-16T07:31:00+00:00"}
    assert data["c8076e7f"]["verdict"] == "yes"


def test_only_every_five_minutes(tmp_path) -> None:
    sb = SB(ROWS)
    j = _j(sb, tmp_path)
    j.sync_reviews(); j.sync_reviews()
    assert sb.calls == 1


def test_missing_table_warns_once_and_never_raises(tmp_path, mocker) -> None:
    warn = mocker.patch("bot.journal.journal.logger.warning")
    j = _j(SB(exc=RuntimeError('relation "trade_reviews" does not exist')), tmp_path)
    assert j.sync_reviews() == 0
    j._reviews_next = 0
    assert j.sync_reviews() == 0
    assert warn.call_count == 1
    assert not (tmp_path / "M1").exists()


def test_no_laptop_folder_does_nothing() -> None:
    sb = SB(ROWS)
    assert _j(sb, None).sync_reviews() == 0
    assert sb.calls == 0

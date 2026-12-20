"""Candle history export (Tommy, 14 Dec 2026): MT5 candles saved in the
"Export bars" format the backtest reads, read only, from each bot's own
terminal."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from bot.backtest.replay.market import load_mt5_bars
from bot.data import export_candles as ec

DT = [("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"),
      ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8")]


def _rates(start: int, n: int) -> np.ndarray:
    r = np.zeros(n, dtype=DT)
    for i in range(n):
        r[i] = (start + 60 * i, 3700 + i, 3701 + i, 3699 + i, 3700.5 + i, 100 + i, 45, 0)
    return r


def test_saved_file_reads_back_in_the_backtest(tmp_path) -> None:
    t0 = int(datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc).timestamp())
    r = np.concatenate([_rates(t0, 3), _rates(t0, 1)])[[3, 0, 1, 2]]   # out of order + a repeat
    f = tmp_path / "XAUUSD_M1.csv"
    f.write_text(ec.to_mt5_export(r), encoding="utf-8")
    bars = load_mt5_bars(str(f))
    assert len(bars) == 3
    assert str(bars.index[0]) == "2026-12-14 09:00:00+00:00"
    assert bars.iloc[1].to_dict() == {"open": 3701.0, "high": 3702.0, "low": 3700.0,
                                      "close": 3701.5, "volume": 101.0, "spread": pytest.approx(0.45)}


def test_empty_history_is_just_the_header() -> None:
    assert ec.to_mt5_export(np.array([])) == ec.HEADER + "\n"


class FakeMT5:
    TIMEFRAME_M1, TIMEFRAME_M5 = 1, 5

    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.init_kwargs = None
        self.shut = False
        self.calls: list[str] = []

    def initialize(self, **kw):
        self.init_kwargs = kw
        return self.ok

    def last_error(self):
        return (-10003, "IPC initialize failed")

    def account_info(self):
        return SimpleNamespace(login=540334604)

    def symbol_select(self, *a):
        return True

    def symbol_info(self, s):
        return SimpleNamespace(digits=2)

    def copy_rates_range(self, symbol, tf, a, b):
        t0 = int(a.timestamp()) // 60 * 60
        return _rates(t0, 2)

    def shutdown(self):
        self.shut = True

    def __getattr__(self, name):   # anything that would trade or change something
        raise AssertionError(f"export_candles must not call mt5.{name}")


def test_exports_read_only_and_lets_go(tmp_path, monkeypatch) -> None:
    (tmp_path / ".env.m1").write_text("MT5_PATH=C:/MT5 M1/terminal64.exe\nMT5_PASSWORD=x\n")
    fake = FakeMT5()
    monkeypatch.setattr(ec, "mt5", fake)
    lines = ec.export_slot("m1", 60, ["M1", "M5"], root=tmp_path, out_dir=tmp_path / "out")
    # attaches to the open terminal by its path only: no login, no password
    assert fake.init_kwargs == {"path": "C:/MT5 M1/terminal64.exe"}
    assert fake.shut
    for tf in ("M1", "M5"):
        f = tmp_path / "out" / "M1" / "540334604" / f"XAUUSD_{tf}.csv"
        assert len(load_mt5_bars(str(f))) == 6   # 60 days read a month at a time: 3 reads x 2 candles
    assert len(lines) == 2 and "Claude FTMO" in lines[0]
    assert not any("PASSWORD" in line or "shorter" in line for line in lines)


def test_terminal_not_open_is_reported(tmp_path, monkeypatch) -> None:
    (tmp_path / ".env").write_text("MT5_PATH=C:/MT5/terminal64.exe\n")
    monkeypatch.setattr(ec, "mt5", FakeMT5(ok=False))
    lines = ec.export_slot("m5", 10, ["M1"], root=tmp_path, out_dir=tmp_path / "out")
    assert "Is MT5 open?" in lines[0]


def test_missing_env_file_is_skipped(tmp_path) -> None:
    assert "not found" in ec.export_slot("m1", 10, ["M1"], root=tmp_path, out_dir=tmp_path)[0]


def test_eurusd_h1_export(tmp_path, monkeypatch) -> None:
    """20 Dec 2026: other symbols, for the EURUSD H1 backtest."""
    (tmp_path / ".env.m1").write_text("MT5_PATH=C:/MT5 M1/terminal64.exe\n")
    fake = FakeMT5()
    fake.TIMEFRAME_H1 = 16385
    seen = []
    fake.copy_rates_range = lambda symbol, tf, a, b: (seen.append((symbol, tf)), _rates(int(a.timestamp()) // 60 * 60, 2))[1]
    fake.symbol_info = lambda s: SimpleNamespace(digits=5)
    monkeypatch.setattr(ec, "mt5", fake)
    lines = ec.export_slot("m1", 30, ["H1"], root=tmp_path, out_dir=tmp_path / "out", symbol="EURUSD")
    assert (tmp_path / "out" / "M1" / "540334604" / "EURUSD_H1.csv").exists()
    assert seen and all(s == ("EURUSD", 16385) for s in seen)
    assert "EURUSD_H1.csv" in lines[0]

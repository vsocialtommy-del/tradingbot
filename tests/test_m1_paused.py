"""18 Dec 2026: M1 zones paused on Claude FTMO (M5 only)."""
from bot.profiles import build_profile


def test_claude_ftmo_m1_paused_by_default(monkeypatch):
    monkeypatch.delenv("PLAN_M1", raising=False)
    cfg, _ = build_profile("m1", plan=True)
    assert cfg.m1_zones_paused is True


def test_plan_m1_on_brings_them_back(monkeypatch):
    monkeypatch.setenv("PLAN_M1", "on")
    cfg, _ = build_profile("m1", plan=True)
    assert cfg.m1_zones_paused is False


def test_m5_zones_unaffected(monkeypatch):
    monkeypatch.delenv("PLAN_M1", raising=False)
    cfg, _ = build_profile("m1", plan=True)
    assert cfg.plan is not None and cfg.m5_tp_r == 2.0

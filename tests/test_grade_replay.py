"""20 Dec 2026: replay zones for blind grading."""
import json

from bot.journal import grade_replay as gr


class FakeSB:
    def __init__(self):
        self.files, self.rows = [], []

    def upload_file(self, bucket, path, data, ct):
        self.files.append((bucket, path, len(data), ct))

    def upsert_rows(self, table, rows, on_conflict):
        assert table == "trade_charts" and on_conflict == "bot,account,setup_key"
        self.rows += rows


def test_all_71_uploaded_blind_under_replay_account():
    sb = FakeSB()
    assert gr.upload(sb) == 71
    assert all(f[0] == "trade-charts" and f[1].startswith("M1/replay/") and f[2] > 10_000 for f in sb.files)
    keys = [r["setup_key"] for r in sb.rows]
    assert len(set(keys)) == 71 and all(len(k) == 8 and int(k, 16) >= 0 for k in keys)
    assert all(r["account"] == 0 and r["bot"] == "M1" and r["data"]["blind_path"] == r["path"] for r in sb.rows)


def test_replay_results_uploaded_for_the_scorecard():
    sb = FakeSB()
    sb.results = []
    orig = sb.upsert_rows

    def up(table, rows, on_conflict):
        if table == "zone_results":
            assert on_conflict == "bot,account,setup_key"
            sb.results += rows
        else:
            orig(table, rows, on_conflict)
    sb.upsert_rows = up
    gr.upload(sb)
    assert len(sb.results) == 71 and all(r["account"] == 0 and r["bot"] == "M1" for r in sb.results)


def test_scorecard_upload_waits_for_sql_023():
    class Boom(FakeSB):
        def upsert_rows(self, table, rows, on_conflict):
            raise RuntimeError('relation "zone_results" does not exist')
    assert gr.upload_results(Boom()) == 0


def test_no_results_on_the_pictures():
    zones = json.loads((gr.FOLDER / "zones.json").read_text())
    for z in zones:
        assert set(z) == {"key", "file", "opened_at", "direction"}   # no P&L, no exit

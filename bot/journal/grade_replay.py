"""Upload the 12-month replay's M5 zones to the blind grading page (20 Dec 2026).

The 71 M5 zones Claude FTMO took in the 12-month replay on FTMO candles are
drawn as blind pictures (cut at the entry, the bot's own picture code) in
``research/grade_replay``. This puts them on the dashboard's GRADE ZONES
(BLIND) screen next to the live ones, under account 0 ("replay") so they never
mix into the live calendar or day views. Results are not in the repo, so the
grading stays blind.

    python -m bot.journal.grade_replay      (grade_replay.bat)

Uses Claude FTMO's Supabase details from .env.m1 (nothing is printed).
Safe to run twice: it overwrites the same rows and pictures.
"""
from __future__ import annotations

import json
from pathlib import Path

from bot.journal.journal import BUCKET, VERSION

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "research" / "grade_replay"
REPLAY_ACCOUNT = 0


def rows_and_files(folder: Path = FOLDER) -> list[tuple[dict, str, Path]]:
    """(trade_charts row, storage path, local picture) for every replay zone."""
    out = []
    for z in json.loads((folder / "zones.json").read_text()):
        day = z["opened_at"][:10]
        path = f"M1/replay/{day}/{z['key']}_blind.png"
        row = {"bot": "M1", "account": REPLAY_ACCOUNT, "setup_key": z["key"], "path": path,
               "opened_at": z["opened_at"], "closed_at": z["opened_at"],
               "data": {"blind_path": path, "v": VERSION, "source": "replay"}}
        out.append((row, path, folder / z["file"]))
    return out


def upload(sb, folder: Path = FOLDER) -> int:
    n = 0
    for row, path, png in rows_and_files(folder):
        sb.upload_file(BUCKET, path, png.read_bytes(), "image/png")
        sb.upsert_rows("trade_charts", [row], on_conflict="bot,account,setup_key")
        n += 1
    upload_results(sb, folder)
    return n


def upload_results(sb, folder: Path = FOLDER) -> int:
    """The replay zones' results (BOS TP1 + 25% runner, £100 risk: the target the pictures show) for the dashboard
    scorecard (SQL 023, 21 Dec 2026). The dashboard only shows them once a
    grader has done every zone. Skipped quietly until SQL 023 is run."""
    f = folder / "results.json"
    if not f.exists():
        return 0
    rows = [{"bot": "M1", "account": REPLAY_ACCOUNT, "setup_key": r["key"], "pnl": r["pnl"]}
            for r in json.loads(f.read_text())]
    try:
        sb.upsert_rows("zone_results", rows, on_conflict="bot,account,setup_key")
    except Exception as exc:  # noqa: BLE001
        print(f"Scorecard results not uploaded yet ({exc}); run migrations/023_take_skip.sql, then this again.")
        return 0
    return len(rows)


def main() -> None:
    from dotenv import load_dotenv

    from bot.logging.supabase_logger import SupabaseLogger
    load_dotenv(ROOT / ".env.m1", override=True)
    sb = SupabaseLogger.from_env()
    n = upload(sb)
    print(f"Done: {n} replay zones are on the GRADE ZONES (BLIND) screen.")


if __name__ == "__main__":
    main()

"""Copy saved trade pictures to the laptop (Tommy, 14 Dec 2026).

New pictures are copied to ``logs/journal`` as they're made. This fetches
the ones made before that, from the Supabase bucket, using the bot's own
.env / .env.m1 (nothing is printed from them).

    python -m bot.journal.fetch            # both bots, last 30 days
    python -m bot.journal.fetch --days 60
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from bot.journal.journal import BUCKET, LOCAL_DIR, save_local

# bot slot -> (env file, bot name used in the pictures' paths)
BOTS = {"m1": (".env.m1", "M1"), "m5": (".env", "M5")}


def fetch(sb, bot: str, since: datetime, root: Path) -> tuple[int, int, int]:
    """(saved, already there, failed)"""
    saved = have = failed = 0
    for r in sb.trade_chart_rows(bot, since):
        out = root / r["path"]
        if out.exists() and out.with_suffix(".json").exists():
            have += 1
            continue
        try:
            save_local(root, r["path"], sb.download_file(BUCKET, r["path"]), r.get("data") or {})
            saved += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  {r['path']}: {exc}")
    return saved, have, failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--bot", choices=["m1", "m5", "both"], default="both")
    args = ap.parse_args()
    from bot.logging.supabase_logger import SupabaseLogger
    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    for slot in (["m1", "m5"] if args.bot == "both" else [args.bot]):
        env_file, name = BOTS[slot]
        if not Path(env_file).exists():
            print(f"{name}: {env_file} not found, skipped")
            continue
        for k in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY"):
            os.environ.pop(k, None)
        load_dotenv(env_file, override=True)
        saved, have, failed = fetch(SupabaseLogger.from_env(), name, since, LOCAL_DIR)
        print(f"{name}: {saved} pictures saved, {have} already there, {failed} failed "
              f"-> {LOCAL_DIR / name}")


if __name__ == "__main__":
    main()

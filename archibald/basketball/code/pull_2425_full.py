"""Pull the rest of the 2024-25 regular season into schema s2425.

The follow-up pull took every 8th game (153). This takes every game that is not loaded yet:
play-by-play and the same four box scores. Safe to stop and restart; it skips games already marked loaded.

    .venv/bin/python code/pull_2425_full.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pull_2025_26 as base  # noqa: E402
import pull_followup as F  # noqa: E402


def all_game_ids() -> list[str]:
    with psycopg.connect(F.DSN) as conn:
        df = pd.read_sql("SELECT DISTINCT game_id, game_date FROM s2425.game_log_team", conn)
    df["game_id"] = df["game_id"].map(lambda v: str(v).split(".")[0].zfill(10))
    return df.sort_values(["game_date", "game_id"]).drop_duplicates("game_id")["game_id"].tolist()


def main() -> None:
    base.SLEEP = 2.0
    F.ensure_schema()
    for attempt in range(1, 6):
        ids = [g for g in all_game_ids() if not F.seen(g)]
        base.log(f"2024-25 full season: pass {attempt}, {len(ids)} games to go")
        if not ids:
            break
        for i, game_id in enumerate(ids, 1):
            F.clear_schema_game(game_id)
            saved = F.pull_game(F.SCHEMA, game_id)
            if all(v == "ok" for v in saved.values()):
                F.mark(game_id, 0)
            else:
                base.log(f"{game_id} incomplete {saved}")
                time.sleep(20)
            if i % 25 == 0:
                base.log(f"full 2024-25 progress {i}/{len(ids)} (pass {attempt})")
        time.sleep(60)
    left = [g for g in all_game_ids() if not F.seen(g)]
    base.log(f"FULL 2024-25 DONE, {len(left)} games still missing")


if __name__ == "__main__":
    main()

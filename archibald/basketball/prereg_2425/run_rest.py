"""Run the functions that more2.py, more3.py and unset.py never reached on the held-out games.

Those scripts call their analyses in one loop with no error handling. On 2024-25 an early analysis
hits an input that was never downloaded for that season (the team game log is empty; hustle boxes
were not pulled), and the loop stops before the preregistered tests further down. This driver calls
each function exactly as the script's main() does, one at a time, and records any that cannot run.
The functions themselves are the unchanged copies in prereg_2425/code/.

    ../.venv/bin/python run_rest.py
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))

import levers as L  # noqa: E402
import more2  # noqa: E402
import more3  # noqa: E402
import unset  # noqa: E402

OUT = HERE / "results" / "rest"


def attempt(name, fn, res):
    print("==", name, flush=True)
    try:
        res[name] = fn()
        print(json.dumps(res[name], indent=1, default=str)[:3000], flush=True)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        res[name] = {"error": repr(exc)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = L.load_possessions()
    pbp = L.load_pbp()
    tg = L.team_games()

    r2 = {}
    for name, fn in [
        ("push_by_rebounder", lambda: more2.push_by_rebounder(p)),
        ("after_block", lambda: more2.after_block(p, pbp)),
        ("after_ft_miss", lambda: more2.after_ft_miss(p)),
        ("rest", lambda: more2.rest(season_games=tg)),
        ("clutch_ft", lambda: more2.clutch_ft(pbp)),          # primary test 5
        ("home_whistle", lambda: more2.home_whistle(p, pbp)),
        ("referees", lambda: more2.referees(pbp, tg)),
    ]:
        attempt(name, fn, r2)
    json.dump(r2, open(OUT / "more2.json", "w"), indent=2, default=str)

    r3 = {}
    for name, fn in [
        ("hustle", lambda: more3.hustle(tg)),
        ("ft_miss_rebounds", lambda: more3.ft_miss_rebounds(pbp, tg)),
        ("momentum", lambda: more3.momentum(p)),
        ("letdown", lambda: more3.letdown()),
        ("foul_up_three", lambda: more3.foul_up_three(pbp, tg)),
    ]:
        attempt(name, fn, r3)
    json.dump(r3, open(OUT / "more3.json", "w"), indent=2, default=str)

    ru = {}
    import pandas as pd
    poss = pd.read_csv(HERE / "results" / "scoreboard" / "possessions.csv", dtype={"game_id": str})
    tgu = pd.read_csv(HERE / "results" / "scoreboard" / "team_games.csv", dtype={"game_id": str})
    attempt("crash_structure", lambda: unset.crash_structure(tgu), ru)
    attempt("unset_defense", lambda: unset.unset_defense(poss, tgu), ru)
    json.dump(ru, open(OUT / "unset.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()

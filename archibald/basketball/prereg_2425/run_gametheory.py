"""gametheory.main() on the held-out games, without star_equilibrium.

star_equilibrium (primary test 8, G8, G9) reads results/patterns/matchup_pairs.csv, built by
matchup_patterns.py from the matchup boxes and league matchup tables. Those were never downloaded
for 2024-25, so the test cannot run, and because main() has no error handling its failure stopped
every other test in the file. This calls the same functions in the same order, records test 8 as
not run, and leaves the functions themselves unchanged (prereg_2425/code/gametheory.py).

    ../.venv/bin/python run_gametheory.py
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))

import gametheory as G  # noqa: E402

L, X = G.L, G.X


def main() -> None:
    G.OUT.mkdir(parents=True, exist_ok=True)
    p = L.load_possessions()
    ev = X.events("h2425")
    res = {}

    def attempt(name, fn):
        print("==", name, flush=True)
        try:
            res[name] = fn()
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            res[name] = {"error": repr(exc)}

    attempt("crash_game", lambda: G.crash_game(p))
    attempt("shot_timing", lambda: G.shot_timing(p))
    wp = G.WinProb(p, G.winners("h2425"))
    res["win_prob"] = {"coefficients": [G.r3(v, 4) for v in wp.b], "calibration": wp.calibration()}
    attempt("trailing_foul", lambda: G.trailing_foul(p, ev, wp))
    attempt("up_three", lambda: G.up_three(p, ev, wp))
    attempt("hot_hand_response", lambda: G.hot_hand_response(ev))
    res["star_equilibrium"] = {"not_run": "no matchup data downloaded for 2024-25 (box_matchups_team, league matchups)"}
    attempt("foul_trouble_offense", lambda: G.foul_trouble_offense("h2425"))
    tg = L.team_games()
    tg["mg"] = np.where(tg["side"] == "h", tg["home_score"] - tg["away_score"], tg["away_score"] - tg["home_score"])
    t = tg.groupby("team_tricode").agg(w=("mg", lambda v: float((v > 0).mean())), m=("mg", "mean"))
    slope = float(np.polyfit(t["m"], t["w"], 1)[0])
    res["points_to_wins"] = {"win_pct_per_point_of_margin": G.r3(slope, 4), "wins_per_82_per_point_a_game": G.r3(slope * 82, 2)}
    json.dump(res, open(G.OUT / "summary.json", "w"), indent=1, default=str)
    print("done")


if __name__ == "__main__":
    main()

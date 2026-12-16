"""Primary test 5 as the preregistration words it.

PREREGISTRATION_2026-27.md defines test 5 as: last 30 seconds of the 4th or overtime, score within 3,
each attempt minus the same shooter's rate on his other free throws (20 or more). It names
`more2.clutch_ft` as the code, but that function uses the last 120 seconds and a rate that includes
the shot itself, so it does not produce the preregistered numbers (-10.2 +/- 2.2 on 421 attempts
under 10 seconds; -9.1 +/- 2.7 on 258 at 10-30 seconds).

This file implements the written definition. It is checked first on 2025-26 (schema games), where it
must reproduce the preregistered counts and estimates, and only then run once on the held-out games.

    ../.venv/bin/python test5_late_ft.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import levers as L  # noqa: E402  (original, for 2025-26)

BINS = [(-0.1, 10, "under 10 s"), (10, 30, "10-30 s"), (30, 60, "30-60 s"), (60, 120, "60-120 s")]


def late_ft(pbp: pd.DataFrame, margin_after_shot: bool) -> dict:
    ft = pbp[pbp["action_type"] == "Free Throw"].copy()
    ft = ft[~ft["description"].str.contains("Technical", na=False) & ft["person_id"].notna()]
    ft["made"] = (~ft["description"].str.startswith("MISS")).astype(float)
    ft["t"] = ft["remaining"]
    m = ft["score_home"].astype(float) - ft["score_away"].astype(float)
    m = np.where(ft["location"] == "h", m, -m)
    if not margin_after_shot:
        m = m - ft["made"]          # the row's score already counts this shot when it goes in
    ft["margin"] = m
    tot = ft.groupby("person_id")["made"].agg(["sum", "count"])
    n_other = ft["person_id"].map(tot["count"]) - 1
    ft["other_rate"] = (ft["person_id"].map(tot["sum"]) - ft["made"]) / n_other
    ft = ft[n_other >= 20].copy()
    ft["vs_own"] = ft["made"] - ft["other_rate"]
    late = ft[(ft["period"] >= 4) & (ft["margin"].abs() <= 3)]
    out = {}
    for lo, hi, lab in BINS:
        d = late[(late["t"] > lo) & (late["t"] <= hi)]
        out[lab] = {"pp": round(100 * float(d["vs_own"].mean()), 1), "se": round(100 * float(d["vs_own"].sem()), 1), "n": int(len(d))}
    d = late[late["t"] <= 30]
    out["last 30 s"] = {"pp": round(100 * float(d["vs_own"].mean()), 1), "se": round(100 * float(d["vs_own"].sem()), 1), "n": int(len(d))}
    return out


def main() -> None:
    res = {}
    pbp26 = L.load_pbp("games")
    for flag in (True, False):
        res[f"2025-26 margin_after_shot={flag}"] = late_ft(pbp26, flag)
    print(json.dumps(res, indent=1))
    target = {"under 10 s": (-10.2, 421), "10-30 s": (-9.1, 258)}
    # The score after the shot (the variant matching the preregistered numbers: 423 vs 421 attempts,
    # -10.1 vs -10.2) selects misses at the edge of "within 3". Both variants are run once on the held-out games.
    res["note"] = "margin_after_shot=True reproduces the preregistered 2025-26 numbers but is biased; False is the score before the shot"
    pbp_h = L.load_pbp("h2425")
    for flag in (True, False):
        res[f"held-out 2024-25 margin_after_shot={flag}"] = late_ft(pbp_h, flag)
    res["held-out games"] = int(pbp_h["game_id"].nunique())
    print(json.dumps({k: v for k, v in res.items() if k.startswith("held-out")}, indent=1))
    (HERE / "results" / "test5.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

"""Shared base for the exploit sweeps (sweep 5 on).

Builds, once per season, an event table with:
  - who is on the floor for each side at every play-by-play row (from lineups.floor_by_event)
  - each on-floor player's personal fouls so far
  - how long the acting player has been on the floor this period, and whether he came in by substitution
  - the average time on the floor this period for each side's five
and links the possession table to it.

Cached under results/exploit/. Delete the cache files to rebuild.
"""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levers as L  # noqa: E402
import lineups as LU  # noqa: E402
from scoreboard import build_possessions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exploit"
PF = re.compile(r"\(P(\d+)")


def load_raw(schema: str = "games") -> pd.DataFrame:
    where = "WHERE game_id IN (SELECT game_id FROM games.loaded)" if schema == "games" else ""
    pbp = L.read(
        f"""
        SELECT game_id, action_number, action_id, period, clock, team_id, team_tricode, person_id, location,
               action_type, sub_type, shot_value, shot_distance, shot_result, description,
               score_home, score_away, x_legacy, y_legacy
        FROM {schema}.pbp {where}
        """
    )
    pbp = pbp.sort_values(["game_id", "action_number", "action_id"], kind="stable")
    for c in ("score_home", "score_away"):
        pbp[c] = pd.to_numeric(pbp[c], errors="coerce")
        pbp[c] = pbp.groupby("game_id")[c].ffill().fillna(0)
    pbp["remaining"] = pbp["clock"].map(L.clock_seconds)
    pbp["elapsed"] = [L.period_len(p) - r for p, r in zip(pbp["period"], pbp["remaining"])]
    pbp["half"] = L.half(pbp["game_id"])
    return pbp.reset_index(drop=True)


def sides_of(pbp: pd.DataFrame) -> dict:
    d = pbp[pbp["location"].isin(["h", "v"]) & pbp["team_tricode"].fillna("").ne("")]
    m = d.groupby(["game_id", "team_tricode"])["location"].agg(lambda s: s.value_counts().idxmax()).reset_index()
    out: dict = {}
    for r in m.itertuples(index=False):
        out.setdefault(r.game_id, {})[r.team_tricode] = r.location
    return out


def box_of(schema: str) -> pd.DataFrame:
    box = L.read(f"SELECT game_id, team_tricode, person_id, family_name, name_i, position, minutes FROM {schema}.box_traditional_player")
    return box[box["minutes"].fillna("").str.contains(":")]


def events(schema: str = "games", rebuild: bool = False) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"events_{schema}.pkl"
    if cache.exists() and not rebuild:
        return pickle.load(open(cache, "rb"))
    pbp = load_raw(schema)
    sides = sides_of(pbp)
    box = box_of(schema)
    ok = set(box["game_id"]) & {g for g, s in sides.items() if set(s.values()) == {"h", "v"}}
    pbp = pbp[pbp["game_id"].isin(ok)].reset_index(drop=True)
    floor = LU.floor_by_event(pbp, box, sides)
    pbp = pbp.merge(floor, on=["game_id", "action_number", "action_id"], how="left")
    pbp = pbp.sort_values(["game_id", "action_number", "action_id"], kind="stable").reset_index(drop=True)

    n = len(pbp)
    stint = np.full(n, np.nan)
    by_sub = np.zeros(n, dtype=bool)
    avg_h = np.full(n, np.nan)
    avg_v = np.full(n, np.nan)
    pf_h: list = [None] * n
    pf_v: list = [None] * n
    actor_pf = np.full(n, np.nan)
    cols = {c: pbp[c].to_numpy() for c in ("game_id", "period", "elapsed", "location", "person_id", "action_type", "description", "on_h", "on_v")}
    cur_game, cur_period = None, None
    entry: dict = {}
    came_by_sub: dict = {}
    fouls: dict = {}
    for i in range(n):
        g, per, t = cols["game_id"][i], cols["period"][i], cols["elapsed"][i]
        if g != cur_game:
            cur_game, cur_period, entry, came_by_sub, fouls = g, None, {}, {}, {}
        on = {"h": cols["on_h"][i], "v": cols["on_v"][i]}
        if not isinstance(on["h"], frozenset) or not isinstance(on["v"], frozenset):
            continue
        if per != cur_period:
            cur_period = per
            entry = {p: 0.0 for s in ("h", "v") for p in on[s]}
            came_by_sub = {p: False for p in entry}
        else:
            for s in ("h", "v"):
                for p in on[s]:
                    if p not in entry:
                        entry[p] = t
                        came_by_sub[p] = True
            gone = [p for p in entry if p not in on["h"] and p not in on["v"]]
            for p in gone:
                entry.pop(p, None)
                came_by_sub.pop(p, None)
        pid = cols["person_id"][i]
        pid = int(pid) if pd.notna(pid) and pid else None
        if cols["action_type"][i] == "Foul" and pid is not None:
            m = PF.search(str(cols["description"][i]))
            if m:
                actor_pf[i] = fouls.get(pid, 0)  # fouls before this one
                fouls[pid] = int(m.group(1))
        elif pid is not None:
            actor_pf[i] = fouls.get(pid, 0)
        if pid is not None and pid in entry:
            stint[i] = t - entry[pid]
            by_sub[i] = came_by_sub.get(pid, False)
        if on["h"]:
            avg_h[i] = float(np.mean([t - entry.get(p, t) for p in on["h"]]))
        if on["v"]:
            avg_v[i] = float(np.mean([t - entry.get(p, t) for p in on["v"]]))
        pf_h[i] = tuple((p, fouls.get(p, 0)) for p in sorted(on["h"]))
        pf_v[i] = tuple((p, fouls.get(p, 0)) for p in sorted(on["v"]))
    pbp["stint_sec"] = stint
    pbp["by_sub"] = by_sub
    pbp["stint_avg_h"] = avg_h
    pbp["stint_avg_v"] = avg_v
    pbp["pf_h"] = pf_h
    pbp["pf_v"] = pf_v
    pbp["actor_pf"] = actor_pf
    pickle.dump(pbp, open(cache, "wb"))
    return pbp


def possessions(schema: str = "games") -> pd.DataFrame:
    if schema == "games":
        return L.load_possessions()
    cache = OUT / f"possessions_{schema}.pkl"
    if cache.exists():
        p = pickle.load(open(cache, "rb"))
        p["timeout_before_by"] = p["timeout_before_by"].replace("", np.nan)  # the csv round trip does this for 2025-26
        return p
    raw = L.read(f"SELECT * FROM {schema}.pbp")
    p = build_possessions(raw)
    p["timeout_before_by"] = p["timeout_before_by"].replace("", np.nan)
    p["half"] = L.half(p["game_id"])
    p["pushed"] = p["seconds_to_first_action"] <= 8
    p["opp"] = p["side"].map({"h": "v", "v": "h"})
    p = p.sort_values(["game_id", "period", "start_time"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(p, open(cache, "wb"))
    return p


def possessions_with_floor(schema: str = "games") -> pd.DataFrame:
    """Possession table with the floor, fouls and stint state taken at the possession's first action."""
    p = possessions(schema)
    ev = events(schema)
    e = ev[ev["location"].isin(["h", "v"]) & ev["action_type"].isin(["Made Shot", "Missed Shot", "Turnover", "Free Throw", "Heave"])]
    e = e[["game_id", "period", "location", "elapsed", "action_type", "on_h", "on_v", "pf_h", "pf_v", "stint_avg_h", "stint_avg_v", "x_legacy", "y_legacy", "sub_type"]].copy()
    e["k"] = e["elapsed"].round(1)
    e = e.drop_duplicates(["game_id", "period", "location", "k", "action_type"])
    p = p.copy()
    p["k"] = p["first_action_time"].round(1)
    m = p.merge(e.rename(columns={"location": "side", "action_type": "first_action", "sub_type": "first_sub_type"}).drop(columns=["elapsed"]),
                on=["game_id", "period", "side", "k", "first_action"], how="left")
    return m.drop(columns=["k"])


def team_of(schema: str = "games") -> pd.DataFrame:
    """game_id, side, team_tricode."""
    pbp = load_raw(schema) if not (OUT / f"events_{schema}.pkl").exists() else events(schema)
    s = sides_of(pbp)
    return pd.DataFrame([(g, side, tri) for g, d in s.items() for tri, side in d.items()], columns=["game_id", "side", "team_tricode"])


if __name__ == "__main__":
    for schema in ("games", "s2425"):
        ev = events(schema, rebuild=True)
        ok = ev["on_h"].map(lambda s: isinstance(s, frozenset) and len(s) == 5) & ev["on_v"].map(lambda s: isinstance(s, frozenset) and len(s) == 5)
        print(schema, "rows", len(ev), "games", ev["game_id"].nunique(), "rows with five on both sides", round(float(ok.mean()), 4))
        pf = possessions_with_floor(schema)
        print(schema, "possessions", len(pf), "linked to a floor", round(float(pf["on_h"].notna().mean()), 4))

"""Sweep 6: the findings as games. Who can respond, and what happens if they do.

  crash_game          offense sends bodies to the glass, defense keeps bodies home or runs: payoff matrix and equilibrium
  shot_timing         shoot now or keep the possession: value of the shot against the value of continuing, by clock
  win_prob            win probability by margin, time, and who has the ball (late game), used by the next two
  trailing_foul       when a trailing team should start fouling, and what the late free-throw drop does to that
  up_three            foul or defend when leading by three
  hot_hand_response   what the next three looks like after two makes (the defense's and the shooter's response)
  star_equilibrium    a tougher defender on a star: do payoffs equalize across the offense's options
  foul_trouble_offense  the player in foul trouble at the other end

Run from the basketball folder:  .venv/bin/python code/gametheory.py
Writes results/gametheory/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levers as L  # noqa: E402
import xbase as X  # noqa: E402
import exploit2 as E2  # noqa: E402
from exploit3 import ols_cluster  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gametheory"


def r3(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def ms(x) -> dict:
    x = pd.Series(x).dropna().astype(float)
    return {"mean": r3(x.mean()), "se": r3(x.sem()), "n": int(len(x))}


# ------------------------------------------------------------ 1. crash against run

def solve_2x2(a: np.ndarray) -> dict:
    """Zero-sum game, row player (offense) maximises a[i, j], column player (defense) minimises."""
    rows, cols = ["crash", "hold"], ["stay", "leak"]
    maximin = a.min(axis=1).max()
    minimax = a.max(axis=0).min()
    if abs(maximin - minimax) < 1e-12:
        i = int(a.min(axis=1).argmax())
        j = int(a.max(axis=0).argmin())
        return {"kind": "pure", "offense": rows[i], "defense": cols[j], "value": r3(a[i, j])}
    den = a[0, 0] - a[0, 1] - a[1, 0] + a[1, 1]
    p = (a[1, 1] - a[1, 0]) / den  # offense plays crash with probability p
    q = (a[1, 1] - a[0, 1]) / den  # defense plays stay with probability q
    return {"kind": "mixed", "offense_crash_share": r3(p), "defense_stay_share": r3(q), "value": r3(p * q * a[0, 0] + p * (1 - q) * a[0, 1] + (1 - p) * q * a[1, 0] + (1 - p) * (1 - q) * a[1, 1])}


def crash_game(p: pd.DataFrame) -> dict:
    tg = L.team_games()
    box = L.read("SELECT game_id, team_tricode, field_goals_attempted - field_goals_made AS misses FROM games.box_traditional_team_1")
    box["misses"] = pd.to_numeric(box["misses"], errors="coerce")
    tg = tg.merge(box.drop_duplicates(["game_id", "team_tricode"]), on=["game_id", "team_tricode"], how="left")
    c = L.clean(p)
    sc = c[c["oreb"] > 0].groupby(["game_id", "side"])["points"].sum().rename("second_chance_pts")
    dr = c[c["start_type"] == "def_reb"].groupby(["game_id", "side"]).agg(dreb_start_pts=("points", "sum"), dreb_starts=("points", "size"), dreb_pushed=("pushed", "mean"))
    tg = tg.merge(sc.reset_index(), on=["game_id", "side"], how="left").merge(dr.reset_index(), on=["game_id", "side"], how="left")
    a = tg.merge(tg, left_on=["game_id", "opponent"], right_on=["game_id", "team_tricode"], suffixes=("", "_b")).copy()
    a["crash"] = a["rebound_chances_offensive"] / a["misses"]
    a["stay"] = a["rebound_chances_defensive_b"] / a["misses"]
    a["b_run_share"] = a["dreb_pushed_b"]
    a["b_ppp_after_dreb"] = a["dreb_start_pts_b"] / a["dreb_starts_b"]
    a["b_pts_per_miss"] = a["dreb_start_pts_b"] / a["misses"]
    a["a_second_chance_per_miss"] = a["second_chance_pts"].fillna(0) / a["misses"]
    a["glass_net_per_miss"] = a["a_second_chance_per_miss"] - a["b_pts_per_miss"]
    a["half"] = L.half(a["game_id"])
    a = a.replace([np.inf, -np.inf], np.nan).dropna(subset=["crash", "stay", "oreb_pct", "net_rating", "glass_net_per_miss", "b_ppp_after_dreb", "b_run_share"])
    A = pd.get_dummies(a["team_tricode"], dtype=float).to_numpy()
    B = pd.get_dummies(a["opponent"], dtype=float).to_numpy()[:, 1:]
    fe = np.column_stack([A, B])

    def resid(v):
        b, *_ = np.linalg.lstsq(fe, v, rcond=None)
        return v - fe @ b

    a["c"], a["s"], a["r"] = resid(a["crash"].to_numpy(float)), resid(a["stay"].to_numpy(float)), resid(a["b_run_share"].to_numpy(float))
    sd_c, sd_s, sd_r = float(a["c"].std()), float(a["s"].std()), float(a["r"].std())
    out = {"team_games": int(len(a)), "bodies_per_miss": {"offense_mean": r3(a["crash"].mean()), "defense_mean": r3(a["stay"].mean()), "offense_sd_within_team": r3(sd_c), "defense_sd_within_team": r3(sd_s)},
           "defense_run_share_after_its_rebound": {"mean": r3(a["b_run_share"].mean()), "sd_within_team": r3(sd_r)}}
    out["do_they_respond_to_each_other"] = {"corr_offense_bodies_and_defense_bodies_same_game": r3(np.corrcoef(a["c"], a["s"])[0, 1]),
                                            "corr_offense_bodies_and_defense_run_share": r3(np.corrcoef(a["c"], a["r"])[0, 1]),
                                            "corr_defense_bodies_and_its_own_run_share": r3(np.corrcoef(a["s"], a["r"])[0, 1])}

    def fit(d, y, x2):
        z1, z2 = d["c"] / sd_c, d[x2] / (sd_s if x2 == "s" else sd_r)
        Xm = np.column_stack([z1, z2, z1 * z2, fe[d.index.to_numpy()]])
        b, se = ols_cluster(Xm, d[y].to_numpy(float), d["game_id"].to_numpy())
        return b[:3], se[:3]

    a = a.reset_index(drop=True)
    res = {}
    for x2, label in (("s", "defense keeps bodies home (per sd)"), ("r", "defense runs after its rebound (per sd)")):
        block = {}
        for y in ("oreb_pct", "a_second_chance_per_miss", "b_ppp_after_dreb", "b_pts_per_miss", "glass_net_per_miss", "offensive_rating", "defensive_rating", "net_rating"):
            b, se = fit(a, y, x2)
            be, _ = fit(a[a["half"] == "even"], y, x2)
            bo, _ = fit(a[a["half"] == "odd"], y, x2)
            block[y] = {"offense_crashes (per sd)": [r3(b[0], 4), r3(se[0], 4)], label: [r3(b[1], 4), r3(se[1], 4)], "both together, beyond the sum": [r3(b[2], 4), r3(se[2], 4)],
                        "halves_crash": [r3(be[0], 4), r3(bo[0], 4)], "halves_defense": [r3(be[1], 4), r3(bo[1], 4)], "halves_product": [r3(be[2], 4), r3(bo[2], 4)]}
        res[label] = block
    out["effects"] = res
    # the 2x2 game at plus and minus one standard deviation, payoff to the offense
    games = {}
    for x2, label, cols in (("s", "defense: stay home vs leak out (bodies)", (1, -1)), ("r", "defense: walk it up vs run (share pushed)", (-1, 1))):
        for y, unit in (("net_rating", "offense's net rating per 100"), ("glass_net_per_miss", "points per miss: second chances minus what the defense scores off its rebound")):
            b, _ = fit(a, y, x2)
            m = np.array([[b[0] * i + b[1] * j + b[2] * i * j for j in cols] for i in (1, -1)])
            games[f"{label} | {unit}"] = {"rows_crash_hold__cols_stay_leak": [[r3(v) for v in row] for row in m], "solution": solve_2x2(m),
                                          "crash_gain_if_defense_stays": r3(m[0, 0] - m[1, 0]), "crash_gain_if_defense_leaks": r3(m[0, 1] - m[1, 1]),
                                          "leak_gain_for_defense_if_offense_crashes": r3(m[0, 0] - m[0, 1]), "leak_gain_for_defense_if_offense_holds": r3(m[1, 0] - m[1, 1])}
    out["games"] = games
    # break-even: how much better would the defense have to score off its rebounds to cancel one sd of crashing
    b, _ = fit(a, "net_rating", "s")
    starts_per_100 = 100 * float((a["dreb_starts_b"] / a["possessions"]).mean())
    c2 = L.clean(p)
    d = c2[c2["start_type"] == "def_reb"]
    push_gain = float(d.loc[d["pushed"], "points"].mean() - d.loc[~d["pushed"], "points"].mean())
    out["break_even"] = {"net_gain_per_100_from_one_sd_more_crashing": r3(b[0]), "defense_rebound_starts_per_100": r3(starts_per_100, 1),
                         "extra_points_per_such_start_the_defense_would_need": r3(b[0] / starts_per_100), "what_pushing_one_of_them_gains_now": r3(push_gain),
                         "share_pushed_now": r3(d["pushed"].mean()), "gain_per_100_if_the_defense_pushed_every_one": r3((1 - d["pushed"].mean()) * push_gain * starts_per_100)}
    return out


# ------------------------------------------------------------ 2. shoot now or keep the possession

def shot_timing(p: pd.DataFrame) -> dict:
    d = L.clean(p)
    d = d[d["start_type"].isin(["made_fg", "made_ft", "dead_tov"]) & d["timeout_before_by"].isna() & (d["period"] <= 4) & (d["start_remaining"] > 35) & d["seconds_to_first_action"].notna()].copy()
    d["t"] = d["seconds_to_first_action"].clip(lower=0)
    shot = d["first_action"].isin(["Made Shot", "Missed Shot", "Free Throw"])
    d["kind"] = np.where(d["first_action"] == "Free Throw", "fouled", np.where(~shot, "turnover", np.where(d["first_shot_value"] == 3, "three", np.where(d["first_shot_dist"] <= 4, "rim", "two outside 4 ft"))))
    edges = [0, 6, 9, 12, 15, 18, 21, 30]
    out = {"possessions": int(len(d)), "overall_ppp": r3(d["points"].mean()), "by_clock": {}}
    for lo, hi in zip(edges[:-1], edges[1:]):
        at_risk = d[d["t"] >= lo]
        inbin = at_risk[at_risk["t"] < hi]
        took = inbin[inbin["kind"] != "turnover"]
        cont = at_risk[(at_risk["t"] >= hi) | (at_risk["kind"] == "turnover")]
        row = {"reached_this_point": int(len(at_risk)), "share_that_shoot_here": r3(len(took) / len(at_risk)), "value_of_shooting_here": r3(took["points"].mean()),
               "value_of_not_shooting_here": r3(cont["points"].mean()), "turnover_share_here": r3((inbin["kind"] == "turnover").mean() * len(inbin) / len(at_risk))}
        row["gap"] = r3(took["points"].mean() - cont["points"].mean())
        kinds = {}
        for k, g in took.groupby("kind"):
            kinds[k] = {"share_of_shots": r3(len(g) / len(took)), "value": r3(g["points"].mean()), "se": r3(g["points"].sem()), "minus_continuing": r3(g["points"].mean() - cont["points"].mean()),
                        "even": r3(g.loc[g["half"] == "even", "points"].mean() - cont.loc[cont["half"] == "even", "points"].mean()), "odd": r3(g.loc[g["half"] == "odd", "points"].mean() - cont.loc[cont["half"] == "odd", "points"].mean())}
        row["by_shot"] = kinds
        out["by_clock"][f"{lo}-{hi} s"] = row
    return out


# ------------------------------------------------------------ 3. win probability, late game

def game_seconds_left(period, remaining):
    period = np.asarray(period)
    return np.where(period <= 4, (4 - period) * 720.0, 0.0) + np.asarray(remaining, dtype=float)


def winners(schema: str = "games") -> pd.Series:
    ev = X.events(schema)
    last = ev.dropna(subset=["score_home", "score_away"]).groupby("game_id")[["score_home", "score_away"]].last().astype(float)
    return pd.Series(np.where(last["score_home"] > last["score_away"], "h", "v"), index=last.index)


def features(m, T):
    m, T = np.asarray(m, dtype=float), np.asarray(T, dtype=float)
    s = np.sqrt(T + 4.0)
    one = ((m >= -3) & (m <= -1)).astype(float)
    return np.column_stack([np.ones_like(m), m / s, 1.0 / s, m, one / s, (m == 0).astype(float) / s, m * np.log1p(T) / 10])


def logit_fit(Xm, y, ridge=1e-3, iters=60):
    b = np.zeros(Xm.shape[1])
    for _ in range(iters):
        z = np.clip(Xm @ b, -30, 30)
        mu = 1 / (1 + np.exp(-z))
        w = mu * (1 - mu) + 1e-9
        H = Xm.T @ (Xm * w[:, None]) + ridge * np.eye(Xm.shape[1])
        step = np.linalg.solve(H, Xm.T @ (y - mu) - ridge * b)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b


class WinProb:
    """P(the team with the ball wins) from its margin and the game seconds left. Fitted on the 4th quarter and overtime."""

    def __init__(self, p: pd.DataFrame, win: pd.Series):
        d = p[(p["period"] >= 4) & p["margin_at_start"].notna()].copy()
        d["T"] = game_seconds_left(d["period"], d["start_remaining"])
        d["won"] = (d["game_id"].map(win) == d["side"]).astype(float)
        d = d[d["game_id"].map(win).notna() & (d["margin_at_start"].abs() <= 15)]
        self.d = d
        self.b = logit_fit(features(d["margin_at_start"], d["T"]), d["won"].to_numpy())

    def w(self, m, T):
        m, T = np.broadcast_arrays(np.atleast_1d(np.asarray(m, dtype=float)), np.atleast_1d(np.maximum(np.asarray(T, dtype=float), 0.0)))
        z = features(m, T) @ self.b
        out = 1 / (1 + np.exp(-z))
        # with no time left the margin decides it; a tie goes to overtime
        out = np.where(T <= 0.5, np.where(m > 0, 1.0, np.where(m < 0, 0.0, 0.5)), out)
        return float(out[0]) if out.size == 1 else out

    def calibration(self) -> dict:
        d = self.d.copy()
        d["pred"] = self.w(d["margin_at_start"], d["T"])
        d["tb"] = pd.cut(d["T"], [-1, 15, 30, 60, 120, 300, 720], labels=["0-15 s", "15-30 s", "30-60 s", "1-2 min", "2-5 min", "5-12 min"])
        d["mb"] = pd.cut(d["margin_at_start"], [-16, -7, -4, -1, 0, 3, 6, 15], labels=["-15..-7", "-6..-4", "-3..-1", "tied", "+1..+3", "+4..+6", "+7..+15"])
        rows = {}
        for (tb, mb), g in d.groupby(["tb", "mb"], observed=True):
            if len(g) >= 40:
                rows[f"{tb} | {mb}"] = {"n": int(len(g)), "predicted": r3(g["pred"].mean()), "actual": r3(g["won"].mean())}
        err = np.mean([abs(v["predicted"] - v["actual"]) for v in rows.values()])
        return {"possessions": int(len(d)), "mean_abs_gap_across_cells": r3(err), "cells": rows}


# ------------------------------------------------------------ 4. the trailing team's foul

def trailing_foul(p: pd.DataFrame, ev: pd.DataFrame, wp: WinProb) -> dict:
    d = p[(p["period"] >= 4) & p["margin_at_start"].between(1, 8)].copy()
    d["T"] = game_seconds_left(d["period"], d["start_remaining"])
    d = d[d["T"] <= 90]
    # was the possession stopped by a deliberate-looking foul inside its first six seconds
    f = ev[(ev["action_type"] == "Foul") & ev["sub_type"].isin(["Personal", "Personal Take", "Shooting", "Away From Play"]) & ev["location"].isin(["h", "v"])][["game_id", "period", "elapsed", "location"]]
    pp = d[["game_id", "period", "start_time", "end_time", "side"]].reset_index().rename(columns={"index": "row"}).sort_values("start_time")
    m = pd.merge_asof(f.sort_values("elapsed"), pp, left_on="elapsed", right_on="start_time", by=["game_id", "period"], direction="backward")
    m = m[m["row"].notna() & (m["location"] != m["side"]) & (m["elapsed"] <= m["end_time"] + 0.5)]
    first = (m["elapsed"] - m["start_time"]).groupby(m["row"]).min()
    d["foul_at"] = first.reindex(d.index)
    d["fouled_early"] = (d["foul_at"] <= 6).fillna(False)
    out = {"leader_possessions_last_90_s": int(len(d))}
    # what actually happens: share fouled early by lead and time
    d["tb"] = pd.cut(d["T"], [0, 10, 20, 30, 45, 60, 90], labels=["0-10", "10-20", "20-30", "30-45", "45-60", "60-90"])
    d["lead"] = np.where(d["margin_at_start"] <= 3, "1-3", np.where(d["margin_at_start"] <= 6, "4-6", "7-8"))
    out["share_fouled_in_first_6_s"] = {f"lead {ld}": {str(tb): {"share": r3(g["fouled_early"].mean()), "n": int(len(g))} for tb, g in sub.groupby("tb", observed=True)} for ld, sub in d.groupby("lead")}
    # what a leader's possession looks like when it is not fouled early: seconds used and points
    free = d[~d["fouled_early"] & (d["T"] >= 35) & (d["margin_at_start"] <= 6)]
    dur, pts = free["duration"].clip(lower=1).to_numpy(float), free["points"].to_numpy(float)
    out["leader_possession_when_defended"] = {"n": int(len(free)), "median_seconds": r3(np.median(dur), 1), "points": r3(pts.mean())}
    fo = d[d["fouled_early"] & (d["fta"] >= 2)]
    out["leader_possession_when_fouled"] = {"n": int(len(fo)), "seconds_until_the_foul": r3(fo["foul_at"].median(), 1), "points": r3(fo["points"].mean())}
    lag = 3.0

    def wp_foul(lead, T, ft):
        k = np.array([0, 1, 2])
        pk = np.array([(1 - ft) ** 2, 2 * ft * (1 - ft), ft ** 2])
        return float((pk * wp.w(-(lead + k), T - lag)).sum())

    def wp_defend(lead, T):
        used = np.minimum(dur, T)
        over = dur >= T
        w = wp.w(-(lead + pts), T - used)
        return float(np.where(over, 0.0, w).mean())

    grid = {}
    for lead in (1, 2, 3, 4, 5, 6):
        row = {}
        for ft in (0.78, 0.68, 0.60, 0.90):
            start = None
            for T in range(75, 4, -1):
                if wp_foul(lead, T, ft) > wp_defend(lead, T):
                    start = T
                    break
            row[f"start_fouling_with_seconds_left__shooter_{int(ft * 100)}"] = start
        for T in (60, 45, 30, 24, 15, 10):
            row[f"T={T}"] = {"defend": r3(wp_defend(lead, T)), "foul_78": r3(wp_foul(lead, T, 0.78)), "foul_68": r3(wp_foul(lead, T, 0.68))}
        grid[f"down {lead}"] = row
    out["model"] = grid
    out["what_ten_points_of_free_throw_pct_is_worth_to_the_fouling_team"] = {f"down {lead}, {T} s": r3(wp_foul(lead, T, 0.68) - wp_foul(lead, T, 0.78), 4) for lead in (1, 2, 3, 4) for T in (30, 20, 10)}
    # raw outcomes, for reference
    close = d[(d["margin_at_start"] <= 4) & (d["T"] <= 40) & (d["T"] >= 8)]
    win = winners("games")
    close = close.assign(trailer_won=(close["game_id"].map(win) != close["side"]).astype(float))
    adj = d[(d["margin_at_start"] <= 6) & d["T"].between(12, 45)].copy()
    adj["trailer_won"] = (adj["game_id"].map(win) != adj["side"]).astype(float)
    adj = adj[adj["game_id"].map(win).notna()]
    lead_d = pd.get_dummies(adj["margin_at_start"].astype(int), dtype=float).to_numpy()
    Xm = np.column_stack([adj["fouled_early"].astype(float), lead_d, lead_d * (adj["T"].to_numpy()[:, None] - 28) / 10])
    b, se = ols_cluster(Xm, adj["trailer_won"].to_numpy(float), adj["game_id"].to_numpy())
    out["trailer_win_rate_fouled_minus_not__same_lead_and_time__12_to_45_s"] = {"coef": r3(b[0]), "se": r3(se[0]), "n": int(len(adj)), "fouled": int(adj["fouled_early"].sum())}
    out["raw_trailer_win_rate_8_to_40_s_down_1_to_4"] = {"fouled_early": ms(close.loc[close["fouled_early"], "trailer_won"]), "not_fouled_early": ms(close.loc[~close["fouled_early"], "trailer_won"])}
    return out


# ------------------------------------------------------------ 5. leading by three

def up_three(p: pd.DataFrame, ev: pd.DataFrame, wp: WinProb) -> dict:
    out = {}
    e = ev[(ev["period"] >= 4) & (ev["remaining"] <= 24) & ev["action_type"].isin(["Made Shot", "Missed Shot"])].copy()
    hm = e["location"] == "h"
    e["margin"] = np.where(hm, e["score_home"].astype(float) - e["score_away"].astype(float), e["score_away"].astype(float) - e["score_home"].astype(float))
    # the score on a made-shot row already includes the shot
    e["margin_before"] = e["margin"] - np.where(e["action_type"] == "Made Shot", e["shot_value"].fillna(0).astype(float), 0.0)
    t3 = e[(e["margin_before"] == -3) & (e["shot_value"] == 3)]
    q = float((t3["action_type"] == "Made Shot").mean())
    out["threes_when_down_three_last_24_s"] = {"n": int(len(t3)), "made": r3(q)}
    d = p[(p["period"] >= 4) & (p["margin_at_start"] == -3)].copy()
    d["T"] = game_seconds_left(d["period"], d["start_remaining"])
    d = d[d["T"] <= 24]
    win = winners("games")
    d["won"] = (d["game_id"].map(win) == d["side"]).astype(float)
    out["possessions_down_three_last_24_s"] = {"n": int(len(d)), "trailer_won": r3(d["won"].mean()), "took_a_three_first": r3((d["first_shot_value"] == 3).mean()), "went_to_the_line_first": r3((d["first_action"] == "Free Throw").mean())}
    reb = 0.136

    def leader_wp_foul(T, ft, lag=2.0):
        t = T - lag
        total = 0.0
        for k1 in (0, 1):
            for k2 in (0, 1):
                pr = (ft if k1 else 1 - ft) * (ft if k2 else 1 - ft)
                lead = 3 - k1 - k2
                if k2 == 1:
                    total += pr * float(wp.w(lead, t))
                else:
                    # last free throw missed: the trailing team gets it back 13.6% of the time
                    total += pr * ((1 - reb) * float(wp.w(lead, t)) + reb * (1 - float(wp.w(-lead, t - 1))))
        return total

    rows = {}
    for T in (20, 15, 10, 7, 5):
        rows[f"{T} s"] = {"defend": r3(1 - float(wp.w(-3, T))), "foul_shooter_78": r3(leader_wp_foul(T, 0.78)), "foul_shooter_68": r3(leader_wp_foul(T, 0.68))}
    out["leader_win_probability"] = rows
    return out


# ------------------------------------------------------------ 6. after two makes

def hot_hand_response(ev: pd.DataFrame, min_threes: int = 50) -> dict:
    t = ev[ev["action_type"].isin(["Made Shot", "Missed Shot"]) & (ev["shot_value"] == 3) & ev["person_id"].notna()].copy()
    t = t[pd.to_numeric(t["shot_distance"], errors="coerce") <= 35].sort_values(["game_id", "person_id", "period", "elapsed"])
    t["made"] = (t["action_type"] == "Made Shot").astype(float)
    t["dist"] = pd.to_numeric(t["shot_distance"], errors="coerce")
    t["off_dribble"] = t["sub_type"].isin(["Pullup Jump shot", "Step Back Jump shot", "Running Pull-Up Jump Shot", "Running Jump Shot"]).astype(float)
    t["tsec"] = game_seconds_left(t["period"], t["remaining"])
    g = t.groupby(["game_id", "person_id"])
    t["p1"], t["p2"] = g["made"].shift(1), g["made"].shift(2)
    t["gap"] = g["tsec"].shift(1) - t["tsec"]
    t = t[t.groupby("person_id")["made"].transform("size") >= min_threes]
    for c in ("dist", "off_dribble"):
        t["d_" + c] = t[c] - t.groupby("person_id")[c].transform("mean")
    # the shooter's rate on his other threes: leave out this shot and the two before it, otherwise two known makes sit in the baseline
    tot, n = t.groupby("person_id")["made"].transform("sum"), t.groupby("person_id")["made"].transform("size")
    t["d_made_naive"] = t["made"] - tot / n
    t["d_made"] = t["made"] - (tot - t["made"] - t["p1"].fillna(0) - t["p2"].fillna(0)) / (n - 1 - t["p1"].notna().astype(int) - t["p2"].notna().astype(int))
    hot = t[(t["p1"] == 1) & (t["p2"] == 1)]
    cold = t[(t["p1"] == 0) & (t["p2"] == 0)]
    out = {}
    for label, s in (("after_two_makes", hot), ("after_two_misses", cold)):
        out[label] = {"n": int(len(s)), "made_vs_own": ms(s["d_made"]), "made_vs_own_naive_baseline": ms(s["d_made_naive"]), "feet_farther_than_own_average": ms(s["d_dist"]), "off_the_dribble_share_vs_own": ms(s["d_off_dribble"]),
                      "median_seconds_since_last_three": r3(s["gap"].median(), 0)}
    # does the harder shot explain the drop: add distance and shot type as controls
    s = t[t["p2"].notna()].copy()
    s["hot"] = ((s["p1"] == 1) & (s["p2"] == 1)).astype(float)
    Xm = np.column_stack([np.ones(len(s)), s["hot"], s["d_dist"], s["d_off_dribble"]])
    b, se = ols_cluster(Xm, s["d_made"].to_numpy(float), s["game_id"].to_numpy())
    out["made_vs_own_after_two_makes_holding_distance_and_shot_type"] = [r3(b[1], 4), r3(se[1], 4)]
    out["per_foot_farther"] = [r3(b[2], 4), r3(se[2], 4)]
    quick = hot[hot["gap"] <= 60]
    out["after_two_makes_next_three_within_a_minute"] = {"n": int(len(quick)), "made_vs_own": ms(quick["d_made"]), "feet_farther": ms(quick["d_dist"]), "off_the_dribble_vs_own": ms(quick["d_off_dribble"])}
    return out


# ------------------------------------------------------------ 7. the star and the tougher defender

def star_equilibrium() -> dict:
    m = pd.read_csv(ROOT / "results" / "patterns" / "matchup_pairs.csv")
    m["others_ppp"] = m["team_ppp"] - m["player_ppp"]
    # the csv's def_team column is the defender's team points per possession, not a team; take the club from the roster
    club = L.read("SELECT player_id, team_abbreviation FROM league.rosters").drop_duplicates("player_id").set_index("player_id")["team_abbreviation"]
    m["def_club"] = m["def_player_id"].map(club)
    # a second toughness measure: what the defender allows relative to each scorer's own rate, in his other matchups
    m["rel"] = (m["player_ppp"] - m["off_ppp"]) * m["partial_poss"]
    g = m.groupby("def_player_id")
    other_poss = g["partial_poss"].transform("sum") - m["partial_poss"]
    m["def_rel"] = ((g["rel"].transform("sum") - m["rel"]) / other_poss).where(other_poss >= 150)
    m["pts_per_shot"] = m["player_ppp"] / m["fga_per_poss"].where(m["fga_per_poss"] > 0)
    m["exp_w"] = m["off_ppp"] * m["partial_poss"]
    m["def_exp"] = ((m.groupby("def_player_id")["exp_w"].transform("sum") - m["exp_w"]) / other_poss).where(other_poss >= 150)
    out = {}
    for tier, d in m.groupby("tier"):
        dz = d.dropna(subset=["def_rel", "def_exp", "def_club"]).copy()
        ww = dz["partial_poss"].to_numpy(float)
        sds = {c: float(np.sqrt(np.average((dz[c] - np.average(dz[c], weights=ww)) ** 2, weights=ww))) for c in ("def_rel", "def_exp")}
        club_d = pd.get_dummies(dz["def_club"], dtype=float).iloc[:, 1:]
        wsum = pd.Series(ww, index=dz.index).groupby(dz["off_player_id"]).transform("sum")
        dm = lambda v: (v - (v * ww).groupby(dz["off_player_id"]).transform("sum") / wsum).to_numpy(float)  # noqa: E731
        base_x = np.column_stack([dm(dz["def_rel"]), dm(dz["def_exp"])])
        clubs = np.column_stack([dm(club_d[c]) for c in club_d.columns])
        rw = np.sqrt(ww)[:, None]
        two = {"pairs": int(len(dz)), "sd_holds_scorers_below_their_rate": r3(sds["def_rel"], 4), "sd_guards_lower_scorers": r3(sds["def_exp"], 4)}
        for y in ("fga_per_poss", "player_ppp", "pts_per_shot", "others_ppp", "team_ppp"):
            ok = dz[y].notna().to_numpy()
            yy = dm(dz[y].fillna(0))
            res = {}
            for label, Xm in (("scorer_fixed", base_x), ("scorer_and_defenders_club_fixed", np.column_stack([base_x, clubs]))):
                for cl_name, cl in (("", dz["off_player_id"].to_numpy()), ("__se_by_defender", dz["def_player_id"].to_numpy())):
                    b, se = ols_cluster((Xm * rw)[ok], (yy * rw[:, 0])[ok], cl[ok])
                    res[label + cl_name] = {"holds_scorers_below_their_rate_one_sd": [r3(-b[0] * sds["def_rel"], 4), r3(se[0] * sds["def_rel"], 4)],
                                            "guards_lower_scorers_one_sd": [r3(-b[1] * sds["def_exp"], 4), r3(se[1] * sds["def_exp"], 4)]}
            for h, hm in (("even_defenders", dz["def_player_id"].to_numpy() % 2 == 0), ("odd_defenders", dz["def_player_id"].to_numpy() % 2 == 1)):
                k = ok & hm
                b, _ = ols_cluster((np.column_stack([base_x, clubs]) * rw)[k], (yy * rw[:, 0])[k], dz["off_player_id"].to_numpy()[k])
                res[h] = r3(-b[0] * sds["def_rel"], 4)
            two[y] = res
        out.setdefault(tier, {})["two_parts_of_toughness"] = two
    for tier, d in m.groupby("tier"):
        d = d.copy()
        w = d["partial_poss"].to_numpy(float)
        sd = float(np.sqrt(np.average((d["def_ppp"] - np.average(d["def_ppp"], weights=w)) ** 2, weights=w)))
        block = {"pairs": int(len(d)), "sd_of_defender_points_allowed_rate": r3(sd, 4)}
        for xcol, tag in (("def_ppp", "raw"), ("def_rel", "relative_to_who_he_guards")):
            dx = d.dropna(subset=[xcol])
            wx = dx["partial_poss"].to_numpy(float)
            sdx = float(np.sqrt(np.average((dx[xcol] - np.average(dx[xcol], weights=wx)) ** 2, weights=wx)))
            sub = {"pairs": int(len(dx)), "sd": r3(sdx, 4)}
            for y in ("fga_per_poss", "player_ppp", "pts_per_shot", "ts", "others_ppp", "team_ppp", "tov_per_poss"):
                s = dx.dropna(subset=[y])
                ww = s["partial_poss"].to_numpy(float)
                gm = lambda col: s[col] - (s[col] * ww).groupby(s["off_player_id"]).transform("sum") / pd.Series(ww, index=s.index).groupby(s["off_player_id"]).transform("sum")  # noqa: E731
                yt, xt = gm(y).to_numpy(float), gm(xcol).to_numpy(float)
                sxx = float((ww * xt ** 2).sum())
                b = float((ww * xt * yt).sum() / sxx)
                e = yt - b * xt
                sc = pd.Series(ww * xt * e).groupby(s["off_player_id"].to_numpy()).sum()
                se = float(np.sqrt((sc ** 2).sum()) / sxx)
                sub[y] = {"mean": r3(np.average(s[y], weights=ww)), "change_against_a_one_sd_tougher_defender": r3(-b * sdx, 4), "se": r3(se * sdx, 4), "n": int(len(s))}
            # split toughness into the defender against his own teammates, and his team's average: a stopper on a good defense carries both
            dz = dx.dropna(subset=["def_club"]).copy()
            tm = (dz[xcol] * dz["partial_poss"]).groupby(dz["def_club"]).transform("sum") / dz["partial_poss"].groupby(dz["def_club"]).transform("sum")
            dz["x_team"], dz["x_ind"] = tm, dz[xcol] - tm
            sd_i = float(np.sqrt(np.average(dz["x_ind"] ** 2, weights=dz["partial_poss"])))
            sd_t = float(np.sqrt(np.average((dz["x_team"] - np.average(dz["x_team"], weights=dz["partial_poss"])) ** 2, weights=dz["partial_poss"])))
            split = {"sd_defender_vs_his_teammates": r3(sd_i, 4), "sd_team_average": r3(sd_t, 4)}
            for y in ("fga_per_poss", "player_ppp", "pts_per_shot", "others_ppp", "team_ppp"):
                s = dz.dropna(subset=[y])
                ww = s["partial_poss"].to_numpy(float)
                wsum = pd.Series(ww, index=s.index).groupby(s["off_player_id"]).transform("sum")
                gm = lambda col: (s[col] - (s[col] * ww).groupby(s["off_player_id"]).transform("sum") / wsum).to_numpy(float)  # noqa: E731
                rw = np.sqrt(ww)
                Xm = np.column_stack([gm("x_ind") * rw, gm("x_team") * rw])
                b, se = ols_cluster(Xm, gm(y) * rw, s["off_player_id"].to_numpy())
                split[y] = {"tougher_than_his_teammates_one_sd": [r3(-b[0] * sd_i, 4), r3(se[0] * sd_i, 4)], "on_a_tougher_team_one_sd": [r3(-b[1] * sd_t, 4), r3(se[1] * sd_t, 4)]}
            sub["split"] = split
            block[tag] = sub
        block["two_parts_of_toughness"] = out.get(tier, {}).get("two_parts_of_toughness")
        out[tier] = block
    return out


# ------------------------------------------------------------ 8. foul trouble at the offensive end

def foul_trouble_offense(schema: str = "games") -> dict:
    pf = E2.floor_possessions(schema)
    ev = X.events(schema)
    d = L.clean(pf)
    d = d[d["period"] <= 4].copy()
    d["t0"] = E2.abs_time(d["period"], d["start_time"])
    d["turnover"] = (d["tov"] > 0).astype(float)
    tf = ev[(ev["action_type"] == "Foul") & ev["sub_type"].isin(L.TEAM_FOULS) & ev["location"].isin(["h", "v"])].sort_values(["game_id", "period", "elapsed"]).copy()
    tf["k"] = tf.groupby(["game_id", "period", "location"]).cumcount() + 1
    fifth = tf[tf["k"] == 5][["game_id", "period", "location", "elapsed"]].rename(columns={"location": "opp", "elapsed": "penalty_at"})
    d = d.merge(fifth.drop_duplicates(["game_id", "period", "opp"]), on=["game_id", "period", "opp"], how="left")
    d["in_bonus"] = (d["penalty_at"].notna() & (d["start_time"] >= d["penalty_at"])).astype(int)
    d["minute"] = (d["start_time"] // 180).astype(int)
    rows = []
    for row, side, ph, pv in zip(d["pid_row"].to_numpy(), d["side"].to_numpy(), d["pf_h"].to_numpy(), d["pf_v"].to_numpy()):
        for pid, _ in (ph if side == "h" else pv):
            rows.append((row, pid))
    x = pd.DataFrame(rows, columns=["pid_row", "player"]).merge(d[["pid_row", "game_id", "period", "half", "points", "rim", "three", "turnover", "ft_trip", "t0", "in_bonus", "minute"]], on="pid_row")
    f = ev[(ev["action_type"] == "Foul") & ev["person_id"].notna() & ev["location"].isin(["h", "v"])].copy()
    f["pcount"] = pd.to_numeric(f["description"].str.extract(X.PF.pattern)[0], errors="coerce")
    f = f[f["pcount"].notna()]
    f["player"] = f["person_id"].astype(int)
    f["t"] = E2.abs_time(f["period"], f["elapsed"]) - np.where(f["sub_type"].isin(E2.OFFENSIVE_OR_LOOSE), 0.01, 0.0)
    prior = pd.merge_asof(x[["pid_row", "player", "game_id", "t0"]].sort_values("t0"), f[["game_id", "player", "t", "pcount"]].sort_values("t"),
                          left_on="t0", right_on="t", by=["game_id", "player"], direction="backward", allow_exact_matches=False)
    x = x.merge(prior[["pid_row", "player", "pcount"]], on=["pid_row", "player"], how="left")
    x["trouble"] = (x["pcount"].fillna(0) >= x["period"] + 1).astype(float)
    # did he take the first shot
    sh = ev[ev["action_type"].isin(["Made Shot", "Missed Shot"]) & ev["person_id"].notna()][["game_id", "period", "elapsed", "location", "person_id"]].copy()
    sh["k"] = sh["elapsed"].round(1)
    dd = d[d["first_action"].isin(["Made Shot", "Missed Shot"])][["pid_row", "game_id", "period", "side", "first_action_time"]].copy()
    dd["k"] = dd["first_action_time"].round(1)
    j = dd.merge(sh.rename(columns={"location": "side"}).drop_duplicates(["game_id", "period", "side", "k"]), on=["game_id", "period", "side", "k"], how="left")
    x = x.merge(j[["pid_row", "person_id"]], on="pid_row", how="left")
    x["took_first_shot"] = np.where(x["person_id"].notna(), (x["person_id"] == x["player"]).astype(float), np.nan)
    out = {"share_in_trouble": r3(x["trouble"].mean(), 4)}
    for y in ("points", "took_first_shot", "rim", "three", "turnover", "ft_trip"):
        out[y] = E2.halves(x, y, "trouble", ["player", "period"])
    out["share_of_his_trouble_possessions_with_the_offense_in_the_bonus"] = r3(x.loc[x["trouble"] > 0, "in_bonus"].mean())
    out["share_of_other_possessions_with_the_offense_in_the_bonus"] = r3(x.loc[x["trouble"] == 0, "in_bonus"].mean())
    for y in ("points", "ft_trip"):
        out[y + "__same_bonus_state_and_part_of_quarter"] = E2.halves(x, y, "trouble", ["player", "period", "in_bonus", "minute"])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = L.load_possessions()
    ev = X.events("games")
    res = {}
    res["crash_game"] = crash_game(p)
    res["shot_timing"] = shot_timing(p)
    wp = WinProb(p, winners("games"))
    res["win_prob"] = {"coefficients": [r3(v, 4) for v in wp.b], "calibration": wp.calibration(),
                       "examples_team_with_ball": {f"margin {m:+d}, {T} s": r3(float(wp.w(m, T))) for m in (-6, -3, -2, -1, 0, 1, 3) for T in (10, 24, 60, 120)}}
    res["trailing_foul"] = trailing_foul(p, ev, wp)
    res["up_three"] = up_three(p, ev, wp)
    res["hot_hand_response"] = hot_hand_response(ev)
    res["star_equilibrium"] = star_equilibrium()
    res["foul_trouble_offense"] = foul_trouble_offense("games")
    # last season's game sample (whatever xbase has cached), for the two checks that need only play-by-play
    p2 = X.possessions("s2425").copy()
    p2["half"] = L.half(p2["game_id"])
    res["last_season_sample"] = {"games": int(p2["game_id"].nunique()), "shot_timing": shot_timing(p2), "hot_hand_response": hot_hand_response(X.events("s2425"), min_threes=20)}
    # what a point a game is worth in wins, from this season's 30 teams
    tg = L.team_games()
    tg["mg"] = np.where(tg["side"] == "h", tg["home_score"] - tg["away_score"], tg["away_score"] - tg["home_score"])
    t = tg.groupby("team_tricode").agg(w=("mg", lambda v: float((v > 0).mean())), m=("mg", "mean"))
    slope = float(np.polyfit(t["m"], t["w"], 1)[0])
    res["points_to_wins"] = {"win_pct_per_point_of_margin": r3(slope, 4), "wins_per_82_per_point_a_game": r3(slope * 82, 2), "r": r3(np.corrcoef(t["m"], t["w"])[0, 1])}
    json.dump(res, open(OUT / "summary.json", "w"), indent=1, default=str)
    print("done")


if __name__ == "__main__":
    main()

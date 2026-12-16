"""Checks for the offensive-rebound paper. 2025-26 only (schemas games, league).

Not part of the preregistered tests: these answer two objections a reviewer will raise,
and use only the season the findings came from, so they do not touch the held-out games.

A. Is the crash effect partly mechanical? Rebound chances are counted where the ball comes
   down, so a miss that happens to bounce toward the offense raises both the crash measure
   and the offensive rebounds. Checks:
     1. the published estimate (levers.crash), reproduced
     2. holding the kind of miss fixed (three share, rim share, mean miss distance)
     3. holding fixed how many defenders were near the ball (opponent's defensive chances per miss)
     4. the team's crashing in its previous five games, which cannot contain this game's bounces
        or respond to this game's score: reduced form and instrumental-variable estimate
B. After an offensive rebound, is resetting worse because of the decision or the situation?
   Points for the rest of the possession by first action, with and without controls for the
   miss, the rebound, the rebounder, the score, the clock and the team.

    .venv/bin/python code/paper_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levers as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper_checks"


def r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def ols_hc1(X: np.ndarray, y: np.ndarray):
    """OLS with an intercept and heteroskedasticity-robust (HC1) standard errors."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    y = np.asarray(y, float)
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    meat = (X * e[:, None]).T @ (X * e[:, None])
    V = XtX_inv @ meat @ XtX_inv * n / max(n - k, 1)
    return b, np.sqrt(np.diag(V))


def iv_hc1(x: np.ndarray, z: np.ndarray, y: np.ndarray, W: np.ndarray | None = None):
    """Just-identified 2SLS of y on x, instrument z, exogenous controls W; HC1 errors."""
    n = len(y)
    ones = np.ones((n, 1))
    Wm = ones if W is None else np.column_stack([ones, W])
    X = np.column_stack([x, Wm])
    Z = np.column_stack([z, Wm])
    ZX_inv = np.linalg.inv(Z.T @ X)
    b = ZX_inv @ Z.T @ y
    e = y - X @ b
    meat = (Z * e[:, None]).T @ (Z * e[:, None])
    V = ZX_inv @ meat @ ZX_inv.T * n / max(n - X.shape[1], 1)
    return float(b[0]), float(np.sqrt(V[0, 0]))


def demean(df: pd.DataFrame, cols: list[str], by: str) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = df[c] - df.groupby(by)[c].transform("mean")
    return out


# ---------------------------------------------------------------- A. crash

def crash_frame() -> pd.DataFrame:
    tg = L.team_games()
    roster = L.read("SELECT player_id, position FROM league.rosters").drop_duplicates("player_id")
    roster["cls"] = roster["position"].map(L.pos_class)
    tp = L.read("SELECT game_id, team_tricode, person_id, rebound_chances_offensive AS och FROM games.box_tracking_player WHERE minutes LIKE '%:%'")
    tp = tp.merge(roster[["player_id", "cls"]], left_on="person_id", right_on="player_id", how="left")
    tp["cls"] = tp["cls"].fillna("unknown")
    pv = tp.pivot_table(index=["game_id", "team_tricode"], columns="cls", values="och", aggfunc="sum", fill_value=0).reset_index()
    pv.columns = ["game_id", "team_tricode"] + [f"och_{c}" for c in pv.columns[2:]]
    trad = L.read("SELECT game_id, team_tricode, field_goals_attempted - field_goals_made AS misses FROM games.box_traditional_team_1")
    misc = L.read("SELECT game_id, team_tricode, opp_points_fast_break AS opp_fb FROM games.box_misc_team")
    # defenders near the ball on our misses = the opponent's defensive rebound chances
    dch = L.read("SELECT game_id, team_tricode AS opponent, rebound_chances_defensive AS opp_dch FROM games.box_tracking_team")
    # what kind of misses: from play-by-play
    miss = L.read(
        """
        SELECT game_id, team_tricode,
               count(*) AS pbp_misses,
               avg((shot_value = 3)::int) AS miss_three_share,
               avg((shot_distance < 5)::int) AS miss_rim_share,
               avg(shot_distance) AS miss_mean_dist
        FROM games.pbp
        WHERE action_type = 'Missed Shot' AND game_id IN (SELECT game_id FROM games.loaded)
        GROUP BY 1, 2
        """
    )
    f = tg.merge(pv, on=["game_id", "team_tricode"]).merge(trad, on=["game_id", "team_tricode"]).merge(misc, on=["game_id", "team_tricode"], how="left")
    f = f.merge(dch, on=["game_id", "opponent"], how="left").merge(miss, on=["game_id", "team_tricode"], how="left")
    for c in ("och_big", "och_forward", "och_guard"):
        if c not in f.columns:
            f[c] = 0.0
    f = f[f["misses"] > 0].copy()
    f["crash_per_miss"] = (f["och_big"] + f["och_forward"] + f["och_guard"]) / f["misses"]
    f["opp_def_near_per_miss"] = f["opp_dch"] / f["misses"]
    f["opp_fb_per_100"] = 100 * f["opp_fb"] / f["possessions"]
    # the team's crashing in its previous five games (not this one)
    f["date"] = pd.to_datetime(f["game_date_est"])
    f = f.sort_values(["team_tricode", "date", "game_id"])
    f["crash_prev5"] = f.groupby("team_tricode")["crash_per_miss"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
    return f.replace([np.inf, -np.inf], np.nan)


def crash_checks(f: pd.DataFrame) -> dict:
    out = {}
    ys = ["net_rating", "offensive_rating", "defensive_rating", "oreb_pct", "opp_fb_per_100"]
    mix = ["miss_three_share", "miss_rim_share", "miss_mean_dist"]

    def within(d, x_cols, y):
        dm = demean(d, [y] + x_cols, "team_tricode")
        b, se = ols_hc1(dm[x_cols].to_numpy(), dm[y].to_numpy())
        return {"per_crasher": r(b[1]), "se": r(se[1]), "team_games": int(len(d))}

    base = f.dropna(subset=["crash_per_miss"] + ys)
    out["1_published_spec"] = {y: within(base, ["crash_per_miss"], y) for y in ys}
    d2 = base.dropna(subset=mix)
    out["2_hold_miss_kind_fixed"] = {y: within(d2, ["crash_per_miss"] + mix, y) for y in ys}
    d3 = d2.dropna(subset=["opp_def_near_per_miss"])
    out["3_plus_defenders_near_ball"] = {y: within(d3, ["crash_per_miss", "opp_def_near_per_miss"] + mix, y) for y in ys}
    out["3_note"] = "opp_def_near_per_miss = opponent's defensive rebound chances per own miss"
    out["3_coef_defenders_near_ball_on_net"] = within(d3, ["opp_def_near_per_miss", "crash_per_miss"] + mix, "net_rating")

    # 4. previous five games as the source of variation
    d4 = base.dropna(subset=["crash_prev5"]).copy()
    dm = demean(d4, ["crash_per_miss", "crash_prev5"] + ys, "team_tricode")
    fs_b, fs_se = ols_hc1(dm[["crash_prev5"]].to_numpy(), dm["crash_per_miss"].to_numpy())
    blk = {"team_games": int(len(d4)), "first_stage": {"coef": r(fs_b[1]), "se": r(fs_se[1]), "F": r((fs_b[1] / fs_se[1]) ** 2, 1)}}
    for y in ys:
        rf_b, rf_se = ols_hc1(dm[["crash_prev5"]].to_numpy(), dm[y].to_numpy())
        iv_b, iv_se = iv_hc1(dm["crash_per_miss"].to_numpy(), dm["crash_prev5"].to_numpy(), dm[y].to_numpy())
        blk[y] = {"reduced_form": {"coef": r(rf_b[1]), "se": r(rf_se[1])}, "iv_per_crasher": r(iv_b), "iv_se": r(iv_se)}
    out["4_previous_five_games"] = blk
    out["4_note"] = ("Within team. The instrument is the mean crash rate of the team's previous five games. "
                     "It cannot contain this game's bounces or respond to this game's score. It does move with "
                     "anything else that drifts over a season (opponents, health), so it is a check, not proof.")
    # same instrument, ordinary estimate on the same games, for a like-for-like comparison
    out["4_ols_same_games"] = {y: within(d4, ["crash_per_miss"], y) for y in ys}
    out["sd_within_team_crash"] = r(demean(base, ["crash_per_miss"], "team_tricode")["crash_per_miss"].std())
    return out


# ---------------------------------------------------------------- B. after the offensive rebound

def oreb_events() -> pd.DataFrame:
    pbp = L.read(
        """
        SELECT game_id, action_number, action_id, period, clock, team_id, team_tricode, person_id, location,
               action_type, sub_type, shot_value, shot_distance, description, score_home, score_away
        FROM games.pbp WHERE game_id IN (SELECT game_id FROM games.loaded)
        """
    )
    pbp = pbp.sort_values(["game_id", "action_number", "action_id"], kind="stable").reset_index(drop=True)
    for c in ("score_home", "score_away"):
        pbp[c] = pd.to_numeric(pbp[c], errors="coerce")
        pbp[c] = pbp.groupby("game_id")[c].ffill().fillna(0)
    pbp["remaining"] = pbp["clock"].map(L.clock_seconds)
    pbp["elapsed"] = [L.period_len(p) - x for p, x in zip(pbp["period"], pbp["remaining"])]
    roster = L.read("SELECT player_id, position FROM league.rosters").drop_duplicates("player_id")
    pos = dict(zip(roster["player_id"], roster["position"].map(L.pos_class)))

    rows = []
    offensive = {"Made Shot", "Missed Shot", "Heave", "Turnover", "Free Throw"}
    for gid, g in pbp.groupby("game_id", sort=False):
        a = g["action_type"].to_numpy(); sub = g["sub_type"].fillna("").to_numpy(); loc = g["location"].fillna("").to_numpy()
        t = g["elapsed"].to_numpy(); per = g["period"].to_numpy(); val = g["shot_value"].fillna(0).to_numpy()
        dist = g["shot_distance"].to_numpy(); desc = g["description"].fillna("").to_numpy(); pid = g["person_id"].to_numpy(); tid = g["team_id"].to_numpy()
        remaining = g["remaining"].to_numpy(); tri = g["team_tricode"].fillna("").to_numpy()
        sh = g["score_home"].to_numpy(); sa = g["score_away"].to_numpy()
        cur_side, pts, orebs, last_miss_side, cur_period = None, 0, [], None, None
        last_miss = {}

        def flush():
            for o in orebs:
                o["points_after"] = pts - o["pts_at"]
                rows.append(o)

        for i in range(len(g)):
            if per[i] != cur_period:
                flush(); orebs = []; cur_side = None; pts = 0; cur_period = per[i]; last_miss_side = None
            k = a[i]
            if k == "Rebound":
                if not loc[i]:
                    continue
                if last_miss_side is not None and loc[i] == last_miss_side and cur_side == loc[i]:
                    margin = (sh[i] - sa[i]) if loc[i] == "h" else (sa[i] - sh[i])
                    # team rebounds carry the team's id (1610612xxx) as person_id and team_id 0
                    team_reb = bool(tid[i] == 0 or (pd.notna(pid[i]) and pid[i] >= 1_610_000_000))
                    orebs.append({"game_id": gid, "period": int(per[i]), "t": float(t[i]), "remaining": float(remaining[i]), "side": loc[i],
                                  "team": tri[i] or last_miss.get("tri", ""), "pts_at": pts, "team_rebound": team_reb,
                                  "rebounder_cls": "team" if team_reb else pos.get(pid[i], "unknown"),
                                  "miss_dist": last_miss.get("dist", np.nan), "miss_three": last_miss.get("three", np.nan),
                                  "miss_ft": last_miss.get("ft", np.nan), "margin": float(margin),
                                  "next": None, "delta": np.nan, "zone": None, "n_prev_oreb": len(orebs)})
                else:
                    flush(); orebs = []; cur_side = loc[i]; pts = 0
                last_miss_side = None
                continue
            if k not in offensive or not loc[i]:
                continue
            if k == "Free Throw" and "Technical" in sub[i]:
                continue
            if cur_side != loc[i]:
                flush(); orebs = []; cur_side = loc[i]; pts = 0
            for o in orebs:
                if o["next"] is None:
                    o["next"] = k
                    o["delta"] = float(t[i] - o["t"])
                    if k in ("Made Shot", "Missed Shot", "Heave"):
                        v = int(val[i]) if val[i] else 2
                        o["zone"] = "three" if v == 3 else ("rim" if dist[i] < 5 else "other2")
            if k == "Made Shot":
                pts += int(val[i]) if val[i] else 2
                last_miss_side = None
            elif k in ("Missed Shot", "Heave"):
                last_miss_side = loc[i]
                v = int(val[i]) if val[i] else 2
                last_miss = {"dist": float(dist[i]) if pd.notna(dist[i]) else np.nan, "three": float(v == 3), "ft": 0.0, "tri": tri[i]}
            elif k == "Free Throw":
                if desc[i].startswith("MISS"):
                    last_miss_side = loc[i]
                    last_miss = {"dist": 15.0, "three": 0.0, "ft": 1.0, "tri": tri[i]}
                else:
                    pts += 1
                    last_miss_side = None
            elif k == "Turnover":
                flush(); orebs = []; cur_side = None; pts = 0; last_miss_side = None
        flush()
    ev = pd.DataFrame(rows)
    ev = ev[ev["next"].notna() & (ev["remaining"] > 24)].copy()   # as in levers.after_oreb
    ev["choice"] = np.select(
        [ev["next"] == "Turnover", (ev["next"] == "Free Throw"),
         (ev["delta"] <= 3) & (ev["zone"] == "rim"), (ev["delta"] <= 8) & (ev["zone"] == "three"),
         (ev["delta"] <= 8) & (ev["zone"] == "other2"), (ev["delta"] <= 8) & (ev["zone"] == "rim"), ev["delta"] > 8],
        ["turnover", "fouled", "putback_now", "kickout_three", "quick_other_two", "rim_within_8", "reset"], default="other")
    ev["garbage"] = ((ev["period"] >= 4) & (ev["remaining"] < 180)) | (ev["margin"].abs() > 20)
    return ev


def reset_checks(ev: pd.DataFrame) -> dict:
    out = {"offensive_rebounds": int(len(ev))}
    raw = ev.groupby("choice")["points_after"].agg(["mean", "sem", "count"])
    out["raw"] = {c: {"points": r(x["mean"]), "se": r(x["sem"]), "n": int(x["count"])} for c, x in raw.iterrows()}

    # what kind of rebound each choice follows: the selection story
    ev = ev.copy()
    ev["miss_bin"] = pd.cut(ev["miss_dist"], [-1, 4, 9, 16, 23, 100], labels=["0-4", "5-9", "10-16", "17-23", "24+"]).astype(str)
    ev.loc[ev["miss_ft"] == 1, "miss_bin"] = "free_throw"
    mix = ev[ev["choice"].isin(["putback_now", "kickout_three", "reset"])]
    out["situation_mix"] = {
        "team_rebound_share": mix.groupby("choice")["team_rebound"].mean().round(3).to_dict(),
        "miss_three_share": mix.groupby("choice")["miss_three"].mean().round(3).to_dict(),
        "miss_free_throw_share": mix.groupby("choice")["miss_ft"].mean().round(3).to_dict(),
        "rebounder": mix.groupby("choice")["rebounder_cls"].value_counts(normalize=True).round(3).unstack(fill_value=0).to_dict("index"),
    }

    # regression: points after on choice dummies (reset = base) with controls and team fixed effects
    keep = ["putback_now", "rim_within_8", "kickout_three", "quick_other_two", "reset"]

    def fit(d: pd.DataFrame, controls: bool) -> dict:
        d = d[d["choice"].isin(keep)].copy()
        X = pd.get_dummies(d["choice"], dtype=float).drop(columns="reset")
        if controls:
            d["rem_bin"] = pd.cut(d["remaining"], [24, 120, 300, 480, 720], labels=False).astype(str)
            d["margin_bin"] = pd.cut(d["margin"].clip(-25, 25), [-26, -10, -4, 3, 9, 26], labels=False).astype(str)
            C = pd.get_dummies(d[["miss_bin", "rebounder_cls", "rem_bin", "margin_bin", "team"]].astype(str), drop_first=True, dtype=float)
            C["period"] = d["period"].clip(upper=5).astype(float)
            C["n_prev_oreb"] = d["n_prev_oreb"].astype(float)
            X = pd.concat([X, C], axis=1)
        b, se = ols_hc1(X.to_numpy(), d["points_after"].to_numpy())
        names = list(X.columns)
        res = {c: {"vs_reset": r(b[1 + names.index(c)]), "se": r(se[1 + names.index(c)])} for c in keep if c != "reset"}
        res["n"] = int(len(d))
        return res

    out["vs_reset_no_controls"] = fit(ev, controls=False)
    out["vs_reset_with_controls"] = fit(ev, controls=True)
    out["vs_reset_with_controls_no_garbage"] = fit(ev[~ev["garbage"]], controls=True)
    # the cleanest cell: a player (not team) rebound of a two-point miss, not a free throw
    cell = ev[(~ev["team_rebound"]) & (ev["miss_three"] == 0) & (ev["miss_ft"] == 0)]
    out["vs_reset_player_rebound_of_two_with_controls"] = fit(cell, controls=True)
    out["controls"] = "miss distance bin (or free throw), rebounder position or team rebound, time left in period bin, score margin bin, period, earlier offensive rebounds this trip, offense team fixed effect"
    # late resets
    rs = ev[ev["choice"] == "reset"].copy()
    rs["bin"] = pd.cut(rs["delta"], [8, 12, 16, 24])
    out["reset_by_seconds"] = {str(k): {"points": r(x["mean"]), "n": int(x["count"])} for k, x in rs.groupby("bin", observed=True)["points_after"].agg(["mean", "count"]).iterrows()}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"season": "2025-26", "purpose": "objections to the offensive-rebound paper; does not touch held-out games"}
    print("A. crash", flush=True)
    f = crash_frame()
    res["crash"] = crash_checks(f)
    print(json.dumps(res["crash"], indent=1)[:5000], flush=True)
    print("B. after the offensive rebound", flush=True)
    ev = oreb_events()
    res["after_oreb"] = reset_checks(ev)
    print(json.dumps(res["after_oreb"], indent=1)[:5000], flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()

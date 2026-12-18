"""Proposition 2 against every power setting in the paper.

For each non-null setting of results/extensions_summary.json and results/real_data_summary.json this
script rebuilds the setting's paired-difference distribution (the same draw functions the tests were
run on), draws a large sample, rescales it to the unit interval with the setting's declared bound, and
computes, with y = u - m0 the centred unit-scale difference, sign-aligned with the gap:

  delta_u, sigma_u          mean and sd of y
  lambda_star               delta_u / E[y^2], the limit of the unclipped plug-in wager
  binds                     lambda_star > c (the clip binds in the limit), c = 0.99 / max(m0, 1 - m0)
  g                         E log(1 + lambda_pi y), lambda_pi = min(lambda_star, c): the limiting growth
                            rate of log-wealth (Prop. 2(ii))
  n_law                     2 h log(1/alpha) / (c delta) = log(1/alpha) / (c delta_u), the leading term
  n_lower                   smallest n at which the Chebyshev-Doob bound of Prop. 2(iii),
                            P(tau <= n) <= (n-1) c^2 sigma_u^2 / (log(1/alpha) - c delta_u (n-1))^2, reaches 0.8.
                            It holds for every predictable wager in [-c, c]; n - 1 because the plug-in's
                            first wager is 0. A rigorous lower bound on n80.
  n_asym                    1 + log(1/alpha) / g (Prop. 2(ii), the alpha -> 0 rate)
  n_fp                      smallest n at which the first-passage law of Brownian motion with drift g and
                            variance Var log(1 + lambda_pi y), run for n - 1 steps, reaches log(1/alpha)
                            with probability 0.8 (heuristic, Prop. 2(iv))
  kappa                     (sigma^2 + delta^2) / (2 h delta): the relative size of the second-order term

Five-task slices draw their tasks once per path, so their streams are i.i.d. only given the slice;
for those the bound and the heuristic are averaged over 200 sampled slices. Writes results/prop2_check.json and results/prop2_check.csv.

    python code/s4_prop2.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
from s4_extensions import bbf_aggregate_path, bbf_game_path, beta_gap_path, load_bbf  # noqa: E402
from s4_real_data import aggregate_path, bootstrap_pair_path, fresh_pool, load_fresh, load_tdmpc2  # noqa: E402

RES = PROJECT / "results"
ALPHA = 0.05
CLIP_FRACTION = 0.99
BBF_GAMES = ("alien", "hero", "qbert", "zaxxon", "kangaroo", "frostbite", "choppercommand", "asterix")


class Sources:
    def __init__(self, fresh_pool_name: str):
        self.bbf = {}
        self.tdmpc2 = {}
        self.fresh = load_fresh(fresh_pool_name)

    def bbf_frame(self, name: str):
        if name not in self.bbf:
            self.bbf[name] = load_bbf(name)
        return self.bbf[name]

    def td(self, algo: str, suite: str):
        key = (algo, suite)
        if key not in self.tdmpc2:
            self.tdmpc2[key] = load_tdmpc2(algo, suite)
        return self.tdmpc2[key]

    def components(self, name: str, rng: np.random.Generator, n_draws: int = 250, n_subsets: int = 200) -> list[np.ndarray] | None:
        """Samples of the paired difference for the setting. One array for settings whose paths are
        i.i.d. from one distribution; for five-task slices, whose paths each draw their own five tasks,
        one array per sampled slice (the stream is i.i.d. only conditionally on the slice)."""
        base = name.split("_bound")[0]
        if base.endswith("_subset5"):
            suite, rest = base.split("_", 1)
            left, right = rest.removesuffix("_subset5").split("_vs_")
            draw = aggregate_path(self.td(left, suite), self.td(right, suite), n=4000, subset=5)
            return [np.asarray(draw(rng), dtype=np.float64) for _ in range(n_subsets)]
        draw = self.draw_for(name)
        if draw is None:
            return None
        return [np.concatenate([np.asarray(draw(rng), dtype=np.float64) for _ in range(n_draws)])]

    def draw_for(self, name: str):
        """The draw function behind a setting name, or None for settings this check does not cover."""
        base = name.split("_bound")[0]
        if base.startswith("beta_gap0.14_conc"):
            return beta_gap_path(float(base.removeprefix("beta_gap0.14_conc")), 0.14)
        if base.startswith("bbf_vs_"):
            rest = base.removeprefix("bbf_vs_")
            left = self.bbf_frame("RR2_BBF")
            if rest.endswith("_aggregate"):
                return bbf_aggregate_path(left, self.bbf_frame(rest.removesuffix("_aggregate")))
            for game in BBF_GAMES:
                if rest.endswith("_" + game):
                    return bbf_game_path(left, self.bbf_frame(rest.removesuffix("_" + game)), game)
            return None
        for suite in ("dmcontrol", "metaworld"):
            if base.startswith(suite + "_"):
                rest = base.removeprefix(suite + "_")
                subset = 5 if rest.endswith("_subset5") else None
                rest = rest.removesuffix("_subset5").removesuffix("_aggregate")
                left, right = rest.split("_vs_")
                return aggregate_path(self.td(left, suite), self.td(right, suite), subset=subset)
        if base.startswith("fresh_"):
            rest = base.removeprefix("fresh_").rsplit("_", 1)[0]  # drop _genuine / _bootstrap
            for env in ("cartpole", "acrobot", "breakout", "space_invaders", "asterix", "freeway", "seaquest"):
                if rest.startswith(env + "_"):
                    left, right = rest.removeprefix(env + "_").split("_vs_")
                    return bootstrap_pair_path(fresh_pool(self.fresh, env, left), fresh_pool(self.fresh, env, right))
        return None


def first_passage_cdf(t: float, drift: float, sd: float, level: float) -> float:
    """P(first time Brownian motion with drift and diffusion sd reaches level <= t) (inverse Gaussian)."""
    if drift <= 0 or t <= 0:
        return 0.0
    s = sd * np.sqrt(t)
    a = stats.norm.cdf((drift * t - level) / s)
    log_b = 2.0 * drift * level / sd**2 + stats.norm.logcdf(-(drift * t + level) / s)
    return float(min(1.0, a + np.exp(min(log_b, 700.0))))


def chebyshev_doob_bound(n_bets: float, delta_u: float, sigma_u: float, c: float, level: float) -> float:
    """Prop. 2(iii): P(tau <= n) <= n c^2 sigma_u^2 / (level - c |delta_u| n)^2 when c |delta_u| n < level,
    for every predictable wager |lambda_i| <= c; n_bets is the number of nonzero wagers."""
    gap = level - c * abs(delta_u) * n_bets
    if gap <= 0:
        return 1.0
    return float(min(1.0, n_bets * c**2 * sigma_u**2 / gap**2))


def quantile_n(cdf, q: float = 0.8, n_max: int = 100000) -> int:
    """Smallest integer n with cdf(n) >= q (cdf nondecreasing), or n_max."""
    lo, hi = 1, 1
    while cdf(hi) < q:
        if hi >= n_max:
            return n_max
        lo, hi = hi, min(2 * hi, n_max)
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf(mid) >= q:
            hi = mid
        else:
            lo = mid + 1
    return lo


def component_stats(x: np.ndarray, low: float, high: float, sign: float) -> dict:
    u = np.clip((x - low) / (high - low), 0.0, 1.0)
    m0 = (0.0 - low) / (high - low)
    c = CLIP_FRACTION / max(m0, 1.0 - m0)
    y = sign * (u - m0)
    delta_u = float(y.mean())
    m2 = float(np.mean(y * y))
    lam_star = delta_u / m2 if m2 > 0 else np.inf
    lam_pi = float(np.clip(lam_star, -c, c))
    inc = np.log1p(lam_pi * y)
    return {"delta_u": delta_u, "sigma_u": float(y.std()), "m2": m2, "lam_star": lam_star, "c": c,
            "g": float(inc.mean()), "s_g": float(inc.std())}


def analyse(setting: dict, comps: list[np.ndarray]) -> dict:
    low, high = setting["bound"]
    h = (high - low) / 2.0
    level = np.log(1.0 / ALPHA)
    pooled = np.concatenate(comps)
    sign = 1.0 if pooled.mean() >= 0 else -1.0
    st = component_stats(pooled, low, high, sign)
    per = [component_stats(x, low, high, sign) for x in comps]
    c = st["c"]
    delta = sign * float(pooled.mean())
    sd = float(pooled.std())

    # The plug-in's first wager is 0, so n observations carry n - 1 wagers.
    def lower_cdf(n: int) -> float:
        return float(np.mean([chebyshev_doob_bound(n - 1, p["delta_u"], p["sigma_u"], c, level) for p in per]))

    def fp_cdf(n: int) -> float:
        return float(np.mean([first_passage_cdf(n - 1, p["g"], p["s_g"], level) for p in per]))

    return {
        "name": setting["name"],
        "components": len(comps),
        "h": h,
        "delta": delta,
        "sd": sd,
        "h_over_sd": h / sd,
        "delta_over_sd": delta / sd,
        "delta_u": st["delta_u"],
        "sigma_u": st["sigma_u"],
        "lambda_star": st["lam_star"],
        "clip": c,
        "binds": bool(st["lam_star"] > c),
        "kappa": (sd**2 + delta**2) / (2.0 * h * delta),
        "g": st["g"],
        "g_over_c_delta_u": st["g"] / (c * st["delta_u"]),
        "n_law": level / (c * st["delta_u"]),
        "n_law_simple": h * level / delta,
        "n_lower": quantile_n(lower_cdf),
        "n_asym": (1.0 + level / st["g"]) if st["g"] > 0 else None,
        "n_fp": quantile_n(fp_cdf),
        "power_bound_at_cap": lower_cdf(setting["cap"]),
        "fp_power_at_cap": fp_cdf(setting["cap"]),
        "measured_n80": setting["bet_plugin"]["n80"],
        "measured_reject_rate": setting["bet_plugin"]["reject_rate"],
        "t_n80": setting["t_fixed"]["n80"],
        "seq_t_n80": setting["seq_t"]["n80"],
        "cap": setting["cap"],
        "violated_bound_rate": setting["violated_bound_rate"],
    }


def summarize(rows: list[dict]) -> dict:
    """Agreement of the bound, the leading-term law and the first-passage heuristic with the measured n80."""
    rows = [r for r in rows if r["file"] != "real_data_summary_pool_original.json"]
    resolved = [r for r in rows if r["measured_n80"] is not None]
    unresolved = [r for r in rows if r["measured_n80"] is None]

    def rel(r: dict, key: str) -> float:
        return (r["measured_n80"] - r[key]) / r["measured_n80"]

    def describe(group: list[dict], key: str) -> dict:
        if not group:
            return {"rows": 0}
        e = np.array([rel(r, key) for r in group])
        return {"rows": len(group), "median_rel_under": float(np.median(e)), "min_rel_under": float(e.min()), "max_rel_under": float(e.max()),
                "within_10pct": int(np.sum(np.abs(e) <= 0.10)), "max_abs_seeds": int(np.max(np.abs([r["measured_n80"] - r[key] for r in group])))}

    # Multiplier over the one-look t-test implied by the leading term and n_t ~ (z_{1-a/2} + z_{0.8})^2 sigma^2 / delta^2.
    c = CLIP_FRACTION / 0.5
    mult_const = 2.0 * np.log(1.0 / ALPHA) / (c * (stats.norm.isf(ALPHA / 2) + stats.norm.isf(0.2)) ** 2)
    off_floor = [r for r in resolved if r["t_n80"] is not None and r["t_n80"] >= 8 and r["h"] == 1.0]
    mult_ratio = [(r["measured_n80"] / r["t_n80"]) / (mult_const * r["h_over_sd"] * r["delta_over_sd"]) for r in off_floor]
    strong = [r for r in resolved if r["delta_over_sd"] >= 1.0]
    weak = [r for r in resolved if r["delta_over_sd"] < 1.0]
    binding = [r for r in resolved if r["binds"]]
    return {
        "resolved_rows": len(resolved),
        "lower_bound_violations": [r["name"] for r in resolved if r["measured_n80"] < r["n_lower"]],
        "unresolved_rows": len(unresolved),
        "unresolved_power_above_bound": [r["name"] for r in unresolved if r["measured_reject_rate"] > r["power_bound_at_cap"] + 0.03],
        "unresolved_lower_bound_above_cap": [r["name"] for r in unresolved if r["n_lower"] > r["cap"]],
        "resolved_binding_rows": len(binding),
        "law_on_binding_rows": describe(binding, "n_law"),
        "fp_delta_over_sd_ge_1": describe(strong, "n_fp"),
        "fp_delta_over_sd_lt_1": describe(weak, "n_fp"),
        "fp_all": describe(resolved, "n_fp"),
        "multiplier_constant": float(mult_const),
        "multiplier_check_rows": len(off_floor),
        "multiplier_measured_over_predicted": {r["name"]: float(v) for r, v in zip(off_floor, mult_ratio)},
    }


def main() -> None:
    rng = np.random.default_rng(2)
    rows = []
    # The original-pool file contributes only its Breakout rows (30-40 seeds per agent); everything
    # else in it duplicates real_data_summary.json.
    for fname in ("extensions_summary.json", "real_data_summary.json", "real_data_summary_pool_original.json"):
        path = RES / fname
        if not path.exists():
            continue
        blob = json.loads(path.read_text())
        sources = Sources(blob.get("fresh_pool", "original"))
        for s in blob["settings"]:
            if s["name"].startswith("null"):
                continue
            if fname == "real_data_summary_pool_original.json" and not s["name"].startswith("fresh_breakout"):
                continue
            comps = sources.components(s["name"], rng)
            if comps is None:
                print("skip", s["name"])
                continue
            row = analyse(s, comps)
            row["file"] = fname
            rows.append(row)
            m = row["measured_n80"]
            print(f"{row['name']:46s} h/sd {row['h_over_sd']:6.1f} lam* {row['lambda_star']:7.1f} binds {int(row['binds'])} kappa {row['kappa']:.3f} "
                  f"g/(c du) {row['g_over_c_delta_u']:.2f}  law {row['n_law']:6.1f} lower {row['n_lower']:4d} asym {row['n_asym'] or float('nan'):6.1f} "
                  f"fp {row['n_fp'] or float('nan'):6.1f} measured {m if m is not None else '>' + str(row['cap'])}", flush=True)
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    (RES / "prop2_check.json").write_text(json.dumps({"alpha": ALPHA, "summary": summary, "rows": rows}, indent=1))
    with (RES / "prop2_check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", RES / "prop2_check.json")


if __name__ == "__main__":
    main()

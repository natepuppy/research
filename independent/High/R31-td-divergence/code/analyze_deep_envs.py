"""Mechanism statistics for DQN divergence across environments (CartPole + n1_deep_envs.py runs).

For every (env, config) group: divergence count, final |Q| (median), lr x sharpness during the growth
phase and at the last finite measurement before blow-up, sign of the tracked lambda_max(S), curl fraction.

For diverging runs, "growth onset" is the first measurement where |Q| exceeds 3 x its value at the first
measurement; lr x sharpness at onset separates an outward field (<< 2) from a step-size overshoot (~2).

    python code/analyze_deep_envs.py
Writes results/deep_envs_summary.json and paper/figures/fig6_deep_envs.png.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent  # code/
PROJECT = HERE.parent
RES = PROJECT / "results"
FIG = PROJECT / "paper" / "figures"


def col(run: dict, key: str) -> np.ndarray:
    return np.array([np.nan if e.get(key) is None else e.get(key) for e in run["log"]], dtype=float)


def finite(a: np.ndarray) -> np.ndarray:
    return a[np.isfinite(a)]


def load() -> list[dict]:
    """Original runs plus the extra seeds from n1_rlc_runs.py --parts seeds (same code paths, 10,000 steps, SGD)."""
    runs = []
    for name in ("cartpole_runs.json", "cartpole_runs_extra.json"):
        if (RES / name).exists():
            runs += [{**r, "env": "cartpole"} for r in json.load(open(RES / name))["runs"]]
    for name in ("deep_envs_runs.json", "deep_envs_runs_extra.json"):
        if (RES / name).exists():
            runs += json.load(open(RES / name))["runs"]
    return [r for r in runs if "error" not in r]


def onset_index(r: dict) -> int | None:
    """First measurement where mean |Q| exceeds 3x its first finite value."""
    q = col(r, "q_abs")
    ok = np.isfinite(q)
    if ok.sum() == 0:
        return None
    idx = np.flatnonzero(ok & (q > 3 * max(q[ok][0], 1e-3)))
    return int(idx[0]) if idx.size else None


def pre_divergence(r: dict, key: str = "lr_times_sharpness", window: int = 1000, tail: int = 100) -> dict | None:
    """For a diverged run: median of `key` over finite measurements with step in [T - window, T - tail),
    and the |Q| growth factor q(T - tail) / q(T - window) (nearest measurements at or before those steps,
    the first measurement if T - window precedes it). T = divergence step. Excluding the last `tail` steps
    removes the terminal blow-up, which looks alike under both mechanisms; both numbers are stable under a
    change of measurement interval from 100 to 10 steps, unlike the earlier growth-onset rule."""
    if r.get("diverged_at") is None:
        return None
    t_div = r["diverged_at"]
    st, q, v = col(r, "step"), col(r, "q_abs"), col(r, key)
    sel = (st >= t_div - window) & (st < t_div - tail) & np.isfinite(v)
    if not sel.any():
        sel = (st < t_div - tail) & np.isfinite(v)
    if not sel.any():
        return None

    def q_at(s):
        idx = np.flatnonzero((st <= s) & np.isfinite(q))
        return float(q[idx[-1]]) if idx.size else float(q[np.isfinite(q)][0])

    return {"product": float(np.median(v[sel])), "growth": q_at(t_div - tail) / max(q_at(t_div - window), 1e-6)}


def group_stats(rs: list[dict]) -> dict:
    out: dict = {"n": len(rs)}
    div = [r for r in rs if r.get("diverged_at") is not None]
    out["diverged"] = len(div)
    out["onset_steps"] = sorted(r["diverged_at"] for r in div)
    q_final = []
    for r in rs:
        q = finite(col(r, "q_abs"))
        q_final.append(q[-1] if len(q) else np.nan)
    out["q_final_median"] = float(np.nanmedian(q_final))
    out["q_final_max"] = float(np.nanmax(q_final))
    measurable = [r for r in rs if len(finite(col(r, "lam_max_S")))]
    out["n_measurable"] = len(measurable)
    out["seeds"] = sorted(r["seed"] for r in rs)
    ls_median = [float(np.nanmedian(col(r, "lr_times_sharpness"))) for r in measurable]
    out["lr_sharp_median_over_runs"] = float(np.nanmedian(ls_median)) if ls_median else float("nan")
    out["lr_sharp_per_run_median_range"] = [float(np.nanmin(ls_median)), float(np.nanmax(ls_median))] if ls_median else None
    out["lam_pos_runs"] = int(sum(1 for r in measurable if np.nanmax(col(r, "lam_max_S")) > 0))
    out["lam_pos_first_measurement"] = int(sum(1 for r in measurable if finite(col(r, "lam_max_S"))[0] > 0))
    out["lam_per_run_median_range"] = [float(np.nanmin([np.nanmedian(col(r, "lam_max_S")) for r in measurable])), float(np.nanmax([np.nanmedian(col(r, "lam_max_S")) for r in measurable]))] if measurable else None
    out["q_final_range"] = [float(np.nanmin(q_final)), float(np.nanmax(q_final))]
    stable = [i for i, r in enumerate(rs) if r.get("diverged_at") is None]
    out["q_final_median_stable"] = float(np.nanmedian([q_final[i] for i in stable])) if stable else None
    out["q_final_range_stable"] = [float(np.nanmin([q_final[i] for i in stable])), float(np.nanmax([q_final[i] for i in stable]))] if stable else None
    out["final_return_median_stable"] = float(np.nanmedian([rs[i]["final_return"] for i in stable])) if stable else None
    rets = [r["final_return"] for r in rs]
    out["final_return_range"] = [float(np.nanmin(rets)), float(np.nanmax(rets))]
    out["lam_median"] = float(np.nanmedian([np.nanmedian(col(r, "lam_max_S")) for r in rs]))
    out["curl_median"] = float(np.nanmedian([np.nanmedian(col(r, "curl_fraction")) for r in rs]))
    out["final_return_median"] = float(np.nanmedian([r["final_return"] for r in rs]))
    onset_ls, last_ls = [], []
    for r in div:
        q = col(r, "q_abs")
        ls = col(r, "lr_times_sharpness")
        ok = np.isfinite(q)
        if ok.sum() == 0:
            continue
        q0 = q[ok][0]
        idx = np.flatnonzero(ok & (q > 3 * max(q0, 1e-3)))
        if idx.size:
            onset_ls.append(float(ls[idx[0]]))
        last_ls.append(float(finite(ls)[-1]) if len(finite(ls)) else float("nan"))
    out["lr_sharp_at_growth_onset"] = onset_ls
    out["lr_sharp_last_finite"] = last_ls
    pre = [p for p in (pre_divergence(r) for r in div) if p is not None]
    out["pre_div_product"] = [p["product"] for p in pre]
    out["pre_div_growth"] = [p["growth"] for p in pre]
    out["pre_div_product_median"] = float(np.median(out["pre_div_product"])) if pre else None
    out["pre_div_product_range"] = [float(min(out["pre_div_product"])), float(max(out["pre_div_product"]))] if pre else None
    out["pre_div_growth_median"] = float(np.median(out["pre_div_growth"])) if pre else None
    out["pre_div_growth_range"] = [float(min(out["pre_div_growth"])), float(max(out["pre_div_growth"]))] if pre else None
    return out


def main() -> None:
    runs = load()
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in runs:
        groups[(r["env"], r["lr"], r["tau"], r["gamma"], r["damp_k"])].append(r)
    summary = []
    for key in sorted(groups):
        s = group_stats(groups[key])
        s.update(dict(zip(("env", "lr", "tau", "gamma", "damp_k"), key)))
        summary.append(s)
        onset = s["lr_sharp_at_growth_onset"]
        last = s["lr_sharp_last_finite"]
        print(
            f"{s['env']:14s} lr {s['lr']:<6g} tau {s['tau']:<6g} g {s['gamma']} k {s['damp_k']} | div {s['diverged']}/{s['n']}"
            f" onset {s['onset_steps'][:4]}{'...' if len(s['onset_steps']) > 4 else ''} | |Q| fin {s['q_final_median']:.1f}"
            f" | lr*sh med {s['lr_sharp_median_over_runs']:.3f}"
            f" | at growth onset {np.median(onset) if onset else float('nan'):.2f} [{min(onset) if onset else float('nan'):.2f},{max(onset) if onset else float('nan'):.2f}]"
            f" | last finite {np.median(last) if last else float('nan'):.2f}"
            f" | pre-div {s['pre_div_product_median'] if s['pre_div_product_median'] is None else round(s['pre_div_product_median'], 3)} {s['pre_div_product_range']}"
            f" growth {s['pre_div_growth_median'] if s['pre_div_growth_median'] is None else round(s['pre_div_growth_median'], 2)}"
            f" | lam>0 {s['lam_pos_runs']}/{s['n']} | ret {s['final_return_median']:.1f}"
        )
    totals = {
        "runs": len(runs),
        "measurable": sum(s["n_measurable"] for s in summary),
        "lam_pos_some_measurement": sum(s["lam_pos_runs"] for s in summary),
        "lam_pos_first_measurement": sum(s["lam_pos_first_measurement"] for s in summary),
        "by_env_runs": {e: sum(s["n"] for s in summary if s["env"] == e) for e in sorted({s["env"] for s in summary})},
        "by_env_lam_pos": {e: [sum(s["lam_pos_runs"] for s in summary if s["env"] == e), sum(s["n_measurable"] for s in summary if s["env"] == e)] for e in sorted({s["env"] for s in summary})},
    }
    # pre-divergence product of every diverging no-target gamma-0.99 SGD run without damping, per environment
    pre_by_env = collections.defaultdict(list)
    for s in summary:
        if s["tau"] == 1.0 and s["gamma"] == 0.99 and s["damp_k"] == 0:
            pre_by_env[s["env"]] += s["pre_div_product"]
    totals["pre_div_product_by_env"] = {e: {"n": len(v), "min": float(min(v)), "max": float(max(v)), "n_below_1": int(sum(x < 1 for x in v))} for e, v in pre_by_env.items() if v}
    print("totals", totals)
    (RES / "deep_envs_summary.json").write_text(json.dumps({"totals": totals, "groups": summary}, indent=1))

    # Figure: per environment, lr x sharpness at growth onset (diverging, no-target, k=0 runs) and the
    # full distribution of lr x sharpness in non-diverging no-target runs, against the threshold 2.
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.0))
    envs = ["cartpole", "acrobot", "mountaincar", "breakout", "space_invaders"]
    env_colors = dict(zip(envs, ("tab:green", "tab:blue", "tab:orange", "tab:purple", "tab:brown")))
    ax = axes[0]
    xs, ys, cs = [], [], []
    plane = collections.defaultdict(list)
    for i, env in enumerate(envs):
        for key, rs in groups.items():
            if key[0] != env or key[2] != 1.0 or key[3] != 0.99 or key[4] != 0:
                continue
            for r in rs:
                if not np.isfinite(col(r, "q_abs")).any():
                    continue
                diverged = r.get("diverged_at") is not None
                if diverged:
                    p = pre_divergence(r)
                    if p is None:
                        continue
                    val = p["product"]
                    plane[(env, key[1])].append((p["product"], p["growth"]))
                else:
                    val = np.nanmedian(col(r, "lr_times_sharpness"))
                xs.append(i + (0.15 if diverged else -0.15) + 0.04 * np.random.default_rng(r["seed"]).normal())
                ys.append(max(val, 1e-4))
                cs.append("tab:red" if diverged else "tab:gray")
    ax.scatter(xs, ys, c=cs, s=14, alpha=0.7)
    ax.axhline(2.0, ls="--", c="k", lw=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(envs)))
    ax.set_xticklabels(["CartPole", "Acrobot", "MountainCar", "Breakout", "SpaceInv."], fontsize=8)
    ax.set_ylabel("lr × sharpness")
    ax.set_title("SGD, no target, γ=0.99. red: median over the 1,000 steps before divergence\n(last 100 excluded); gray: run median of stable runs; dashed = 2", fontsize=8)
    ax = axes[1]
    for (env, lr), pts in sorted(plane.items()):
        lrs_env = sorted({k[1] for k in plane if k[0] == env})
        mk = "o^s"[lrs_env.index(lr)]
        p = np.array(pts)
        ax.scatter(p[:, 0], p[:, 1], c=env_colors[env], marker=mk, s=16, alpha=0.75, label=f"{env} lr {lr:g}")
    ax.axvline(2.0, ls="--", c="k", lw=1)
    ax.axhline(1.0, ls=":", c="k", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("pre-divergence lr × sharpness")
    ax.set_ylabel("|Q| growth over the same window")
    ax.set_title("diverging runs: outward field (low product, sustained growth)\nvs overshoot (product near 2, no growth until the blow-up)", fontsize=8)
    ax.legend(fontsize=6)
    ax = axes[2]
    labels, divs, qs = [], [], []
    for env in envs:
        for key, rs in sorted(groups.items()):
            if key[0] != env:
                continue
            tag = f"{env[:5]} lr{key[1]:g}" + (" targ" if key[2] < 1 else "") + (f" γ{key[3]}" if key[3] != 0.99 else "") + (f" SD k{key[4]}" if key[4] else "")
            labels.append(tag)
            divs.append(sum(1 for r in rs if r.get("diverged_at") is not None) / len(rs))
    ax.barh(range(len(labels)), divs, color="tab:red")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("fraction of runs diverged")
    ax.set_title("divergence fraction per configuration", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_deep_envs.png", dpi=150)
    print("wrote", FIG / "fig6_deep_envs.png")


if __name__ == "__main__":
    main()

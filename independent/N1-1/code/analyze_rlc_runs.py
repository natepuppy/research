"""Statistics and figure for the RLC-revision runs (n1_rlc_runs.py --parts long,adam,fine).

  long  Acrobot / MountainCar at 100,000 steps: divergence, |Q| and lr x sharpness over the run.
  adam  Adam without a target network: divergence, onset step vs lr, and at growth onset the
        preconditioned product lr x lambda_1(P^-1/2 sym(Dg) P^-1/2) against the frozen-Adam threshold
        (2 + 2 beta1) / (1 - beta1) = 38 (beta1 = 0.9), next to the raw lr x sharpness.
  fine  growth-onset product with a measurement every 10 steps (Space Invaders and Breakout, lr 3e-2).

    python code/analyze_rlc_runs.py

Writes results/rlc_runs_summary.json and paper/figures/fig7_long_adam.png.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_deep_envs import col, finite, onset_index, pre_divergence

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RES = PROJECT / "results"
FIG = PROJECT / "paper" / "figures"
ADAM_THRESHOLD = (2 + 2 * 0.9) / (1 - 0.9)


def _load(name: str) -> list[dict]:
    path = RES / name
    if not path.exists():
        return []
    return [r for r in json.loads(path.read_text())["runs"] if "error" not in r]


def _rng(vals) -> list[float] | None:
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return [float(min(vals)), float(max(vals))] if vals else None


def _med(vals) -> float | None:
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else None


def common(rs: list[dict], product_key: str = "lr_times_sharpness") -> dict:
    div = [r for r in rs if r.get("diverged_at") is not None]
    q_final = [finite(col(r, "q_abs"))[-1] if len(finite(col(r, "q_abs"))) else np.nan for r in rs]
    onset_vals, onset_raw, onset_steps, last_vals = [], [], [], []
    for r in div:
        i = onset_index(r)
        if i is not None:
            onset_vals.append(float(col(r, product_key)[i]))
            onset_raw.append(float(col(r, "lr_times_sharpness")[i]))
            onset_steps.append(int(r["log"][i]["step"]))
        lv = finite(col(r, product_key))
        if len(lv):
            last_vals.append(float(lv[-1]))
    measurable = [r for r in rs if len(finite(col(r, "lam_max_S")))]
    per_run_med = [float(np.nanmedian(col(r, product_key))) for r in measurable]
    pre = [p for p in (pre_divergence(r, product_key) for r in div) if p is not None]
    pre_raw = [p for p in (pre_divergence(r) for r in div) if p is not None]
    # whole finite trace before divergence (for runs that die before the 1,000-step window has data)
    trace_prod, trace_growth = [], []
    for r in div:
        q, v = col(r, "q_abs"), col(r, product_key)
        ok = np.isfinite(q) & (q < 1e4) & np.isfinite(v)
        if ok.sum() >= 2:
            trace_prod.append(float(np.median(v[ok][:-1])))
            trace_growth.append(float(q[ok][-1] / max(q[ok][0], 1e-6)))
    return {
        "trace_product_excl_last_median": _med(trace_prod),
        "trace_product_excl_last_range": _rng(trace_prod),
        "trace_growth_median": _med(trace_growth),
        "trace_growth_range": _rng(trace_growth),
        "pre_div_product": [p["product"] for p in pre],
        "pre_div_product_median": _med([p["product"] for p in pre]),
        "pre_div_product_range": _rng([p["product"] for p in pre]),
        "pre_div_raw_lr_sharp_median": _med([p["product"] for p in pre_raw]),
        "pre_div_growth": [p["growth"] for p in pre],
        "pre_div_growth_median": _med([p["growth"] for p in pre]),
        "pre_div_growth_range": _rng([p["growth"] for p in pre]),
        "n": len(rs),
        "seeds": sorted(r["seed"] for r in rs),
        "diverged": len(div),
        "diverged_at": sorted(r["diverged_at"] for r in div),
        "growth_onset_step": sorted(onset_steps),
        "growth_onset_step_median": _med(onset_steps),
        "product_at_onset": onset_vals,
        "product_at_onset_median": _med(onset_vals),
        "product_at_onset_range": _rng(onset_vals),
        "raw_lr_sharp_at_onset_median": _med(onset_raw),
        "raw_lr_sharp_at_onset_range": _rng(onset_raw),
        "product_last_finite_median": _med(last_vals),
        "product_run_median": _med(per_run_med),
        "product_per_run_median_range": _rng(per_run_med),
        "q_final_median": _med(q_final),
        "q_final_range": _rng(q_final),
        "final_return_median": _med([r["final_return"] for r in rs]),
        "lam_pos_runs": int(sum(1 for r in measurable if np.nanmax(col(r, "lam_max_S")) > 0)),
        "n_measurable": len(measurable),
        "wall_seconds_median": _med([r.get("wall_seconds") for r in rs]),
    }


def long_stats(rs: list[dict]) -> dict:
    out = common(rs)
    # second half of the run, and how often the product sits above the quadratic threshold
    late, frac_above, q_max, theta_final = [], [], [], []
    for r in rs:
        steps = col(r, "step")
        ls = col(r, "lr_times_sharpness")
        half = steps >= 0.5 * r["steps"]
        if half.any():
            late.append(float(np.nanmedian(ls[half])))
        frac_above.append(float(np.mean(finite(ls) > 2.0)) if len(finite(ls)) else np.nan)
        q_max.append(float(np.nanmax(col(r, "q_abs"))))
        theta_final.append(float(finite(col(r, "theta_norm"))[-1]))
    out["lr_sharp_second_half_median"] = _med(late)
    out["lr_sharp_second_half_per_run_range"] = _rng(late)
    out["frac_measurements_above_2_median"] = _med(frac_above)
    out["frac_measurements_above_2_range"] = _rng(frac_above)
    out["q_max_range"] = _rng(q_max)
    out["theta_norm_final_range"] = _rng(theta_final)
    out["steps"] = rs[0]["steps"]
    return out


def adam_stats(rs: list[dict]) -> dict:
    out = common(rs, "lr_times_precond_sharpness")
    out["threshold"] = ADAM_THRESHOLD
    eff = [_med([e.get("median_effective_lr") for e in r["log"]]) for r in rs]
    out["median_effective_lr"] = _med(eff)
    out["raw_lr_sharp_run_median"] = _med([float(np.nanmedian(col(r, "lr_times_sharpness"))) for r in rs if len(r["log"])])
    return out


def main() -> None:
    summary: dict = {"long": [], "adam": [], "fine": []}
    groups = collections.defaultdict(list)
    for r in _load("long_runs.json"):
        groups[(r["env"], r["lr"])].append(r)
    for (env, lr), rs in sorted(groups.items()):
        s = {"env": env, "lr": lr, **long_stats(rs)}
        summary["long"].append(s)
        print(f"LONG {env:12s} lr {lr:g}: div {s['diverged']}/{s['n']} |Q| fin {s['q_final_median']:.1f} {s['q_final_range']} max {s['q_max_range']} "
              f"lr*sh run med {s['product_run_median']:.2f} {s['product_per_run_median_range']} 2nd half {s['lr_sharp_second_half_median']:.2f} "
              f"frac>2 {s['frac_measurements_above_2_median']:.2f} lam>0 {s['lam_pos_runs']}/{s['n_measurable']} ret {s['final_return_median']:.0f} div_at {s['diverged_at']} pre {s['pre_div_product_range']} growth {s['pre_div_growth_range']}")
    long_groups = groups

    groups = collections.defaultdict(list)
    for r in _load("adam_runs.json"):
        groups[(r["env"], r["lr"], r["tau"])].append(r)
    for (env, lr, tau), rs in sorted(groups.items()):
        s = {"env": env, "lr": lr, "tau": tau, **adam_stats(rs)}
        summary["adam"].append(s)
        print(f"ADAM {env:14s} lr {lr:g} tau {tau:g}: div {s['diverged']}/{s['n']} onset {s['growth_onset_step_median']} div_at {s['diverged_at'][:3]}.. "
              f"lr*P-sharp@onset {s['product_at_onset_median']} {s['product_at_onset_range']} raw {s['raw_lr_sharp_at_onset_median']} "
              f"run med {s['product_run_median']} {s['product_per_run_median_range']} |Q| {s['q_final_median']} ret {s['final_return_median']} lam>0 {s['lam_pos_runs']}/{s['n_measurable']} | pre-div {s['pre_div_product_median']} {s['pre_div_product_range']} raw {s['pre_div_raw_lr_sharp_median']} growth {s['pre_div_growth_median']} {s['pre_div_growth_range']}")
    adam_groups = groups

    groups = collections.defaultdict(list)
    for r in _load("fine_onset_runs.json"):
        groups[(r["env"], r["lr"])].append(r)
    for (env, lr), rs in sorted(groups.items()):
        s = {"env": env, "lr": lr, "measure_every": 10, **common(rs)}
        summary["fine"].append(s)
        print(f"FINE {env:14s} lr {lr:g}: div {s['diverged']}/{s['n']} at {s['diverged_at'][:5]} onset step {s['growth_onset_step_median']} "
              f"lr*sh@onset {s['product_at_onset_median']} {s['product_at_onset_range']} last {s['product_last_finite_median']} pre-div {s['pre_div_product_median']} {s['pre_div_product_range']} growth {s['pre_div_growth_median']} {s['pre_div_growth_range']} lam>0 {s['lam_pos_runs']}/{s['n_measurable']}")
    (RES / "rlc_runs_summary.json").write_text(json.dumps(summary, indent=1))

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    colors = {("acrobot", 1e-3): "tab:blue", ("acrobot", 3e-3): "navy", ("mountaincar", 1e-3): "tab:orange", ("mountaincar", 3e-3): "saddlebrown"}
    for key, rs in sorted(long_groups.items()):
        for i, r in enumerate(rs):
            st = col(r, "step")
            axes[0].plot(st, col(r, "q_abs"), color=colors.get(key, "k"), lw=0.6, alpha=0.6, label=f"{key[0]} lr {key[1]:g}" if i == 0 else None)
            axes[1].plot(st, col(r, "lr_times_sharpness"), color=colors.get(key, "k"), lw=0.4, alpha=0.4)
    axes[0].set_title("SGD, no target, γ=0.99, 100k steps: mean |Q|", fontsize=8)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=6)
    axes[1].set_title("same runs: lr × sharpness (dashed: 2)", fontsize=8)
    axes[1].axhline(2.0, ls="--", c="k", lw=1)
    axes[1].set_yscale("log")
    for ax in axes[:2]:
        ax.set_xlabel("environment steps")
    envs = ["cartpole", "breakout", "space_invaders"]
    lrs = [1e-4, 3e-4, 1e-3]
    ax = axes[2]
    for (env, lr, tau), rs in adam_groups.items():
        if tau < 1:
            continue
        x = envs.index(env) + (lrs.index(lr) - 1) * 0.25
        for r in rs:
            jit = 0.03 * np.random.default_rng(r["seed"]).normal()
            if r.get("diverged_at") is not None:
                p = pre_divergence(r, "lr_times_precond_sharpness")
                if p is None:
                    continue
                ax.scatter(x + jit, max(p["product"], 1e-4), c="tab:red", s=12)
            else:
                ax.scatter(x + jit, max(np.nanmedian(col(r, "lr_times_precond_sharpness")), 1e-4), c="tab:gray", s=12)
    ax.axhline(ADAM_THRESHOLD, ls="--", c="k", lw=1)
    ax.set_yscale("log")
    ax.set_xticks([i + d * 0.25 for i in range(3) for d in (-1, 0, 1)])
    ax.set_xticklabels([f"{e[:5]}\n{lr:g}" for e in envs for lr in lrs], fontsize=6)
    ax.set_title("Adam, no target: lr × preconditioned sharpness\nred = 1,000 steps before divergence, gray = run median; dashed = 38", fontsize=8)
    ax = axes[3]
    for env, c in zip(envs, ("tab:green", "tab:purple", "tab:brown")):
        xs, ys = [], []
        for (e, lr, tau), rs in adam_groups.items():
            if e != env or tau < 1:
                continue
            for r in rs:
                if r.get("diverged_at") is not None:
                    xs.append(lr * np.exp(0.05 * np.random.default_rng(r["seed"]).normal()))
                    ys.append(r["diverged_at"])
        ax.scatter(xs, ys, c=c, s=12, label=env)
    ref = np.array([1e-4, 1e-3])
    ax.plot(ref, 300 * 1e-3 / ref, "k:", lw=1, label="∝ 1/lr")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Adam lr")
    ax.set_ylabel("divergence step")
    ax.set_title("Adam, no target: divergence step vs lr", fontsize=8)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_long_adam.png", dpi=150)
    print("wrote", FIG / "fig7_long_adam.png")


if __name__ == "__main__":
    main()

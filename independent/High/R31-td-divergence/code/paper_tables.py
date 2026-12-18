"""Render the deep-RL tables of paper_rlc.md / paper.md from the summary files, so no number is typed by hand.

    python code/analyze_deep_envs.py && python code/analyze_rlc_runs.py && python code/paper_tables.py

Writes results/paper_tables.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
NAMES = {"cartpole": "CartPole", "acrobot": "Acrobot", "mountaincar": "MountainCar", "breakout": "Breakout", "space_invaders": "Space Invaders"}


def lr_tex(lr: float) -> str:
    m, e = f"{lr:.0e}".split("e")
    e = int(e)
    return f"\\(10^{{{e}}}\\)" if m == "1" else f"\\({m} \\times 10^{{{e}}}\\)"


def f(x, nd=2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    ax = abs(x)
    if ax >= 100:
        return f"{x:,.0f}"
    if ax >= 10:
        return f"{x:.0f}" if nd <= 1 else f"{x:.1f}"
    if ax >= 0.1 or ax == 0:
        return f"{x:.{nd}f}"
    return f"{x:.3f}"


def rng(r, nd=2) -> str:
    return "—" if not r else f"{f(r[0], nd)}–{f(r[1], nd)}"


def steps(s) -> str:
    return "—" if not s else (f"{s[0]:,}" if s[0] == s[-1] else f"{s[0]:,}–{s[-1]:,}")


def main() -> None:
    deep = json.loads((RES / "deep_envs_summary.json").read_text())
    rlc = json.loads((RES / "rlc_runs_summary.json").read_text())
    groups = {(g["env"], g["lr"], g["tau"], g["gamma"], g["damp_k"]): g for g in deep["groups"]}
    out = []

    out.append("## Table: SGD, 10,000 steps (Section 6)\n")
    out.append("| Environment, configuration | Diverged | Divergence step | Pre-divergence lr × sharp., median (range) | \\(|Q|\\) growth in that window, median | lr × sharp., run median | Final \\(|Q|\\) | Return |")
    out.append("|---|---:|---|---|---:|---:|---:|---:|")
    order = []
    for env in ("cartpole", "acrobot", "mountaincar", "breakout", "space_invaders"):
        lrs = sorted({k[1] for k in groups if k[0] == env and k[2] == 1.0 and k[3] == 0.99 and k[4] == 0})
        for lr in lrs:
            order.append((env, lr, 1.0, 0.99, 0, ""))
        ctrl_lr = 3e-2 if env in ("breakout", "space_invaders") else 3e-3
        order.append((env, ctrl_lr, 0.005, 0.99, 0, "target net"))
        order.append((env, ctrl_lr, 1.0, 0.9, 0, "\\(\\gamma = 0.9\\)"))
    for env, lr, tau, gamma, k, tag in order:
        g = groups.get((env, lr, tau, gamma, k))
        if g is None:
            continue
        name = f"{NAMES[env]}, {tag + ', ' if tag else ''}lr {lr_tex(lr)}"
        div = g["diverged"]
        pre = f"{f(g['pre_div_product_median'])} ({rng(g['pre_div_product_range'])})" if g["pre_div_product_median"] is not None else ("n.a. (see 10-step runs)" if div else "—")
        growth = f(g["pre_div_growth_median"], 1) if g["pre_div_growth_median"] is not None else "—"
        q = f(g["q_final_median_stable"], 1) if g["q_final_median_stable"] is not None else "—"
        ret = f(g["final_return_median_stable"], 1) if g["final_return_median_stable"] is not None else "—"
        out.append(f"| {name} | {div}/{g['n']} | {steps(g['onset_steps'])} | {pre} | {growth} | {f(g['lr_sharp_median_over_runs'])} | {q} | {ret} |")
    t = deep["totals"]
    out.append(f"\nTotals: {t['runs']} runs, {t['measurable']} with a finite measurement; tracked lambda_max(S) > 0 at some measurement in {t['lam_pos_some_measurement']}, at the first in {t['lam_pos_first_measurement']}. By env: {t['by_env_lam_pos']}.\n")

    out.append("## Table: 10-step measurement interval, SGD lr 3e-2, no target\n")
    out.append("| Environment | Diverged | Divergence step | Pre-divergence lr × sharp. | growth | Whole finite trace: lr × sharp. (excl. last), median (range) | \\(|Q|\\) growth first → last finite, median (range) | old growth-onset rule: lr × sharp. median (range), onset step | Steps from plateau (\\(|Q| \\le 2\\times\\) window median) to non-finite |")
    out.append("|---|---:|---|---|---:|---|---|---|---|")
    for g in rlc["fine"]:
        out.append(
            f"| {NAMES[g['env']]} | {g['diverged']}/{g['n']} | {steps(g['diverged_at'])} | {f(g['pre_div_product_median'])} ({rng(g['pre_div_product_range'])}), {len(g['pre_div_product'])} runs | {f(g['pre_div_growth_median'], 1)} "
            f"| {f(g['trace_product_excl_last_median'])} ({rng(g['trace_product_excl_last_range'])}) | {f(g['trace_growth_median'], 1)} ({rng(g['trace_growth_range'], 1)}) "
            f"| {f(g['product_at_onset_median'])} ({rng(g['product_at_onset_range'])}), step {f(g['growth_onset_step_median'], 1)} "
            f"| {f(g['blowup_steps_median'], 1) if g['blowup_steps'] else '—'} ({steps(g['blowup_steps']) if g['blowup_steps'] else ''}) |"
        )

    out.append("\n## Table: 100,000 steps, SGD, no target, gamma 0.99 (Acrobot, MountainCar)\n")
    out.append("| Environment, lr | Diverged | Divergence step | Pre-divergence lr × sharp. | growth | lr × sharp., per-run median range | second half, median | share of measurements > 2, median (range) | Final \\(|Q|\\), median (range) | Return |")
    out.append("|---|---:|---|---|---|---|---:|---|---|---:|")
    for g in rlc["long"]:
        pre = f"{f(g['pre_div_product_median'])} ({rng(g['pre_div_product_range'])})" if g["pre_div_product_median"] is not None else "—"
        gr = rng(g["pre_div_growth_range"]) if g["pre_div_growth_range"] else "—"
        out.append(
            f"| {NAMES[g['env']]}, {lr_tex(g['lr'])} | {g['diverged']}/{g['n']} | {', '.join(f'{s:,}' for s in g['diverged_at']) or '—'} | {pre} | {gr} | {rng(g['product_per_run_median_range'])} "
            f"| {f(g['lr_sharp_second_half_median'])} | {f(g['frac_measurements_above_2_median'])} ({rng(g['frac_measurements_above_2_range'])}) | {f(g['q_final_median'], 1)} ({rng(g['q_final_range'], 1)}) | {f(g['final_return_median'], 1)} |"
        )

    for key, title in (("adam", "Adam, 10,000 steps"), ("adam_long", "Adam, 100,000 steps, no target")):
        if not rlc.get(key):
            continue
        out.append(f"\n## Table: {title}\n")
        out.append("| Environment, configuration | Diverged | Pre-divergence lr × precond. sharp. (growth) | lr × precond. sharp., run median (per-run range) | at peak \\(|Q|\\) | Peak \\(|Q|\\), median (range) | Peak step | Runs with \\(|Q| > 1/(1-\\gamma)\\) | Final \\(|Q|\\) | \\(|Q|\\) final / midpoint | Median effective step: first measurement → at peak | Return |")
        out.append("|---|---:|---|---|---:|---|---:|---:|---:|---:|---|---:|")
        for g in rlc[key]:
            name = f"{NAMES[g['env']]}, {'target net, ' if g['tau'] < 1 else ''}lr {lr_tex(g['lr'])}"
            divs = f"{g['diverged']}/{g['n']}" + (f" ({', '.join(f'{s:,}' for s in g['diverged_at'])})" if g["diverged"] else "")
            pre = f"{f(g['pre_div_product_median'])} ({rng(g['pre_div_product_range'])}; growth {f(g['pre_div_growth_median'], 1)})" if g["pre_div_product_median"] is not None else "—"
            out.append(
                f"| {name} | {divs} | {pre} | {f(g['product_run_median'])} ({rng(g['product_per_run_median_range'])}) | {f(g['precond_product_at_peak_median'])} | {f(g['q_peak_median'], 1)} ({rng(g['q_peak_range'], 1)}) "
                f"| {f(g['q_peak_step_median'], 1)} | {g['runs_q_above_1_over_1_minus_gamma']}/{g['n']} | {f(g['q_final_median_stable'], 1)} | {f(g['q_growth_second_half_median'])} "
                f"| {g['effective_lr_first_measurement_median']:.1e} → {g['effective_lr_at_peak_median']:.1e} | {f(g['final_return_median_stable'], 1)} |"
            )

    out.append("\n## Table: SD-DQN (k = 2) against DQN, 10,000 steps, SGD\n")
    out.append("| Environment, lr | DQN no target | SD-DQN k = 2 | SD-DQN k = 1 | Target net | SD-DQN pre-div. lr × sharp. | SD-DQN final \\(|Q|\\), median (range) | DQN no-target final \\(|Q|\\) | Return SD-DQN k = 2 (target net) |")
    out.append("|---|---:|---:|---:|---:|---|---|---:|---|")
    for env in ("cartpole", "acrobot", "mountaincar", "breakout", "space_invaders"):
        for lr in sorted({k[1] for k in groups if k[0] == env and k[4] == 2}):
            base, sd2, sd1, tgt = (groups.get((env, lr, 1.0, 0.99, 0)), groups.get((env, lr, 1.0, 0.99, 2)), groups.get((env, lr, 1.0, 0.99, 1)), groups.get((env, lr, 0.005, 0.99, 0)))
            c = lambda g: "—" if g is None else f"{g['diverged']}/{g['n']}"  # noqa: E731
            pre = f"{f(sd2['pre_div_product_median'])} ({rng(sd2['pre_div_product_range'])})" if sd2["pre_div_product_median"] is not None else "—"
            bq = f(base["q_final_median_stable"], 1) if base["q_final_median_stable"] is not None else "—"
            out.append(
                f"| {NAMES[env]}, {lr_tex(lr)} | {c(base)} | {c(sd2)} | {c(sd1)} | {c(tgt)} | {pre} | {f(sd2['q_final_median_stable'], 1)} ({rng(sd2['q_final_range_stable'], 1)}) | {bq} "
                f"| {f(sd2['final_return_median'], 1)} ({f(tgt['final_return_median'], 1) if tgt else '—'}) |"
            )
    for key, title in (("gpu_cnn", "MinAtar CNN, 100,000 steps (GPU runs)"), ("gpu_classic_1m", "Acrobot / MountainCar, 1,000,000 steps (GPU-box runs)")):
        if not rlc.get(key):
            continue
        out.append(f"\n## Table: {title}\n")
        out.append("| Environment, configuration | Diverged | Divergence step | Pre-divergence product (lr × sharp.; Adam: lr × precond. sharp.), median (range) | \\(|Q|\\) growth over window | Product, run median | Final \\(|Q|\\) (non-diverged) | Return (non-diverged) |")
        out.append("|---|---:|---|---|---:|---:|---:|---:|")
        for g in rlc[key]:
            name = f"{NAMES[g['env']]}, {g['optimizer']}, {'target net, ' if g['tau'] < 1 else ''}lr {lr_tex(g['lr'])}"
            pre = f"{f(g['pre_div_product_median'])} ({rng(g['pre_div_product_range'])})" if g["pre_div_product_median"] is not None else "—"
            out.append(
                f"| {name} | {g['diverged']}/{g['n']} | {steps(g['diverged_at'])} | {pre} | {f(g['pre_div_growth_median'], 1)} | {f(g['product_run_median'])} "
                f"| {f(g['q_final_median_stable'], 1)} | {f(g['final_return_median_stable'], 1)} |"
            )
    (RES / "paper_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

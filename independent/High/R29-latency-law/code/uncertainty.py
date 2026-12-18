"""Bootstrap intervals for the online fits quoted in paper/paper_rlc.md. Reads results/, trains nothing.

    python code/uncertainty.py            # writes results/uncertainty.txt

Every interval is a 95% percentile interval from 5,000 resamples. The fits in the paper are fits on cell medians, so each
resample draws the runs of every cell with replacement, recomputes the cell medians and refits.
  - corridor DQN (results/dqn_cpu, results/gpu): the same seeds are used at every K (or tau), so seeds are resampled jointly.
  - neural GAE (results/gae_neural): runs are resampled within each (D, lambda, T) cell.
The MiniGrid intervals are computed the same way by code/confirm_minigrid.py and are in results/minigrid/confirmation.md.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
B = 5000


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


BIG = 1e9  # stands for "unbounded" (a resample in which a coefficient is not identified)


def ci(v):
    lo, hi = np.percentile(np.minimum(np.array(v, float), BIG), [2.5, 97.5], axis=0)
    return lo, hi


def num(x, fmt):
    return "unbounded" if x >= BIG / 10 else format(x, fmt)


def corridor(rows, label, out, rng):
    """rows: one (kind, enc, reset, L) group. Slope of the median arrival time on K (hard target) or 1/tau (Polyak)."""
    kind = rows[0]["kind"]
    x_of = (lambda k: k) if kind == "dqn" else (lambda k: 1.0 / k)
    knobs = sorted({float(r["knob"]) for r in rows}, key=x_of)
    seeds = sorted({int(r["seed"]) for r in rows})
    T = np.array([[next(float(r["T"]) for r in rows if float(r["knob"]) == k and int(r["seed"]) == s) for k in knobs] for s in seeds])
    x = np.array([x_of(k) for k in knobs])
    fit = lambda M: np.polyfit(x, np.median(M, axis=0), 1)
    b = fit(T)
    boots = [fit(T[rng.integers(0, len(seeds), len(seeds))]) for _ in range(B)]
    lo, hi = ci(boots)
    L = int(rows[0]["L"]) if "L" in rows[0] else 40
    out.append(f"{label}: slope {b[0]:.2f} [{lo[0]:.2f}, {hi[0]:.2f}] (law {L - 1}); hops per sync {L / b[0]:.3f} "
               f"[{L / hi[0]:.3f}, {L / lo[0]:.3f}]; intercept {b[1]:,.0f} [{lo[1]:,.0f}, {hi[1]:,.0f}]; {len(seeds)} seeds, "
               f"{len(knobs)} settings")


def gae(tag, out, rng):
    rows = load(RES / "gae_neural" / tag / "runs.csv")
    cell = lambda r: (int(r["D"]), float(r["lam"]), int(r["T"]))
    cells = sorted({cell(r) for r in rows})
    out.append(f"-- {tag}: critic {rows[0]['critic_epochs']} epochs, lr {rows[0]['critic_lr']}; {len(rows)} runs, {len(cells)} cells, "
               f"{len(rows) // len(cells)} seeds per cell")
    for key, hit in (("t_V", "V_hit"), ("t_front", "front_hit")):
        data = {c: np.array([float(r[key]) for r in rows if cell(r) == c]) for c in cells}
        hits = {c: sum(int(r[hit]) for r in rows if cell(r) == c) for c in cells}
        free = [c for c in cells if c[2] == 0 and hits[c] * 2 > len(data[c])]  # no segment cap, not censored (as in analyse_gae_neural.py)
        X = np.column_stack([[c[0] * (1 - c[1]) for c in free], np.ones(len(free))])

        def fit(sample):
            y = np.array([np.median(sample(data[c])) for c in free])
            return np.linalg.lstsq(X, y, rcond=None)[0]

        b = fit(lambda v: v)
        lo, hi = ci([fit(lambda v: rng.choice(v, len(v))) for _ in range(B)])
        out.append(f"{key}, no segment cap ({len(free)} cells) = {b[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] * D(1-lam) + "
                   f"{b[1]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}]")
        brief = [i for i, c in enumerate(free) if c[1] >= 0.8]
        Xb = X[brief]

        def fit_b(sample):
            y = np.array([np.median(sample(data[free[i]])) for i in brief])
            return np.linalg.lstsq(Xb, y, rcond=None)[0]

        b = fit_b(lambda v: v)
        lo, hi = ci([fit_b(lambda v: rng.choice(v, len(v))) for _ in range(B)])
        out.append(f"{key}, no segment cap, lambda >= 0.8 only ({len(brief)} cells) = {b[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] * D(1-lam) + "
                   f"{b[1]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}]")
        if key == "t_V":
            cap = max(float(r["iters"]) for r in rows)
            capped = {c: int((data[c] >= cap).sum()) for c in free if (data[c] >= cap).any()}
            out.append(f"   cells with runs at the iteration cap ({cap:g}): " + (", ".join(
                f"D = {c[0]}, lam = {c[1]}: {k} of {len(data[c])} runs" for c, k in capped.items()) or "none"))
    data = {c: np.array([float(r["t_V"]) for r in rows if cell(r) == c]) for c in cells}
    hits = {c: sum(int(r["V_hit"]) for r in rows if cell(r) == c) for c in cells}
    jc = [c for c in cells if hits[c] * 2 > len(data[c])]
    Ts = sorted({c[2] for c in cells if c[2] > 0})
    X = np.column_stack([[c[0] * (1 - c[1]) for c in jc]] + [[c[0] * (c[2] == T) for c in jc] for T in Ts] + [np.ones(len(jc))])

    def joint(sample):
        y = np.array([np.median(sample(data[c])) for c in jc])
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        return [w[0]] + [w[0] / w[1 + i] if w[1 + i] > 0 else BIG for i in range(len(Ts))]

    b = joint(lambda v: v)
    lo, hi = ci([joint(lambda v: rng.choice(v, len(v))) for _ in range(B)])
    out.append(f"joint fit over {len(jc)} cells: a = {b[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]; "
               + "; ".join(f"T_eff at T = {T}: {num(b[1 + i], '.1f')} [{num(lo[1 + i], '.1f')}, {num(hi[1 + i], '.1f')}]"
                           for i, T in enumerate(Ts)))
    lam1 = [c for c in cells if c[1] == 1.0 and c[2] == 0]
    out.append("lambda = 1, no segment cap, t_V by run: "
               + "; ".join(f"D = {c[0]}: median {np.median(data[c]):g}, range [{data[c].min():g}, {data[c].max():g}]" for c in lam1))


def main():
    rng = np.random.default_rng(0)
    out = [f"Bootstrap 95% intervals ({B:,} resamples, percentile method). Fits are on cell medians; see the docstring of "
           "code/uncertainty.py for what is resampled.", ""]
    out.append("== corridor DQN, CPU (results/dqn_cpu/runs.csv), Tables 3 and 4")
    rows = load(RES / "dqn_cpu" / "runs.csv")
    for L in sorted({int(r["L"]) for r in rows}):
        for kind in ("dqn", "polyak"):
            sel = [r for r in rows if int(r["L"]) == L and r["kind"] == kind]
            corridor(sel, f"L = {L}, {'hard target, slope on K' if kind == 'dqn' else 'Polyak target, slope on 1/tau'}", out, rng)
    out.append("")
    out.append("== corridor DQN, RTX 3080 (results/gpu/runs.csv), L = 40, 4 seeds")
    rows = load(RES / "gpu" / "runs.csv")
    for kind, enc, reset in sorted({(r["kind"], r["enc"], r["reset"]) for r in rows if r["kind"] in ("dqn", "polyak")}):
        sel = [r for r in rows if (r["kind"], r["enc"], r["reset"]) == (kind, enc, reset)]
        try:
            corridor(sel, f"{kind}, {enc}, {reset} reset", out, rng)
        except StopIteration:
            out.append(f"{kind}, {enc}, {reset} reset: seeds are not the same at every setting; skipped")
    out.append("")
    out.append("== neural actor-critic with GAE (results/gae_neural), Section 7.3")
    for tag in ("strong", "main"):
        gae(tag, out, rng)
    text = "\n".join(out) + "\n"
    (RES / "uncertainty.txt").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

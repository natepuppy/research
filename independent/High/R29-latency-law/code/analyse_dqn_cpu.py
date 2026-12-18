"""Per-cell medians, per-seed slopes and a figure for results/dqn_cpu/runs.csv (code/dqn_corridor_cpu.py).

Writes results/dqn_cpu/analysis.txt and figures/dqn_corridor.png. The 3080 rows (results/gpu/runs.csv,
one-hot, random reset) are drawn on the same axes for comparison.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "dqn_cpu"
FIG = ROOT / "figures"


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["knob"] = float(r["knob"])
        r["T"], r["L"], r["seed"], r["solved"] = int(r["T"]), int(r["L"]), int(r["seed"]), int(r["solved"])
    return rows


def x_of(kind, knob):
    return knob if kind == "dqn" else 1.0 / knob


def main():
    rows = load(RES / "runs.csv")
    gpu = [r for r in load(ROOT / "results" / "gpu" / "runs.csv") if r["enc"] == "onehot" and r["reset"] == "random"]
    lines = []
    for L in sorted({r["L"] for r in rows}):
        for kind in ("dqn", "polyak"):
            sel = [r for r in rows if r["L"] == L and r["kind"] == kind]
            knobs = sorted({r["knob"] for r in sel}, key=lambda k: x_of(kind, k))
            lines.append(f"== L = {L}, {kind}: {sum(r['solved'] for r in sel)}/{len(sel)} runs solved")
            for k in knobs:
                c = [r for r in sel if r["knob"] == k]
                T = np.array([r["T"] for r in c], float)
                law = (L - 1) * x_of(kind, k)
                early = sum(1 for t in T if t < 0.75 * law)
                lines.append(f"  knob {k:g}: median {np.median(T):.0f}, IQR [{np.percentile(T, 25):.0f}, {np.percentile(T, 75):.0f}], "
                             f"range [{T.min():.0f}, {T.max():.0f}], leading term {law:.0f}, runs below 0.75x leading term: {early}")
            slopes = []
            for sd in sorted({r["seed"] for r in sel}):
                c = sorted([r for r in sel if r["seed"] == sd], key=lambda r: x_of(kind, r["knob"]))
                if len(c) == len(knobs) and all(r["solved"] for r in c):
                    x = np.array([x_of(kind, r["knob"]) for r in c])
                    slopes.append(np.polyfit(x, [r["T"] for r in c], 1)[0])
            s = np.array(slopes)
            lines.append(f"  per-seed slopes ({len(s)} seeds): median {np.median(s):.2f}, range [{s.min():.2f}, {s.max():.2f}], "
                         f"law {L - 1}; hops per sync {L / np.median(s):.3f}")
    fits = list(csv.DictReader(open(RES / "fits.csv")))
    lines.append("== fits on cell medians (results/dqn_cpu/fits.csv)")
    for f in fits:
        lines.append(f"  L = {f['L']} {f['kind']}: slope {float(f['slope']):.2f} (law {int(f['L']) - 1}), intercept {float(f['intercept']):.0f}, "
                     f"R2 {float(f['r2']):.4f}, eta {float(f['eta']):.3f}, solved {f['n_solved']}/{f['n_runs']}")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, kind, xl in ((axes[0], "dqn", "K (updates per sync)"), (axes[1], "polyak", "1/τ")):
        for L, col in ((40, "C0"), (80, "C1")):
            sel = [r for r in rows if r["L"] == L and r["kind"] == kind]
            ax.scatter([x_of(kind, r["knob"]) for r in sel], [r["T"] for r in sel], s=10, color=col, alpha=0.5,
                       label=f"CPU, L={L}, 8 seeds")
            xs = np.array(sorted({x_of(kind, r["knob"]) for r in sel}))
            ax.plot(xs, (L - 1) * xs, color=col, lw=1, ls="--", label=f"(L−1)·x, L={L}")
        g = [r for r in gpu if r["kind"] == kind]
        ax.scatter([x_of(kind, r["knob"]) for r in g], [r["T"] for r in g], marker="x", color="k", s=18,
                   label="3080, L=40, 4 seeds")
        ax.set_xlabel(xl)
        ax.set_ylabel("updates until the front reaches the start")
        ax.set_title("hard target" if kind == "dqn" else "Polyak target")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "dqn_corridor.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Fits for code/minigrid_dqn.py. Usage: python code/analyse_minigrid.py <tag> [<tag> ...]

For each tag writes results/minigrid/<tag>/summary.csv and appends to results/minigrid/analysis.txt.
Post-discovery times are t - t_disc. Each is regressed, on cell medians, on the law (ceil(D/n) - 1)*K.
A run whose measurement never arrived is counted at its cap; a cell whose median is capped is
reported and left out of the fit.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "minigrid"
FIG = ROOT / "figures"


def ols(x, y):
    X = np.column_stack([x, np.ones(len(x))])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ b
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return b, r2


def analyse(tag):
    rows = list(csv.DictReader(open(RES / tag / "runs.csv")))
    for r in rows:
        for k in r:
            if k not in ("lr", "reward", "obs"):
                r[k] = int(float(r[k]))
    D, size = rows[0]["D"], rows[0]["size"]
    cells = sorted({(r["K"], r["n"]) for r in rows})
    S = []
    M = ("path", "start", "front", "greedy")
    for K, n in cells:
        sel = [r for r in rows if (r["K"], r["n"]) == (K, n)]
        rec = dict(K=K, n=n, law=sel[0]["law"], seeds=len(sel), t_disc=float(np.median([r["t_disc"] for r in sel])))
        for m in M:
            v = np.array([r["t_" + m] - max(r["t_disc"], 0) for r in sel], float)
            rec[m + "_post"] = float(np.median(v))
            rec[m + "_min"], rec[m + "_max"] = float(v.min()), float(v.max())
            rec[m + "_hit"] = sum(r[m + "_hit"] for r in sel)
        S.append(rec)
    with open(RES / tag / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(S[0].keys()))
        w.writeheader()
        w.writerows(S)
    out = [f"== {tag}: MiniGrid-Empty-{size}x{size}, D = {D}, reward {rows[0].get('reward', 'minigrid')}, "
           f"{len(rows)} runs, {len(cells)} cells. "
           "Medians of updates after the first reward (hits of seeds)."]
    out.append("K     n   law      disc   path-front     start          all-front      greedy")
    for s in S:
        out.append(f"{s['K']:<5d} {s['n']:<3d} {s['law']:<8d} {s['t_disc']:<6.0f} "
                   + " ".join(f"{s[m + '_post']:<8.0f}({s[m + '_hit']}/{s['seeds']})" for m in M))
    fits = {}
    for key, hit in (("path_post", "path_hit"), ("start_post", "start_hit"), ("front_post", "front_hit"),
                     ("greedy_post", "greedy_hit")):
        c = [s for s in S if s[hit] * 2 > s["seeds"]]
        if len(c) >= 3:
            b, r2 = ols(np.array([s["law"] for s in c], float), np.array([s[key] for s in c]))
            big = [s for s in c if s["law"] >= 4 * abs(b[1]) and s["law"] > 0]
            ratio = [s[key] / s["law"] for s in big]
            fits[key] = (b, r2)
            out.append(f"{key}: slope on law {b[0]:.3f}, intercept {b[1]:.0f}, R2 {r2:.3f} over {len(c)} cells; "
                       f"median ratio to law where law >= 4x|intercept| ({len(big)} cells): "
                       f"{np.median(ratio) if ratio else float('nan'):.2f}")
    c = [s for s in S if s["path_hit"] * 2 > s["seeds"]]
    if len(c) >= 4:
        X = np.column_stack([[s["law"] for s in c], [s["K"] for s in c], np.ones(len(c))])
        y = np.array([s["path_post"] for s in c])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out.append(f"post hoc, path front = a*law + b*K + c: a = {b[0]:.3f}, b = {b[1]:.2f} extra syncs, c = {b[2]:.0f}, R2 = {r2:.3f}")
    early = sum(1 for r in rows if r["greedy_hit"] and r["path_hit"] and r["t_greedy"] < r["t_path"])
    both = sum(1 for r in rows if r["greedy_hit"] and r["path_hit"])
    out.append(f"greedy success before the path front reached the start in {early}/{both} runs where both arrived")
    big = [s for s in S if s["law"] >= 20000 and s["path_hit"] * 2 > s["seeds"]]
    if big:
        out.append("cells with law >= 20000, ratio of median post-discovery time to law: "
                   + "; ".join(f"K={s['K']} n={s['n']}: path {s['path_post'] / s['law']:.2f}, start {s['start_post'] / s['law']:.2f}, "
                               f"greedy {s['greedy_post'] / s['law']:.2f}" for s in big))
    early_d = [r for r in rows if r["t_disc"] == 0]
    late_d = [r for r in rows if r["t_disc"] != 0]
    out.append(f"path front reached the start in {sum(r['path_hit'] for r in early_d)}/{len(early_d)} runs whose first reward "
               f"came during warm-up and {sum(r['path_hit'] for r in late_d)}/{len(late_d)} of the others")
    miss = [r for r in rows if not r["path_hit"]]
    if miss:
        rate = [r["final_path_front"] / r["n"] / ((r["updates"] - max(r["t_disc"], 0)) / r["K"]) for r in miss]
        moved = [x for x in rate if x > 0]
        out.append(f"path front never reached the start in {len(miss)}/{len(rows)} runs; final path front (states) "
                   + "; ".join(f"K={K} n={n}: " + ",".join(str(r["final_path_front"]) for r in miss if (r["K"], r["n"]) == (K, n))
                               for K, n in cells if any((r["K"], r["n"]) == (K, n) for r in miss))
                   + f". Hops per sync in those runs: median {np.median(rate):.3f}, max {max(rate):.3f}; "
                   f"front moved at all in {len(moved)}/{len(miss)}")
    fr = list(csv.DictReader(open(RES / tag / "fronts.csv")))
    if fr and "q1_qstart_goalcount" in fr[0]:
        same, tot, last = 0, 0, []
        for r in fr:
            d = [tuple(map(float, x.split("/"))) for x in r["q1_qstart_goalcount"].split()]
            same += sum(abs(a - b) < 0.005 for a, b, _ in d)
            tot += len(d)
            last.append(d[-1])
        out.append(f"evaluations where max Q over distance-1 states is within 0.005 of Q(start): {same}/{tot}; "
                   f"final max Q at distance 1: median {np.median([x[0] for x in last]):.3f} (threshold 0.5); "
                   f"final goal transitions in replay: median {np.median([x[2] for x in last]):.0f}")
    out.append("")
    return S, fits, D, size, out


def figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(results), figsize=(4.6 * len(results), 3.8))
    for ax, (tag, (S, fits, D, size)) in zip(np.atleast_1d(axes), results.items()):
        for n, mk in ((1, "o"), (3, "s"), (10, "^")):
            c = [s for s in S if s["n"] == n and s["path_hit"] * 2 > s["seeds"]]
            ax.scatter([s["law"] for s in c], [s["path_post"] for s in c], marker=mk, color="C0", label=f"path front, n={n}")
            c = [s for s in S if s["n"] == n and s["path_hit"] * 2 <= s["seeds"]]
            if c:
                ax.scatter([s["law"] for s in c], [s["path_post"] for s in c], marker=mk, color="0.6",
                           label=f"path front not reached (cap), n={n}")
            c = [s for s in S if s["n"] == n and s["greedy_hit"] * 2 > s["seeds"]]
            ax.scatter([s["law"] for s in c], [s["greedy_post"] for s in c], marker=mk, facecolors="none",
                       edgecolors="C3", label=f"greedy, n={n}")
        m = max(s["law"] for s in S)
        ax.plot([0, m], [0, m], "k--", lw=1, label="law (slope 1)")
        if "path_post" in fits:
            b, r2 = fits["path_post"]
            ax.plot([0, m], [b[1], b[1] + b[0] * m], "C0-", lw=1,
                    label=f"path-front fit: {b[0]:.2f}·law + {b[1]:,.0f} (R² {r2:.2f})")
        ax.set_xlabel("(⌈D/n⌉ − 1) K")
        ax.set_ylabel("updates after first reward (median)")
        ax.set_title(f"MiniGrid-Empty-{size}x{size}, D = {D} ({tag})")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "minigrid_law.png", dpi=150)
    plt.close(fig)


def main():
    tags = sys.argv[1:] or ["cpu8"]
    lines, results = [], {}
    for t in tags:
        S, fits, D, size, out = analyse(t)
        results[t] = (S, fits, D, size)
        lines += out
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure({t: v for t, v in results.items() if not (t.startswith("diag") or t.endswith(("_mgreward", "_warm")))})


if __name__ == "__main__":
    main()

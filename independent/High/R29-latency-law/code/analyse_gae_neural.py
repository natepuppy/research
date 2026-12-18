"""Fits and figures for the neural GAE grid (code/gae_neural.py). Applies results/gae_neural/PREDICTIONS.md.

Writes results/gae_neural/<tag>/summary.csv, results/gae_neural/analysis.txt, figures/gae_neural_*.png.
A cell median that sits at the iteration cap is censored and is left out of every fit.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "gae_neural"
FIG = ROOT / "figures"
R19_A, R19_C = 1.25, 1.9


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def ols(X, y):
    X1 = np.column_stack([X, np.ones(len(y))])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    pred = X1 @ b
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return b, r2


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summarise(tag):
    rows = load(RES / tag / "runs.csv")
    cap = max(int(r["iters"]) for r in rows)
    cap = max(cap, max(int(r["t_V"]) for r in rows))
    cells = sorted({(int(r["D"]), float(r["lam"]), int(r["T"])) for r in rows})
    out = []
    for D, lam, T in cells:
        sel = [r for r in rows if (int(r["D"]), float(r["lam"]), int(r["T"])) == (D, lam, T)]
        rec = dict(D=D, lam=lam, T=T, n=len(sel))
        for k in ("t_V", "t_front", "t_pi", "t_choice"):
            if k not in sel[0]:
                continue
            v = np.array([int(r[k]) for r in sel], float)
            hit = np.array([int(r[k.replace("t_", "") + "_hit"]) for r in sel])
            rec[k] = float(np.median(v))
            rec[k + "_q25"] = float(np.percentile(v, 25))
            rec[k + "_q75"] = float(np.percentile(v, 75))
            rec[k + "_hit"] = int(hit.sum())
            rec[k + "_cens"] = int(hit.sum() * 2 <= len(sel))
        rec["x"] = D * (1 - lam)
        out.append(rec)
    with open(RES / tag / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return out, cap, rows


def analyse(tag, lines):
    S, cap, rows = summarise(tag)
    cfg = rows[0]
    lines.append(f"== {tag}: critic {cfg['critic_epochs']} epochs x 4 minibatches, lr {cfg['critic_lr']}; "
                 f"{len(rows)} runs, {len(S)} cells, cap {cap} iterations")
    res = {}
    for key in ("t_V", "t_front"):
        c0 = [s for s in S if s["T"] == 0 and not s[key + "_cens"]]
        b, r2 = ols(np.array([[s["x"]] for s in c0]), np.array([s[key] for s in c0]))
        cb = [s for s in S if s["T"] == 0 and 0.8 <= s["lam"] and not s[key + "_cens"]]
        bb, r2b = ols(np.array([[s["x"]] for s in cb]), np.array([s[key] for s in cb]))
        cens = [(s["D"], s["lam"]) for s in S if s["T"] == 0 and s[key + "_cens"]]
        lines.append(f"G1 {key} (T = cap, {len(c0)} uncensored cells, censored {cens}): "
                     f"{key} = {b[0]:.3f} * D(1-lam) + {b[1]:.2f}, R2 = {r2:.3f}. "
                     f"Brief grid lam >= 0.8 only ({len(cb)} cells): slope {bb[0]:.3f}, intercept {bb[1]:.2f}, R2 = {r2b:.3f}.")
        res[key] = dict(a=b[0], c=b[1], r2=r2, a_b=bb[0], c_b=bb[1], r2_b=r2b, n=len(c0))
    g1 = res["t_V"]["r2"] >= 0.9 and res["t_V"]["a"] >= 1.0
    lines.append(f"G1 verdict (R2 >= 0.9 and slope >= 1 on t_V): {'PASS' if g1 else 'FAIL'}")
    c2 = [s for s in S if s["T"] == 0 and s["lam"] == 1.0]
    b2, _ = ols(np.log([[s["D"]] for s in c2]), np.log([s["t_V"] for s in c2]))
    lines.append(f"G2 lam = 1, T = cap: t_V by D = {[(s['D'], s['t_V']) for s in c2]}, "
                 f"log-log slope {b2[0]:.2f} -> {'PASS' if b2[0] < 0.3 else 'FAIL'} (< 0.3)")
    c3 = [s for s in S if s["T"] == 16 and s["lam"] == 1.0]
    b3, _ = ols(np.log([[s["D"]] for s in c3]), np.log([s["t_V"] for s in c3]))
    jc = [s for s in S if not s["t_V_cens"]]
    Ts = sorted({s["T"] for s in S if s["T"] > 0})
    X = np.array([[s["x"]] + [s["D"] * (s["T"] == T) for T in Ts] for s in jc], float)
    bj, r2j = ols(X, np.array([s["t_V"] for s in jc]))
    teff = {T: bj[0] / bj[1 + i] for i, T in enumerate(Ts)}
    g3 = 0.7 <= b3[0] <= 1.3 and teff[Ts[-1]] > teff[Ts[0]]
    lines.append(f"G3 lam = 1, T = 16: t_V by D = {[(s['D'], s['t_V']) for s in c3]}, log-log slope {b3[0]:.2f}. "
                 f"Joint fit over {len(jc)} cells: t_V = {bj[0]:.3f}*D(1-lam) + "
                 + " + ".join(f"{bj[1 + i]:.4f}*D[T={T}]" for i, T in enumerate(Ts))
                 + f" + {bj[-1]:.2f}, R2 = {r2j:.3f}; T_eff = "
                 + ", ".join(f"{teff[T]:.1f} (T={T})" for T in Ts) + f" -> {'PASS' if g3 else 'FAIL'}")
    rhos = {}
    for pk in ("t_pi", "t_choice"):
        if pk not in S[0]:
            continue
        c4 = [s for s in S if not s["t_V_cens"] and not s[pk + "_cens"]]
        rho = spearman(np.array([s[pk] for s in c4]), np.array([s["t_V"] for s in c4]))
        rhos[pk] = rho
        lag = np.array([s[pk] - s["t_V"] for s in c4])
        hi = [s for s in c4 if s["lam"] >= 0.95]
        lag_hi = np.array([s[pk] - s["t_V"] for s in hi])
        lo = [s for s in c4 if s["lam"] <= 0.8]
        lag_lo = np.array([s[pk] - s["t_V"] for s in lo])
        floor = [s for s in S if s["T"] == 0 and s["lam"] == 1.0]
        cens = [(s["D"], s["lam"], s["T"]) for s in S if s[pk + "_cens"]]
        lines.append(f"G4 Spearman({pk}, t_V) over {len(c4)} cells = {rho:+.2f} -> {'PASS' if rho >= 0.8 else 'FAIL'} (>= 0.8). "
                     f"{pk} - t_V: median {np.median(lag):.1f}, range [{lag.min():.0f}, {lag.max():.0f}]; "
                     f"median at lam <= 0.8: {np.median(lag_lo):.1f}; at lam >= 0.95: {np.median(lag_hi):.1f}. "
                     f"lam = 1, T = cap: {pk} by D = {[(s['D'], s[pk]) for s in floor]}. Censored cells: {cens}")
        sub = [s for s in c4 if s["T"] == 0]
        b, r2 = ols(np.array([[s["x"]] for s in sub]), np.array([s[pk] for s in sub]))
        lines.append(f"   {pk} (T = cap, {len(sub)} cells) = {b[0]:.3f} * D(1-lam) + {b[1]:.2f}, R2 = {r2:.3f}")
    n_hit = sum(int(r["V_hit"]) for r in rows)
    lines.append(f"Value arrived in {n_hit}/{len(rows)} runs; success policy in {sum(int(r['pi_hit']) for r in rows)}/{len(rows)}"
                 + (f"; decision in {sum(int(r['choice_hit']) for r in rows)}/{len(rows)}." if "choice_hit" in rows[0] else "."))
    rho = rhos.get("t_choice", rhos["t_pi"])
    fr = load(RES / tag / "fronts.csv")
    sp = []
    for D in (64, 128):
        for lam in (0.5, 0.8, 0.9):
            v = []
            for r in fr:
                if int(r["D"]) == D and float(r["lam"]) == lam and int(r["T"]) == 0:
                    f = np.array([int(x) for x in r["fronts"].split()], float)
                    m = (f >= 0.1 * (D - 1)) & (f <= 0.9 * (D - 1))
                    if m.sum() >= 3:
                        it = np.arange(1, len(f) + 1)[m]
                        v.append(np.polyfit(it, f[m], 1)[0])
            if v:
                sp.append((D, lam, float(np.median(v)), float(np.median(v)) * (1 - lam)))
    lines.append("Front speed, T = cap (states per iteration, median of per-run slopes between 10% and 90% of the corridor; "
                 "law 1/(a(1-lam)), so speed*(1-lam) = 1/a): "
                 + "; ".join(f"D={D} lam={l}: {s:.2f}, x(1-lam) = {k:.2f}" for D, l, s, k in sp))
    lines.append("")
    lines.append("")
    return S, res, dict(a=bj[0], teff=teff, c=bj[-1], r2=r2j, rho=rho, g2=b2[0], g3=b3[0])


def figures(all_S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(all_S), figsize=(5 * len(all_S), 4), sharey=True)
    for ax, (tag, (S, res, _)) in zip(np.atleast_1d(axes), all_S.items()):
        for T, mk in ((0, "o"), (64, "s"), (16, "^")):
            for D, col in ((32, "C0"), (64, "C1"), (128, "C2")):
                c = [s for s in S if s["T"] == T and s["D"] == D and not s["t_V_cens"]]
                ax.scatter([s["x"] for s in c], [s["t_V"] for s in c], marker=mk, color=col, s=22,
                           label=f"D={D}, T={'cap' if T == 0 else T}")
        xs = np.linspace(0, max(s["x"] for s in S if not s["t_V_cens"]), 50)
        r = res["t_V"]
        ax.plot(xs, r["a"] * xs + r["c"], "k-", lw=1, label=f"fit, T=cap: {r['a']:.2f}x + {r['c']:.1f}")
        ax.plot(xs, R19_A * xs + R19_C, "k--", lw=1, label="exact critic (R19): 1.25x + 1.9")
        ax.set_xlabel("D (1 - λ)")
        ax.set_title(tag)
    np.atleast_1d(axes)[0].set_ylabel("iterations until V(s0) arrives (median, 8 seeds)")
    np.atleast_1d(axes)[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "gae_neural_tV.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(all_S), figsize=(5 * len(all_S), 3.6), sharey=True)
    for ax, tag in zip(np.atleast_1d(axes), all_S):
        fr = load(RES / tag / "fronts.csv")
        for lam, col in ((0.5, "tab:purple"), (0.8, "tab:blue"), (0.9, "tab:orange"), (0.95, "tab:green"),
                         (0.99, "tab:red"), (1.0, "k")):
            sel = [r for r in fr if int(r["D"]) == 128 and float(r["lam"]) == lam and int(r["T"]) == 0]
            for j, r in enumerate(sel):
                f = [int(v) for v in r["fronts"].split()]
                ax.plot(range(1, len(f) + 1), f, color=col, lw=0.7, alpha=0.6, label=f"λ={lam}" if j == 0 else None)
        ax.set_xlim(0, 120)
        ax.set_xlabel("iteration")
        ax.set_title(f"{tag}: D = 128, T = cap")
    np.atleast_1d(axes)[0].set_ylabel("value front (positions from goal)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "gae_neural_fronts.png", dpi=150)
    plt.close(fig)


def main():
    lines = []
    all_S = {}
    for tag in ("main", "strong"):
        if (RES / tag / "runs.csv").exists():
            all_S[tag] = analyse(tag, lines)
    if (RES / "main_v1" / "runs.csv").exists():
        S1, _, _ = summarise("main_v1")
        l0 = [(s["D"], s["t_V"], s["t_V_hit"]) for s in S1 if s["lam"] == 0.0 and s["T"] == 0]
        lines.append(f"main_v1 (first grid, with lam = 0; t_choice not recorded): lam = 0, T = cap, (D, median t_V, runs arrived of 8) = {l0}")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figures(all_S)


if __name__ == "__main__":
    main()

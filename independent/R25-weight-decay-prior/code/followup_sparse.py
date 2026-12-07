"""R25 follow-up: does the AdamW noise prior return, by the predicted amount, as features become sparse?

Same fork as the pilot (D = 3, mu_R = 1.1). Each (state, action) pair gets a random binary code with k active units out
of n = 32, scaled by 1/sqrt(k); Q = Phi w (linear, fully representable: 8 used pairs << 32 features).
k = 1 is tabular; larger k shares parameters across pairs, so each parameter's sampling rate rises and its gradient
noise mixes deterministic and noisy pairs.

Prediction (no Adam dynamics): the mean-field AdamW equilibrium per parameter j,
     E[g_j] / sqrt(E[g_j^2]) = -wd * w_j,
     E[g_j] = mean_x phi_j(x)(q(x) - y(x)),  E[g_j^2] = mean_x phi_j^2 (q - y)^2 / B + (1 - 1/B) E[g_j]^2,
solved by damped deterministic iteration inside an outer loop of target refreshes. Reference: the same with wd = 0
(the unregularised fixed point). Outcome: bias of Q(s0, Risky) = reference - learned.

  python followup_sparse.py --probe        design probe (not counted)
  python followup_sparse.py                 pre-registered run -> results/sparse.csv, results/sparse_verdict.txt
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, save_csv  # noqa: E402
from r25_weight_decay import make_dataset, layout, GAMMA, BATCH, K_TARGET, ADAM_LR, B1, B2, EPS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
NF = 32
D, MU_R = 3, 1.1


def codes(k, rng, nS):
    """binary k-sparse code per (state, action) pair, scaled 1/sqrt(k). Distinct codes guaranteed for k = 1."""
    nP = nS * 2
    Phi = np.zeros((nP, NF))
    if k == 1:
        idx = rng.permutation(NF)[:nP]
        Phi[np.arange(nP), idx] = 1.0
    else:
        for i in range(nP):
            Phi[i, rng.choice(NF, k, replace=False)] = 1.0 / np.sqrt(k)
    return Phi


def pair_index(s, a):
    return s * 2 + a


def targets(data, w_t, Phi):
    s, a, r, s2, d = data
    q = Phi @ w_t
    v = np.where(s2 == 0, np.maximum(q[0], q[1]), q[pair_index(s2, 0)])
    return r + GAMMA * (1 - d) * v


def mean_field(data, Phi, wd, outer=60, inner=3000, step=3e-3):
    """deterministic AdamW (or plain Adam, wd = 0) equilibrium from per-pair sufficient statistics of the targets:
    frequency f_p, mean ybar_p, variance v_p (E[(q - y)^2 | p] = (q - ybar)^2 + v_p)."""
    s, a, *_ = data
    pid = pair_index(s, a); N = len(s)
    used = np.unique(pid); Xp = Phi[used]
    f = np.array([(pid == u).mean() for u in used])
    w = np.zeros(NF); w_t = w.copy()
    for _ in range(outer):
        y = targets(data, w_t, Phi)
        yb = np.array([y[pid == u].mean() for u in used]); yv = np.array([y[pid == u].var() for u in used])
        for _ in range(inner):
            b = Xp @ w - yb                                        # mean error per pair
            Eg = (f * b) @ Xp
            Eg2 = (f * (b ** 2 + yv)) @ (Xp ** 2) / BATCH + (1 - 1 / BATCH) * Eg ** 2
            w = w - step * (Eg / (np.sqrt(Eg2) + 1e-12) + wd * w)
        w_t = w.copy()
    return Phi @ w


def adamw_learn(data, Phi, wd, T, rng):
    s, a, r, s2, d = data
    N = len(s); X = Phi[pair_index(s, a)]
    w = np.zeros(NF); m = np.zeros(NF); v = np.zeros(NF); acc = np.zeros(NF); n = 0
    for t in range(1, T + 1):
        if t % K_TARGET == 1:
            w_t = w.copy()
        idx = rng.integers(0, N, BATCH)
        y = targets((s[idx], a[idx], r[idx], s2[idx], d[idx]), w_t, Phi)
        err = X[idx] @ w - y
        g = (X[idx] * err[:, None]).mean(0)
        m = B1 * m + (1 - B1) * g; v = B2 * v + (1 - B2) * g * g
        w = w - ADAM_LR * (m / (1 - B1 ** t)) / (np.sqrt(v / (1 - B2 ** t)) + EPS) - ADAM_LR * wd * w
        if t > 0.75 * T:
            acc += w; n += 1
    return Phi @ (acc / n)


def cell(k, sigma, rho, wd, seed, T):
    rng = np.random.default_rng(10_000 + 97 * seed + 13 * k + int(10 * sigma) + int(100 * rho))
    nS = layout(D)
    data = make_dataset(D, rho, MU_R, sigma, rng)
    Phi = codes(k, rng, nS)
    ref = mean_field(data, Phi, 0.0)
    pred = mean_field(data, Phi, wd)
    learned = adamw_learn(data, Phi, wd, T, rng)
    return dict(k=k, sigma=sigma, rho=rho, wd=wd, seed=seed, ref_risky=ref[1], pred_risky=pred[1], learned_risky=learned[1],
                bias_pred=ref[1] - pred[1], bias_meas=ref[1] - learned[1], ref_safe=ref[0], pred_safe=pred[0], learned_safe=learned[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probe", action="store_true"); ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.probe:
        for k, sg in [(1, 1.0), (4, 1.0), (16, 1.0), (16, 0.0)]:
            t0 = time.time(); r = cell(k, sg, 0.1, 0.3, 99, 30000)
            print(f"k={k} sigma={sg}: bias pred {r['bias_pred']:+.4f} meas {r['bias_meas']:+.4f}  (ref {r['ref_risky']:.3f}) [{time.time() - t0:.0f}s]", flush=True)
        return
    grid = list(itertools.product([1, 2, 4, 8, 16], [0.0, 1.0], [0.5, 0.1], [0.1, 0.3], range(6)))
    if args.part >= 0:
        rows = [cell(*g, T=60000) for i, g in enumerate(grid) if i % 8 == args.part]
        save_csv(RESULTS / f"sparse_part{args.part}.csv", rows); return
    if args.summarize:
        from lib.io_utils import load_csv
        rows = []
        for p in sorted(RESULTS.glob("sparse_part*.csv")):
            rows += load_csv(p)
        save_csv(RESULTS / "sparse.csv", rows)
        bm = np.array([r["bias_meas"] for r in rows]); bp = np.array([r["bias_pred"] for r in rows])
        rr = float(np.corrcoef(bm, bp)[0, 1]); slope = float(np.polyfit(bp, bm, 1)[0])
        k9 = rr >= 0.9 and 0.7 <= slope <= 1.3
        # noise-induced bias by k: mean over seeds of bias(sigma=1) - bias(sigma=0), per (rho, wd)
        lines = []; rhos = []
        for rho, wd in itertools.product([0.5, 0.1], [0.1, 0.3]):
            nb = []; nbp = []
            for k in [1, 2, 4, 8, 16]:
                f = lambda sg, key: np.mean([r[key] for r in rows if r["k"] == k and r["rho"] == rho and r["wd"] == wd and r["sigma"] == sg])
                nb.append(f(1.0, "bias_meas") - f(0.0, "bias_meas")); nbp.append(f(1.0, "bias_pred") - f(0.0, "bias_pred"))
            rs = spearmanr([1, 2, 4, 8, 16], nb).statistic; rhos.append(rs)
            lines.append(f"  rho={rho} wd={wd}: noise-induced bias by k=1,2,4,8,16 measured " + ", ".join(f"{x:+.3f}" for x in nb)
                         + " | predicted " + ", ".join(f"{x:+.3f}" for x in nbp) + f"  Spearman(k, measured) {rs:+.2f}")
        k10 = float(np.median(rhos)) <= -0.8
        txt = (f"K9 mean-field AdamW law on k-sparse features: Pearson(measured, predicted bias of Q(s0,R)) = {rr:.3f} (>=0.9), slope {slope:.2f} (0.7-1.3), "
               f"{len(rows)} runs -> {k9}. K10 noise-induced bias falls with code density: median Spearman(k, bias) = {np.median(rhos):+.2f} (<=-0.8) -> {k10}")
        line = kill_test(True if (k9 and k10) else (None if (k9 or k10) else False), txt)
        (RESULTS / "sparse_verdict.txt").write_text(line + "\n" + "\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()

"""R25: Weight decay is a value prior, and which prior depends on the optimiser.

Coupled L2 (SGD or Adam with lambda*||w||^2/2 in the loss) shrinks a parameter in proportion to how
RARELY it is sampled:            q = p*ybar / (p + lambda).
Decoupled AdamW shrinks it in proportion to how NOISY its targets are:  solve
           E[g] / sqrt(E[g^2]) = wd * q,   E[g] = -p b,  E[g^2] = (p(s^2+b^2) - p^2 b^2)/B + p^2 b^2,
with b = ybar - q the bias, s the std of the target, p the per-sample probability of the parameter's
(state, action) and B the batch size. With s = 0 there is no bias (below a cap |q| < c/wd).

Testbed: a fork. s0 has two actions, Safe and Risky; each enters its own corridor of D states that ends in a
reward (Safe: mu_S deterministic; Risky: mu_R + sigma * N(0,1)). Fixed dataset, uniform replay, batch B,
hard target table every K updates, tabular (one-hot linear) Q. Vectorised over all runs.

  --smoke        tiny grid
  (default)      tabular pilot grid, writes results/runs.csv, summary.csv
  --mlp          shared-parameter MLP check (K4)
  --summarize    kill test from saved CSVs
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GAMMA = 0.99
MU_S = 1.0
N_DATA = 4000
BATCH = 32
K_TARGET = 1000
SGD_LR = 0.5
ADAM_LR = 3e-3
B1, B2, EPS = 0.9, 0.999, 1e-8

# grid (pre-registered)
OPT_REGS = {"sgd_l2": [1e-3, 1e-2, 3e-2], "adam_l2": [1e-3, 1e-2, 3e-2], "adamw": [0.03, 0.1, 0.3]}
SIGMAS = [0.0, 0.5, 1.0]
RHOS = [0.5, 0.1]          # share of episodes that take Risky
DEPTHS = [0, 3]            # corridor states after the s0 action
MU_RS = [1.1, 1.3]
SEEDS = 8


# ----------------------------------------------------------------------------- environment / data
def layout(D):
    """state 0 = s0 (actions 0=Safe, 1=Risky); Safe corridor states 1..D; Risky corridor D+1..2D.
    Corridor states have one meaningful action (0); action 1 is never in the data and is masked."""
    return 1 + 2 * D


def make_dataset(D, rho, mu_r, sigma, rng):
    s, a, r, s2, d = [], [], [], [], []
    while len(s) < N_DATA:
        risky = rng.random() < rho
        reward = mu_r + sigma * rng.standard_normal() if risky else MU_S
        base = D + 1 if risky else 1
        if D == 0:
            s.append(0); a.append(int(risky)); r.append(reward); s2.append(0); d.append(1.0)
            continue
        s.append(0); a.append(int(risky)); r.append(0.0); s2.append(base); d.append(0.0)
        for k in range(D):
            st = base + k
            if k == D - 1:
                s.append(st); a.append(0); r.append(reward); s2.append(0); d.append(1.0)
            else:
                s.append(st); a.append(0); r.append(0.0); s2.append(st + 1); d.append(0.0)
    return (np.array(s[:N_DATA]), np.array(a[:N_DATA]), np.array(r[:N_DATA]),
            np.array(s2[:N_DATA]), np.array(d[:N_DATA]))


# ----------------------------------------------------------------------------- predictions
def adamw_bias(ybar, sd, p, wd, B=BATCH):
    """bias b = ybar - q at the AdamW equilibrium for one parameter (ybar > 0)."""
    if ybar <= 0:
        return 0.0

    def ratio(b):
        eg = p * b
        eg2 = (p * (sd ** 2 + b ** 2) - p ** 2 * b ** 2) / B + p ** 2 * b ** 2
        return eg / np.sqrt(eg2)

    F = lambda b: ratio(b) - wd * (ybar - b)
    lo = 1e-12
    if F(lo) >= 0:
        return 0.0
    return brentq(F, lo, ybar)


def predict_Q(data, nS, opt, reg, iters=60):
    """fixed point of the optimiser-specific biased Bellman operator, from the dataset's empirical moments."""
    s, a, r, s2, d = data
    N = len(s)
    Q = np.zeros((nS, 2))
    keys = s * 2 + a
    uniq = np.unique(keys)
    for _ in range(iters):
        V = Q[:, 0].copy()
        V[0] = Q[0].max()
        y = r + GAMMA * (1 - d) * V[s2]
        Qn = np.zeros_like(Q)
        for k in uniq:
            m = keys == k
            p = m.sum() / N
            ybar = y[m].mean(); sd = y[m].std()
            if opt in ("sgd_l2", "adam_l2"):
                q = p * ybar / (p + reg)
            else:
                q = ybar - adamw_bias(ybar, sd, p, reg)
            Qn[k // 2, k % 2] = q
        Q = Qn
    return Q


def true_Q(D, mu_r):
    return MU_S * GAMMA ** D, mu_r * GAMMA ** D


# ----------------------------------------------------------------------------- learner (vectorised tabular)
def run_tabular(cells, T, log):
    """cells: list of dicts with opt, reg, sigma, rho, D, mu_r, seed. Runs grouped by D (same nS)."""
    out = []
    for D in sorted({c["D"] for c in cells}):
        group = [c for c in cells if c["D"] == D]
        nS = layout(D); P = nS * 2; R = len(group)
        datas = []
        S_ = np.zeros((R, N_DATA), int); A_ = np.zeros_like(S_); R_ = np.zeros((R, N_DATA)); S2_ = np.zeros_like(S_); D_ = np.zeros((R, N_DATA))
        for i, c in enumerate(group):
            rng = np.random.default_rng(10_000 * c["seed"] + int(1000 * c["sigma"]) + int(100 * c["rho"]) + int(10 * c["mu_r"]) + D)
            dat = make_dataset(D, c["rho"], c["mu_r"], c["sigma"], rng)
            datas.append(dat)
            S_[i], A_[i], R_[i], S2_[i], D_[i] = dat
        opt = np.array([c["opt"] for c in group])
        reg = np.array([c["reg"] for c in group])[:, None]
        is_sgd = (opt == "sgd_l2")[:, None]; is_al2 = (opt == "adam_l2")[:, None]; is_aw = (opt == "adamw")[:, None]
        q = np.zeros((R, P)); m = np.zeros((R, P)); v = np.zeros((R, P)); qt = q.copy()
        rng = np.random.default_rng(D + 7)
        acc = np.zeros((R, P)); nacc = 0; picks = np.zeros(R)
        rows = np.arange(R)[:, None]
        t0 = time.time()
        for t in range(1, T + 1):
            if t % K_TARGET == 1:
                qt = q.copy()
            idx = rng.integers(0, N_DATA, size=(R, BATCH))
            s = S_[rows, idx]; a = A_[rows, idx]; r = R_[rows, idx]; s2 = S2_[rows, idx]; dn = D_[rows, idx]
            # V(s2): s0 takes max over 2 actions; corridor states use action 0
            v_s2 = np.where(s2 == 0, np.maximum(qt[rows, 0], qt[rows, 1]), qt[rows, s2 * 2])
            y = r + GAMMA * (1 - dn) * v_s2
            pidx = s * 2 + a
            err = q[rows, pidx] - y                                            # dL/dq per sample
            flat = (rows * P + pidx).ravel()
            g = np.bincount(flat, weights=err.ravel() / BATCH, minlength=R * P).reshape(R, P)
            # sgd_l2
            q_sgd = q - SGD_LR * (g + reg * q)
            # adam variants
            g_a = np.where(is_al2, g + reg * q, g)
            m = B1 * m + (1 - B1) * g_a
            v = B2 * v + (1 - B2) * g_a * g_a
            mh = m / (1 - B1 ** t); vh = v / (1 - B2 ** t)
            step = ADAM_LR * mh / (np.sqrt(vh) + EPS)
            q_adam = q - step - np.where(is_aw, ADAM_LR * reg * q, 0.0)
            q = np.where(is_sgd, q_sgd, q_adam)
            if t > 0.75 * T:
                acc += q; nacc += 1
                picks += (q[:, 1] > q[:, 0])
            if log and t % 20000 == 0:
                log(f"  D={D} t={t}/{T} {time.time() - t0:.0f}s")
        qbar = acc / nacc
        for i, c in enumerate(group):
            pred = predict_Q(datas[i], nS, c["opt"], c["reg"])
            tS, tR = true_Q(D, c["mu_r"])
            out.append(dict(c, q_safe=qbar[i, 0], q_risky=qbar[i, 1], pred_safe=pred[0, 0], pred_risky=pred[0, 1],
                            true_safe=tS, true_risky=tR, frac_pick_risky=picks[i] / nacc,
                            q_last_risky=qbar[i, 2 * (D + 1)] if D > 0 else qbar[i, 1],
                            pred_last_risky=pred[D + D if D > 0 else 0, 0 if D > 0 else 1]))
    return out


# ----------------------------------------------------------------------------- shared-parameter MLP (K4)
def run_mlp(T, log):
    """One-hidden-layer ReLU MLP Q(s,.) on one-hot states plus a constant input, D=3, rho=0.5, mu_R=1.1.
    Opt in {sgd_l2, adamw} x reg x sigma x seeds. Vectorised over runs with einsum."""
    D, rho, mu_r = 3, 0.5, 1.1
    nS = layout(D); H = 64
    configs = [("sgd_l2", 1e-2), ("sgd_l2", 3e-2), ("adamw", 0.1), ("adamw", 0.3), ("sgd_l2", 0.0)]
    cells = [dict(opt=o, reg=g, sigma=sg, seed=sd) for (o, g), sg, sd in itertools.product(configs, [0.0, 0.5, 1.0, 2.0], range(SEEDS))]
    R = len(cells)
    S_ = np.zeros((R, N_DATA), int); A_ = np.zeros_like(S_); R_ = np.zeros((R, N_DATA)); S2_ = np.zeros_like(S_); D_ = np.zeros((R, N_DATA))
    for i, c in enumerate(cells):
        rng = np.random.default_rng(777 + 100 * c["seed"] + int(10 * c["sigma"]))
        S_[i], A_[i], R_[i], S2_[i], D_[i] = make_dataset(D, rho, mu_r, c["sigma"], rng)
    X = np.concatenate([np.eye(nS), np.ones((nS, 1))], 1)  # nS x (nS+1)
    In = nS + 1
    rng = np.random.default_rng(3)
    W1 = rng.standard_normal((R, In, H)) * np.sqrt(2 / In); b1 = np.zeros((R, H))
    W2 = rng.standard_normal((R, H, 2)) * np.sqrt(1 / H) * 0.1; b2 = np.zeros((R, 2))
    params = [W1, b1, W2, b2]
    ms = [np.zeros_like(p) for p in params]; vs = [np.zeros_like(p) for p in params]
    opt = np.array([c["opt"] for c in cells]); reg = np.array([c["reg"] for c in cells])
    is_sgd = opt == "sgd_l2"
    lr_sgd, lr_adam = 0.05, 1e-3
    rows = np.arange(R)[:, None]

    def fwd(P, xs):  # xs: R x n x In
        W1, b1, W2, b2 = P
        h = np.einsum("rni,rih->rnh", xs, W1) + b1[:, None]
        z = np.maximum(h, 0)
        return np.einsum("rnh,rha->rna", z, W2) + b2[:, None], h, z

    target = [p.copy() for p in params]
    acc = np.zeros((R, 2)); nacc = 0
    t0 = time.time()
    for t in range(1, T + 1):
        if t % K_TARGET == 1:
            target = [p.copy() for p in params]
        idx = rng.integers(0, N_DATA, size=(R, BATCH))
        s = S_[rows, idx]; a = A_[rows, idx]; r = R_[rows, idx]; s2 = S2_[rows, idx]; dn = D_[rows, idx]
        q2, _, _ = fwd(target, X[s2])
        v2 = np.where(s2 == 0, q2.max(-1), q2[..., 0])
        y = r + GAMMA * (1 - dn) * v2
        qa, h, z = fwd(params, X[s])
        qsel = np.take_along_axis(qa, a[..., None], -1)[..., 0]
        err = (qsel - y) / BATCH
        dq = np.zeros_like(qa); np.put_along_axis(dq, a[..., None], err[..., None], -1)
        gW2 = np.einsum("rnh,rna->rha", z, dq); gb2 = dq.sum(1)
        dz = np.einsum("rna,rha->rnh", dq, params[2]) * (h > 0)
        gW1 = np.einsum("rni,rnh->rih", X[s], dz); gb1 = dz.sum(1)
        grads = [gW1, gb1, gW2, gb2]
        for j, (p, gr) in enumerate(zip(params, grads)):
            shp = (R,) + (1,) * (p.ndim - 1)
            rg = reg.reshape(shp); sg = is_sgd.reshape(shp)
            new_sgd = p - lr_sgd * (gr + rg * p)
            ms[j] = B1 * ms[j] + (1 - B1) * gr
            vs[j] = B2 * vs[j] + (1 - B2) * gr * gr
            mh = ms[j] / (1 - B1 ** t); vh = vs[j] / (1 - B2 ** t)
            new_aw = p - lr_adam * mh / (np.sqrt(vh) + EPS) - lr_adam * rg * p
            params[j][...] = np.where(sg, new_sgd, new_aw)
        if t > 0.75 * T:
            q0, _, _ = fwd(params, X[[0]][None].repeat(R, 0))
            acc += q0[:, 0]; nacc += 1
        if log and t % 10000 == 0:
            log(f"  mlp t={t}/{T} {time.time() - t0:.0f}s")
    qbar = acc / nacc
    return [dict(c, q_safe=qbar[i, 0], q_risky=qbar[i, 1], diff=qbar[i, 1] - qbar[i, 0]) for i, c in enumerate(cells)]


# ----------------------------------------------------------------------------- analysis
def summarize(log=print):
    runs = load_csv(RESULTS / "runs.csv")
    keys = ["opt", "reg", "sigma", "rho", "D", "mu_r"]
    cells = {}
    for r in runs:
        cells.setdefault(tuple(r[k] for k in keys), []).append(r)
    summ = []
    for k, rs in cells.items():
        row = dict(zip(keys, k))
        for f in ["q_safe", "q_risky", "pred_safe", "pred_risky", "true_safe", "true_risky", "q_last_risky", "pred_last_risky"]:
            row[f] = float(np.mean([r[f] for r in rs]))
        row["q_risky_sd"] = float(np.std([r["q_risky"] for r in rs]))
        row["seeds_pick_risky"] = int(sum(r["frac_pick_risky"] > 0.5 for r in rs))
        row["n_seeds"] = len(rs)
        row["pred_margin"] = row["pred_risky"] - row["pred_safe"]
        summ.append(row)
    save_csv(RESULTS / "summary.csv", summ)
    lines = []

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1])

    # K1 coupled L2
    c1 = [r for r in summ if r["opt"] in ("sgd_l2", "adam_l2")]
    ql = np.array([[r["q_safe"], r["q_risky"]] for r in c1]).ravel(); qp = np.array([[r["pred_safe"], r["pred_risky"]] for r in c1]).ravel()
    r1 = corr(ql, qp); rel1 = float(np.median(np.abs(ql - qp) / np.abs(qp)))
    k1 = r1 >= 0.95 and rel1 <= 0.05
    lines.append(f"K1 coupled-L2 value law: Pearson r={r1:.4f} (>=0.95), median |rel err|={rel1:.4f} (<=0.05), {len(c1)} cells -> {k1}")
    # K2 AdamW: bias of risky vs predicted
    c2 = [r for r in summ if r["opt"] == "adamw"]
    bl = np.array([r["true_risky"] - r["q_risky"] for r in c2]); bp = np.array([r["true_risky"] - r["pred_risky"] for r in c2])
    r2 = corr(bl, bp)
    zero = [r for r in c2 if r["sigma"] == 0.0 and abs(r["true_risky"] - r["pred_risky"]) < 1e-6]
    zb = max(abs(r["true_risky"] - r["q_risky"]) / r["true_risky"] for r in zero) if zero else float("nan")
    k2 = r2 >= 0.90 and (zb <= 0.02 if zero else False)
    lines.append(f"K2 AdamW noise law: Pearson r(bias measured, predicted)={r2:.4f} (>=0.90); max |rel bias| in sigma=0 cells below cap={zb:.4f} (<=0.02, {len(zero)} cells) -> {k2}")
    # K3 policy dissociation
    dec = [r for r in summ if abs(r["pred_margin"]) > 0.02]
    agree = sum((r["seeds_pick_risky"] >= r["n_seeds"] / 2) == (r["pred_margin"] > 0) for r in dec)
    k3 = agree / len(dec) >= 0.85
    lines.append(f"K3 greedy choice at s0 matches sign of predicted margin: {agree}/{len(dec)} = {agree / len(dec):.3f} (>=0.85) -> {k3}")
    # descriptive dissociation table
    for opt in OPT_REGS:
        for factor in ["sigma", "rho", "D"]:
            sub = [r for r in summ if r["opt"] == opt]
            vals = sorted({r[factor] for r in sub})
            means = [np.mean([(r["true_risky"] - r["q_risky"]) / r["true_risky"] for r in sub if r[factor] == vv]) for vv in vals]
            lines.append(f"  [{opt}] mean relative risky bias by {factor}: " + ", ".join(f"{vv}:{mm:.3f}" for vv, mm in zip(vals, means)))
    # K4 MLP
    mlp = load_csv(RESULTS / "mlp_runs.csv")
    if mlp:
        from scipy.stats import spearmanr
        for (o, g) in sorted({(r["opt"], r["reg"]) for r in mlp}):
            sub = [r for r in mlp if r["opt"] == o and r["reg"] == g]
            rho_s = spearmanr([r["sigma"] for r in sub], [r["diff"] for r in sub]).statistic
            ms = {sg: np.mean([r["diff"] for r in sub if r["sigma"] == sg]) for sg in sorted({r["sigma"] for r in sub})}
            lines.append(f"  K4 MLP [{o}, reg={g}] Spearman(sigma, Q_R-Q_S)={rho_s:+.3f}; mean Q_R-Q_S by sigma: " + ", ".join(f"{k}:{v:+.3f}" for k, v in ms.items()))
    sup = (k1 and k2 and k3)
    verdict = None if (not sup and (k1 or k2 or k3) and (k1 + k2 + k3) >= 2) else sup
    if not sup and (k1 + k2 + k3) < 2:
        verdict = False
    line = kill_test(verdict, " ".join(lines[:3]))
    (RESULTS / "verdict.txt").write_text(line + "\n")
    (RESULTS / "details.txt").write_text("\n".join(lines) + "\n")
    for ln in lines:
        log(ln)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mlp", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--T", type=int, default=60_000)
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if args.summarize:
        summarize(); return
    if args.mlp:
        rows = run_mlp(args.T if args.T != 60_000 else 40_000, log)
        save_csv(RESULTS / "mlp_runs.csv", rows); summarize(); return
    if args.smoke:
        cells = [dict(opt=o, reg=OPT_REGS[o][1], sigma=sg, rho=0.1, D=dd, mu_r=1.1, seed=0)
                 for o in OPT_REGS for sg in [0.0, 1.0] for dd in DEPTHS]
        rows = run_tabular(cells, 20_000, log)
        for r in rows:
            log(f"{r['opt']:8s} sig={r['sigma']} D={r['D']} qS={r['q_safe']:.3f}/{r['pred_safe']:.3f} qR={r['q_risky']:.3f}/{r['pred_risky']:.3f} true={r['true_risky']:.3f}")
        return
    cells = [dict(opt=o, reg=g, sigma=sg, rho=rh, D=dd, mu_r=mr, seed=sd)
             for o in OPT_REGS for g in OPT_REGS[o] for sg in SIGMAS for rh in RHOS for dd in DEPTHS for mr in MU_RS for sd in range(SEEDS)]
    log(f"R25 pilot: {len(cells)} learners, T={args.T}")
    rows = run_tabular(cells, args.T, log)
    save_csv(RESULTS / "runs.csv", rows)
    summarize(log)


if __name__ == "__main__":
    main()

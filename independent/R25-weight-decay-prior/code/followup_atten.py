"""R25 follow-up 3: predict the attenuation of the AdamW noise prior in learned (dense ReLU) networks.

Law under test (the "L1 law"). At AdamW's mean-field equilibrium every parameter satisfies theta_j = -r_j / wd,
r_j = E[g_j] / sqrt(E[g_j^2]). Contracting with the Jacobian J_ij = dQ_i/dtheta_j gives, for every data pair i,
    sum_j J_ij r_j(b) = -wd * (J theta)_i                                      (*)
with b_i = Q_i - ybar_i the pair's mean TD error. For a ReLU network with biases, J theta = (L+1) Q - b_out (Euler).
In the fork only pair n (the last Risky state) has target noise. If the other pairs fit (b ~ 0), every parameter touched
by n has gradient noise from n alone, so r_j = sign(J_nj) r_tab(b_n), and (*) for n is the pilot's tabular law with
    wd_eff = alpha * wd,   alpha = (J theta)_n / (Q_n * ||J_n||_1)   (~ (L+1) / ||J_n||_1; alpha = 1 for one-hot).
The bias reaches Q(s0, Risky) discounted by gamma^D. alpha is a property of the trained network's geometry: Adam moves
each parameter by about the same amount, so a network whose noisy value depends on many parameters (large ||J_n||_1)
needs only a small error to balance the decay. Pre-registered predictor (`predict_rows`): alpha from the noise-free
(sigma = 0) network trained with the same config, seed and wd; noisy-pair statistics from the sigma = 1 dataset.
Measured: paired bias Q_R(wd = 0) - Q_R(wd); noise-induced bias (NIB) = mean at sigma = 1 minus at sigma = 0.

  python followup_atten.py --probe          design probe, seed 999 (not counted)
  python followup_atten.py --part {0,1,2}   main-run configs -> results/atten_part{i}.csv
  python followup_atten.py --summarize      -> results/atten.csv, results/atten_verdict.txt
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
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from r25_weight_decay import adamw_bias, make_dataset, layout, predict_Q, GAMMA, BATCH, K_TARGET, B1, B2, EPS, N_DATA  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
MU_R = 1.1
BASE = dict(H=64, L=1, lr=1e-3, T=40_000, D=3, rho=0.1)


def pairs_of(D):
    return [(0, 0), (0, 1)] + [(s, 0) for s in range(1, layout(D))]


def pair_id(s, a):
    return np.where(s == 0, a, s + 1)


# ----------------------------------------------------------------------------- network, vectorised over runs
def init_params(cfg, rng):
    nS = layout(cfg["D"]); In = nS + 1; H = cfg["H"]
    P = {}
    for l in range(cfg["L"]):
        fan = In if l == 0 else H
        P[f"W{l}"] = rng.standard_normal((fan, H)) * np.sqrt(2 / fan); P[f"b{l}"] = np.zeros(H)
    P["Wo"] = rng.standard_normal((H, 2)) * np.sqrt(1 / H) * 0.1; P["bo"] = np.zeros(2)
    return P


def fwd(P, X, L):
    """X: R x n x In. Returns Q (R x n x 2) and the per-layer (input, preactivation) caches."""
    z = X; cache = []
    for l in range(L):
        h = np.einsum("rni,rih->rnh", z, P[f"W{l}"]) + P[f"b{l}"][:, None]
        cache.append((z, h)); z = np.maximum(h, 0)
    return np.einsum("rnh,rha->rna", z, P["Wo"]) + P["bo"][:, None], cache, z


def train(cfg, groups, wds, log=None):
    """groups: list of (sigma, seed). Runs = groups x wds; dataset, init and minibatches shared across wd."""
    D, L, T, lr, rho = cfg["D"], cfg["L"], cfg["T"], cfg["lr"], cfg["rho"]
    nS = layout(D); X1H = np.concatenate([np.eye(nS), np.ones((nS, 1))], 1)
    gid = np.array([i for i in range(len(groups)) for _ in wds]); wd = np.array([w for _ in groups for w in wds]); R = len(gid)
    key = lambda sg, seed: 1000 * seed + int(10 * sg) + int(100 * rho) + 7 * D
    datas = [make_dataset(D, rho, MU_R, sg, np.random.default_rng(80_000 + key(sg, seed))) for sg, seed in groups]
    S_, A_, R_, S2_, D_ = (np.stack([d[k] for d in datas])[gid] for k in range(5))
    inits = [init_params(cfg, np.random.default_rng(90_000 + key(sg, seed) + cfg["H"])) for sg, seed in groups]
    P = {k: np.stack([inits[i][k] for i in gid]).astype(float) for k in inits[0]}
    M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
    Pacc = {k: np.zeros_like(v) for k, v in P.items()}
    brng = [np.random.default_rng(95_000 + key(sg, seed)) for sg, seed in groups]
    rows = np.arange(R)[:, None]; acc = np.zeros((R, 2)); nacc = 0; t0 = time.time()
    X0 = X1H[np.zeros((R, 1), int)]
    for t in range(1, T + 1):
        if t % K_TARGET == 1:
            Pt = {k: v.copy() for k, v in P.items()}
        idx = np.stack([b.integers(0, N_DATA, BATCH) for b in brng])[gid]
        s = S_[rows, idx]; a = A_[rows, idx]; r = R_[rows, idx]; s2 = S2_[rows, idx]; dn = D_[rows, idx]
        q2 = fwd(Pt, X1H[s2], L)[0]
        y = r + GAMMA * (1 - dn) * np.where(s2 == 0, q2.max(-1), q2[..., 0])
        qa, cache, z = fwd(P, X1H[s], L)
        err = (np.take_along_axis(qa, a[..., None], -1)[..., 0] - y) / BATCH
        dq = np.zeros_like(qa); np.put_along_axis(dq, a[..., None], err[..., None], -1)
        g = {"Wo": np.einsum("rnh,rna->rha", z, dq), "bo": dq.sum(1)}
        dz = np.einsum("rna,rha->rnh", dq, P["Wo"])
        for l in reversed(range(L)):
            zin, h = cache[l]; dh = dz * (h > 0)
            g[f"W{l}"] = np.einsum("rni,rnh->rih", zin, dh); g[f"b{l}"] = dh.sum(1)
            if l > 0:
                dz = np.einsum("rnh,rih->rni", dh, P[f"W{l}"])
        for k in P:
            shp = (R,) + (1,) * (P[k].ndim - 1)
            M[k] = B1 * M[k] + (1 - B1) * g[k]; V[k] = B2 * V[k] + (1 - B2) * g[k] ** 2
            P[k] = P[k] - lr * (M[k] / (1 - B1 ** t)) / (np.sqrt(V[k] / (1 - B2 ** t)) + EPS) - lr * wd.reshape(shp) * P[k]
        if t > 0.75 * T:
            acc += fwd(P, X0, L)[0][:, 0]; nacc += 1
            for k in P:
                Pacc[k] += P[k]
        if log and t % 10_000 == 0:
            log(f"    t={t}/{T} {time.time() - t0:.0f}s")
    return gid, wd, acc / nacc, {k: v / nacc for k, v in Pacc.items()}, datas


# ----------------------------------------------------------------------------- the Euler-kernel prediction
def jacobian(p, cfg):
    """Q over the data pairs, J (pairs x params) and theta for one run's (averaged) parameters."""
    D, L = cfg["D"], cfg["L"]; nS = layout(D); X1H = np.concatenate([np.eye(nS), np.ones((nS, 1))], 1)
    keys = [k for l in range(L) for k in (f"W{l}", f"b{l}")] + ["Wo", "bo"]
    pr = pairs_of(D); rows_J = []; Q = []
    for s, a in pr:
        z = X1H[s]; zs, hs = [], []
        for l in range(L):
            h = z @ p[f"W{l}"] + p[f"b{l}"]; zs.append(z); hs.append(h); z = np.maximum(h, 0)
        Q.append(z @ p["Wo"][:, a] + p["bo"][a])
        gr = {"Wo": np.zeros_like(p["Wo"]), "bo": np.eye(2)[a]}; gr["Wo"][:, a] = z
        dz = p["Wo"][:, a].copy()
        for l in reversed(range(L)):
            dh = dz * (hs[l] > 0); gr[f"W{l}"] = np.outer(zs[l], dh); gr[f"b{l}"] = dh; dz = p[f"W{l}"] @ dh
        rows_J.append(np.concatenate([gr[k].ravel() for k in keys]))
    theta = np.concatenate([p[k].ravel() for k in keys])
    return np.array(Q), np.array(rows_J), theta


def pair_stats(data, Q, D):
    """frequency and target variance per pair, with targets from the network's Q over the pairs."""
    s, a, r, s2, d = data
    pid = pair_id(s, a); n = len(pr := pairs_of(D))
    qs = {pp: Q[i] for i, pp in enumerate(pr)}
    v_next = np.array([max(qs[(0, 0)], qs[(0, 1)]) if x == 0 else qs[(x, 0)] for x in range(layout(D))])
    y = r + GAMMA * (1 - d) * v_next[s2]
    f = np.bincount(pid, minlength=n) / len(s)
    cnt = np.maximum(np.bincount(pid, minlength=n), 1)
    yb = np.bincount(pid, weights=y, minlength=n) / cnt
    v = np.maximum(np.bincount(pid, weights=y ** 2, minlength=n) / cnt - yb ** 2, 0)
    return f, v


def l1_law(J, c, Q, f, v, wd, D):
    """single-noisy-pair reduction of (*). Pair n (last Risky state) is the only pair with target noise; if the other
    pairs' mean errors are ~0, every parameter touched by n has noise from n alone, so r_j = sign(J_nj) * r_tab(b_n) and
    (*) for pair n reads  ||J_n||_1 * r_tab(b_n) = -wd * (J theta)_n.  That is the tabular law with
        wd_eff = wd * (J theta)_n / (Q_n * ||J_n||_1)      (attenuation alpha = (J theta)_n / (Q_n ||J_n||_1) ~ (L+1)/||J_n||_1).
    The deterministic chain above n fits its targets, so the bias reaches Q(s0, Risky) discounted by gamma^D."""
    n = 2 * D + 1
    l1 = float(np.abs(J[n]).sum()); alpha = float(c[n] / (Q[n] * l1))
    bn = adamw_bias(Q[n], float(np.sqrt(v[n])), f[n], wd * alpha) if wd > 0 else 0.0
    return GAMMA ** D * bn, alpha, l1


def run_config(name, cfg, sigmas, seeds, wds, log):
    groups = list(itertools.product(sigmas, seeds))
    t0 = time.time()
    gid, wdv, q, Pbar, datas = train(cfg, groups, wds, log)
    out = []
    for gi, (sg, seed) in enumerate(groups):
        ir = [i for i in range(len(gid)) if gid[i] == gi]; iref = [i for i in ir if wdv[i] == 0.0][0]
        p0 = {k: v[iref] for k, v in Pbar.items()}
        Q0, J, th = jacobian(p0, cfg); c = J @ th
        f, v = pair_stats(datas[gi], Q0, cfg["D"])
        tab0 = predict_Q(datas[gi], layout(cfg["D"]), "adamw", 0.0)[0, 1]
        n = 2 * cfg["D"] + 1
        act = float((np.abs(J[n, -2 * cfg["H"] - 2:-2]) > 0).mean())   # share of last-layer units active on the noisy pair
        for i in ir:
            w = float(wdv[i])
            pred, alpha, l1 = l1_law(J, c, Q0, f, v, w, cfg["D"])
            Qw, Jw, thw = jacobian({k: vv[i] for k, vv in Pbar.items()}, cfg)          # diagnostic only: J at the wd net
            pred_w, alpha_w, _ = l1_law(Jw, Jw @ thw, Qw, f, v, w, cfg["D"])
            tab = predict_Q(datas[gi], layout(cfg["D"]), "adamw", w)[0, 1] if w > 0 else tab0
            out.append(dict(config=name, **cfg, sigma=sg, seed=seed, wd=w, q_safe=q[i, 0], q_risky=q[i, 1],
                            bias_meas=q[iref, 1] - q[i, 1], bias_pred=pred, bias_tab=tab0 - tab, alpha=alpha, l1=l1,
                            bias_pred_wdnet=pred_w, alpha_wdnet=alpha_w, act_noisy=act, n_params=J.shape[1],
                            Qn=float(Q0[n]), fn=float(f[n]), sdn=float(np.sqrt(v[n]))))
    if log:
        log(f"  {name} done {time.time() - t0:.0f}s")
    return out


# ----------------------------------------------------------------------------- designs
PROBE = {  # seed 999 only, rho = 0.1, D = 3 unless stated; disclosed in README (not counted)
    "base": BASE,
    "H32": {**BASE, "H": 32}, "H128": {**BASE, "H": 128},
    "lr3e-4": {**BASE, "lr": 3e-4}, "lr3e-3": {**BASE, "lr": 3e-3},
    "T20k": {**BASE, "T": 20_000}, "L2": {**BASE, "L": 2}, "rho0.5": {**BASE, "rho": 0.5},
}
C = lambda **k: {**BASE, **k}
MAIN = {  # pre-registered after the probe; none of these (H, L, lr, D, rho) combinations was run in the probe or follow-up 2
    "H16": C(H=16), "H256": C(H=256), "H32_L2": C(H=32, L=2), "H128_lr5e-4": C(H=128, lr=5e-4),
    "H64_lr2e-3_rho0.3": C(lr=2e-3, rho=0.3), "H64_D1": C(D=1), "H32_D5_rho0.2": C(H=32, D=5, rho=0.2),
    "H128_L2_rho0.5": C(H=128, L=2, rho=0.5),
}
MAIN_PARTS = [["H256"], ["H128_L2_rho0.5", "H128_lr5e-4"], ["H16", "H32_L2", "H64_lr2e-3_rho0.3", "H64_D1", "H32_D5_rho0.2"]]
MAIN_SEEDS = list(range(100, 106))
WD_POS = [0.1, 0.3]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true"); ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--only", default="")
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)
    if args.probe:
        names = args.only.split(",") if args.only else list(PROBE)
        rows = []
        for nm in names:
            rows += run_config(nm, PROBE[nm], [0.0, 1.0], [999], [0.0, 0.3], log)
        save_csv(RESULTS / f"atten_probe{('_' + '_'.join(names)) if args.only else ''}.csv", rows)
        for r in rows:
            if r["wd"] > 0:
                log(f"{r['config']:7s} sigma={r['sigma']} meas {r['bias_meas']:+.4f} pred {r['bias_pred']:+.4f} tab {r['bias_tab']:+.4f} "
                    f"alpha {r['alpha']:.3f} (wd-net {r['alpha_wdnet']:.3f}, pred {r['bias_pred_wdnet']:+.4f}) l1 {r['l1']:.1f} act {r['act_noisy']:.2f}")
        return
    if args.part >= 0:
        rows = []
        names = [n for n in MAIN_PARTS[args.part] if not args.only or n in args.only.split(",")]   # --only: split a part
        for nm in names:
            rows += run_config(nm, MAIN[nm], [0.0, 1.0], MAIN_SEEDS, [0.0, 0.1, 0.3], log)
        save_csv(RESULTS / f"atten_part{args.part}{'_' + '_'.join(names) if args.only else ''}.csv", rows); return
    if args.summarize:
        summarize()


def predict_rows(rows):
    """pre-registered prediction for each sigma = 1, wd > 0 run: the L1 law with alpha taken from the noise-free
    (sigma = 0) network of the same config, seed and wd, applied to this run's noisy-pair statistics."""
    al = {(r["config"], r["seed"], r["wd"]): r["alpha_wdnet"] for r in rows if r["sigma"] == 0.0 and r["wd"] > 0}
    for r in rows:
        if r["sigma"] == 1.0 and r["wd"] > 0:
            a = al[(r["config"], r["seed"], r["wd"])]
            r["alpha_pred"] = a
            r["bias_law"] = GAMMA ** r["D"] * adamw_bias(r["Qn"], r["sdn"], r["fn"], r["wd"] * a)
    return rows


def summarize():
    rows = []
    for p in sorted(RESULTS.glob("atten_part*.csv")):
        rows += load_csv(p)
    rows = predict_rows(rows)
    save_csv(RESULTS / "atten.csv", rows)
    cfgs = [c for c in MAIN if any(r["config"] == c for r in rows)]
    m = lambda c, wd, sg, key: float(np.mean([r[key] for r in rows if r["config"] == c and r["wd"] == wd and r["sigma"] == sg]))
    cells = []
    for c in cfgs:
        for wd in WD_POS:
            nib = m(c, wd, 1.0, "bias_meas") - m(c, wd, 0.0, "bias_meas")
            se = np.std([r["bias_meas"] for r in rows if r["config"] == c and r["wd"] == wd and r["sigma"] == 1.0]) / np.sqrt(len(MAIN_SEEDS))
            cells.append(dict(config=c, wd=wd, nib=nib, se=se, pred=m(c, wd, 1.0, "bias_law"), tab=m(c, wd, 1.0, "bias_tab"),
                              alpha=m(c, wd, 1.0, "alpha_pred"), s0=m(c, wd, 0.0, "bias_meas"), alpha_same=m(c, wd, 1.0, "alpha_wdnet"),
                              pred_same=m(c, wd, 1.0, "bias_pred_wdnet"), alpha_wd0=m(c, wd, 1.0, "alpha")))
    nib = np.array([x["nib"] for x in cells]); pred = np.array([x["pred"] for x in cells]); tab = np.array([x["tab"] for x in cells])
    r13 = float(np.corrcoef(pred, nib)[0, 1]); s13 = float(pred @ nib / (pred @ pred))
    k13 = r13 >= 0.9 and 0.6 <= s13 <= 1.5
    att_meas = np.array([sum(x["nib"] * x["tab"] for x in cells if x["config"] == c) / sum(x["tab"] ** 2 for x in cells if x["config"] == c) for c in cfgs])
    att_pred = np.array([np.mean([x["alpha"] for x in cells if x["config"] == c]) for c in cfgs])
    r14 = float(spearmanr(att_pred, att_meas)[0]); k14 = r14 >= 0.7
    # reported baselines (not tests): constant follow-up-2 factor 0.102 (dense), and the same-network / wd=0-network variants
    const = 0.102 * tab
    rm = lambda x: float(np.sqrt(np.mean((x - nib) ** 2)))
    same = np.array([x["pred_same"] for x in cells])
    lines = [f"  {x['config']:18s} wd={x['wd']}: NIB meas {x['nib']:+.4f} (se {x['se']:.4f}; sigma=0 bias {x['s0']:+.4f}) "
             f"law {x['pred']:+.4f}  tab {x['tab']:+.4f}  alpha {x['alpha']:.3f} (sigma=1 same-net {x['alpha_same']:.3f}, wd=0 net {x['alpha_wd0']:.3f})"
             for x in cells]
    lines += [f"  attenuation {c:18s}: measured {am:.3f}  predicted alpha {ap:.3f}" for c, am, ap in zip(cfgs, att_meas, att_pred)]
    lines += [f"  baseline constant 0.102 x tabular: Pearson {np.corrcoef(const, nib)[0, 1]:.3f}, RMSE {rm(const):.4f}; law RMSE {rm(pred):.4f}; "
              f"same-net alpha variant: Pearson {np.corrcoef(same, nib)[0, 1]:.3f}, ratio {same @ nib / (same @ same):.3f}, RMSE {rm(same):.4f}",
              f"  OLS slope of measured on law (with intercept): {np.polyfit(pred, nib, 1)[0]:.3f}; Pearson(alpha_pred, measured attenuation) {np.corrcoef(att_pred, att_meas)[0, 1]:.3f}"]
    for c in cfgs:
        fl = {(wd, sg): sum(r["q_risky"] < r["q_safe"] for r in rows if r["config"] == c and r["wd"] == wd and r["sigma"] == sg) for wd in [0.0] + WD_POS for sg in (0.0, 1.0)}
        lines.append(f"  flips (Q_R < Q_S) {c}: " + ", ".join(f"wd={wd} sigma=1 {fl[(wd, 1.0)]}/{len(MAIN_SEEDS)}" for wd in [0.0] + WD_POS)
                     + f"; sigma=0 total {sum(fl[(wd, 0.0)] for wd in [0.0] + WD_POS)}")
    txt = (f"K13 L1-law predicts the noise-induced bias: Pearson {r13:.3f} (>=0.9) and through-origin ratio measured/predicted {s13:.3f} "
           f"([0.6, 1.5]) over {len(cells)} (config, wd) cells -> {k13}. K14 predicted attenuation orders the {len(cfgs)} configs: "
           f"Spearman {r14:.3f} (>=0.7) -> {k14}")
    line = kill_test(True if (k13 and k14) else (None if (k13 or k14) else False), txt)
    (RESULTS / "atten_verdict.txt").write_text(line + "\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()

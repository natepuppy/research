"""R25 follow-up 2: does the AdamW noise prior appear in a learned network with a per-state embedding table?

Same fork and settings as K4 (D = 3, mu_R = 1.1, batch 32, gamma 0.99, hard target every 1 000, Adam lr 1e-3,
40 000 updates, Q(s0, .) averaged over the last 25 %). Arms:
  dense   K4's network: [one-hot(s), 1] -> 64 ReLU -> 2 outputs (replicate)
  emb8    learned embedding table E[s] in R^8  -> Linear(8, 64) -> ReLU -> 2 outputs
  emb16   the same with E[s] in R^16
  tab     closed-form tabular prediction (pilot predict_Q) on the same datasets
All parameters are decayed (as in BBF-style AdamW). Within a group (arm, sigma, rho, seed) the dataset, the
initialisation and the minibatch sequence are shared across wd in {0, 0.1, 0.3}, so the bias
  bias = Q_R(wd = 0) - Q_R(wd)
is paired and free of dataset noise. Noise-induced bias = mean bias at sigma = 1 minus at sigma = 0.

K11: embedding arms' noise-induced bias exceeds the dense arm's. K12: each network arm's noise-induced bias is
proportional to the tabular law's (pilot predict_Q on the same datasets) across (rho, wd), with a ratio in [0.03, 0.3].
The probe also computed a tangent mean-field prediction (the follow-up-1 equilibrium E[g_j]/sqrt(E[g_j^2]) = -wd*theta_j
on the network linearised at its wd = 0 solution); it was unreliable (nonzero at sigma = 0), so it is probe-only.

  python followup_embed.py --probe          design probe, seed 999 (not counted)
  python followup_embed.py --part {0,1,2}   one arm per part -> results/embed_part{i}.csv
  python followup_embed.py --summarize      -> results/embed.csv, results/embed_verdict.txt
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from r25_weight_decay import make_dataset, layout, predict_Q, true_Q, GAMMA, BATCH, K_TARGET, B1, B2, EPS, N_DATA  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
D, MU_R, H, LR, T = 3, 1.1, 64, 1e-3, 40_000
NS = layout(D)
ARMS = ["dense", "emb8", "emb16"]
EDIM = {"dense": None, "emb8": 8, "emb16": 16}
WDS = [0.0, 0.1, 0.3]
SIGMAS, RHOS, SEEDS = [0.0, 1.0], [0.5, 0.1], list(range(8))
PAIRS = [(0, 0), (0, 1)] + [(s, 0) for s in range(1, NS)]  # the 8 (s, a) pairs that occur in the data
X1H = np.concatenate([np.eye(NS), np.ones((NS, 1))], 1)


def pair_of(s, a):
    return np.where(s == 0, a, s + 1)


# ----------------------------------------------------------------------------- network (vectorised over runs)
def init_params(arm, rng):
    e = EDIM[arm]
    In = NS + 1 if e is None else e
    P = {"W1": rng.standard_normal((In, H)) * np.sqrt(2 / In), "b1": np.zeros(H),
         "W2": rng.standard_normal((H, 2)) * np.sqrt(1 / H) * 0.1, "b2": np.zeros(2)}
    if e is not None:
        P = {"E": rng.standard_normal((NS, e)), **P}
    return P


def fwd(P, s, rows):
    z0 = X1H[s] if "E" not in P else P["E"][rows, s]
    h = np.einsum("rni,rih->rnh", z0, P["W1"]) + P["b1"][:, None]
    z = np.maximum(h, 0)
    return np.einsum("rnh,rha->rna", z, P["W2"]) + P["b2"][:, None], z0, h, z


def train(arm, groups, log):
    """groups: list of (sigma, rho, seed). Runs = groups x WDS. Returns per-run dict and last-quarter mean params."""
    runs = [(g, wd) for g in groups for wd in WDS]
    R = len(runs); G = len(groups)
    gid = np.array([i for i in range(G) for _ in WDS]); wd = np.array([w for _ in groups for w in WDS])
    datas = []
    for sg, rho, seed in groups:
        datas.append(make_dataset(D, rho, MU_R, sg, np.random.default_rng(50_000 + 100 * seed + int(10 * sg) + int(100 * rho))))
    S_, A_, R_, S2_, D_ = (np.stack([d[k] for d in datas])[gid] for k in range(5))
    inits = [init_params(arm, np.random.default_rng(60_000 + 100 * seed + int(10 * sg) + int(100 * rho))) for sg, rho, seed in groups]
    P = {k: np.stack([inits[i][k] for i in gid]).astype(float) for k in inits[0]}
    M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
    Pacc = {k: np.zeros_like(v) for k, v in P.items()}
    brng = [np.random.default_rng(70_000 + 100 * seed + int(10 * sg) + int(100 * rho)) for sg, rho, seed in groups]
    rows = np.arange(R)[:, None]; acc = np.zeros((R, 2)); nacc = 0; t0 = time.time()
    s0 = np.zeros((R, 1), int)
    for t in range(1, T + 1):
        if t % K_TARGET == 1:
            Pt = {k: v.copy() for k, v in P.items()}
        idx = np.stack([b.integers(0, N_DATA, BATCH) for b in brng])[gid]
        s = S_[rows, idx]; a = A_[rows, idx]; r = R_[rows, idx]; s2 = S2_[rows, idx]; dn = D_[rows, idx]
        q2 = fwd(Pt, s2, rows)[0]
        y = r + GAMMA * (1 - dn) * np.where(s2 == 0, q2.max(-1), q2[..., 0])
        qa, z0, h, z = fwd(P, s, rows)
        err = (np.take_along_axis(qa, a[..., None], -1)[..., 0] - y) / BATCH
        dq = np.zeros_like(qa); np.put_along_axis(dq, a[..., None], err[..., None], -1)
        dh = np.einsum("rna,rha->rnh", dq, P["W2"]) * (h > 0)
        g = {"W1": np.einsum("rni,rnh->rih", z0, dh), "b1": dh.sum(1), "W2": np.einsum("rnh,rna->rha", z, dq), "b2": dq.sum(1)}
        if "E" in P:
            dz0 = np.einsum("rnh,rih->rni", dh, P["W1"])
            gE = np.zeros((R * NS, P["E"].shape[-1])); np.add.at(gE, (rows * NS + s).ravel(), dz0.reshape(-1, dz0.shape[-1]))
            g["E"] = gE.reshape(R, NS, -1)
        for k in P:
            shp = (R,) + (1,) * (P[k].ndim - 1)
            M[k] = B1 * M[k] + (1 - B1) * g[k]; V[k] = B2 * V[k] + (1 - B2) * g[k] ** 2
            P[k] = P[k] - LR * (M[k] / (1 - B1 ** t)) / (np.sqrt(V[k] / (1 - B2 ** t)) + EPS) - LR * wd.reshape(shp) * P[k]
        if t > 0.75 * T:
            acc += fwd(P, s0, rows)[0][:, 0]; nacc += 1
            for k in P:
                Pacc[k] += P[k]
        if log and t % 5000 == 0:
            log(f"  {arm} t={t}/{T} {time.time() - t0:.0f}s")
    q = acc / nacc; Pbar = {k: v / nacc for k, v in Pacc.items()}
    return runs, q, Pbar, datas


# ----------------------------------------------------------------------------- tangent mean-field prediction
def tangent(Pbar, i, arm):
    """Q for the 8 pairs and its Jacobian wrt the flattened parameters of run i."""
    p = {k: v[i] for k, v in Pbar.items()}
    keys = (["E"] if "E" in p else []) + ["W1", "b1", "W2", "b2"]
    sizes = [p[k].size for k in keys]; off = np.cumsum([0] + sizes)
    J = np.zeros((len(PAIRS), off[-1])); Q = np.zeros(len(PAIRS))
    for j, (s, a) in enumerate(PAIRS):
        z0 = X1H[s] if "E" not in p else p["E"][s]
        hh = z0 @ p["W1"] + p["b1"]; z = np.maximum(hh, 0); Q[j] = z @ p["W2"][:, a] + p["b2"][a]
        dh = p["W2"][:, a] * (hh > 0)
        blocks = {"W1": np.outer(z0, dh), "b1": dh, "W2": np.zeros((H, 2)), "b2": np.eye(2)[a]}
        blocks["W2"][:, a] = z
        if "E" in p:
            gE = np.zeros_like(p["E"]); gE[s] = p["W1"] @ dh; blocks["E"] = gE
        for k, o in zip(keys, off[:-1]):
            J[j, o:o + p[k].size] = blocks[k].ravel()
    theta = np.concatenate([p[k].ravel() for k in keys])
    return Q, J, theta


def mean_field_tangent(Q0, J, theta0, data, wds, outer=40, inner=2000, step=3e-3):
    """vectorised over len(wds) solves sharing one linearisation. Returns Q_lin for the 8 pairs per wd."""
    s, a, r, s2, d = data
    pid = pair_of(s, a); f = np.bincount(pid, minlength=8) / len(s)
    wds = np.asarray(wds)[:, None]; K = len(wds)
    dl = np.zeros((K, J.shape[1])); J2 = J ** 2
    for _ in range(outer):
        qt = Q0 + dl @ J.T                                                   # K x 8 target-network values
        v2 = np.where(s2[None] == 0, qt[:, :2].max(1, keepdims=True), qt[:, np.minimum(s2 + 1, 7)])
        y = r[None] + GAMMA * (1 - d[None]) * v2
        yb = np.stack([np.bincount(pid, weights=y[k], minlength=8) for k in range(K)]) / np.maximum(f * len(s), 1)
        yv = np.stack([np.bincount(pid, weights=y[k] ** 2, minlength=8) for k in range(K)]) / np.maximum(f * len(s), 1) - yb ** 2
        yv = np.maximum(yv, 0)
        for _ in range(inner):
            b = Q0 + dl @ J.T - yb
            Eg = (f * b) @ J
            Eg2 = (f * (b ** 2 + yv)) @ J2 / BATCH + (1 - 1 / BATCH) * Eg ** 2
            dl = dl - step * (Eg / (np.sqrt(Eg2) + 1e-12) + wds * (theta0 + dl))
    return Q0 + dl @ J.T


# ----------------------------------------------------------------------------- one arm
def run_arm(arm, groups, log, with_tangent=False):
    runs, q, Pbar, datas = train(arm, groups, log)
    out = []; t0 = time.time()
    for gi, (sg, rho, seed) in enumerate(groups):
        ir = [i for i, (g, w) in enumerate(runs) if g == (sg, rho, seed)]
        iref = ir[WDS.index(0.0)]
        Q0, J, th = tangent(Pbar, iref, arm)
        ql = mean_field_tangent(Q0, J, th, datas[gi], WDS) if with_tangent else np.full((len(WDS), 8), np.nan)
        tab = {w: predict_Q(datas[gi], NS, "adamw", w) for w in WDS}
        tS, tR = true_Q(D, MU_R)
        for k, i in enumerate(ir):
            w = WDS[k]
            out.append(dict(arm=arm, sigma=sg, rho=rho, seed=seed, wd=w, q_safe=q[i, 0], q_risky=q[i, 1],
                            q_risky_ref=q[iref, 1], bias_meas=q[iref, 1] - q[i, 1], bias_pred=ql[0, 1] - ql[k, 1],
                            bias_tab=tab[0.0][0, 1] - tab[w][0, 1], tab_safe=tab[w][0, 0], tab_risky=tab[w][0, 1],
                            emp_risky=tab[0.0][0, 1], true_risky=tR, true_safe=tS, flip=bool(q[i, 1] < q[i, 0]),
                            n_params=J.shape[1]))
        if log:
            log(f"  {arm} prediction group {gi + 1}/{len(groups)} {time.time() - t0:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true"); ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)
    if args.probe:
        for arm in ARMS:
            rows = run_arm(arm, [(0.0, 0.1, 999), (1.0, 0.1, 999)], None, with_tangent=True)
            for r in rows:
                log(f"{arm:6s} sigma={r['sigma']} wd={r['wd']}: Q_S {r['q_safe']:.3f} Q_R {r['q_risky']:.3f}  bias meas {r['bias_meas']:+.4f} "
                    f"pred {r['bias_pred']:+.4f} tab {r['bias_tab']:+.4f}  (n_params {r['n_params']})")
        return
    groups = list(itertools.product(SIGMAS, RHOS, SEEDS))
    if args.part >= 0:
        arm = ARMS[args.part]
        save_csv(RESULTS / f"embed_part{args.part}.csv", run_arm(arm, groups, log)); return
    if args.summarize:
        summarize()


def summarize():
    rows = []
    for p in sorted(RESULTS.glob("embed_part*.csv")):
        rows += load_csv(p)
    save_csv(RESULTS / "embed.csv", rows)
    m = lambda arm, rho, wd, sg, key: float(np.mean([r[key] for r in rows if r["arm"] == arm and r["rho"] == rho and r["wd"] == wd and r["sigma"] == sg]))
    nib = lambda arm, rho, wd, key="bias_meas": m(arm, rho, wd, 1.0, key) - m(arm, rho, wd, 0.0, key)
    cells = list(itertools.product(RHOS, [0.1, 0.3]))
    lines = []; k11_hits = 0; k11_n = 0
    for rho, wd in cells:
        nd = nib("dense", rho, wd)
        parts = [f"tab {nib('dense', rho, wd, 'bias_tab'):+.4f}"]
        for arm in ARMS:
            se = np.std([r["bias_meas"] for r in rows if r["arm"] == arm and r["rho"] == rho and r["wd"] == wd and r["sigma"] == 1.0]) / np.sqrt(len(SEEDS))
            parts.append(f"{arm} {nib(arm, rho, wd):+.4f} (se {se:.4f}; sigma=0 bias {m(arm, rho, wd, 0.0, 'bias_meas'):+.4f})")
        for arm in ["emb8", "emb16"]:
            ne = nib(arm, rho, wd); k11_n += 1
            k11_hits += int(ne > 0 and ne - nd >= 0.02)
        lines.append(f"  rho={rho} wd={wd}: noise-induced bias of Q(s0,R): " + "; ".join(parts))
    k12_ok = []
    for arm in ARMS:
        net = np.array([nib(arm, rho, wd) for rho, wd in cells]); tab = np.array([nib(arm, rho, wd, "bias_tab") for rho, wd in cells])
        rr = float(np.corrcoef(net, tab)[0, 1]); ratio = float(net @ tab / (tab @ tab))
        ok = rr >= 0.9 and 0.03 <= ratio <= 0.3; k12_ok.append(ok)
        lines.append(f"  K12 {arm}: Pearson(network, tabular noise-induced bias) over 4 cells = {rr:.3f} (>=0.9), ratio {ratio:.3f} ([0.03, 0.3]) -> {ok}")
    for arm in ARMS:
        for wd in WDS:
            sub = [r for r in rows if r["arm"] == arm and r["wd"] == wd]
            fl = {sg: sum(r["flip"] for r in sub if r["sigma"] == sg) for sg in SIGMAS}
            lines.append(f"  flips (Q_R < Q_S) {arm} wd={wd}: sigma=0 {fl[0.0]}/16, sigma=1 {fl[1.0]}/16")
    k11 = k11_hits >= 6; k12 = all(k12_ok)
    txt = (f"K11 embedding prior exceeds dense: noise-induced bias(emb) > 0 and >= dense + 0.02 in {k11_hits}/{k11_n} (e, rho, wd) cells (>= 6) -> {k11}. "
           f"K12 network bias follows the tabular law up to a constant: r >= 0.9 and ratio in [0.03, 0.3] in {sum(k12_ok)}/3 arms (3) -> {k12}")
    line = kill_test(True if (k11 and k12) else (None if (k11 or k12) else False), txt)
    (RESULTS / "embed_verdict.txt").write_text(line + "\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

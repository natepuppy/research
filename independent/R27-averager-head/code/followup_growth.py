"""R27 follow-up 3: fixed vs bounded vs growing feature norm, and feature-norm growth as a predictor of divergence.

Same learner as followup_dose.py / followup_norm.py (semi-gradient offline Q-learning, linear head, Adam, no target
network, 20 000 updates, gamma = 0.99, random family), with feature transforms applied to the head input f:
  +fix@c  : f' = c * f / ||f||                         (fixed norm; identical to followup_dose '+l2' at c)
  +ball@c : f' = f * min(1, c / ||f||)                 (ball projection: rescale only if ||f|| > c)
  +grow@c : f' = f * min(1, c(t) / ||f||), c(t) = c * (1 + t / TAU)   (slowly growing cap)
  +scale  : learned unbounded softplus scale (as in followup_norm)
  (none)  : unconstrained
Every LOG_EVERY updates (and at t = 0) the mean over all 40 states of ||f'|| and max |Q| are logged.

  python followup_growth.py --worker i --nworkers 3      (writes results/growth_part<i>.csv, results/growth_traj_part<i>.csv)
  python followup_growth.py --summarize                  (results/growth.csv, results/growth_traj.csv, results/growth_verdict.txt)
  python followup_growth.py --probe                      (seed 999 only: equivalence with followup_dose.run, timing, trajectories)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from r27_averager import Adam, make_mdp, softmax_rows  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
LR = 3e-3
C_GRID = [1.0, 8.0, 32.0]
TAU = 2000
TORSOS = ["topk", "dense"]
CONSTRAINED = ["fix", "ball", "grow"]
SEEDS_A = range(400, 420)             # fresh: 20 runs per constrained cell
SEEDS_B = range(400, 420)             # fresh: 20 runs per unconstrained arm
UNCONSTRAINED = ["dense", "topk", "sem_semi+scale"]
LOG_EVERY = 50
T_EARLY = 500                         # early-window end for the growth statistic G (pre-registered)
PREC_FACTOR = 2.0                     # feature-growth event: mean ||phi|| >= 2 x its t = 0 value


def run(arm, seed, gamma=0.99, lr=LR, T=20000, nS=40, nA=4, emb=16, H=64, L=8, V=8, B=64, N=5000, TOPK=8, log=True):
    rng = np.random.default_rng(seed)
    P, R, Qstar = make_mdp(rng, nS, nA, gamma); X = rng.standard_normal((nS, emb))
    ds = rng.dirichlet(np.ones(nS) * 0.5)
    S = rng.choice(nS, N, p=ds); A = rng.integers(0, nA, N)
    S2 = np.array([rng.choice(nS, p=P[s, a]) for s, a in zip(S, A)]); Rw = R[S, A]
    base, _, trc = arm.partition("+")
    tr, _, cs = trc.partition("@")
    c0 = float(cs) if cs else 0.0
    sem = base == "sem_semi"
    K = L * V if sem else H
    prm = dict(W1=rng.standard_normal((emb, H)) * np.sqrt(2 / emb), b1=np.zeros(H))
    W2 = rng.standard_normal((H, L * V)) * np.sqrt(1 / H)
    prm["Wh"] = rng.standard_normal((K, nA)) * 0.01
    if sem:
        prm["W2"] = W2
    if tr == "scale":
        prm["ws"] = np.zeros(H); prm["bs"] = np.array([0.5413])
    keys = ["W1", "b1", "Wh"] + (["W2"] if sem else []) + (["ws", "bs"] if tr == "scale" else [])
    params = [prm[k] for k in keys]
    opt = Adam(params, lr)
    bound = np.abs(R).max() / (1 - gamma)
    cap = [c0]

    def forward(x, p):
        h = x @ p["W1"] + p["b1"]
        cc = {}
        if base == "dense_ln":
            mu = h.mean(1, keepdims=True); sd = h.std(1, keepdims=True) + 1e-5
            un = (h - mu) / sd; z = np.maximum(un, 0); cc.update(un=un, sd=sd)
        else:
            z = np.maximum(h, 0)
        cc["h"] = h; cc["z"] = z
        if base == "topk":
            thr = np.sort(z, 1)[:, -TOPK][:, None]; mask = (z >= thr) & (z > 0); f = z * mask; cc["mask"] = mask
        elif sem:
            u = (z @ p["W2"]).reshape(len(x), L, V); phi = softmax_rows(u, 1.0).reshape(len(x), L * V); f = phi; cc["phi"] = phi
        else:
            f = z
        cc["f"] = f
        if tr == "scale":
            a_ = z @ p["ws"] + p["bs"][0]; s_ = np.logaddexp(0, a_); cc["a"] = a_; cc["s"] = s_; f = f * s_[:, None]
        elif tr == "fix":
            nr = np.sqrt((f ** 2).sum(1, keepdims=True)) + 1e-6; cc["nr"] = nr; f = c0 * f / nr
        elif tr in ("ball", "grow"):
            nr = np.sqrt((f ** 2).sum(1, keepdims=True)) + 1e-6; cc["nr"] = nr
            act = nr > cap[0]; cc["act"] = act
            f = np.where(act, cap[0] * f / nr, f)
        cc["fo"] = f
        return f @ p["Wh"], cc

    traj = []

    def log_point(t):
        Qa, cc = forward(X, prm)
        fin = np.isfinite(Qa).all() and np.isfinite(cc["fo"]).all()
        traj.append(dict(arm=arm, seed=seed, t=t, phi_norm=float(np.sqrt((cc["fo"] ** 2).sum(1)).mean()) if fin else np.inf,
                         raw_norm=float(np.sqrt((cc["f"] ** 2).sum(1)).mean()) if fin else np.inf,
                         q_max=float(np.abs(Qa).max()) if fin else np.inf, cap=cap[0] if tr in ("ball", "grow", "fix") else ""))

    if log:
        log_point(0)
    peak = 0.0; diverged = False
    for t in range(1, T + 1):
        if tr == "grow":
            cap[0] = c0 * (1 + (t - 1) / TAU)
        idx = rng.integers(0, N, B)
        s, a, s2, r = S[idx], A[idx], S2[idx], Rw[idx]
        y = r + gamma * forward(X[s2], prm)[0].max(1)
        qall, cc = forward(X[s], prm)
        e = (qall[np.arange(B), a] - y) / B
        fo = cc["fo"]; Wh = prm["Wh"]
        gWh = np.zeros_like(Wh); np.add.at(gWh.T, a, fo * e[:, None])
        dfo = Wh[:, a].T * e[:, None]
        g = {"Wh": gWh}
        if tr == "scale":
            f = cc["f"]; df = dfo * cc["s"][:, None]
            ds_ = (f * dfo).sum(1); da = ds_ / (1 + np.exp(-cc["a"]))
            g["ws"] = cc["z"].T @ da; g["bs"] = np.array([da.sum()])       # stop-gradient into the torso
        elif tr == "fix":
            f = cc["f"]; nr = cc["nr"]; fh = f / nr
            df = (c0 / nr) * (dfo - fh * (fh * dfo).sum(1, keepdims=True))
        elif tr in ("ball", "grow"):
            f = cc["f"]; nr = cc["nr"]; fh = f / nr
            df = np.where(cc["act"], (cap[0] / nr) * (dfo - fh * (fh * dfo).sum(1, keepdims=True)), dfo)
        else:
            df = dfo
        if sem:
            phi = cc["phi"]; dphi3 = df.reshape(B, L, V); phi3 = phi.reshape(B, L, V)
            du = (phi3 * (dphi3 - (phi3 * dphi3).sum(-1, keepdims=True))).reshape(B, L * V)
            g["W2"] = cc["z"].T @ du; dz = du @ prm["W2"].T
        elif base == "topk":
            dz = df * cc["mask"]
        else:
            dz = df
        if base == "dense_ln":
            un, sd = cc["un"], cc["sd"]; du_ = dz * (un > 0)
            dh = (du_ - du_.mean(1, keepdims=True) - un * (du_ * un).mean(1, keepdims=True)) / sd
        else:
            dh = dz * (cc["h"] > 0)
        g["W1"] = X[s].T @ dh; g["b1"] = dh.sum(0)
        opt.step(params, [g[k] for k in keys])
        if log and t % LOG_EVERY == 0:
            log_point(t)
        if t % 100 == 0 or t == T:
            Qa = forward(X, prm)[0]
            m = float(np.abs(Qa).max()) if np.isfinite(Qa).all() else np.inf
            peak = max(peak, m)
            if not np.isfinite(m) or m > 10 * bound:
                diverged = True; break
    Qa = forward(X, prm)[0]
    if diverged or not np.isfinite(Qa).all():
        err = np.inf; val = np.nan
    else:
        seen = np.zeros((nS, nA), bool); seen[S, A] = True
        err = float(np.sqrt(np.mean((Qa - Qstar)[seen] ** 2)))
        pi = Qa.argmax(1)
        Vpi = np.linalg.solve(np.eye(nS) - gamma * P[np.arange(nS), pi], R[np.arange(nS), pi])
        mn = Qstar.argmin(1); Vmin = np.linalg.solve(np.eye(nS) - gamma * P[np.arange(nS), mn], R[np.arange(nS), mn])
        val = float(np.mean((Vpi - Vmin) / (Qstar.max(1) - Vmin + 1e-9)))
    row = dict(arm=arm, torso=base, kind=tr or "none", c=c0 if cs else "", seed=seed, gamma=gamma, lr=lr, diverged=diverged,
               updates=t, peak_over_bound=peak / bound, bound=bound, q_rmse=err, normalized_value=val)
    for k, v in run_stats(traj, bound).items():
        row[k] = v
    return row, traj


def run_stats(traj, bound):
    """Pre-registered per-run statistics from the logged trajectory.
    G       = mean||phi||(t_e) / mean||phi||(0), t_e = T_EARLY, or the last finite logged point before T_EARLY if the run
              stopped earlier.
    t_phi   = first logged t with mean||phi|| >= PREC_FACTOR * mean||phi||(0)  ('' if never)
    t_q     = first logged t with max|Q| > bound = R_max / (1 - gamma)           ('' if never)"""
    if not traj:
        return {}
    phi0 = traj[0]["phi_norm"]
    early = [p for p in traj if p["t"] <= T_EARLY and np.isfinite(p["phi_norm"])]
    G = early[-1]["phi_norm"] / phi0
    t_phi = next((p["t"] for p in traj if p["phi_norm"] >= PREC_FACTOR * phi0), "")
    t_q = next((p["t"] for p in traj if p["q_max"] > bound), "")
    return dict(phi0=phi0, G=G, G_t=early[-1]["t"], t_phi=t_phi, t_q=t_q,
                phi_final=next((p["phi_norm"] for p in reversed(traj) if np.isfinite(p["phi_norm"])), np.nan))


def jobs():
    js = []
    for torso in TORSOS:
        for kind in CONSTRAINED:
            for c in C_GRID:
                js += [(f"{torso}+{kind}@{c:g}", sd) for sd in SEEDS_A]
    for arm in UNCONSTRAINED:
        js += [(arm, sd) for sd in SEEDS_B]
    return js


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]; neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def summarize():
    rows, traj = [], []
    for p in sorted(RESULTS.glob("growth_part*.csv")):
        rows += load_csv(p)
    for p in sorted(RESULTS.glob("growth_traj_part*.csv")):
        traj += load_csv(p)
    save_csv(RESULTS / "growth.csv", rows); save_csv(RESULTS / "growth_traj.csv", traj)
    rate = lambda rs: float(np.mean([r["diverged"] for r in rs])) if rs else float("nan")
    lines, det = [], []
    # K11
    cell = {}
    for torso in TORSOS:
        for kind in CONSTRAINED:
            for c in C_GRID:
                cell[(torso, kind, c)] = [r for r in rows if r["arm"] == f"{torso}+{kind}@{c:g}"]
        cell[(torso, "none", None)] = [r for r in rows if r["arm"] == torso]
    ball = {(t, c): rate(cell[(t, "ball", c)]) for t in TORSOS for c in C_GRID}
    grow = {(t, c): rate(cell[(t, "grow", c)]) for t in TORSOS for c in C_GRID}
    mb = float(np.mean(list(ball.values()))); mg = float(np.mean(list(grow.values())))
    a_ = max(ball.values()) <= 0.05
    b_ = mg - mb >= 0.20
    k11 = a_ and b_
    lines.append(f"K11 (a) every ball cell <= 0.05: max {max(ball.values()):.2f} {a_}; (b) mean grow - mean ball "
                 f"{mg:.3f} - {mb:.3f} = {mg - mb:.3f} >= 0.20 {b_} -> {k11}")
    mu = float(np.mean([rate(cell[(t, 'none', None)]) for t in TORSOS]))
    mf = float(np.mean([rate(cell[(t, 'fix', c)]) for t in TORSOS for c in C_GRID]))
    det.append(f"  reported: mean fixed {mf:.3f}, mean ball {mb:.3f}, mean grow {mg:.3f}, mean unconstrained (dense, topk) {mu:.3f}; "
               f"grow between fixed and unconstrained: {mf <= mg <= mu}")
    for torso in TORSOS:
        for kind in CONSTRAINED + ["none"]:
            for c in (C_GRID if kind != "none" else [None]):
                sub = cell[(torso, kind, c)]
                fin = [r["q_rmse"] for r in sub if np.isfinite(r["q_rmse"])]
                det.append(f"  {torso:5s} {kind:5s} c={'-' if c is None else f'{c:g}':3s} n={len(sub):2d} diverged {rate(sub):.2f}  "
                           f"median q_rmse {np.median(fin) if fin else float('nan'):7.2f}  median peak/bound "
                           f"{np.median([r['peak_over_bound'] for r in sub]):6.2f}  median phi0 {np.median([r['phi0'] for r in sub]):6.2f}  "
                           f"median final phi {np.nanmedian([r['phi_final'] for r in sub]):8.2f}  median G {np.median([r['G'] for r in sub]):.2f}")
    # K12
    ub = [r for r in rows if r["arm"] in UNCONSTRAINED]
    A = auc([r["G"] for r in ub], [r["diverged"] for r in ub])
    npos = sum(r["diverged"] for r in ub); nneg = len(ub) - npos
    dv = [r for r in ub if r["diverged"]]
    prec = [r["t_phi"] != "" and (r["t_q"] == "" or r["t_phi"] <= r["t_q"]) for r in dv]
    pf = float(np.mean(prec)) if prec else float("nan")
    enough = npos >= 5 and nneg >= 5
    k12 = enough and A >= 0.80 and pf >= 0.80
    lines.append(f"K12 unconstrained pool (dense, topk, sem_semi+scale; n={len(ub)}, diverged {npos}, stable {nneg}; >= 5 each {enough}): "
                 f"AUC of G = ||phi||({T_EARLY})/||phi||(0) for divergence {A:.3f} >= 0.80 {A >= 0.80}; precedence (t_phi <= t_q) in "
                 f"{sum(prec)}/{len(prec)} = {pf:.2f} of diverging runs >= 0.80 {pf >= 0.80} -> {k12}")
    for arm in UNCONSTRAINED:
        sub = [r for r in ub if r["arm"] == arm]
        d = [r for r in sub if r["diverged"]]; s_ = [r for r in sub if not r["diverged"]]
        pr = [r["t_phi"] != "" and (r["t_q"] == "" or r["t_phi"] <= r["t_q"]) for r in d]
        det.append(f"  {arm:15s} diverged {rate(sub):.2f}  AUC(G) within arm {auc([r['G'] for r in sub], [r['diverged'] for r in sub]):.3f}  "
                   f"median G diverged {np.median([r['G'] for r in d]) if d else float('nan'):.2f} / stable "
                   f"{np.median([r['G'] for r in s_]) if s_ else float('nan'):.2f}  precedence {sum(pr)}/{len(pr)}  "
                   f"median t_phi {np.median([r['t_phi'] for r in d if r['t_phi'] != '']) if any(r['t_phi'] != '' for r in d) else float('nan'):.0f}"
                   f"  median t_q {np.median([r['t_q'] for r in d if r['t_q'] != '']) if any(r['t_q'] != '' for r in d) else float('nan'):.0f}"
                   f"  stable runs ever with phi >= 2x: {sum(r['t_phi'] != '' for r in s_)}/{len(s_)}")
    verdict = True if (k11 and k12) else (None if (k11 or k12) else False)
    line = kill_test(verdict, " ".join(l for l in lines if l.startswith("K")))
    (RESULTS / "growth_verdict.txt").write_text(line + "\n" + "\n".join(lines + det) + "\n")
    print("\n".join(lines + det))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int, default=3)
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); sys.exit()
    if args.probe:   # seed 999 only, never used in the study
        from followup_dose import run as run_dose
        for arm in ("topk", "dense", "sem_semi+scale"):
            a = run_dose(arm, "random", 999, 0.99, LR, T=1500); b, _ = run(arm, 999, T=1500)
            print("equivalence (unconstrained)", arm, a["peak_over_bound"] == b["peak_over_bound"], a["q_rmse"] == b["q_rmse"])
        a = run_dose("topk+l2", "random", 999, 0.99, LR, c=8.0, T=1500); b, _ = run("topk+fix@8", 999, T=1500)
        print("equivalence fix@8 vs l2 c=8", a["peak_over_bound"] == b["peak_over_bound"], a["q_rmse"] == b["q_rmse"])
        for arm in ("topk", "dense", "sem_semi+scale", "topk+ball@8", "topk+grow@1"):
            t0 = time.time(); r, tj = run(arm, 999)
            print(f"{arm}: diverged {r['diverged']} updates {r['updates']} G {r['G']:.2f} t_phi {r['t_phi']} t_q {r['t_q']} [{time.time() - t0:.1f}s]")
            print("   ", " ".join(f"{p['t']}:{p['phi_norm']:.1f}/{p['q_max']:.0f}" for p in tj if p["t"] in (0, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000) or p is tj[-1]))
        sys.exit()
    js = jobs()[args.worker::args.nworkers]
    rows, trajs = [], []; t0 = time.time()
    for i, (arm, sd) in enumerate(js):
        r, tj = run(arm, sd)
        rows.append(r); trajs += tj
        print(f"[{i + 1}/{len(js)}] {arm} seed {sd}: diverged {r['diverged']} updates {r['updates']} G {r['G']:.2f} [{time.time() - t0:.0f}s]", flush=True)
        if (i + 1) % 10 == 0 or i + 1 == len(js):
            save_csv(RESULTS / f"growth_part{args.worker}.csv", rows); save_csv(RESULTS / f"growth_traj_part{args.worker}.csv", trajs)

"""R27 follow-up 2: dose-response in the feature norm, and target networks.

Same learner as followup_norm.py (semi-gradient offline Q-learning, linear head, Adam, 20 000 updates, gamma = 0.99),
with two extensions:
  +l2@c : f' = c * f / ||f||, a FIXED (not learned) norm c. Dose part: torsos topk and sem_semi, c in C_GRID.
  tgt=N : bootstrap target from a frozen copy of all parameters, hard-copied every N updates (0 = no target network).

  python followup_dose.py --part dose --torso <topk|sem_semi>      (writes results/dose_dose_<torso>.csv)
  python followup_dose.py --part target --arms <a,b,...>            (writes results/dose_target_<first arm>.csv)
  python followup_dose.py --summarize                               (results/dose.csv, results/dose_verdict.txt)
  python followup_dose.py --probe                                   (seed 999 only: equivalence with followup_norm.run, timing)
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
from followup_norm import ring_env  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
C_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
DOSE_SEEDS = range(200, 210)          # fresh: pilot used 0-9, follow-up 1 used 0-9 (ring) and 100-109 (random)
TARGET_SEEDS = range(300, 310)        # fresh
LRS = (1e-3, 3e-3)
TGT_N = 500
BOUNDED = ["dense_ln", "sem_semi", "topk+l2", "dense+l2"]
UNBOUNDED = ["dense", "topk", "sem_semi+scale", "dense_ln+scale"]
FU1_UNBOUNDED_MEAN = (0.65 + 0.60 + 1.00 + 0.30) / 4   # follow-up 1, random family, no target network (reference only)


def run(arm, env, seed, gamma, lr, c=4.0, tgt=0, T=20000, nS=40, nA=4, emb=16, H=64, L=8, V=8, B=64, N=5000, TOPK=8):
    """followup_norm.run generalised to a fixed L2 norm c and an optional hard-updated target network.
    With c = 4 and tgt = 0 it reproduces followup_norm.run(arm, env, seed - 100) for env='random' (checked by --probe)."""
    rng = np.random.default_rng(seed)
    if env == "random":
        P, R, Qstar = make_mdp(rng, nS, nA, gamma); X = rng.standard_normal((nS, emb))
    else:
        P, R, Qstar, X = ring_env(rng, nS, nA, gamma)
    ds = rng.dirichlet(np.ones(nS) * 0.5)
    S = rng.choice(nS, N, p=ds); A = rng.integers(0, nA, N)
    S2 = np.array([rng.choice(nS, p=P[s, a]) for s, a in zip(S, A)]); Rw = R[S, A]
    base, _, tr = arm.partition("+")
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
    tprm = {k: v.copy() for k, v in prm.items()} if tgt else prm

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
        elif tr == "l2":
            nr = np.sqrt((f ** 2).sum(1, keepdims=True)) + 1e-6; cc["nr"] = nr; f = c * f / nr
        cc["fo"] = f
        return f @ p["Wh"], cc

    peak = 0.0; diverged = False
    for t in range(1, T + 1):
        idx = rng.integers(0, N, B)
        s, a, s2, r = S[idx], A[idx], S2[idx], Rw[idx]
        y = r + gamma * forward(X[s2], tprm)[0].max(1)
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
        elif tr == "l2":
            f = cc["f"]; nr = cc["nr"]; fh = f / nr
            df = (c / nr) * (dfo - fh * (fh * dfo).sum(1, keepdims=True))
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
        if tgt and t % tgt == 0:
            for k in keys:
                tprm[k][...] = prm[k]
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
    return dict(arm=arm, c=c if tr == "l2" else "", tgt=tgt, env=env, seed=seed, gamma=gamma, lr=lr, diverged=diverged,
                updates=t, peak_over_bound=peak / bound, bound=bound, q_rmse=err, normalized_value=val)


def c_reach(lr, bound=100.0, K=64, T=20000, adam_max=0.1 / np.sqrt(0.001)):
    """Necessary condition for divergence with unit-norm features times c: |Q| <= c * ||w_head|| and each head
    coordinate moves at most adam_max * lr per Adam step (Kingma & Ba bound, (1-b1)/sqrt(1-b2) = 3.16), so
    |Q| <= c * sqrt(K) * adam_max * lr * T (+ init ~0.08 c). Divergence (|Q| > 10 * bound) is impossible for c below this.
    With adam_max = 1 (typical Adam step ~ lr) it is a heuristic, not a bound."""
    return 10 * bound / (np.sqrt(K) * adam_max * lr * T)


def summarize():
    rows = []
    for p in sorted(RESULTS.glob("dose_dose_*.csv")) + sorted(RESULTS.glob("dose_target_*.csv")):
        rows += load_csv(p)
    save_csv(RESULTS / "dose.csv", rows)
    lines, det = [], []
    rate = lambda rs: float(np.mean([r["diverged"] for r in rs])) if rs else float("nan")
    # K9: dose-response
    k9 = True
    for torso in ("topk", "sem_semi"):
        rs = [r for r in rows if r.get("part") == "dose" and r["arm"] == f"{torso}+l2"]
        dv = [rate([r for r in rs if r["c"] == cval]) for cval in C_GRID]
        mono = all(dv[i + 1] >= dv[i] - 0.10 for i in range(len(dv) - 1))
        trans = dv[0] <= 0.05 and dv[-1] >= 0.50
        crit = next((cval for cval, d in zip(C_GRID, dv) if d >= 0.50), None)
        k9 = k9 and mono and trans
        lines.append(f"K9 {torso}+l2@c: divergence " + " ".join(f"c={cval:g}:{d:.2f}" for cval, d in zip(C_GRID, dv))
                     + f"; monotone (each step >= previous - 0.10) {mono}; c=0.5 <= 0.05 and c=16 >= 0.50 {trans}; critical c (first >= 0.50) {crit}")
        for lr in LRS:
            dl = [rate([r for r in rs if r["c"] == cval and r["lr"] == lr]) for cval in C_GRID]
            below = [d for cval, d in zip(C_GRID, dl) if cval < c_reach(lr)]
            det.append(f"  {torso} lr={lr:g}: " + " ".join(f"c={cval:g}:{d:.2f}" for cval, d in zip(C_GRID, dl))
                       + f"  (rigorous c_reach {c_reach(lr):.2f}: max divergence below it {max(below) if below else float('nan'):.2f};"
                       f" heuristic c_reach {c_reach(lr, adam_max=1.0):.2f})")
        for cval in C_GRID:
            sub = [r for r in rs if r["c"] == cval]
            fin = [r["q_rmse"] for r in sub if np.isfinite(r["q_rmse"])]
            det.append(f"  {torso}+l2 c={cval:<4g} diverged {rate(sub):.2f}  median q_rmse {np.median(fin) if fin else float('nan'):7.2f}  "
                       f"median peak/bound {np.median([r['peak_over_bound'] for r in sub]):.2f}  median updates {np.median([r['updates'] for r in sub]):.0f}")
    lines.append(f"K9 -> {k9}")
    # K10: target networks
    tr = [r for r in rows if r.get("part") == "target"]
    d_t = {a: rate([r for r in tr if r["arm"] == a and r["tgt"] == TGT_N]) for a in BOUNDED + UNBOUNDED}
    d_0 = {a: rate([r for r in tr if r["arm"] == a and r["tgt"] == 0]) for a in UNBOUNDED}
    mb = float(np.mean([d_t[a] for a in BOUNDED])); mu_t = float(np.mean([d_t[a] for a in UNBOUNDED]))
    mu_0 = float(np.mean([d_0[a] for a in UNBOUNDED]))
    i_ = max(d_t[a] for a in BOUNDED) <= 0.05
    ii = mu_t - mb >= 0.20
    iii = mu_t <= mu_0 - 0.10
    k10 = i_ and ii and iii
    lines.append(f"K10 target net (hard copy every {TGT_N}): (i) every bounded arm <= 0.05: max {max(d_t[a] for a in BOUNDED):.2f} {i_}; "
                 f"(ii) gap mean unbounded - mean bounded {mu_t:.3f} - {mb:.3f} = {mu_t - mb:.3f} >= 0.20 {ii}; "
                 f"(iii) mean unbounded with target {mu_t:.3f} <= without (same seeds) {mu_0:.3f} - 0.10 {iii} -> {k10}")
    for a in BOUNDED + UNBOUNDED:
        for tg in (0, TGT_N):
            sub = [r for r in tr if r["arm"] == a and r["tgt"] == tg]
            if not sub:
                continue
            fin = [r["q_rmse"] for r in sub if np.isfinite(r["q_rmse"])]
            det.append(f"  target {a:15s} {'bounded' if a in BOUNDED else 'UNBOUND':7s} tgt={tg:<4d} diverged {rate(sub):.2f}  median q_rmse "
                       f"{np.median(fin) if fin else float('nan'):7.2f}  median value {np.nanmedian([r['normalized_value'] for r in sub]):.3f}  "
                       f"median peak/bound {np.median([r['peak_over_bound'] for r in sub]):.2f}")
    verdict = True if (k9 and k10) else (None if (k9 or k10) else False)
    line = kill_test(verdict, " ".join(l for l in lines if l.startswith("K")))
    (RESULTS / "dose_verdict.txt").write_text(line + "\n" + "\n".join(lines + det) + "\n")
    print("\n".join(lines + det))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part"); ap.add_argument("--torso"); ap.add_argument("--arms")
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); sys.exit()
    if args.probe:   # seed 999 only, never used in the study
        from followup_norm import run as run_norm
        for arm in ("topk+l2", "sem_semi+scale", "dense_ln"):
            a = run_norm(arm, "random", 999, 0.99, 3e-3, T=1500); b = run(arm, "random", 1099, 0.99, 3e-3, c=4.0, T=1500)
            print("equivalence", arm, a["peak_over_bound"] == b["peak_over_bound"], a["q_rmse"] == b["q_rmse"])
        t0 = time.time(); r = run("topk+l2", "random", 999, 0.99, 1e-3, c=1.0, tgt=TGT_N)
        print(f"timing full run topk+l2 c=1 tgt={TGT_N}: {time.time() - t0:.1f}s")
        sys.exit()
    rows = []; t0 = time.time()
    if args.part == "dose":
        arm = f"{args.torso}+l2"
        for cval in C_GRID:
            for lr in LRS:
                for sd in DOSE_SEEDS:
                    rows.append(dict(part="dose", **run(arm, "random", sd, 0.99, lr, c=cval)))
            sub = [r for r in rows if r["c"] == cval]
            print(f"dose {arm} c={cval:g}: diverged {np.mean([r['diverged'] for r in sub]):.2f} [{time.time() - t0:.0f}s]", flush=True)
        save_csv(RESULTS / f"dose_dose_{args.torso}.csv", rows)
    else:
        arms = args.arms.split(",")
        for arm in arms:
            for tg in ((0, TGT_N) if arm in UNBOUNDED else (TGT_N,)):
                sub = []
                for lr in LRS:
                    for sd in TARGET_SEEDS:
                        sub.append(dict(part="target", **run(arm, "random", sd, 0.99, lr, tgt=tg)))
                rows += sub
                print(f"target {arm} tgt={tg}: diverged {np.mean([r['diverged'] for r in sub]):.2f} [{time.time() - t0:.0f}s]", flush=True)
            save_csv(RESULTS / f"dose_target_{arms[0].replace('+', '_')}.csv", rows)

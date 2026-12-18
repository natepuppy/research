"""R27 follow-up: is it the norm bound? Manipulate feature normalisation inside each architecture.

Head input f (ReLU features for dense/LN/top-k, simplex features for SEM), then an optional transform:
  +scale : f' = s(x) * f,  s = softplus(z . w_s + b_s) learned and unbounded (input z = torso hidden, stop-gradient)
  +l2    : f' = c * f / ||f||,  c = 4   (a hard norm bound)
Linear Q head, semi-gradient offline Q-learning, no target network, Adam, as in the pilot's part 3.

Environment families: 'random' (pilot generator, fresh seeds 100+) and 'ring' (chosen before running: 40 states on a
ring, actions -1/+1/stay/jump-to-fixed-random-state, slip 0.2, smooth rewards plus a goal, 16-d Fourier state features).

  python followup_norm.py --arm <arm> --env <random|ring>   (one process per arm/env; writes results/norm_<env>_<arm>.csv)
  python followup_norm.py --summarize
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
NORMALISED = ["dense_ln", "sem_semi", "topk+l2", "dense+l2"]
UNNORMALISED = ["dense", "topk", "sem_semi+scale", "dense_ln+scale"]
ARMS = NORMALISED + UNNORMALISED
C_L2 = 4.0


def ring_env(rng, nS, nA, gamma):
    jump = rng.integers(0, nS, nS)
    P = np.zeros((nS, nA, nS))
    for s in range(nS):
        dests = [(s - 1) % nS, (s + 1) % nS, s, jump[s]]
        for a in range(nA):
            P[s, a, dests[a]] += 0.8
            for d_ in dests:
                P[s, a, d_] += 0.05
    th = 2 * np.pi * np.arange(nS) / nS
    base = 0.5 * np.sin(th + rng.uniform(0, 2 * np.pi)) + 0.3 * np.cos(2 * th + rng.uniform(0, 2 * np.pi))
    R = np.repeat(base[:, None], nA, 1) + 0.1 * rng.standard_normal((nS, nA))
    R[rng.integers(0, nS), :] += 1.0
    R = np.clip(R, -1, 1)
    Q = np.zeros((nS, nA))
    for _ in range(5000):
        Q = R + gamma * P @ Q.max(1)
    X = np.concatenate([np.stack([np.cos(k * th), np.sin(k * th)], 1) for k in range(1, 9)], 1)
    return P, R, Q, X


def run(arm, env, seed, gamma, lr, T=20000, nS=40, nA=4, emb=16, H=64, L=8, V=8, B=64, N=5000, TOPK=8):
    rng = np.random.default_rng(seed + (100 if env == "random" else 0))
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
    W1 = rng.standard_normal((emb, H)) * np.sqrt(2 / emb); b1 = np.zeros(H)
    W2 = rng.standard_normal((H, L * V)) * np.sqrt(1 / H)
    Wh = rng.standard_normal((K, nA)) * 0.01
    ws = np.zeros(H); bs = np.array([0.5413])          # softplus(0.5413) = 1
    params = [W1, b1, Wh] + ([W2] if sem else []) + ([ws, bs] if tr == "scale" else [])
    opt = Adam(params, lr)
    bound = np.abs(R).max() / (1 - gamma)

    def forward(x):
        h = x @ W1 + b1
        c = {}
        if base == "dense_ln":
            mu = h.mean(1, keepdims=True); sd = h.std(1, keepdims=True) + 1e-5
            un = (h - mu) / sd; z = np.maximum(un, 0); c.update(un=un, sd=sd)
        else:
            z = np.maximum(h, 0)
        c["h"] = h; c["z"] = z
        if base == "topk":
            thr = np.sort(z, 1)[:, -TOPK][:, None]; mask = (z >= thr) & (z > 0); f = z * mask; c["mask"] = mask
        elif sem:
            u = (z @ W2).reshape(len(x), L, V); phi = softmax_rows(u, 1.0).reshape(len(x), L * V); f = phi; c["phi"] = phi
        else:
            f = z
        c["f"] = f
        if tr == "scale":
            a_ = z @ ws + bs[0]; s_ = np.logaddexp(0, a_); c["a"] = a_; c["s"] = s_; f = f * s_[:, None]
        elif tr == "l2":
            nr = np.sqrt((f ** 2).sum(1, keepdims=True)) + 1e-6; c["nr"] = nr; f = C_L2 * f / nr
        c["fo"] = f
        return f @ Wh, c

    peak = 0.0; diverged = False
    for t in range(1, T + 1):
        idx = rng.integers(0, N, B)
        s, a, s2, r = S[idx], A[idx], S2[idx], Rw[idx]
        y = r + gamma * forward(X[s2])[0].max(1)
        qall, c = forward(X[s])
        e = (qall[np.arange(B), a] - y) / B
        fo = c["fo"]
        gWh = np.zeros_like(Wh); np.add.at(gWh.T, a, fo * e[:, None])
        dfo = Wh[:, a].T * e[:, None]
        grads_extra = []
        if tr == "scale":
            f = c["f"]; df = dfo * c["s"][:, None]
            ds_ = (f * dfo).sum(1); da = ds_ / (1 + np.exp(-c["a"]))
            grads_extra = [c["z"].T @ da, np.array([da.sum()])]       # stop-gradient into the torso
        elif tr == "l2":
            f = c["f"]; nr = c["nr"]; fh = f / nr
            df = (C_L2 / nr) * (dfo - fh * (fh * dfo).sum(1, keepdims=True))
        else:
            df = dfo
        if sem:
            phi = c["phi"]; dphi3 = df.reshape(B, L, V); phi3 = phi.reshape(B, L, V)
            du = (phi3 * (dphi3 - (phi3 * dphi3).sum(-1, keepdims=True))).reshape(B, L * V)
            gW2 = c["z"].T @ du; dz = du @ W2.T
        elif base == "topk":
            dz = df * c["mask"]
        else:
            dz = df
        if base == "dense_ln":
            un, sd = c["un"], c["sd"]; du_ = dz * (un > 0)
            dh = (du_ - du_.mean(1, keepdims=True) - un * (du_ * un).mean(1, keepdims=True)) / sd
        else:
            dh = dz * (c["h"] > 0)
        grads = [X[s].T @ dh, dh.sum(0), gWh] + ([gW2] if sem else []) + grads_extra
        opt.step(params, grads)
        if t % 100 == 0 or t == T:
            Qa = forward(X)[0]
            m = float(np.abs(Qa).max()) if np.isfinite(Qa).all() else np.inf
            peak = max(peak, m)
            if not np.isfinite(m) or m > 10 * bound:
                diverged = True; break
    Qa = forward(X)[0]
    if diverged or not np.isfinite(Qa).all():
        err = np.inf; val = np.nan
    else:
        seen = np.zeros((nS, nA), bool); seen[S, A] = True
        err = float(np.sqrt(np.mean((Qa - Qstar)[seen] ** 2)))
        pi = Qa.argmax(1)
        Vpi = np.linalg.solve(np.eye(nS) - gamma * P[np.arange(nS), pi], R[np.arange(nS), pi])
        mn = Qstar.argmin(1); Vmin = np.linalg.solve(np.eye(nS) - gamma * P[np.arange(nS), mn], R[np.arange(nS), mn])
        val = float(np.mean((Vpi - Vmin) / (Qstar.max(1) - Vmin + 1e-9)))
    return dict(arm=arm, env=env, seed=seed, gamma=gamma, lr=lr, diverged=diverged, peak_over_bound=peak / bound, q_rmse=err, normalized_value=val)


def summarize():
    rows = []
    for p in sorted(RESULTS.glob("norm_*.csv")):
        rows += load_csv(p)
    lines = []
    div = {(e, a): float(np.mean([r["diverged"] for r in rows if r["env"] == e and r["arm"] == a])) for e in ("random", "ring") for a in ARMS
           if any(r["env"] == e and r["arm"] == a for r in rows)}
    ok = sum(div[("random", a)] <= 0.05 for a in NORMALISED) + sum(div[("random", a)] >= 0.20 for a in UNNORMALISED)
    k7 = ok >= 7
    lines.append(f"K7 random family: {ok}/8 arms on the predicted side (normalised <= 5 %, unnormalised >= 20 %) (>=7) -> {k7}")
    ring_un = [div[("ring", a)] for a in UNNORMALISED]; ring_no = [div[("ring", a)] for a in NORMALISED]
    if max(ring_un) < 0.10:
        k8 = None; lines.append(f"K8 ring family uninformative: no unnormalised arm diverged in >= 10 % (max {max(ring_un):.2f})")
    else:
        k8 = max(ring_no) < min(ring_un)
        lines.append(f"K8 ring family: max normalised divergence {max(ring_no):.2f} < min unnormalised {min(ring_un):.2f} -> {k8}")
    for e in ("random", "ring"):
        for a in ARMS:
            rs = [r for r in rows if r["env"] == e and r["arm"] == a]
            if not rs:
                continue
            fin = [r["q_rmse"] for r in rs if np.isfinite(r["q_rmse"])]
            lines.append(f"  {e:6s} {a:15s} {'norm' if a in NORMALISED else 'UNNORM':6s} diverged {div[(e, a)]:.2f}  median q_rmse {np.median(fin) if fin else float('nan'):7.2f}  "
                         f"median value {np.nanmedian([r['normalized_value'] for r in rs]):.3f}  median peak/bound {np.median([r['peak_over_bound'] for r in rs]):.2f}")
    verdict = True if (k7 and k8 is not False) else (None if (k7 or k8) else False)
    line = kill_test(verdict, " ".join(l for l in lines if l.startswith("K")))
    (RESULTS / "norm_verdict.txt").write_text(line + "\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm"); ap.add_argument("--env", default="random"); ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); sys.exit()
    if args.smoke:
        for e in ("random", "ring"):
            for a in ARMS:
                r = run(a, e, 0, 0.99, 3e-3, T=1500); print(e, a, r["diverged"], round(r["peak_over_bound"], 2), r["q_rmse"])
        sys.exit()
    rows = []; t0 = time.time()
    for lr in (1e-3, 3e-3):
        for sd in range(10):
            rows.append(run(args.arm, args.env, sd, 0.99, lr))
    save_csv(RESULTS / f"norm_{args.env}_{args.arm.replace('+', '_')}.csv", rows)
    print(f"{args.env} {args.arm}: diverged {np.mean([r['diverged'] for r in rows]):.2f} [{time.time() - t0:.0f}s]")

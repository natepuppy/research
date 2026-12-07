"""R28: Under function approximation a shaping potential is a feature with its coefficient fixed at 1.

Linear TD with features F, projection Pi = F (F^T D F)^{-1} F^T D, potential p, shaped reward r + g P p - p.
The implied estimate z = (shaped estimate) + p satisfies  z = Pi T z + (I - Pi) p, so
        z - Q  =  (I - g Pi P)^{-1} (I - Pi) (p - Q)          (policy evaluation, exact)
Shaping helps iff it removes unrepresentable structure from Q, hurts iff it adds some. p = Q gives z = Q exactly
even when Q is not representable; p = Q + unrepresentable noise is worse than no shaping.

  --linear   part 1: sampled semi-gradient TD vs the closed form (policy evaluation)
  --control  part 2: linear fitted Q iteration; greedy suboptimality vs the residual |(I-Pi)(Q*-p)|_D
  --deep     part 3: MLP fitted Q iteration on a gridworld; ordering of potentials vs supervised residual of Q*-p
  --smoke, --summarize
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


# ============================================================================ part 1: linear policy evaluation
def stationary(P):
    w, v = np.linalg.eig(P.T)
    mu = np.real(v[:, np.argmin(abs(w - 1))]); return mu / mu.sum()


def potentials_eval(V, Pi, rng, n):
    """named potentials: scale of noise relative to the std of V."""
    s = V.std()
    xi = rng.standard_normal(n); xi_perp = xi - Pi @ xi; xi_perp *= s / xi_perp.std()
    out = {"none": np.zeros(n), "V": V.copy(), "half_V": 0.5 * V, "smooth_V": Pi @ V}
    for eta in (0.25, 0.5, 1.0, 2.0):
        out[f"V+noise{eta}"] = V + eta * xi_perp
        out[f"noise{eta}"] = eta * xi_perp
    return out


def run_linear(n_inst, T, log, n=30, d=6, g=0.95):
    rows = []
    for inst in range(n_inst):
        rng = np.random.default_rng(inst)
        P = rng.dirichlet(np.ones(n) * 0.3, size=n); r = rng.uniform(-1, 1, n)
        mu = stationary(P); F = rng.standard_normal((n, d)) / np.sqrt(d)
        V = np.linalg.solve(np.eye(n) - g * P, r)
        D = np.diag(mu); Pi = F @ np.linalg.solve(F.T @ D @ F, F.T @ D)
        pots = potentials_eval(V, Pi, rng, n)
        names = list(pots)
        Pm = np.stack([pots[k] for k in names])                       # m x n
        pred = V + np.linalg.solve(np.eye(n) - g * Pi @ P, ((np.eye(n) - Pi) @ (Pm - V).T)).T
        # sampled on-policy semi-gradient TD(0), step 1/(1+t/1000)^0.6 * a0, Polyak-averaged over last half
        m = len(names); w = np.zeros((m, d)); wbar = np.zeros((m, d)); nb = 0
        s = rng.choice(n, size=m, p=mu)
        for t in range(T):
            s2 = np.array([rng.choice(n, p=P[x]) for x in s])
            rs = r[s] + g * Pm[np.arange(m), s2] - Pm[np.arange(m), s]
            delta = rs + g * np.einsum("md,md->m", F[s2], w) - np.einsum("md,md->m", F[s], w)
            a = 0.5 / (1 + t / 2000) ** 0.6
            w += a * delta[:, None] * F[s]
            if t >= T // 2:
                wbar += w; nb += 1
            s = s2
        z = (F @ (wbar / nb).T).T + Pm
        for i, k in enumerate(names):
            e_meas = float(np.sqrt(mu @ (z[i] - V) ** 2)); e_pred = float(np.sqrt(mu @ (pred[i] - V) ** 2))
            resid = float(np.sqrt(mu @ ((np.eye(n) - Pi) @ (V - Pm[i])) ** 2))
            rows.append(dict(inst=inst, potential=k, err_measured=e_meas, err_predicted=e_pred, residual=resid,
                             gap_to_pred=float(np.sqrt(mu @ (z[i] - pred[i]) ** 2))))
        log(f"  linear inst {inst}: none {rows[-len(names)]['err_measured']:.3f}/{rows[-len(names)]['err_predicted']:.3f}  "
            f"V {rows[-len(names) + 1]['err_measured']:.3f}/{rows[-len(names) + 1]['err_predicted']:.3f}")
    save_csv(RESULTS / "linear.csv", rows)
    return rows


# ============================================================================ part 2: linear control (fitted Q iteration)
def run_control(n_inst, log, n=30, nA=3, d=24, g=0.95, iters=300):
    rows = []
    for inst in range(n_inst):
        rng = np.random.default_rng(1000 + inst)
        P = rng.dirichlet(np.ones(n) * 0.3, size=(n, nA)); R = rng.uniform(-1, 1, (n, nA))
        Q = np.zeros((n, nA))
        for _ in range(3000):
            Q = R + g * P @ Q.max(1)
        Vs = Q.max(1)
        F = rng.standard_normal((n * nA, d)) / np.sqrt(d)              # state-action features
        mu = np.full(n * nA, 1.0 / (n * nA)); D = np.diag(mu)           # full-coverage uniform data
        Pi = F @ np.linalg.solve(F.T @ D @ F + 1e-8 * np.eye(d), F.T @ D)
        Pi_s = None
        s_std = Vs.std()
        xi = rng.standard_normal(n)
        lift = lambda v: np.repeat(v, nA)
        xi_perp_sa = lift(xi) - Pi @ lift(xi)
        pots = {"none": np.zeros(n), "V*": Vs, "half_V*": 0.5 * Vs}
        for eta in (0.25, 0.5, 1.0, 2.0):
            pots[f"V*+noise{eta}"] = Vs + eta * s_std * xi / xi.std()
            pots[f"noise{eta}"] = eta * s_std * xi / xi.std()
        res = {}; pi_none = None
        for k, p in pots.items():
            Rs = R + g * P @ p - p[:, None]
            w = np.zeros(d); ok = True
            for _ in range(iters):
                Qh = (F @ w).reshape(n, nA)
                y = (Rs + g * P @ Qh.max(1)).ravel()
                w = np.linalg.solve(F.T @ D @ F + 1e-8 * np.eye(d), F.T @ D @ y)
                if not np.isfinite(w).all() or np.abs(w).max() > 1e8:
                    ok = False; break
            Qh = (F @ w).reshape(n, nA)
            pi = Qh.argmax(1)
            Vpi = np.linalg.solve(np.eye(n) - g * P[np.arange(n), pi], R[np.arange(n), pi])
            subopt = float(np.mean(Vs - Vpi)) if ok else np.nan
            resid = float(np.sqrt(mu @ ((np.eye(n * nA) - Pi) @ (Q.ravel() - lift(p))) ** 2))
            if k == "none":
                pi_none = pi.copy()
            rows.append(dict(inst=inst, potential=k, converged=ok, subopt=subopt, residual=resid,
                             frac_actions_changed=float(np.mean(pi != pi_none)),
                             q_err=float(np.sqrt(np.mean((Qh + p[:, None] - Q) ** 2))) if ok else np.nan))
        sub = [r for r in rows if r["inst"] == inst]
        log(f"  control inst {inst}: " + " ".join(f"{r['potential']}:{r['subopt']:.2f}" for r in sub))
    save_csv(RESULTS / "control.csv", rows)
    return rows


# ============================================================================ part 3: deep (MLP FQI on a gridworld)
def grid(Nx=10, g=0.9):
    S = [(x, y) for x in range(Nx) for y in range(Nx)]
    idx = {s: i for i, s in enumerate(S)}
    goal = (Nx - 1, Nx - 1)
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    nS = len(S); nA = 4
    nxt = np.zeros((nS, nA), int); R = np.zeros((nS, nA)); term = np.zeros((nS, nA))
    for s in S:
        for a, (dx, dy) in enumerate(moves):
            t = (min(max(s[0] + dx, 0), Nx - 1), min(max(s[1] + dy, 0), Nx - 1))
            nxt[idx[s], a] = idx[t]
            if t == goal and s != goal:
                R[idx[s], a] = 1.0; term[idx[s], a] = 1.0
            if s == goal:
                term[idx[s], a] = 1.0; nxt[idx[s], a] = idx[s]
    Q = np.zeros((nS, nA))
    for _ in range(500):
        Q = R + g * (1 - term) * Q.max(1)[nxt]
    X = np.array([[x / (Nx - 1), y / (Nx - 1)] for x, y in S]) * 2 - 1
    return X, nxt, R, term, Q, np.array(S), idx[goal]


def deep_potentials(Q, Sxy, goal_i, Nx):
    V = Q.max(1); V[goal_i] = 0.0
    checker = np.where((Sxy[:, 0] + Sxy[:, 1]) % 2 == 0, 1.0, -1.0)
    manh = -(np.abs(Sxy[:, 0] - (Nx - 1)) + np.abs(Sxy[:, 1] - (Nx - 1))) / (2 * (Nx - 1))
    c = 0.25 * V.std() * 4
    return {"none": 0 * V, "V*": V, "manhattan": manh, "V*+checker": V + c * checker,
            "checker": c * checker, "V*+smooth": V + c * (Sxy[:, 0] / (Nx - 1) - 0.5)}


def mlp_init(rng, R, din, H, dout):
    return [rng.standard_normal((R, din, H)) * np.sqrt(2 / din), np.zeros((R, H)),
            rng.standard_normal((R, H, H)) * np.sqrt(2 / H), np.zeros((R, H)),
            rng.standard_normal((R, H, dout)) * np.sqrt(1 / H) * 0.1, np.zeros((R, dout))]


def mlp_fwd(Pr, X):
    W1, b1, W2, b2, W3, b3 = Pr
    h1 = np.einsum("ni,rih->rnh", X, W1) + b1[:, None]; z1 = np.maximum(h1, 0)
    h2 = np.einsum("rnh,rhk->rnk", z1, W2) + b2[:, None]; z2 = np.maximum(h2, 0)
    return np.einsum("rnk,rka->rna", z2, W3) + b3[:, None], (h1, z1, h2, z2)


def mlp_fit(Pr, X, Y, steps, lr, adam):
    """full-batch MSE regression of all runs (R x n x A targets)."""
    W1, b1, W2, b2, W3, b3 = Pr
    n = X.shape[0]
    for _ in range(steps):
        out, (h1, z1, h2, z2) = mlp_fwd(Pr, X)
        e = (out - Y) / n
        g3 = np.einsum("rnk,rna->rka", z2, e); gb3 = e.sum(1)
        d2 = np.einsum("rna,rka->rnk", e, W3) * (h2 > 0)
        g2 = np.einsum("rnh,rnk->rhk", z1, d2); gb2 = d2.sum(1)
        d1 = np.einsum("rnk,rhk->rnh", d2, W2) * (h1 > 0)
        g1 = np.einsum("ni,rnh->rih", X, d1); gb1 = d1.sum(1)
        adam_step(Pr, [g1, gb1, g2, gb2, g3, gb3], adam, lr)
    return float(np.mean((mlp_fwd(Pr, X)[0] - Y) ** 2))


def adam_step(Pr, G, st, lr):
    st["t"] += 1; t = st["t"]
    for i, (p, gr) in enumerate(zip(Pr, G)):
        st["m"][i] = 0.9 * st["m"][i] + 0.1 * gr; st["v"][i] = 0.999 * st["v"][i] + 0.001 * gr * gr
        p -= lr * (st["m"][i] / (1 - 0.9 ** t)) / (np.sqrt(st["v"][i] / (1 - 0.999 ** t)) + 1e-8)


def new_adam(Pr):
    return {"t": 0, "m": [np.zeros_like(p) for p in Pr], "v": [np.zeros_like(p) for p in Pr]}


def run_deep(seeds, log, Nx=10, g=0.9, H=64, iters=40, steps=200, lr=3e-3):
    X, nxt, R, term, Q, Sxy, goal_i = grid(Nx, g)
    pots = deep_potentials(Q, Sxy, goal_i, Nx)
    names = list(pots); m = len(names); Rn = m * seeds
    nS = X.shape[0]
    Pm = np.repeat(np.stack([pots[k] for k in names]), seeds, 0)          # Rn x nS
    V = Q.max(1)
    # supervised predictor: fit Q* - p with the same net and the same total steps
    rng = np.random.default_rng(7)
    Pr = mlp_init(rng, Rn, 2, H, 4); st = new_adam(Pr)
    sup = mlp_fit(Pr, X, Q[None] - Pm[:, :, None], iters * steps, lr, st)
    sup_res = np.mean((mlp_fwd(Pr, X)[0] - (Q[None] - Pm[:, :, None])) ** 2, axis=(1, 2))
    # shaped FQI
    rng = np.random.default_rng(11)
    Pr = mlp_init(rng, Rn, 2, H, 4); st = new_adam(Pr)
    t0 = time.time()
    for it in range(iters):
        Qh, _ = mlp_fwd(Pr, X)
        pn = Pm[:, nxt] * (1 - term)[None]                                    # potential at s', zero at terminal
        Rs = R[None] + g * pn - Pm[:, :, None]
        Y = Rs + g * (1 - term)[None] * Qh.max(2)[:, nxt]
        mlp_fit(Pr, X, Y, steps, lr, st)
        if log and (it + 1) % 10 == 0:
            log(f"  deep FQI iter {it + 1}/{iters} [{time.time() - t0:.0f}s]")
    Qh, _ = mlp_fwd(Pr, X)
    Z = Qh + Pm[:, :, None]
    rows = []
    nonterm = np.arange(nS) != goal_i
    for i in range(Rn):
        pi = Qh[i].argmax(1)
        Vpi = np.zeros(nS)
        for _ in range(500):
            Vpi = R[np.arange(nS), pi] + g * (1 - term[np.arange(nS), pi]) * Vpi[nxt[np.arange(nS), pi]]
        rows.append(dict(potential=names[i // seeds], seed=i % seeds,
                         q_err=float(np.sqrt(np.mean((Z[i] - Q)[nonterm] ** 2))),
                         subopt=float(np.mean((V - Vpi)[nonterm])),
                         sup_residual=float(np.sqrt(sup_res[i]))))
    save_csv(RESULTS / "deep.csv", rows)
    for k in names:
        rs = [r for r in rows if r["potential"] == k]
        log(f"  {k:12s} q_err {np.median([r['q_err'] for r in rs]):.4f}  subopt {np.median([r['subopt'] for r in rs]):.4f}  sup_residual {np.median([r['sup_residual'] for r in rs]):.4f}")
    return rows


# ============================================================================ summary
def summarize(log=print):
    lines = []
    lin = load_csv(RESULTS / "linear.csv"); ctl = load_csv(RESULTS / "control.csv"); dp = load_csv(RESULTS / "deep.csv")
    em = np.array([r["err_measured"] for r in lin]); ep = np.array([r["err_predicted"] for r in lin])
    rr = float(np.corrcoef(em, ep)[0, 1]); rel = float(np.median(np.abs(em - ep) / ep.clip(1e-9)))
    vrows = [r for r in lin if r["potential"] == "V"]; nrows = {r["inst"]: r for r in lin if r["potential"] == "none"}
    hurt = [r for r in lin if r["potential"].startswith("V+noise")]
    k1 = rr >= 0.95 and rel <= 0.10
    lines.append(f"K1 linear evaluation: Pearson(measured, predicted error) = {rr:.4f} (>=0.95), median rel. deviation {rel:.4f} (<=0.10), {len(lin)} (instance, potential) pairs -> {k1}")
    lines.append(f"  p=V: median measured error {np.median([r['err_measured'] for r in vrows]):.4f} vs no shaping {np.median([r['err_measured'] for r in nrows.values()]):.4f}")
    # K2 control
    rhos = []; rhos_s = []
    for inst in sorted({r["inst"] for r in ctl}):
        sub = [r for r in ctl if r["inst"] == inst and r["converged"]]
        if len(sub) >= 5:
            rho = spearmanr([r["residual"] for r in sub], [r["q_err"] for r in sub]).statistic
            rho_s = spearmanr([r["residual"] for r in sub], [r["subopt"] for r in sub]).statistic
            if np.isfinite(rho):
                rhos.append(rho)
            if np.isfinite(rho_s):
                rhos_s.append(rho_s)
    med = float(np.median(rhos)) if rhos else float("nan")
    k2 = med >= 0.9
    conv = float(np.mean([r["converged"] for r in ctl]))
    lines.append(f"K2 linear control: median within-MDP Spearman(residual |(I-Pi)(Q*-p)|_D, value error of z) = {med:.3f} (>=0.9) over {len(rhos)} MDPs; FQI converged in {conv:.3f} of runs -> {k2}")
    lines.append(f"  (reported) median within-MDP Spearman(residual, greedy suboptimality) = {np.median(rhos_s) if rhos_s else float('nan'):.3f}")
    vv = [r for r in ctl if r["potential"] == "V*" and r["converged"]]; nn = {r["inst"]: r for r in ctl if r["potential"] == "none" and r["converged"]}
    lines.append(f"  (reported) tabular invariance violated: greedy action differs from the unshaped run in a median "
                 f"{np.median([r['frac_actions_changed'] for r in ctl if r['potential'] != 'none' and r['converged']]):.3f} of states; "
                 f"potential changes suboptimality by > 0.1 in {np.mean([abs(r['subopt'] - nn[r['inst']]['subopt']) > 0.1 for r in ctl if r['potential'] != 'none' and r['converged'] and r['inst'] in nn]):.2f} of (MDP, potential) pairs")
    lines.append(f"  (reported) p=V*: value error lower than no shaping in {np.mean([r['q_err'] < nn[r['inst']]['q_err'] for r in vv if r['inst'] in nn]):.2f} of MDPs; "
                 f"suboptimality lower-or-equal in {np.mean([r['subopt'] <= nn[r['inst']]['subopt'] + 1e-9 for r in vv if r['inst'] in nn]):.2f}")
    # K3 deep
    k3 = None
    if dp:
        seeds = sorted({r["seed"] for r in dp})
        rho_d = [spearmanr([r["sup_residual"] for r in dp if r["seed"] == s], [r["q_err"] for r in dp if r["seed"] == s]).statistic for s in seeds]
        get = lambda k, s: next(r for r in dp if r["potential"] == k and r["seed"] == s)
        worse = np.mean([get("V*+checker", s)["q_err"] > get("none", s)["q_err"] for s in seeds])
        better = np.mean([get("V*", s)["q_err"] < get("none", s)["q_err"] for s in seeds])
        k3 = float(np.median(rho_d)) >= 0.7 and worse >= 0.8 and better >= 0.8
        lines.append(f"K3 deep: median per-seed Spearman(supervised residual of Q*-p, shaped FQI value error) = {np.median(rho_d):.3f} (>=0.7); "
                     f"V*+checker worse than no shaping in {worse:.2f} of seeds (>=0.8); V* better in {better:.2f} (>=0.8) -> {k3}")
        for k in sorted({r["potential"] for r in dp}):
            rs = [r for r in dp if r["potential"] == k]
            lines.append(f"  deep {k:12s} q_err {np.median([r['q_err'] for r in rs]):.4f} subopt {np.median([r['subopt'] for r in rs]):.4f} sup_residual {np.median([r['sup_residual'] for r in rs]):.4f}")
    n = sum(bool(k) for k in (k1, k2, k3))
    verdict = True if n == 3 else (None if n == 2 else False)
    line = kill_test(verdict, " ".join(l for l in lines if l.startswith("K")))
    (RESULTS / "verdict.txt").write_text(line + "\n")
    (RESULTS / "details.txt").write_text("\n".join(lines) + "\n")
    for ln in lines:
        log(ln)


def main():
    ap = argparse.ArgumentParser()
    for f in ("linear", "control", "deep", "smoke", "summarize"):
        ap.add_argument(f"--{f}", action="store_true")
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if args.smoke:
        run_linear(2, 20000, log); run_control(4, log); run_deep(2, log, iters=20, steps=100); summarize(log); return
    if args.linear:
        run_linear(20, 100000, log)
    if args.control:
        run_control(50, log)
    if args.deep:
        run_deep(10, log)
    summarize(log)


if __name__ == "__main__":
    main()

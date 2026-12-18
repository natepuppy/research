"""R28 follow-up 2: the flip criterion for a neural critic in a harder environment.

Environment: 12x12 gridworld per seed with a random goal (+1, terminal), 14 random traps (-1, terminal), random terrain
cost U(0, 0.04) per step, slip 0.1 (uniform random action), g = 0.9, inputs (x, y) in [-1, 1]. Small action gaps.
Learner: MLP 2-64-64-4, shaped fitted Q-iteration with expected targets (150 iters x 100 full-batch Adam steps, lr 3e-3 -> 3e-4).
A replicate learner per potential (another init) gives the noise ceiling on agreement.
All 10 learners of a seed share one initialisation. Predictors use a different initialisation.
  (a) e0 = f + Phi - Q*, f = the same net regressed on Q* - Phi for 150 x 100 steps (no bootstrapping); e0 = (I - Pi)(Phi - Q*).
  (b) amplified: e = e0 + Fit(g P_{pi*} e), iterated 150 x 100 steps (neural Neumann series of (I - g Pi P_{pi*})^{-1} e0).
Predicted greedy action = argmax_a (Q* + e). Invariance baseline: shaped greedy action = unshaped greedy action.
  --job SEED      one seed -> results/deepflip_parts/seed_SEED.csv
  --summarize     pool parts -> results/deepflip.csv, results/deepflip_verdict.txt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from r28_shaping import adam_step, new_adam  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
N, NA, G, SLIP, NTRAP = 12, 4, 0.9, 0.1, 14
H, ITERS, STEPS, LR = 64, 150, 100, 3e-3
SEEDS = list(range(6000, 6012))


def env(seed):
    rng = np.random.default_rng(seed)
    S = [(x, y) for x in range(N) for y in range(N)]
    nS = len(S)
    cells = rng.permutation(nS)
    goal = cells[0]; traps = cells[1:1 + NTRAP]
    tm = np.zeros(nS); tm[goal] = 1; tm[traps] = 1
    cost = rng.uniform(0, 0.04, nS)
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    nxt = np.zeros((nS, NA), int)
    for i, (x, y) in enumerate(S):
        for a, (dx, dy) in enumerate(moves):
            nxt[i, a] = min(max(x + dx, 0), N - 1) * N + min(max(y + dy, 0), N - 1)
    P = np.zeros((nS, NA, nS))
    for a in range(NA):
        P[np.arange(nS), a, nxt[:, a]] += 1 - SLIP
        for b in range(NA):
            P[np.arange(nS), a, nxt[:, b]] += SLIP / NA
    r_enter = np.where(np.arange(nS) == goal, 1.0, 0.0) - np.isin(np.arange(nS), traps)
    R = P @ r_enter - cost[:, None]                                   # expected reward of (s, a)
    Pc = P * (1 - tm)[None, None]                                     # continuation (zero into terminal)
    Q = np.zeros((nS, NA))
    for _ in range(2000):
        Q = R + G * Pc @ Q.max(1)
    nt = tm == 0
    X = np.array(S, float) / (N - 1) * 2 - 1
    return dict(X=X[nt], P=Pc[nt][:, :, nt], R=R[nt], Q=Q[nt], Sxy=np.array(S)[nt], goal=np.array(S[goal]), rng=rng)


def potentials(E):
    Q, Sxy, rng = E["Q"], E["Sxy"], E["rng"]
    V = Q.max(1); s = V.std(); n = len(V)
    sc = lambda v: s * (v - v.mean()) / v.std()
    checker = sc(np.where(Sxy.sum(1) % 2 == 0, 1.0, -1.0))
    dist = sc(-np.abs(Sxy - E["goal"]).sum(1).astype(float))
    xy = Sxy / (N - 1)
    sm = sum(rng.standard_normal() * np.cos(np.pi * (rng.integers(0, 3) * xy[:, 0] + rng.integers(0, 3) * xy[:, 1]) + rng.uniform(0, 2 * np.pi)) for _ in range(4))
    smooth = sc(sm + 1e-9 * rng.standard_normal(n))
    iid = rng.standard_normal(n); iid = (iid - iid.mean()) / iid.std() * s
    return {"none": 0 * V, "V*": V, "distance": dist, "smooth": smooth, "V*+0.5smooth": V + 0.5 * smooth,
            "checker": checker, "V*+0.5checker": V + 0.5 * checker,
            "V*+0.25iid": V + 0.25 * iid, "V*+0.5iid": V + 0.5 * iid, "V*+1iid": V + 1.0 * iid}


# ---------------------------------------------------------------- batched MLP (matmul; R runs share inputs X)
def init(rng, R):
    return [rng.standard_normal((R, 2, H)) * np.sqrt(1.0), np.zeros((R, 1, H)),
            rng.standard_normal((R, H, H)) * np.sqrt(2 / H), np.zeros((R, 1, H)),
            rng.standard_normal((R, H, NA)) * np.sqrt(1 / H) * 0.1, np.zeros((R, 1, NA))]


def fwd(Pr, X):
    W1, b1, W2, b2, W3, b3 = Pr
    h1 = X @ W1 + b1; z1 = np.maximum(h1, 0)
    h2 = z1 @ W2 + b2; z2 = np.maximum(h2, 0)
    return z2 @ W3 + b3, (h1, z1, h2, z2)


def fit(Pr, X, Y, steps, st, lr=LR):
    W1, b1, W2, b2, W3, b3 = Pr
    n = X.shape[0]
    for _ in range(steps):
        out, (h1, z1, h2, z2) = fwd(Pr, X)
        e = (out - Y) / n
        g3 = z2.transpose(0, 2, 1) @ e; gb3 = e.sum(1, keepdims=True)
        d2 = (e @ W3.transpose(0, 2, 1)) * (h2 > 0)
        g2 = z1.transpose(0, 2, 1) @ d2; gb2 = d2.sum(1, keepdims=True)
        d1 = (d2 @ W2.transpose(0, 2, 1)) * (h1 > 0)
        g1 = X.T[None] @ d1; gb1 = d1.sum(1, keepdims=True)
        adam_step(Pr, [g1, gb1, g2, gb2, g3, gb3], st, lr)


def lr_at(it):
    return LR * 0.1 ** (it / (ITERS - 1))                       # geometric decay 3e-3 -> 3e-4


def vpi(E, pi):
    P, R = E["P"], E["R"]; n = len(pi)
    return np.linalg.solve(np.eye(n) - G * P[np.arange(n), pi], R[np.arange(n), pi])


def run_seed(seed, log):
    E = env(seed); X, P, R, Q = E["X"], E["P"], E["R"], E["Q"]
    pots = potentials(E); names = list(pots); m = len(names); n = len(X)
    Pm = np.stack([pots[k] for k in names])                                       # m x n
    Vs = Q.max(1); pis = Q.argmax(1)
    t0 = time.time()
    # learners (m, shared init) and supervised predictor nets (m, other init) trained together
    L = init(np.random.default_rng(seed * 10 + 1), 1); L = [np.repeat(p, m, 0) for p in L]
    S_ = init(np.random.default_rng(seed * 10 + 2), 1); S_ = [np.repeat(p, m, 0) for p in S_]
    L2 = init(np.random.default_rng(seed * 10 + 4), 1); L2 = [np.repeat(p, m, 0) for p in L2]   # replicate learners (noise ceiling)
    Pr = [np.concatenate([a, b, c], 0) for a, b, c in zip(L, L2, S_)]; st = new_adam(Pr)
    Ysup = Q[None] - Pm[:, :, None]
    Rs = R[None] + G * np.einsum("san,mn->msa", P, Pm) - Pm[:, :, None]
    for it in range(ITERS):
        out, _ = fwd(Pr, X)
        Yfqi = np.concatenate([Rs, Rs], 0) + G * np.einsum("san,mn->msa", P, out[:2 * m].max(2))
        fit(Pr, X, np.concatenate([Yfqi, Ysup], 0), STEPS, st, lr_at(it))
    out, _ = fwd(Pr, X)
    Qh, Qh2, f = out[:m], out[m:2 * m], out[2 * m:]
    e0 = f + Pm[:, :, None] - Q[None]
    log(f"  seed {seed}: learners + supervised done [{time.time() - t0:.0f}s]")
    # amplified predictor: e = e0 + Fit(g P_{pi*} e)
    A = init(np.random.default_rng(seed * 10 + 3), 1); A = [np.repeat(p, m, 0) for p in A]; sta = new_adam(A)
    Ppi = P  # (s, a, s') ; e(s', pi*(s'))
    for it in range(ITERS):
        gq, _ = fwd(A, X)
        e = e0 + gq
        Y = G * np.einsum("san,mn->msa", Ppi, e[:, np.arange(n), pis])
        fit(A, X, Y, STEPS, sta, lr_at(it))
    gq, _ = fwd(A, X); eb = e0 + gq
    log(f"  seed {seed}: amplified done [{time.time() - t0:.0f}s]")
    rows = []
    pi_none = Qh[0].argmax(1)
    for i, k in enumerate(names):
        pi = Qh[i].argmax(1); pa = (Q + e0[i]).argmax(1); pb = (Q + eb[i]).argmax(1)
        fl = pi != pi_none
        sub = lambda p: float(np.mean(Vs - vpi(E, p)))
        rows.append(dict(seed=seed, potential=k, n_states=n,
                         agree_replicate=float(np.mean(Qh2[i].argmax(1) == pi)),
                         agree_a=float(np.mean(pa == pi)), agree_b=float(np.mean(pb == pi)), agree_inv=float(np.mean(pi_none == pi)),
                         frac_changed_vs_none=float(np.mean(fl)),
                         agree_a_on_changed=float(np.mean(pa[fl] == pi[fl])) if fl.any() else np.nan,
                         agree_b_on_changed=float(np.mean(pb[fl] == pi[fl])) if fl.any() else np.nan,
                         flips_actual=float(np.mean(pi != pis)), flips_pred_a=float(np.mean(pa != pis)), flips_pred_b=float(np.mean(pb != pis)),
                         subopt_actual=sub(pi), subopt_pred_a=sub(pa), subopt_pred_b=sub(pb),
                         q_err=float(np.sqrt(np.mean((Qh[i] + Pm[i][:, None] - Q) ** 2))),
                         sup_residual=float(np.sqrt(np.mean(e0[i] ** 2)))))
        log(f"    {k:14s} chg {rows[-1]['frac_changed_vs_none']:.2f} flips {rows[-1]['flips_actual']:.2f} agree a/b/inv/rep "
            f"{rows[-1]['agree_a']:.2f}/{rows[-1]['agree_b']:.2f}/{rows[-1]['agree_inv']:.2f}/{rows[-1]['agree_replicate']:.2f} subopt {rows[-1]['subopt_actual']:.3f} "
            f"pred a/b {rows[-1]['subopt_pred_a']:.3f}/{rows[-1]['subopt_pred_b']:.3f} qerr {rows[-1]['q_err']:.3f} sup {rows[-1]['sup_residual']:.3f}")
    return rows


def summarize(rows, out_csv, out_verdict):
    save_csv(out_csv, rows)
    sh = [r for r in rows if r["potential"] != "none"]
    ab = np.mean([r["agree_b"] for r in sh]); ai = np.mean([r["agree_inv"] for r in sh]); aa = np.mean([r["agree_a"] for r in sh])
    w = np.array([r["frac_changed_vs_none"] for r in sh])
    chg_b = float(np.nansum([r["agree_b_on_changed"] * c for r, c in zip(sh, w)]) / w.sum()) if w.sum() else float("nan")
    chg_a = float(np.nansum([r["agree_a_on_changed"] * c for r, c in zip(sh, w)]) / w.sum()) if w.sum() else float("nan")
    seeds = sorted({r["seed"] for r in rows})
    rb = [spearmanr([r["subopt_pred_b"] for r in rows if r["seed"] == s], [r["subopt_actual"] for r in rows if r["seed"] == s]).statistic for s in seeds]
    ra = [spearmanr([r["subopt_pred_a"] for r in rows if r["seed"] == s], [r["subopt_actual"] for r in rows if r["seed"] == s]).statistic for s in seeds]
    rho_b = float(np.nanmedian(rb)); rho_a = float(np.nanmedian(ra))
    pool_b = spearmanr([r["flips_pred_b"] for r in rows], [r["flips_actual"] for r in rows]).statistic
    pool_a = spearmanr([r["flips_pred_a"] for r in rows], [r["flips_actual"] for r in rows]).statistic
    k7 = (ab - ai) >= 0.05
    k8 = rho_b >= 0.5
    txt = (f"K7 (predictor b, amplified) agreement with shaped learner's greedy action on shaped runs {ab:.3f} vs invariance baseline {ai:.3f}: "
           f"margin {ab - ai:+.3f} (>= +0.05) -> {k7}. "
           f"K8 median within-seed Spearman(predicted b, actual suboptimality) = {rho_b:.3f} (>= 0.5) over {len(seeds)} seeds -> {k8}. "
           f"(reported) predictor a: agreement {aa:.3f}, Spearman {rho_a:.3f}; among states changed vs unshaped "
           f"({w.mean():.3f} of states): a {chg_a:.3f}, b {chg_b:.3f}, invariance 0; pooled Spearman(pred, actual flip fraction from pi*) a {pool_a:.3f}, b {pool_b:.3f}")
    line = kill_test(True if (k7 and k8) else (None if (k7 or k8) else False), txt)
    out_verdict.write_text(line + "\n")
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int); ap.add_argument("--summarize", action="store_true"); ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if a.probe:
        rows = run_seed(999, log)
        scratch = Path(__file__).resolve().parents[1] / "scratch"  # probe outputs; not part of the results
        summarize(rows, scratch / "probe.csv", scratch / "probe_verdict.txt")
        return
    if a.job is not None:
        save_csv(RESULTS / "deepflip_parts" / f"seed_{a.job}.csv", run_seed(a.job, log))
    if a.summarize:
        rows = []
        for s in SEEDS:
            rows += load_csv(RESULTS / "deepflip_parts" / f"seed_{s}.csv")
        log(f"{len(rows)} rows from {len({r['seed'] for r in rows})} seeds")
        summarize(rows, RESULTS / "deepflip.csv", RESULTS / "deepflip_verdict.txt")
        for k in dict.fromkeys(r["potential"] for r in rows):
            rs = [r for r in rows if r["potential"] == k]
            log(f"  {k:14s} " + " ".join(f"{c} {np.median([r[c] for r in rs]):.3f}" for c in
                                          ("frac_changed_vs_none", "flips_actual", "agree_a", "agree_b", "agree_inv", "subopt_actual", "subopt_pred_b", "q_err", "sup_residual")))


if __name__ == "__main__":
    main()

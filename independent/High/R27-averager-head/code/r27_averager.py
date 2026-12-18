"""R27: Simplex features do not make TD safe; the averager loss on the same features does.

Linear head on simplex-valued features phi(s) (rows >= 0, sum 1 per group), prediction Q = phi . w.
  semi-gradient TD   : w += a * phi (y - phi.w)                -> A = Phi^T D (gamma P - I) Phi, can be unstable off-policy
  averager TD (ours) : w_i += a * phi_i (y - w_i)              -> M(gamma B - I), B row-stochastic: always Hurwitz;
                       with a*phi_i <= 1 each w_i moves toward a target bounded by R + gamma*max|w|, so
                       sup|w| <= max(sup|w_0|, R_max/(1-gamma)) for ANY features, data, torso, no target network.

  --exact     part 1: exact expected-update stability on random off-policy MDPs (feature type x loss)
  --sampled   part 2: sampled TD on unstable instances found in part 1
  --deep      part 3: MLP torso + head, offline Q-learning, no target network
  --smoke     tiny versions of all three
  --summarize
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TAUS = [0.05, 0.1, 0.3, 1.0, 3.0]


# ============================================================================ part 1: exact stability
def softmax_rows(z, tau):
    z = z / tau
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def features(kind, nS, k, rng, tau=1.0):
    if kind == "dense":
        return rng.standard_normal((nS, k))
    if kind == "nonneg_sparse":
        return rng.random((nS, k)) * (rng.random((nS, k)) < 0.5)
    if kind == "hard":
        return np.eye(k)[rng.integers(0, k, nS)]
    if kind == "simplex":
        return softmax_rows(rng.standard_normal((nS, k)), tau)
    if kind == "simplex2":  # two groups (SEM with L=2), rows sum to 2
        return np.hstack([softmax_rows(rng.standard_normal((nS, k)), tau) for _ in range(2)])
    raise ValueError(kind)


def random_instance(rng, nS, gamma):
    P = rng.dirichlet(np.ones(nS) * 0.3, size=nS)
    d = rng.dirichlet(np.ones(nS) * 0.3)
    return P, d


def max_real(Phi, P, d, gamma, loss):
    D = np.diag(d)
    if loss == "semi":
        A = Phi.T @ D @ (gamma * P @ Phi - Phi)
    else:
        m = Phi.T @ d
        if (m <= 1e-12).any():
            return -1.0  # unused features: no update, ignore
        Pn = Phi / Phi.sum(1, keepdims=True)          # prediction = mean over groups (L groups -> divide by L)
        A = gamma * Phi.T @ D @ P @ Pn - np.diag(m)
    return float(np.linalg.eigvals(A).real.max())


def run_exact(trials, log):
    rng = np.random.default_rng(0)
    rows = []
    configs = [("dense", None), ("nonneg_sparse", None), ("hard", None)] + [("simplex", t) for t in TAUS] + [("simplex2", 1.0)]
    for nS, k in [(6, 3), (20, 8)]:
        for gamma in [0.9, 0.99]:
            for kind, tau in configs:
                cnt = {"semi": 0, "avg": 0}; worst = {"semi": -9, "avg": -9}
                for _ in range(trials):
                    P, d = random_instance(rng, nS, gamma)
                    Phi = features(kind, nS, k, rng, tau or 1.0)
                    for loss in ("semi", "avg"):
                        if loss == "avg" and kind in ("dense", "nonneg_sparse"):
                            continue
                        mr = max_real(Phi, P, d, gamma, loss)
                        worst[loss] = max(worst[loss], mr)
                        cnt[loss] += mr > 1e-10
                rows.append(dict(nS=nS, k=k, gamma=gamma, kind=kind, tau=tau if tau else "", trials=trials,
                                 unstable_semi=cnt["semi"] / trials,
                                 unstable_avg=(cnt["avg"] / trials) if kind not in ("dense", "nonneg_sparse") else "",
                                 worst_avg=worst["avg"] if kind not in ("dense", "nonneg_sparse") else ""))
                log(f"  nS={nS} g={gamma} {kind:13s} tau={tau}: semi {cnt['semi'] / trials:.4f}  avg {cnt['avg'] / trials:.4f} (worst avg eig {worst['avg']:.2e})")
    save_csv(RESULTS / "exact.csv", rows)
    return rows


# ============================================================================ part 2: sampled TD on unstable instances
def find_unstable(rng, n, nS=4, k=2, gamma=0.99, tau=1.0, thresh=0.01):
    out = []
    while len(out) < n:
        P, d = random_instance(rng, nS, gamma)
        Phi = features("simplex", nS, k, rng, tau)
        if max_real(Phi, P, d, gamma, "semi") > thresh:
            out.append((P, d, Phi))
    return out


def run_sampled(n_inst, seeds, T, log, gamma=0.99, alpha=0.2):
    rng = np.random.default_rng(1)
    insts = find_unstable(rng, n_inst, gamma=gamma)
    rows = []
    for ii, (P, d, Phi) in enumerate(insts):
        nS, k = Phi.shape
        r = rng.uniform(-1, 1, nS)
        vtrue = np.linalg.solve(np.eye(nS) - gamma * P, r)
        for loss in ("semi", "avg"):
            W = np.zeros((seeds, k)); srng = np.random.default_rng(100 + ii)
            peak = np.zeros(seeds)
            for t in range(T):
                s = srng.choice(nS, size=seeds, p=d)
                s2 = np.array([srng.choice(nS, p=P[x]) for x in s])
                y = r[s] + gamma * np.einsum("nk,nk->n", Phi[s2], W)
                if loss == "semi":
                    W += alpha * Phi[s] * (y - np.einsum("nk,nk->n", Phi[s], W))[:, None]
                else:
                    W += alpha * Phi[s] * (y[:, None] - W)
                peak = np.maximum(peak, np.abs(W).max(1))
                if not np.isfinite(W).all():
                    break
            bound = max(1.0, np.abs(r).max()) / (1 - gamma)
            rows.append(dict(instance=ii, loss=loss, seeds=seeds, T=T, max_eig_semi=max_real(Phi, P, d, gamma, "semi"),
                             frac_diverged=float(np.mean(~np.isfinite(peak) | (peak > 1e3 * bound))),
                             frac_within_bound=float(np.mean(np.isfinite(peak) & (peak <= bound + 1e-9))),
                             median_peak=float(np.median(np.where(np.isfinite(peak), peak, 1e300))), bound=bound,
                             vtrue_absmax=float(np.abs(vtrue).max())))
        log(f"  inst {ii}: eig {rows[-1]['max_eig_semi']:.3f} semi diverged {rows[-2]['frac_diverged']:.2f} | avg within bound {rows[-1]['frac_within_bound']:.2f} peak {rows[-1]['median_peak']:.2f}")
    save_csv(RESULTS / "sampled.csv", rows)
    return rows


# ============================================================================ part 3: deep, learned torso
class Adam:
    def __init__(self, params, lr):
        self.lr = lr; self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]; self.t = 0

    def step(self, params, grads):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def make_mdp(rng, nS, nA, gamma):
    nxt = rng.integers(0, nS, size=(nS, nA, 2))
    pr = rng.random((nS, nA)); R = rng.uniform(-1, 1, (nS, nA))
    P = np.zeros((nS, nA, nS))
    for s in range(nS):
        for a in range(nA):
            P[s, a, nxt[s, a, 0]] += pr[s, a]; P[s, a, nxt[s, a, 1]] += 1 - pr[s, a]
    Q = np.zeros((nS, nA))
    for _ in range(5000):
        Q = R + gamma * P @ Q.max(1)
    return P, R, Q


def deep_run(arm, seed, gamma, lr, T, nS=40, nA=4, emb=16, H=64, L=8, V=8, tau=1.0, B=64, N=5000, head_scale=1.0):
    if "_t" in arm:
        arm, ts = arm.split("_t"); tau = float(ts.replace("p", "."))
    arm_name = arm if tau == 1.0 else f"{arm}_t{str(tau).replace('.', 'p')}"
    rng = np.random.default_rng(seed)
    P, R, Qstar = make_mdp(rng, nS, nA, gamma)
    X = rng.standard_normal((nS, emb))
    # offline dataset from a uniform behaviour policy over a skewed state distribution (off-policy)
    ds = rng.dirichlet(np.ones(nS) * 0.5)
    S = rng.choice(nS, N, p=ds); A = rng.integers(0, nA, N)
    S2 = np.array([rng.choice(nS, p=P[s, a]) for s, a in zip(S, A)]); Rw = R[S, A]
    plain = arm in ("dense", "dense_ln", "topk")
    K = L * V if not plain else H
    W1 = rng.standard_normal((emb, H)) * np.sqrt(2 / emb); b1 = np.zeros(H)
    W2 = rng.standard_normal((H, L * V)) * np.sqrt(1 / H)
    Wh = rng.standard_normal((K, nA)) * 0.01
    params = [W1, b1, W2, Wh] if not plain else [W1, b1, Wh]
    TOPK = 8
    opt = Adam(params, lr)
    Rmax = np.abs(R).max(); bound = Rmax / (1 - gamma)

    def feats(x):
        h = x @ W1 + b1
        if arm == "dense_ln":                       # LayerNorm (no affine) before ReLU, as in PQN
            mu = h.mean(1, keepdims=True); sd = h.std(1, keepdims=True) + 1e-5
            un = (h - mu) / sd
            return (un, sd), np.maximum(un, 0), None
        z = np.maximum(h, 0)
        if arm == "topk":                           # sparse but not convex: keep the top-k ReLU units
            thr = np.sort(z, 1)[:, -TOPK][:, None]
            return h, z * (z >= thr) * (z > 0), None
        if arm == "dense":
            return h, z, None
        u = (z @ W2).reshape(len(x), L, V)
        phi = softmax_rows(u, tau).reshape(len(x), L * V)
        return h, z, phi

    def q(x):
        h, z, phi = feats(x)
        if plain:
            return z @ Wh
        if arm == "sem_semi":
            return phi @ Wh
        return phi @ (head_scale * Wh) / L  # averager: mean over groups of convex combinations of vertex values v = head_scale*Wh

    peak = 0.0; diverged = False
    for t in range(1, T + 1):
        idx = rng.integers(0, N, B)
        s, a, s2, r = S[idx], A[idx], S2[idx], Rw[idx]
        y = r + gamma * q(X[s2]).max(1)                          # no target network
        h, z, phi = feats(X[s])
        if plain:
            qa = (z @ Wh)[np.arange(B), a]; e = (qa - y) / B
            gWh = np.zeros_like(Wh); np.add.at(gWh.T, a, z * e[:, None])
            dz = Wh[:, a].T * e[:, None]
        else:
            if arm == "sem_semi":
                qa = (phi @ Wh)[np.arange(B), a]; e = (qa - y) / B
                gWh = np.zeros_like(Wh); np.add.at(gWh.T, a, phi * e[:, None])
                dphi = Wh[:, a].T * e[:, None]
            else:  # averager loss: (1/L) sum_k phi_k (v_ka - y)^2 / 2
                va = head_scale * Wh[:, a].T                       # B x K vertex values
                diff = va - y[:, None]
                gWh = np.zeros_like(Wh); np.add.at(gWh.T, a, head_scale * phi * diff / (L * B))
                dphi = 0.5 * diff ** 2 / (L * B)
            dphi3 = dphi.reshape(B, L, V); phi3 = phi.reshape(B, L, V)
            du = phi3 * (dphi3 - (phi3 * dphi3).sum(-1, keepdims=True)) / tau
            du = du.reshape(B, L * V)
            gW2 = z.T @ du
            dz = du @ W2.T
        if arm == "dense_ln":
            un, sd = h
            du_ = dz * (un > 0)
            dh = (du_ - du_.mean(1, keepdims=True) - un * (du_ * un).mean(1, keepdims=True)) / sd
        else:
            dh = dz * (z > 0) if arm == "topk" else dz * (h > 0)
        gW1 = X[s].T @ dh; gb1 = dh.sum(0)
        grads = [gW1, gb1, gW2, gWh] if not plain else [gW1, gb1, gWh]
        opt.step(params, grads)
        if t % 100 == 0 or t == T:
            Qall = q(X)
            m = float(np.abs(Qall).max()) if np.isfinite(Qall).all() else np.inf
            peak = max(peak, m)
            if not np.isfinite(m) or m > 10 * bound:
                diverged = True; break
    Qall = q(X)
    seen = np.zeros((nS, nA), bool); seen[S, A] = True
    if diverged or not np.isfinite(Qall).all():
        err = np.inf; ret_ratio = np.nan
    else:
        err = float(np.sqrt(np.mean((Qall - Qstar)[seen] ** 2)))
        pi = Qall.argmax(1)
        Ppi = P[np.arange(nS), pi]; Rpi = R[np.arange(nS), pi]
        Vpi = np.linalg.solve(np.eye(nS) - gamma * Ppi, Rpi)
        Vstar = Qstar.max(1); Vmin = np.linalg.solve(np.eye(nS) - gamma * P[np.arange(nS), Qstar.argmin(1)], R[np.arange(nS), Qstar.argmin(1)])
        ret_ratio = float(np.mean((Vpi - Vmin) / (Vstar - Vmin + 1e-9)))
    return dict(arm=arm_name + (f"_S{int(head_scale)}" if head_scale != 1.0 else ""), seed=seed, gamma=gamma, lr=lr, T=T, diverged=diverged, peak_absQ=peak, bound=bound,
                exceeded_bound=peak > bound * (1 + 1e-6), q_rmse=err, normalized_value=ret_ratio)


DEEP_ARMS = ("dense", "dense_ln", "topk", "sem_semi", "sem_avg")


def run_deep(seeds, T, log, arms=DEEP_ARMS, gammas=(0.9, 0.99), lrs=(1e-3, 3e-3), tag="deep"):
    rows = []; t0 = time.time()
    for gamma in gammas:
        for lr in lrs:
            for arm in arms:
                for sd in range(seeds):
                    rows.append(deep_run(arm, sd, gamma, lr, T, head_scale=30.0 if "avg" in arm else 1.0))
                arm = arm + ("_S30" if "avg" in arm else "")
                sub = [r for r in rows if r["arm"] == arm and r["gamma"] == gamma and r["lr"] == lr]
                fin = [r["q_rmse"] for r in sub if np.isfinite(r["q_rmse"])]
                log(f"  g={gamma} lr={lr} {arm:9s} diverged {np.mean([r['diverged'] for r in sub]):.2f} "
                    f"rmse {np.median(fin) if fin else np.nan:.3f} value {np.nanmedian([r['normalized_value'] for r in sub]):.3f} "
                    f"[{time.time() - t0:.0f}s]")
    save_csv(RESULTS / f"{tag}.csv", rows)
    return rows


# ============================================================================ summary / kill test
def summarize(log=print):
    lines = []
    ex = load_csv(RESULTS / "exact.csv"); sa = load_csv(RESULTS / "sampled.csv")
    dp = load_csv(RESULTS / "deep_g0.99.csv") + load_csv(RESULTS / "deep_g0.9.csv") + load_csv(RESULTS / "deep.csv")
    # K1
    avg_unstable = [r for r in ex if r["unstable_avg"] != "" and r["unstable_avg"] > 0]
    simplex = [r for r in ex if r["kind"] in ("simplex", "simplex2")]
    pooled = float(np.mean([r["unstable_semi"] for r in simplex]))
    pos = np.mean([r["unstable_semi"] > 0 for r in simplex])
    nonneg = float(np.mean([r["unstable_semi"] for r in ex if r["kind"] == "nonneg_sparse"]))
    hard = float(np.mean([r["unstable_semi"] for r in ex if r["kind"] == "hard"]))
    k1 = len(avg_unstable) == 0 and pooled >= 0.01 and pos >= 0.8 and nonneg >= pooled
    lines.append(f"K1 exact: averager unstable configs {len(avg_unstable)} (must be 0); semi-gradient on simplex features pooled unstable "
                 f"{pooled:.4f} (>=0.01), >0 in {pos:.2f} of configs (>=0.8); nonneg-sparse {nonneg:.4f} >= simplex; hard {hard:.4f} -> {k1}")
    # K2
    semi = [r for r in sa if r["loss"] == "semi"]; avg = [r for r in sa if r["loss"] == "avg"]
    fs = float(np.mean([r["frac_diverged"] for r in semi])); fa = min(r["frac_within_bound"] for r in avg)
    k2 = fs >= 0.9 and fa == 1.0
    lines.append(f"K2 sampled: semi-gradient diverged in {fs:.3f} of seeds over {len(semi)} unstable instances (>=0.9); "
                 f"averager within R/(1-g) in min {fa:.3f} of seeds (must be 1.0) -> {k2}")
    # K3 (gamma = 0.99 cells)
    k3 = None; det = []
    if dp:
        hi = [r for r in dp if r["gamma"] == 0.99]
        dv = {a: float(np.mean([r["diverged"] for r in hi if r["arm"] == a])) for a in sorted({r["arm"] for r in hi})}
        avg_arm = [a for a in dv if "avg" in a][0]
        exc = float(np.mean([r["exceeded_bound"] for r in dp if r["arm"] == avg_arm]))
        k3 = dv["dense"] >= 0.2 and dv["topk"] >= 0.2 and dv["dense_ln"] <= 0.05 and dv["sem_semi"] <= 0.05 and dv[avg_arm] == 0 and exc == 0
        lines.append("K3 deep, gamma=0.99, no target net: divergence " + ", ".join(f"{a} {v:.3f}" for a, v in dv.items())
                     + f"; averager exceeded R/(1-g) in {exc:.3f} of all runs -> {k3}")
        for g in sorted({r["gamma"] for r in dp}):
            for a in sorted({r["arm"] for r in dp}):
                rs = [r for r in dp if r["arm"] == a and r["gamma"] == g]
                fin = [r["q_rmse"] for r in rs if np.isfinite(r["q_rmse"])]
                det.append(f"  K4 g={g} {a:12s} diverged {np.mean([r['diverged'] for r in rs]):.2f}  median q_rmse (finite) "
                           f"{np.median(fin) if fin else float('nan'):.2f}  median normalized value {np.nanmedian([r['normalized_value'] for r in rs]):.3f}  "
                           f"median peak|Q|/bound {np.median([r['peak_absQ'] / r['bound'] for r in rs]):.2f}")
    n = sum(bool(k) for k in (k1, k2, k3))
    verdict = True if n == 3 else (None if n == 2 else False)
    line = kill_test(verdict, " ".join(lines))
    (RESULTS / "verdict.txt").write_text(line + "\n")
    (RESULTS / "details.txt").write_text("\n".join(lines + det) + "\n")
    for ln in lines + det:
        log(ln)


def main():
    ap = argparse.ArgumentParser()
    for f in ("exact", "sampled", "deep", "smoke", "summarize"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--gamma", default="0.99")
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if args.smoke:
        run_exact(300, log); run_sampled(3, 8, 5000, log)
        run_deep(2, 5000, log, gammas=(0.99,), tag="deep"); summarize(log); return
    if args.exact:
        run_exact(5000, log)
    if args.sampled:
        run_sampled(20, 32, 20000, log)
    ap2 = None
    if args.deep:
        g = float(args.gamma)
        run_deep(10, 20000, log, gammas=(g,), tag=f"deep_g{g}")
    summarize(log)


if __name__ == "__main__":
    main()

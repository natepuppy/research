"""R26: The difficulty clock of group-normalised policy gradient.

One prompt = one logit theta, success probability p = sigmoid(theta) (Bernoulli-logit; the softmax testbed with
M answers, one correct, is the same process with step eta*M/(M-1) in expectation).
Each step draws a group of G samples, k ~ Binomial(G, p). Advantages:
    Dr. GRPO : A_i = r_i - k/G
    GRPO     : A_i = (r_i - k/G) / s_k,  s_k = sqrt(k(G-k))/G  (population std; A = 0 when s_k = 0)
Update  theta += eta/G * sum_i A_i (r_i - p) = eta/G * k * A_+   (sum_i A_i = 0)
          Dr. GRPO: eta * k(G-k)/G^2        GRPO: eta * s_k
Mean-field clock: d theta/dt = eta * E_k[...];  T(p0) = time for p to reach 1/2.
  Dr. GRPO   E = p(1-p)(1-1/G)          ->  T ~ 1/(eta p0)                 (any G)
  GRPO       E = E[sqrt(k(G-k))]/G      ->  T ~ 2/(eta sqrt p0)            for p0 >> 1/(4G)
                                            T ~ 1/(eta sqrt(G-1)... p0)     for p0 << 1/(4G)

  --ode        print predicted T and local slopes
  --smoke      small simulation
  (default)    pilot; writes results/runs.csv, summary.csv, verdict.txt
  --softmax    K4: M-answer softmax testbed
  --summarize
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
P0S = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
GS = [4, 8, 16, 32, 64]
NORMS = ["grpo", "drgrpo"]
ETAS = [0.05, 0.5]
N_PROMPTS = 200
T_MAX = 120_000
P_STOP = 0.5


def drift(p, G, norm):
    """E_k[d theta]/eta for success probability p (vectorised over p)."""
    k = np.arange(G + 1)
    pk = binom.pmf(k[None, :], G, np.atleast_1d(p)[:, None])
    if norm == "drgrpo":
        f = k * (G - k) / G ** 2
    else:
        f = np.sqrt(k * (G - k)) / G
    return pk @ f


def predict_T(p0, G, norm, eta, M=2):
    """integrate d theta/dt = eta' * drift(sigmoid(theta)) from logit(p0) to 0.
    M = 2 is the single-logit Bernoulli model (eta' = eta); M > 2 the M-answer softmax (eta' = eta*M/(M-1))."""
    eff = eta if M == 2 else eta * M / (M - 1)
    th0 = np.log(p0 / (1 - p0))
    ths = np.linspace(th0, 0.0, 4001)
    p = 1 / (1 + np.exp(-ths))
    rate = eff * drift(p, G, norm)
    return float(np.trapezoid(1.0 / rate, ths))


def simulate(cells, log, M=2, seed=0):
    """cells: list of (p0, G, norm, eta). Returns per-prompt T (np.nan if not solved by T_MAX)."""
    rng = np.random.default_rng(seed)
    n = len(cells) * N_PROMPTS
    p0 = np.repeat([c[0] for c in cells], N_PROMPTS)
    G = np.repeat([c[1] for c in cells], N_PROMPTS)
    isg = np.repeat([c[2] == "grpo" for c in cells], N_PROMPTS)
    eta = np.repeat([c[3] for c in cells], N_PROMPTS)
    T = np.full(n, np.nan)
    if M == 2:
        th = np.log(p0 / (1 - p0))
    else:
        # softmax over M answers, answer 0 correct, wrong logits equal at start
        logits = np.zeros((n, M))
        logits[:, 0] = np.log(p0 * (M - 1) / (1 - p0))
    alive = np.arange(n)
    t0 = time.time()
    for t in range(1, T_MAX + 1):
        if M == 2:
            p = 1 / (1 + np.exp(-th[alive]))
            k = rng.binomial(G[alive], p)
            Ga = G[alive]
            dr = np.where(isg[alive], np.sqrt(k * (Ga - k)) / Ga, k * (Ga - k) / Ga ** 2)
            th[alive] += eta[alive] * dr
            p = 1 / (1 + np.exp(-th[alive]))
        else:
            lg = logits[alive]
            pi = np.exp(lg - lg.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
            Ga = G[alive]
            Gmax = int(Ga.max())
            u = rng.random((len(alive), Gmax))
            cdf = np.cumsum(pi, 1)
            ys = (u[..., None] > cdf[:, None, :]).sum(-1)              # samples
            valid = np.arange(Gmax)[None, :] < Ga[:, None]
            r = ((ys == 0) & valid).astype(float)
            k = r.sum(1)
            mean = k / Ga
            s = np.sqrt(k * (Ga - k)) / Ga
            A = np.where(valid, r - mean[:, None], 0.0)
            A = np.where(isg[alive][:, None], np.where(s[:, None] > 0, A / np.where(s[:, None] > 0, s[:, None], 1), 0.0), A)
            onehot = np.zeros((len(alive), Gmax, M)); np.put_along_axis(onehot, ys[..., None], 1.0, -1)
            grad = np.einsum("ng,ngm->nm", A, onehot - pi[:, None, :] * valid[..., None]) / Ga[:, None]
            logits[alive] = lg + eta[alive][:, None] * grad
            lg = logits[alive]
            pi = np.exp(lg - lg.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
            p = pi[:, 0]
        done = p >= P_STOP
        if done.any():
            T[alive[done]] = t
            alive = alive[~done]
        if len(alive) == 0:
            break
        if log and t % 20000 == 0:
            log(f"  t={t} alive={len(alive)} {time.time() - t0:.0f}s")
    return T.reshape(len(cells), N_PROMPTS)


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def run(cells, M, log, tag):
    Ts = simulate(cells, log, M=M)
    rows = []
    for (p0, G, norm, eta), T in zip(cells, Ts):
        pred = predict_T(p0, G, norm, eta, M=M)
        solved = np.isfinite(T)
        rows.append(dict(p0=p0, G=G, norm=norm, eta=eta, M=M, pred_T=pred, median_T=float(np.nanmedian(T)) if solved.mean() > 0.5 else np.nan,
                         mean_T=float(np.nanmean(T)) if solved.all() else np.nan, q10_T=float(np.nanquantile(T, 0.1)) if solved.any() else np.nan,
                         q90_T=float(np.quantile(T, 0.9)) if solved.mean() >= 0.9 else np.nan, frac_solved=float(solved.mean())))
    save_csv(RESULTS / f"{tag}.csv", rows)
    return rows


def summarize(log=print):
    rows = load_csv(RESULTS / "runs.csv")
    lines = []
    main = [r for r in rows if r["eta"] == ETAS[0] and r["frac_solved"] == 1.0]
    ratio = np.array([r["median_T"] / r["pred_T"] for r in main])
    within = float(np.mean((ratio >= 0.8) & (ratio <= 1.25)))
    from scipy.stats import spearmanr
    sp = spearmanr([r["median_T"] for r in main], [r["pred_T"] for r in main]).statistic
    k1 = within >= 0.85 and sp >= 0.95
    lines.append(f"K1 clock (eta={ETAS[0]}): median T / predicted T in [0.8,1.25] in {within:.3f} of {len(main)} cells (>=0.85); Spearman={sp:.4f} (>=0.95); median ratio={np.median(ratio):.3f} -> {k1}")
    # K2: local exponents between adjacent p0 grid points, per (norm, G), vs the ODE's
    okk = 0; tot = 0; det = []
    for norm in NORMS:
        for G in GS:
            sub = sorted([r for r in main if r["norm"] == norm and r["G"] == G], key=lambda r: r["p0"])
            for a, b in zip(sub[:-1], sub[1:]):
                ms = slope([a["p0"], b["p0"]], [a["median_T"], b["median_T"]]); ps = slope([a["p0"], b["p0"]], [a["pred_T"], b["pred_T"]])
                tot += 1; okk += abs(ms - ps) <= 0.15
                det.append(f"{norm} G={G} p0 {a['p0']:.0e}->{b['p0']:.0e}: measured {ms:+.3f} predicted {ps:+.3f}")
    k2 = tot > 0 and okk / tot >= 0.8
    lines.append(f"K2 local exponents within 0.15 of predicted: {okk}/{tot} (>=0.8) -> {k2}")
    # K3: G dependence at the hardest p0: GRPO slope of T on G ~ predicted (about -0.5), Dr.GRPO ~ 0
    hard = min(P0S)
    k3d = {}
    for norm in NORMS:
        s = sorted([r for r in main if r["norm"] == norm and r["p0"] == hard], key=lambda r: r["G"])
        if len(s) >= 3:
            k3d[norm] = (slope([r["G"] for r in s], [r["median_T"] for r in s]), slope([r["G"] for r in s], [r["pred_T"] for r in s]))
    k3 = all(abs(a - b) <= 0.1 for a, b in k3d.values()) and "grpo" in k3d and k3d["grpo"][0] <= -0.3
    lines.append(f"K3 group-size slope at p0={hard}: " + "; ".join(f"{n} measured {a:+.3f} predicted {b:+.3f}" for n, (a, b) in k3d.items()) + f" -> {k3}")
    n_true = k1 + k2 + k3
    verdict = True if (k1 and k2) else (None if (k1 or k2) else False)
    line = kill_test(verdict, " ".join(lines))
    (RESULTS / "verdict.txt").write_text(line + "\n")
    extra = []
    big = [r for r in rows if r["eta"] == ETAS[1] and r["frac_solved"] == 1.0]
    if big:
        rb = np.array([r["median_T"] / r["pred_T"] for r in big])
        extra.append(f"eta={ETAS[1]} (reported): median ratio {np.median(rb):.3f}, in [0.8,1.25]: {np.mean((rb >= 0.8) & (rb <= 1.25)):.3f} of {len(big)}")
    sm = load_csv(RESULTS / "softmax_runs.csv")
    if sm:
        sm = [r for r in sm if r["frac_solved"] == 1.0]
        rs = np.array([r["median_T"] / r["pred_T"] for r in sm])
        extra.append(f"K4 softmax M=8 (reported): median ratio {np.median(rs):.3f}, in [0.8,1.25]: {np.mean((rs >= 0.8) & (rs <= 1.25)):.3f} of {len(sm)}")
    (RESULTS / "details.txt").write_text("\n".join(lines + det + extra) + "\n")
    for ln in lines + det + extra:
        log(ln)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ode", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--softmax", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    global N_PROMPTS
    log = lambda s: print(s, flush=True)
    if args.ode:
        for norm in NORMS:
            for G in GS:
                Tp = [predict_T(p0, G, norm, ETAS[0]) for p0 in P0S]
                log(f"{norm:6s} G={G:2d} " + " ".join(f"{t:9.0f}" for t in Tp))
        return
    if args.summarize:
        summarize(); return
    if args.smoke:
        N_PROMPTS = 40
        cells = [(p0, G, n, ETAS[0]) for p0 in [1e-3, 3e-2] for G in [4, 64] for n in NORMS]
        for r in run(cells, 2, log, "smoke"):
            log(f"{r['norm']:6s} G={r['G']:2d} p0={r['p0']:.0e} median={r['median_T']:.0f} pred={r['pred_T']:.0f} solved={r['frac_solved']}")
        return
    if args.softmax:
        N_PROMPTS = 100
        cells = [(p0, G, n, ETAS[0]) for p0 in [1e-3, 1e-2, 1e-1] for G in [4, 16, 64] for n in NORMS]
        run(cells, 8, log, "softmax_runs"); summarize(); return
    cells = [(p0, G, n, e) for e in ETAS for p0 in P0S for G in GS for n in NORMS]
    log(f"R26 pilot: {len(cells)} cells x {N_PROMPTS} prompts")
    run(cells, 2, log, "runs")
    summarize(log)


if __name__ == "__main__":
    main()

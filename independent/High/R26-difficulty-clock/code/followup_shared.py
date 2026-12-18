"""R26 follow-up: does the difficulty clock survive shared parameters, Adam, and the PPO clip?

M prompts share one parameter vector: logit_x = c_x + theta . f(x), f(x) ~ N(0, I/d), c_x = logit(p0_x), theta_0 = 0.
Each update samples b prompts uniformly; each draws G answers; advantages as in the pilot. Policy-gradient step on theta:
    g = (1/b) sum_x Delta_x f(x),  Delta_x = k(G-k)/G^2 (Dr. GRPO) or sqrt(k(G-k))/G (GRPO).
Prompt x's expected logit drift per update is eta * E[Delta_x] * |f(x)|^2 / M, i.e. the pilot's clock with
eta_eff(x) = eta |f(x)|^2 / M. Cross-prompt terms have mean zero and add interference noise.

Optimisers: 'sgd' (prediction applies), 'adam' (rescales theta's step; the clock's SHAPE in p0, not its scale, is predicted),
'clip' (SGD on the PPO-clipped surrogate, 4 epochs, eps = 0.2; reported only).
  python followup_shared.py --probe | --opt sgd|adam|clip --G g | --summarize
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from r26_clock import predict_T  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
M, DIM, BATCH, ETA_EFF = 512, 64, 64, 0.05
T_MAX = 150_000
BINS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]


def run(opt, G, norm, seed, lam=1.0, eps=0.2, epochs=4, adam_lr=1e-2):
    """logit_x = c_x + th_x + th_s . f(x). A share lam of each prompt's own drift goes through the shared vector:
    private step eta_p = (1-lam) ETA_EFF M, shared step eta_s = lam ETA_EFF M, so the own drift per global update is
    ETA_EFF * E[Delta] * ((1-lam) + lam |f_x|^2) and the clock predicts with that eta_eff."""
    rng = np.random.default_rng(seed)
    p0 = np.exp(rng.uniform(np.log(BINS[0]), np.log(BINS[-1]), M))
    c = np.log(p0 / (1 - p0)); F = rng.standard_normal((M, DIM)) / np.sqrt(DIM)
    eta_p = (1 - lam) * ETA_EFF * M; eta_s = lam * ETA_EFF * M
    thp = np.zeros(M); ths = np.zeros(DIM)
    mp = np.zeros(M); vp = np.zeros(M); ms = np.zeros(DIM); vs = np.zeros(DIM); tp = np.zeros(M)
    T = np.full(M, np.nan)
    for t in range(1, T_MAX + 1):
        idx = rng.choice(M, BATCH, replace=False)
        lg = c[idx] + thp[idx] + F[idx] @ ths; p = 1 / (1 + np.exp(-lg))
        k = rng.binomial(G, p)
        s_k = np.sqrt(k * (G - k)) / G
        if opt == "clip":
            Ap = np.where(s_k > 0, (1 - k / G) / np.where(s_k > 0, s_k, 1), 0.0) if norm == "grpo" else (1 - k / G)
            Am = np.where(s_k > 0, (-k / G) / np.where(s_k > 0, s_k, 1), 0.0) if norm == "grpo" else (-k / G)
            p_old = np.clip(p, 1e-12, 1 - 1e-12); dp_ = np.zeros(BATCH); ds_ = np.zeros(DIM)
            for _ in range(epochs):
                pn = np.clip(1 / (1 + np.exp(-(c[idx] + thp[idx] + dp_ + F[idx] @ (ths + ds_)))), 1e-12, 1 - 1e-12)
                act_p = (pn / p_old) < 1 + eps
                act_m = ((1 - pn) / (1 - p_old)) > 1 - eps
                gl = (k * Ap * (1 - pn) * act_p + (G - k) * Am * (-pn) * act_m) / G
                dp_ += (eta_p / epochs) * gl / BATCH
                ds_ += (eta_s / epochs) * (F[idx].T @ gl) / BATCH
            thp[idx] += dp_; ths += ds_
        else:
            delta = s_k if norm == "grpo" else k * (G - k) / G ** 2
            gp = delta / BATCH; gs = F[idx].T @ delta / BATCH
            if opt == "sgd":
                thp[idx] += eta_p * gp; ths += eta_s * gs
            else:  # Adam on both parameter groups; private Adam state advances only when the prompt is sampled
                tp[idx] += 1; ti = tp[idx]
                mp[idx] = 0.9 * mp[idx] + 0.1 * gp; vp[idx] = 0.999 * vp[idx] + 0.001 * gp * gp
                if lam < 1:
                    thp[idx] += (1 - lam) * adam_lr * (mp[idx] / (1 - 0.9 ** ti)) / (np.sqrt(vp[idx] / (1 - 0.999 ** ti)) + 1e-8)
                ms = 0.9 * ms + 0.1 * gs; vs = 0.999 * vs + 0.001 * gs * gs
                if lam > 0:
                    ths += lam * adam_lr * (ms / (1 - 0.9 ** t)) / (np.sqrt(vs / (1 - 0.999 ** t)) + 1e-8)
        if t % 50 == 0:
            pa = 1 / (1 + np.exp(-(c + thp + F @ ths)))
            new = np.isnan(T) & (pa >= 0.5)
            T[new] = t
            if not np.isnan(T).any():
                break
    eff = (1 - lam) + lam * (F ** 2).sum(1)
    return p0, T, eff


def cells(opt, G, lam, seeds=3):
    rows = []
    for norm in ("grpo", "drgrpo"):
        for sd in range(seeds):
            p0, T, eff = run(opt, G, norm, 100 + sd, lam=lam)
            for i in range(M):
                rows.append(dict(opt=opt, G=G, lam=lam, norm=norm, seed=sd, p0=p0[i], T=T[i],
                                 T_pred=predict_T(p0[i], G, norm, ETA_EFF * eff[i])))
    return rows


def binned(rows):
    out = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        for norm in ("grpo", "drgrpo"):
            rs = [r for r in rows if lo <= r["p0"] < hi and r["norm"] == norm]
            if rs:
                Ts = np.array([r["T"] for r in rs], float); Tp = np.array([r["T_pred"] for r in rs], float)
                solved = np.isfinite(Ts).mean()
                out[(lo, norm)] = dict(med_T=float(np.nanmedian(Ts)) if solved > 0.5 else np.nan, med_ratio=float(np.nanmedian(Ts / Tp)) if solved > 0.5 else np.nan, solved=solved)
    return out


def summarize():
    rows = []
    for p in sorted(RESULTS.glob("shared_*.csv")):
        rows += load_csv(p)
    lines = []; det = []
    hard, easy = BINS[0], BINS[-2]
    res = {}
    for opt in ("sgd", "adam", "clip"):
        for lam in sorted({r["lam"] for r in rows if r["opt"] == opt}):
            for G in sorted({r["G"] for r in rows if r["opt"] == opt and r["lam"] == lam}):
                b = binned([r for r in rows if r["opt"] == opt and r["lam"] == lam and r["G"] == G])
                ratios = [d["med_ratio"] for d in b.values()]
                fin = [x for x in ratios if np.isfinite(x)]
                within = np.mean([(0.8 <= x <= 1.25) if np.isfinite(x) else False for x in ratios])
                sp = {lo: b[(lo, "drgrpo")]["med_T"] / b[(lo, "grpo")]["med_T"] for lo in BINS[:-1] if (lo, "grpo") in b and (lo, "drgrpo") in b}
                solved = np.mean([d["solved"] for d in b.values()])
                res[(opt, lam, G)] = dict(within=within, sp_hard=sp.get(hard, np.nan), solved=solved)
                det.append(f"  {opt:4s} lam={lam:<4} G={G:2d}: bins with median T/T_pred in [0.8,1.25] {within:.2f}; solved {solved:.2f}; "
                           f"speed-up by bin " + ", ".join(f"{v:.2f}" for v in sp.values()) + f" (sqrt G = {np.sqrt(G):.2f}); T/T_pred by bin (GRPO) "
                           + ", ".join(f"{b[(lo, 'grpo')]['med_ratio']:.2f}" for lo in BINS[:-1] if (lo, 'grpo') in b))
    Gs = sorted({r["G"] for r in rows if r["opt"] == "sgd"})
    def holds(lam):
        return all(res[("sgd", lam, G)]["within"] >= 0.8 and abs(res[("sgd", lam, G)]["sp_hard"] / np.sqrt(G) - 1) <= 0.25 for G in Gs)
    k11 = holds(0.0) and holds(0.1)
    lams = sorted({r["lam"] for r in rows if r["opt"] == "sgd"})
    lines.append(f"K11 clock and sqrt(G) speed-up hold (SGD) at lam = 0 and 0.1: {holds(0.0)}, {holds(0.1)} -> {k11}")
    w = [np.mean([res[('sgd', l, G)]['within'] for G in Gs]) for l in lams]
    k12 = all(w[i + 1] <= w[i] + 1e-9 for i in range(len(w) - 1)) and w[-1] < 0.5
    lines.append(f"K12 the clock degrades monotonically with sharing: mean within-fraction by lam {lams}: " + ", ".join(f"{x:.2f}" for x in w) + f" (monotone, last < 0.5) -> {k12}")
    lines.append("  largest lam at which clock and speed-up hold (SGD): " + str(max([l for l in lams if holds(l)], default=None)))
    verdict = True if (k11 and k12) else (None if (k11 or k12) else False)
    line = kill_test(verdict, " ".join(l for l in lines if l.startswith("K")))
    (RESULTS / "shared_verdict.txt").write_text(line + "\n" + "\n".join(lines + det) + "\n")
    print("\n".join(lines + det))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true"); ap.add_argument("--opt"); ap.add_argument("--G", type=int); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); sys.exit()
    if args.probe:
        for opt in ("sgd", "adam", "clip"):
            for norm in ("grpo", "drgrpo"):
                t0 = time.time(); p0, T, nrm = run(opt, 16, norm, 999, lam=1.0)
                tp = np.array([predict_T(a, 16, norm, ETA_EFF * b) for a, b in zip(p0, nrm)])
                hard = p0 < 1e-3; easy = p0 > 0.1
                print(f"{opt} {norm}: solved {np.isfinite(T).mean():.2f}; median T/Tpred hard {np.nanmedian(T[hard] / tp[hard]):.2f} easy {np.nanmedian(T[easy] / tp[easy]):.2f}; "
                      f"median T hard {np.nanmedian(T[hard]):.0f} easy {np.nanmedian(T[easy]):.0f} [{time.time() - t0:.0f}s]", flush=True)
        sys.exit()
    rows = cells(args.opt, args.G, args.lam)
    save_csv(RESULTS / f"shared_{args.opt}_G{args.G}_lam{args.lam}.csv", rows)

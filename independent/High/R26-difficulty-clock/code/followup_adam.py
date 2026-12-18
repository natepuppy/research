"""R26 follow-up 2: the Adam clock.

Private per-prompt logits (lambda = 0) trained by Adam, as in followup_shared.py's 'adam' arm: each global update samples
BATCH of M prompts; a sampled prompt's scalar parameter gets g = Delta / BATCH and one Adam step (its Adam state advances
only when sampled). Prediction (no fitted constant): iterate Adam's recursion on the EXPECTED moments,
    m <- b1 m + (1-b1) E[Delta],  v <- b2 v + (1-b2) E[Delta^2],  theta <- theta + lr * mhat / sqrt(vhat),
from logit(p0) until theta >= 0, with E over k ~ Bin(G, sigmoid(theta)); T_pred = n_steps * M / BATCH.
Corollary: on hard prompts E[Delta]/sqrt(E[Delta^2]) ~ sqrt(G p) for both GRPO and Dr. GRPO, so the std division
does nothing and T ~ 1/sqrt(G p0).
  python followup_adam.py --G g --lr lr --b2 b2 | --summarize
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
M, BATCH, T_MAX = 512, 64, 150_000
BINS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
SEEDS = (200, 201, 202)
B1 = 0.9


def deltas(k, G, norm):
    return np.sqrt(k * (G - k)) / G if norm == "grpo" else k * (G - k) / G ** 2


def moments(p, G, norm):
    k = np.arange(G + 1)[:, None]; w = binom.pmf(k, G, p[None, :]); d = deltas(k, G, norm)
    return (w * d).sum(0), (w * d * d).sum(0)


def predict(p0, G, norm, lr, b2, nmax=60_000):
    th = np.log(p0 / (1 - p0)); m = np.zeros_like(th); v = np.zeros_like(th); T = np.full(len(th), np.nan)
    for n in range(1, nmax + 1):
        a, b = moments(1 / (1 + np.exp(-th)), G, norm)
        m = B1 * m + (1 - B1) * a; v = b2 * v + (1 - b2) * b
        th = th + lr * (m / (1 - B1 ** n)) / (np.sqrt(v / (1 - b2 ** n)) + 1e-8 * BATCH)
        new = np.isnan(T) & (th >= 0); T[new] = n * M / BATCH
        if not np.isnan(T).any():
            break
    return T


def quasi_static(p0, G, norm, lr):
    """first-order law: d theta/dt = lr (BATCH/M) E[Delta]/sqrt(E[Delta^2]) (reported only)."""
    out = []
    for x in p0:
        th = np.linspace(np.log(x / (1 - x)), 0, 2001); a, b = moments(1 / (1 + np.exp(-th)), G, norm)
        out.append(float(np.trapezoid(1 / (lr * BATCH / M * a / np.sqrt(b)), th)))
    return np.array(out)


def run(G, norm, seed, lr, b2):
    rng = np.random.default_rng(seed)
    p0 = np.exp(rng.uniform(np.log(BINS[0]), np.log(BINS[-1]), M)); th = np.log(p0 / (1 - p0))
    m = np.zeros(M); v = np.zeros(M); n = np.zeros(M); T = np.full(M, np.nan)
    for t in range(1, T_MAX + 1):
        idx = rng.choice(M, BATCH, replace=False)
        k = rng.binomial(G, 1 / (1 + np.exp(-th[idx])))
        g = deltas(k, G, norm) / BATCH
        n[idx] += 1; ni = n[idx]
        m[idx] = B1 * m[idx] + (1 - B1) * g; v[idx] = b2 * v[idx] + (1 - b2) * g * g
        th[idx] += lr * (m[idx] / (1 - B1 ** ni)) / (np.sqrt(v[idx] / (1 - b2 ** ni)) + 1e-8)
        if t % 50 == 0:
            new = np.isnan(T) & (th >= 0); T[new] = t
            if not np.isnan(T).any():
                break
    return p0, T


def job(G, lr, b2):
    rows = []
    for norm in ("grpo", "drgrpo"):
        for sd in SEEDS:
            p0, T = run(G, norm, sd, lr, b2)
            Tp = predict(p0, G, norm, lr, b2); Tq = quasi_static(p0, G, norm, lr)
            rows += [dict(G=G, lr=lr, b2=b2, norm=norm, seed=sd, p0=a, T=b, T_pred=c, T_qs=d) for a, b, c, d in zip(p0, T, Tp, Tq)]
            print(f"G={G} lr={lr} b2={b2} {norm} seed {sd}: solved {np.isfinite(T).mean():.2f}, median T/T_pred {np.nanmedian(T / Tp):.3f}", flush=True)
    save_csv(RESULTS / f"adam_G{G}_lr{lr}_b2{b2}.csv", rows)


def summarize():
    rows = []
    for p in sorted(RESULTS.glob("adam_G*.csv")):
        rows += load_csv(p)
    cfgs = sorted({(r["G"], r["lr"], r["b2"]) for r in rows})
    det, inband, k14a = [], [], []
    medT = {}
    for cfg in cfgs:
        rs = [r for r in rows if (r["G"], r["lr"], r["b2"]) == cfg]
        line = []
        for norm in ("grpo", "drgrpo"):
            ratios, qs = [], []
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                b = [r for r in rs if r["norm"] == norm and lo <= r["p0"] < hi]
                T = np.array([r["T"] for r in b], float); Tp = np.array([r["T_pred"] for r in b], float); Tq = np.array([r["T_qs"] for r in b], float)
                ok = np.isfinite(T).mean() > 0.5
                x = float(np.nanmedian(T / Tp)) if ok else np.nan
                ratios.append(x); qs.append(float(np.nanmedian(T / Tq)) if ok else np.nan)
                inband.append(bool(np.isfinite(x) and 0.8 <= x <= 1.25))
                medT[(cfg, norm, lo)] = float(np.nanmedian(T)) if ok else np.nan
            line.append(f"{norm}: T/T_pred " + ", ".join(f"{x:.2f}" for x in ratios) + " | T/T_quasistatic " + ", ".join(f"{x:.2f}" for x in qs))
        sp = medT[(cfg, "drgrpo", BINS[0])] / medT[(cfg, "grpo", BINS[0])]
        k14a.append(0.8 <= sp <= 1.25)
        det.append(f"  G={cfg[0]:2d} lr={cfg[1]} b2={cfg[2]}: hardest-bin Dr/GRPO speed-up {sp:.2f} (SGD clock: sqrt G = {np.sqrt(cfg[0]):.2f})\n    " + "\n    ".join(line))
    k13 = float(np.mean(inband))
    # G-slope in the hardest bin, lr = 1e-2, b2 = 0.999, measured vs predicted (median of T_pred over the same prompts)
    Gs = sorted({c[0] for c in cfgs if c[1] == 0.01 and c[2] == 0.999})
    slopes = []
    for norm in ("grpo", "drgrpo"):
        meas = [medT[((G, 0.01, 0.999), norm, BINS[0])] for G in Gs]
        pred = [np.median([r["T_pred"] for r in rows if (r["G"], r["lr"], r["b2"]) == (G, 0.01, 0.999) and r["norm"] == norm and BINS[0] <= r["p0"] < BINS[1]]) for G in Gs]
        sm = np.polyfit(np.log(Gs), np.log(meas), 1)[0]; spd = np.polyfit(np.log(Gs), np.log(pred), 1)[0]
        slopes.append((norm, sm, spd))
    k14b = all(abs(a - b) <= 0.1 for _, a, b in slopes)
    k13ok = k13 >= 0.8; k14 = all(k14a) and k14b
    lines = [f"K13 Adam-recursion clock: fraction of (config, normaliser, bin) cells with median T/T_pred in [0.8,1.25] = {k13:.3f} (>= 0.8) -> {k13ok}",
             f"K14 std division irrelevant under Adam: hardest-bin Dr/GRPO speed-up in [0.8,1.25] in all {len(k14a)} configs: {all(k14a)}; hardest-bin G-slope measured vs predicted "
             + "; ".join(f"{n} {a:.3f} vs {b:.3f}" for n, a, b in slopes) + f" (within 0.1): {k14b} -> {k14}"]
    verdict = True if (k13ok and k14) else (None if (k13ok or k14) else False)
    line = kill_test(verdict, " ".join(lines))
    (RESULTS / "adam_verdict.txt").write_text(line + "\n" + "\n".join(lines + det) + "\n")
    print(line); print("\n".join(det))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", type=int); ap.add_argument("--lr", type=float); ap.add_argument("--b2", type=float, default=0.999)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize() if a.summarize else job(a.G, a.lr, a.b2)

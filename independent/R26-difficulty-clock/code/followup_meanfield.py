"""R26 follow-up 3: a mean-field clock for shared parameters (SGD and Adam).

Model of followup_shared.py: logit_x = c_x + th_x + th_s . f(x). Replace every stochastic quantity by its expectation
over prompt sampling and answer sampling, and integrate the resulting deterministic dynamics per global update:
  SGD:  th_x += eta_p E[Delta_x] / M ;  th_s += eta_s (1/M) sum_y E[Delta_y] f(y)
  Adam: private: Adam recursion on expected moments per sampled step (follow-up 2), with sampled steps = t B/M;
        shared: m_s <- b1 m_s + (1-b1) E[g],  v_s <- b2 v_s + (1-b2) (E[g]^2 + Var[g]),
        g = (1/B) sum_{x in batch} Delta_x f(x),  Var[g]_j ~ (1/B) [ (1/M) sum_x E[Delta_x^2] f_xj^2 - E[g_j]^2 ].
Predicted T_x = first update at which c_x + th_x + th_s . f(x) >= 0 (checked every 50, as in the simulation).
No fitted constant. Hard prompts are 'carried': the shared vector is driven by the whole population.
  python followup_meanfield.py --probe | --opt sgd|adam --G g --lam l | --summarize
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from followup_shared import BATCH, BINS, DIM, ETA_EFF, M, T_MAX, run  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
B1, B2 = 0.9, 0.999
GRID = np.linspace(-12, 12, 6001)


def tables(G, norm):
    p = 1 / (1 + np.exp(-GRID)); k = np.arange(G + 1)[:, None]; w = binom.pmf(k, G, p[None, :])
    d = np.sqrt(k * (G - k)) / G if norm == "grpo" else k * (G - k) / G ** 2
    return (w * d).sum(0), (w * d * d).sum(0)


def predict(opt, G, norm, seed, lam, adam_lr=1e-2):
    rng = np.random.default_rng(seed)  # regenerate p0 and F exactly as followup_shared.run does
    p0 = np.exp(rng.uniform(np.log(BINS[0]), np.log(BINS[-1]), M))
    c = np.log(p0 / (1 - p0)); F = rng.standard_normal((M, DIM)) / np.sqrt(DIM)
    Ed, Ed2 = tables(G, norm)
    eta_p = (1 - lam) * ETA_EFF * M; eta_s = lam * ETA_EFF * M
    thp = np.zeros(M); ths = np.zeros(DIM)
    mp = np.zeros(M); vp = np.zeros(M); ms = np.zeros(DIM); vs = np.zeros(DIM)
    T = np.full(M, np.nan); frac = BATCH / M
    for t in range(1, T_MAX + 1):
        lg = np.clip(c + thp + F @ ths, GRID[0], GRID[-1])
        a = np.interp(lg, GRID, Ed); b = np.interp(lg, GRID, Ed2)
        Eg = F.T @ a / M
        if opt == "sgd":
            thp += eta_p * a / M; ths += eta_s * Eg
        else:
            n = t * frac  # expected number of sampled steps of a private parameter
            # private: one expected Adam step per sampled step -> frac of a step per global update
            mp += frac * ((1 - B1) * (a / BATCH - mp)); vp += frac * ((1 - B2) * (b / BATCH ** 2 - vp))
            if lam < 1:
                thp += frac * (1 - lam) * adam_lr * (mp / (1 - B1 ** n)) / (np.sqrt(vp / (1 - B2 ** n)) + 1e-8)
            var = np.maximum((F ** 2).T @ b / M - Eg ** 2, 0) / BATCH
            ms = B1 * ms + (1 - B1) * Eg; vs = B2 * vs + (1 - B2) * (Eg ** 2 + var)
            if lam > 0:
                ths += lam * adam_lr * (ms / (1 - B1 ** t)) / (np.sqrt(vs / (1 - B2 ** t)) + 1e-8)
        if t % 50 == 0:
            new = np.isnan(T) & (c + thp + F @ ths >= 0); T[new] = t
            if not np.isnan(T).any():
                break
    return p0, T


def compare(opt, G, lam, seeds, tag):
    rows = []
    for norm in ("grpo", "drgrpo"):
        for sd in seeds:
            p0, T, _ = run(opt, G, norm, sd, lam=lam)
            _, Tp = predict(opt, G, norm, sd, lam)
            rows += [dict(opt=opt, G=G, lam=lam, norm=norm, seed=sd, p0=a, T=b, T_pred=c) for a, b, c in zip(p0, T, Tp)]
            print(f"{tag} {opt} G={G} lam={lam} {norm} seed {sd}: solved {np.isfinite(T).mean():.2f} (pred {np.isfinite(Tp).mean():.2f})", flush=True)
    return rows


def table(rows):
    """per (opt, G, lam): per-bin median T/T_pred over prompts solved in both, solved fractions, hardest-bin speed-ups."""
    out = {}
    for key in sorted({(r["opt"], r["G"], r["lam"]) for r in rows}):
        rs = [r for r in rows if (r["opt"], r["G"], r["lam"]) == key]
        d = dict(ratio={}, solved={}, solved_pred={}, medT={}, medTp={})
        for norm in ("grpo", "drgrpo"):
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                b = [r for r in rs if r["norm"] == norm and lo <= r["p0"] < hi]
                T = np.array([r["T"] for r in b], float); Tp = np.array([r["T_pred"] for r in b], float)
                d["solved"][(norm, lo)] = np.isfinite(T).mean(); d["solved_pred"][(norm, lo)] = np.isfinite(Tp).mean()
                both = np.isfinite(T) & np.isfinite(Tp)
                d["ratio"][(norm, lo)] = float(np.median(T[both] / Tp[both])) if both.mean() > 0.5 else np.nan
                d["medT"][(norm, lo)] = float(np.nanmedian(T)) if np.isfinite(T).mean() > 0.5 else np.nan
                d["medTp"][(norm, lo)] = float(np.nanmedian(Tp)) if np.isfinite(Tp).mean() > 0.5 else np.nan
        out[key] = d
    return out


def report(rows):
    lines = []
    for key, d in table(rows).items():
        sp = d["medT"][("drgrpo", BINS[0])] / d["medT"][("grpo", BINS[0])]
        spp = d["medTp"][("drgrpo", BINS[0])] / d["medTp"][("grpo", BINS[0])]
        lines.append(f"  {key[0]} G={key[1]} lam={key[2]}: hardest-bin speed-up {sp:.2f} (pred {spp:.2f})")
        for norm in ("grpo", "drgrpo"):
            lines.append(f"    {norm}: T/T_pred " + ", ".join(f"{d['ratio'][(norm, lo)]:.2f}" for lo in BINS[:-1])
                         + " | solved " + ", ".join(f"{d['solved'][(norm, lo)]:.2f}/{d['solved_pred'][(norm, lo)]:.2f}" for lo in BINS[:-1]))
    return lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true"); ap.add_argument("--opt"); ap.add_argument("--G", type=int); ap.add_argument("--lam", type=float)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.probe:
        rows = compare(a.opt, a.G, a.lam, (999,), "probe")
        print("\n".join(report(rows)))
    elif a.summarize:
        rows = []
        for f in sorted(RESULTS.glob("mf_*.csv")):
            rows += load_csv(f)
        tab = table(rows)
        cells = [x for d in tab.values() for x in d["ratio"].values()]
        k15v = float(np.mean([np.isfinite(x) and 0.8 <= x <= 1.25 for x in cells]))
        fr = []
        for key in tab:
            rs = [r for r in rows if (r["opt"], r["G"], r["lam"]) == key]
            fr.append(abs(np.mean([np.isfinite(r["T"]) for r in rs]) - np.mean([np.isfinite(r["T_pred"]) for r in rs])))
        k16a = float(np.mean([x <= 0.05 for x in fr]))
        agree = float(np.mean([np.isfinite(r["T"]) == np.isfinite(r["T_pred"]) for r in rows]))
        k15 = k15v >= 0.8; k16 = k16a >= 0.8 and agree >= 0.8
        lines = [f"K15 per-prompt timing: fraction of (config, normaliser, bin) cells with median T/T_pred in [0.8,1.25] = {k15v:.3f} (>= 0.8) -> {k15}",
                 f"K16 fate: configs with |solved - predicted solved| <= 0.05: {k16a:.2f} (>= 0.8; max gap {max(fr):.3f}); per-prompt solved/unsolved agreement {agree:.3f} (>= 0.8) -> {k16}"]
        verdict = True if (k15 and k16) else (None if (k15 or k16) else False)
        line = kill_test(verdict, " ".join(lines))
        det = report(rows)
        (RESULTS / "mf_verdict.txt").write_text(line + "\n" + "\n".join(lines + det) + "\n")
        print(line); print("\n".join(det))
    else:
        rows = compare(a.opt, a.G, a.lam, (300, 301, 302), "main")
        save_csv(RESULTS / f"mf_{a.opt}_G{a.G}_lam{a.lam}.csv", rows)

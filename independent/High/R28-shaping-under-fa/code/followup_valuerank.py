"""R28 follow-up 4: does the in-loop neural predictor rank value error and harm on fresh seeds? (README, K11 and K12.)

Environment, potentials, initialisations, FQI schedule, ensembles A and B and predictor C are follow-up 3's
(followup_deepflip.py and followup_ensflip.py, imported). The batched MLP, its hand-written gradients and its Adam
step are the numpy ones ported to PyTorch (float64), so that the 200 networks of a seed train on one GPU.
A fourth group S of K networks per potential is regressed on Q* - Phi with no bootstrapping (reported only).
  --check          seed 7000 -> compares with results/ensflip_parts/seed_7000.csv (the numpy run); not part of the test
  --job SEED       one seed -> results/valuerank_parts/seed_SEED.csv
  --all            seeds 8000-8011, then --summarize
  --summarize      pool parts -> results/valuerank.csv, results/valuerank_verdict.txt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from followup_deepflip import ITERS, STEPS, G, env, potentials, lr_at, vpi  # noqa: E402
from followup_ensflip import K, group  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = list(range(8000, 8012))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def T(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64, device=DEV)


def fwd(Pr, X):
    W1, b1, W2, b2, W3, b3 = Pr
    h1 = X @ W1 + b1; z1 = h1.clamp_min(0)
    h2 = z1 @ W2 + b2; z2 = h2.clamp_min(0)
    return z2 @ W3 + b3, (h1, z1, h2, z2)


def fit(Pr, X, Y, steps, st, lr):
    W1, b1, W2, b2, W3, b3 = Pr
    n = X.shape[0]
    for _ in range(steps):
        out, (h1, z1, h2, z2) = fwd(Pr, X)
        e = (out - Y) / n
        g3 = z2.transpose(1, 2) @ e; gb3 = e.sum(1, keepdim=True)
        d2 = (e @ W3.transpose(1, 2)) * (h2 > 0)
        g2 = z1.transpose(1, 2) @ d2; gb2 = d2.sum(1, keepdim=True)
        d1 = (d2 @ W2.transpose(1, 2)) * (h1 > 0)
        g1 = X.T[None] @ d1; gb1 = d1.sum(1, keepdim=True)
        st["t"] += 1; t = st["t"]
        for i, (p, gr) in enumerate(zip(Pr, [g1, gb1, g2, gb2, g3, gb3])):
            st["m"][i].mul_(0.9).add_(gr, alpha=0.1); st["v"][i].mul_(0.999).addcmul_(gr, gr, value=0.001)
            p.sub_(lr * (st["m"][i] / (1 - 0.9 ** t)) / ((st["v"][i] / (1 - 0.999 ** t)).sqrt() + 1e-8))


def kmean(out, m):
    return out.reshape(K, m, *out.shape[1:]).mean(0)


@torch.no_grad()
def run_seed(seed, log):
    E = env(seed); Q = E["Q"]
    pots = potentials(E); names = list(pots); m = len(names); n = len(E["X"])
    Pm = np.stack([pots[k] for k in names]); PmK = np.tile(Pm, (K, 1))
    Vs = Q.max(1); pis = Q.argmax(1)
    t0 = time.time()
    X, P, pist = T(E["X"]), T(E["P"]), torch.as_tensor(pis, device=DEV)
    ar = torch.arange(n, device=DEV)
    Rs = T(E["R"][None] + G * np.einsum("san,mn->msa", E["P"], PmK) - PmK[:, :, None])
    Ysup = T(Q[None] - PmK[:, :, None])
    gs = [group(seed, t, m) for t in (1, 2, 3, 4)]                       # A, B, C as in follow-up 3; 4 = supervised
    Pr = [T(np.concatenate(z, 0)) for z in zip(*gs)]
    st = {"t": 0, "m": [torch.zeros_like(p) for p in Pr], "v": [torch.zeros_like(p) for p in Pr]}
    M = K * m
    boot = lambda v: G * torch.einsum("san,mn->msa", P, v)
    for it in range(ITERS):
        out, _ = fwd(Pr, X)
        yA = Rs + boot(out[:M].max(2).values)
        yB = Rs + boot(out[M:2 * M].max(2).values)
        yC = Rs + boot(out[2 * M:3 * M][:, ar, pist])
        fit(Pr, X, torch.cat([yA, yB, yC, Ysup], 0), STEPS, st, lr_at(it))
    out = fwd(Pr, X)[0].cpu().numpy()
    QA_all, QB_all, QC_all, f = out[:M], out[M:2 * M], out[2 * M:3 * M], out[3 * M:]
    QA, QB, QC = kmean(QA_all, m), kmean(QB_all, m), kmean(QC_all, m)
    eC = QC + Pm[:, :, None] - Q[None]
    eS = kmean(f, m) + Pm[:, :, None] - Q[None]
    sub = lambda p: float(np.mean(Vs - vpi(E, p)))
    rows = []
    piA_none = QA[0].argmax(1)
    for i, k in enumerate(names):
        pA = QA[i].argmax(1); pB = QB[i].argmax(1); pC = QC[i].argmax(1); pS = (Q + eS[i]).argmax(1)
        rows.append(dict(seed=seed, potential=k, n_states=n,
                         agree_C=float(np.mean(pC == pA)), agree_inv=float(np.mean(piA_none == pA)),
                         agree_replicate_ens=float(np.mean(pB == pA)),
                         frac_changed_vs_none=float(np.mean(pA != piA_none)),
                         flips_actual=float(np.mean(pA != pis)), flips_pred_C=float(np.mean(pC != pis)),
                         subopt_actual=sub(pA), subopt_replicate=sub(pB), subopt_pred_C=sub(pC), subopt_pred_S=sub(pS),
                         q_err=float(np.sqrt(np.mean((QA[i] + Pm[i][:, None] - Q) ** 2))),
                         q_err_replicate=float(np.sqrt(np.mean((QB[i] + Pm[i][:, None] - Q) ** 2))),
                         e_C=float(np.sqrt(np.mean(eC[i] ** 2))), e_S=float(np.sqrt(np.mean(eS[i] ** 2)))))
        r = rows[-1]
        log(f"    {k:14s} qerr {r['q_err']:.4f} eC {r['e_C']:.4f} eS {r['e_S']:.4f} subopt {r['subopt_actual']:.3f} "
            f"pred C/S {r['subopt_pred_C']:.3f}/{r['subopt_pred_S']:.3f} agree C/inv/rep {r['agree_C']:.2f}/{r['agree_inv']:.2f}/{r['agree_replicate_ens']:.2f}")
    log(f"  seed {seed}: done on {DEV} [{time.time() - t0:.0f}s]")
    return rows


def rank_stats(rows, pred, actual):
    seeds = sorted({r["seed"] for r in rows})
    within = [spearmanr([r[pred] for r in rows if r["seed"] == s], [r[actual] for r in rows if r["seed"] == s]).statistic for s in seeds]
    pooled = spearmanr([r[pred] for r in rows], [r[actual] for r in rows]).statistic
    return float(np.nanmedian(within)), float(pooled), within


def summarize(rows, log):
    save_csv(RESULTS / "valuerank.csv", rows)
    seeds = sorted({r["seed"] for r in rows})
    vC_med, vC_pool, vC = rank_stats(rows, "e_C", "q_err")
    vS_med, vS_pool, vS = rank_stats(rows, "e_S", "q_err")
    hC_med, hC_pool, hC = rank_stats(rows, "subopt_pred_C", "subopt_actual")
    hS_med, hS_pool, hS = rank_stats(rows, "subopt_pred_S", "subopt_actual")
    mean = lambda c: float(np.mean([r[c] for r in rows]))
    k11 = vC_pool >= 0.7 and vC_med >= 0.6
    k12 = hC_med >= 0.6
    sh = [r for r in rows if r["potential"] != "none"]
    ms = lambda c: float(np.mean([r[c] for r in sh]))
    txt = (f"K11 Spearman(||e_C||, ensemble value error): pooled {vC_pool:.3f} (>= 0.7) and median within-seed {vC_med:.3f} (>= 0.6) "
           f"over {len(seeds)} seeds, {len(rows)} runs -> {k11}. "
           f"K12 median within-seed Spearman(predicted C, actual suboptimality) = {hC_med:.3f} (>= 0.6) -> {k12}. "
           f"(reported) supervised residual: value error pooled {vS_pool:.3f}, within-seed {vS_med:.3f}; suboptimality within-seed {hS_med:.3f}, pooled {hS_pool:.3f}. "
           f"C suboptimality pooled {hC_pool:.3f}; predicted/actual mean suboptimality C {mean('subopt_pred_C') / mean('subopt_actual'):.2f}, "
           f"S {mean('subopt_pred_S') / mean('subopt_actual'):.2f}; agreement on shaped runs C {ms('agree_C'):.3f}, invariance {ms('agree_inv'):.3f}, "
           f"replicate ensemble {ms('agree_replicate_ens'):.3f}")
    line = kill_test(True if (k11 and k12) else (None if (k11 or k12) else False), txt)
    (RESULTS / "valuerank_verdict.txt").write_text(line + "\n")
    log("within-seed Spearman, value error, C: " + " ".join(f"{x:.2f}" for x in vC))
    log("within-seed Spearman, value error, S: " + " ".join(f"{x:.2f}" for x in vS))
    log("within-seed Spearman, suboptimality, C: " + " ".join(f"{x:.2f}" for x in hC))
    log("within-seed Spearman, suboptimality, S: " + " ".join(f"{x:.2f}" for x in hS))
    for k in dict.fromkeys(r["potential"] for r in rows):
        rs = [r for r in rows if r["potential"] == k]
        log(f"  {k:14s} " + " ".join(f"{c} {np.mean([r[c] for r in rs]):.4f}" for c in
                                      ("q_err", "e_C", "e_S", "subopt_actual", "subopt_pred_C", "subopt_pred_S", "frac_changed_vs_none",
                                       "agree_C", "agree_inv", "agree_replicate_ens")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int); ap.add_argument("--all", action="store_true")
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if a.check:
        new = run_seed(7000, log)
        old = load_csv(RESULTS / "ensflip_parts" / "seed_7000.csv")
        cols = ("q_err", "e_C", "subopt_actual", "subopt_pred_C", "agree_C", "agree_inv", "agree_replicate_ens")
        log("seed 7000, numpy run (follow-up 3) against this port; largest absolute difference over the 10 potentials")
        for c in cols:
            d = max(abs(o[c] - nw[c]) for o, nw in zip(old, new))
            log(f"  {c:20s} {d:.2e}   (numpy mean {np.mean([o[c] for o in old]):.4f}, port mean {np.mean([nw[c] for nw in new]):.4f})")
        return
    for s in ([a.job] if a.job is not None else SEEDS if a.all else []):
        save_csv(RESULTS / "valuerank_parts" / f"seed_{s}.csv", run_seed(s, log))
    if a.summarize or a.all:
        rows = []
        for s in SEEDS:
            rows += load_csv(RESULTS / "valuerank_parts" / f"seed_{s}.csv")
        log(f"{len(rows)} rows from {len({r['seed'] for r in rows})} seeds")
        summarize(rows, log)


if __name__ == "__main__":
    main()

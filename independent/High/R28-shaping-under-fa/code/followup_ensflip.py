"""R28 follow-up 3: the flip criterion for a neural critic, against an ENSEMBLE learner, with an in-loop stand-in for Pi.

Environment, potentials, MLP, FQI schedule: identical to follow-up 2 (code/followup_deepflip.py, imported).
Per (seed, potential):
  A  target ensemble: K shaped-FQI learners (inits shared across potentials); greedy action = argmax of the K-mean Q.
  B  replicate ensemble: K more learners from disjoint inits; agreement(A, B) is the noise ceiling.
  C  primary predictor, fitted Q-EVALUATION of pi* on the shaped reward with the same net, init family, schedule and
     budget as the learner (target R_Phi + g P Qhat(s', pi*(s'))), K inits disjoint from A and B, K-mean.
     z = Qhat_C + Phi is the neural (I - g Pi P_{pi*})^{-1} (I - Pi)(Phi - Q*) + Q* with Pi = the in-loop network.
     Predicted greedy action = argmax_a (Q* + e) = argmax_a Qhat_C. Never uses A's or B's output.
  S  secondary (follow-up 2's predictor b, ensembled): supervised residual e0 then neural Neumann series. Probe (seed 999) only;
     dropped from the main run for compute.
Invariance baseline: A's greedy action under Phi = A's greedy action under Phi = none.
  --probe         seed 999 only -> scratchpad
  --job SEED      one seed -> results/ensflip_parts/seed_SEED.csv
  --summarize     pool parts -> results/ensflip.csv, results/ensflip_verdict.txt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, load_csv, save_csv  # noqa: E402
from r28_shaping import new_adam  # noqa: E402
from followup_deepflip import ITERS, STEPS, G, env, potentials, init, fwd, fit, lr_at, vpi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCRATCH = ROOT / "scratch"  # probe outputs; not part of the results
K = 5
SEEDS = list(range(7000, 7006))


def group(seed, tag, m):
    """K inits, each repeated over the m potentials; row index = k * m + i."""
    parts = [init(np.random.default_rng([seed, tag, k]), 1) for k in range(K)]
    return [np.concatenate([np.repeat(p[j], m, 0) for p in parts], 0) for j in range(6)]


def kmean(out, m):
    return out.reshape(K, m, *out.shape[1:]).mean(0)


def run_seed(seed, log, secondary=True):
    E = env(seed); X, P, R, Q = E["X"], E["P"], E["R"], E["Q"]
    pots = potentials(E); names = list(pots); m = len(names); n = len(X)
    Pm = np.stack([pots[k] for k in names]); PmK = np.tile(Pm, (K, 1))
    Vs = Q.max(1); pis = Q.argmax(1)
    t0 = time.time()
    Rs = R[None] + G * np.einsum("san,mn->msa", P, PmK) - PmK[:, :, None]        # (K m) x n x A
    Ysup = Q[None] - PmK[:, :, None]
    gs = [group(seed, t, m) for t in ((1, 2, 3, 4) if secondary else (1, 2, 3))]
    Pr = [np.concatenate(z, 0) for z in zip(*gs)]; st = new_adam(Pr); M = K * m
    for it in range(ITERS):
        out, _ = fwd(Pr, X)
        yA = Rs + G * np.einsum("san,mn->msa", P, out[:M].max(2))
        yB = Rs + G * np.einsum("san,mn->msa", P, out[M:2 * M].max(2))
        yC = Rs + G * np.einsum("san,mn->msa", P, out[2 * M:3 * M][:, np.arange(n), pis])
        fit(Pr, X, np.concatenate([yA, yB, yC] + ([Ysup] if secondary else []), 0), STEPS, st, lr_at(it))
    out, _ = fwd(Pr, X)
    QA_all, QB_all, QC_all, f = out[:M], out[M:2 * M], out[2 * M:3 * M], out[3 * M:]
    log(f"  seed {seed}: ensembles done [{time.time() - t0:.0f}s]")
    eS = np.full((m, n, Q.shape[1]), np.nan)
    if secondary:
        e0 = f + PmK[:, :, None] - Q[None]
        Am = group(seed, 5, m); sta = new_adam(Am)
        for it in range(ITERS):
            gq, _ = fwd(Am, X)
            e = e0 + gq
            fit(Am, X, G * np.einsum("san,mn->msa", P, e[:, np.arange(n), pis]), STEPS, sta, lr_at(it))
        gq, _ = fwd(Am, X); eS = kmean(e0 + gq, m)
        log(f"  seed {seed}: secondary amplified done [{time.time() - t0:.0f}s]")
    QA, QB, QC = kmean(QA_all, m), kmean(QB_all, m), kmean(QC_all, m)
    QA0 = QA_all[:m]; QB0 = QB_all[:m]                                               # single members (comparison)
    eC = QC + Pm[:, :, None] - Q[None]
    sub = lambda p: float(np.mean(Vs - vpi(E, p)))
    rows = []
    piA_none = QA[0].argmax(1); piB_none = QB[0].argmax(1)
    for i, k in enumerate(names):
        pA = QA[i].argmax(1); pB = QB[i].argmax(1); pC = QC[i].argmax(1); pS = (Q + eS[i]).argmax(1) if secondary else np.full(n, -1)
        fl = pA != piA_none
        rows.append(dict(seed=seed, potential=k, n_states=n,
                         agree_C=float(np.mean(pC == pA)), agree_S=float(np.mean(pS == pA)) if secondary else np.nan,
                         agree_inv=float(np.mean(piA_none == pA)), agree_inv_cross=float(np.mean(piB_none == pA)),
                         agree_replicate_ens=float(np.mean(pB == pA)),
                         agree_replicate_single=float(np.mean(QB0[i].argmax(1) == QA0[i].argmax(1))),
                         agree_C_single=float(np.mean(pC == QA0[i].argmax(1))),
                         frac_changed_vs_none=float(np.mean(fl)),
                         agree_C_on_changed=float(np.mean(pC[fl] == pA[fl])) if fl.any() else np.nan,
                         flips_actual=float(np.mean(pA != pis)), flips_pred_C=float(np.mean(pC != pis)), flips_pred_S=float(np.mean(pS != pis)) if secondary else np.nan,
                         subopt_actual=sub(pA), subopt_replicate=sub(pB), subopt_pred_C=sub(pC), subopt_pred_S=sub(pS) if secondary else np.nan,
                         q_err=float(np.sqrt(np.mean((QA[i] + Pm[i][:, None] - Q) ** 2))),
                         e_C=float(np.sqrt(np.mean(eC[i] ** 2))), e_S=float(np.sqrt(np.mean(eS[i] ** 2)))))
        r = rows[-1]
        log(f"    {k:14s} chg {r['frac_changed_vs_none']:.2f} off* {r['flips_actual']:.2f} agree C/S/inv/repE/rep1 "
            f"{r['agree_C']:.2f}/{r['agree_S']:.2f}/{r['agree_inv']:.2f}/{r['agree_replicate_ens']:.2f}/{r['agree_replicate_single']:.2f} "
            f"subopt {r['subopt_actual']:.3f} pred C/S {r['subopt_pred_C']:.3f}/{r['subopt_pred_S']:.3f} qerr {r['q_err']:.3f} eC {r['e_C']:.3f}")
    return rows


def summarize(rows, out_csv, out_verdict):
    save_csv(out_csv, rows)
    sh = [r for r in rows if r["potential"] != "none"]
    mean = lambda c, rs=sh: float(np.mean([r[c] for r in rs]))
    ac, ai, arep = mean("agree_C"), mean("agree_inv"), mean("agree_replicate_ens")
    seeds = sorted({r["seed"] for r in rows})
    rhos = lambda c: [spearmanr([r[c] for r in rows if r["seed"] == s], [r["subopt_actual"] for r in rows if r["seed"] == s]).statistic for s in seeds]
    rC, rS = rhos("subopt_pred_C"), rhos("subopt_pred_S")
    rho_C = float(np.nanmedian(rC)); rho_S = float(np.nanmedian(rS))
    ratio_C = mean("subopt_pred_C", rows) / mean("subopt_actual", rows)
    ratio_S = mean("subopt_pred_S", rows) / mean("subopt_actual", rows)
    k9 = (ac - ai) >= 0.03
    k10 = rho_C >= 0.6 and 0.5 <= ratio_C <= 2.0
    w = np.array([r["frac_changed_vs_none"] for r in sh])
    chg = float(np.nansum([r["agree_C_on_changed"] * c for r, c in zip(sh, w)]) / w.sum())
    txt = (f"K9 (predictor C, in-loop FQE of pi*) agreement with ensemble shaped greedy action on shaped runs {ac:.3f} vs invariance {ai:.3f}: "
           f"margin {ac - ai:+.3f} (>= +0.03) -> {k9}; ensemble replicate ceiling {arep:.3f}. "
           f"K10 median within-seed Spearman(pred C, actual suboptimality) = {rho_C:.3f} (>= 0.6) and pooled mean predicted/actual "
           f"suboptimality = {ratio_C:.2f} (in [0.5, 2]) over {len(seeds)} seeds -> {k10}. "
           f"(reported) secondary S (supervised + Neumann, ensembled): agreement {mean('agree_S'):.3f}, Spearman {rho_S:.3f}, ratio {ratio_S:.2f}; "
           f"C on states changed vs unshaped ({w.mean():.3f} of states) {chg:.3f}; invariance with other-init unshaped ensemble {mean('agree_inv_cross'):.3f}; "
           f"single-net replicate {mean('agree_replicate_single'):.3f}")
    line = kill_test(True if (k9 and k10) else (None if (k9 or k10) else False), txt)
    out_verdict.write_text(line + "\n")
    return dict(rC=rC, rS=rS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int); ap.add_argument("--summarize", action="store_true"); ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if a.probe:
        summarize(run_seed(999, log), SCRATCH / "ens_probe.csv", SCRATCH / "ens_probe_verdict.txt")
        return
    if a.job is not None:
        save_csv(RESULTS / "ensflip_parts" / f"seed_{a.job}.csv", run_seed(a.job, log, secondary=False))   # S probed on seed 999 only
    if a.summarize:
        rows = []
        for s in SEEDS:
            rows += load_csv(RESULTS / "ensflip_parts" / f"seed_{s}.csv")
        log(f"{len(rows)} rows from {len({r['seed'] for r in rows})} seeds")
        ex = summarize(rows, RESULTS / "ensflip.csv", RESULTS / "ensflip_verdict.txt")
        log("within-seed Spearman C: " + " ".join(f"{x:.2f}" for x in ex["rC"]))
        log("within-seed Spearman S: " + " ".join(f"{x:.2f}" for x in ex["rS"]))
        for k in dict.fromkeys(r["potential"] for r in rows):
            rs = [r for r in rows if r["potential"] == k]
            log(f"  {k:14s} " + " ".join(f"{c} {np.mean([r[c] for r in rs]):.3f}" for c in
                                          ("frac_changed_vs_none", "flips_actual", "agree_C", "agree_S", "agree_inv", "agree_replicate_ens",
                                           "agree_replicate_single", "subopt_actual", "subopt_pred_C", "subopt_pred_S", "q_err", "e_C")))


if __name__ == "__main__":
    main()

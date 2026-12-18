"""R28 follow-up: a policy-level flip criterion. Linearise the shaped fitted-Q fixed point around Q*:
    e = (I - g Pi P_{pi*})^{-1} (I - Pi)(Phi - Q*),   predicted greedy action = argmax_a (Q* + e)(s, a).
State s flips (relative to pi*) iff some action's error advantage e(s,a) - e(s,a*) exceeds its true gap.
Fresh MDPs (seeds 5000+), never used in the probe. Writes results/flip.csv, results/flip_verdict.txt."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import kill_test, save_csv
R_ = Path(__file__).resolve().parents[1] / "results"
n, nA, d, g, N_MDP = 30, 3, 24, 0.95, 50
rows = []
for inst in range(N_MDP):
    rng = np.random.default_rng(5000 + inst)
    P = rng.dirichlet(np.ones(n) * 0.3, size=(n, nA)); R = rng.uniform(-1, 1, (n, nA))
    Q = np.zeros((n, nA))
    for _ in range(3000):
        Q = R + g * P @ Q.max(1)
    Vs = Q.max(1); pis = Q.argmax(1)
    F = rng.standard_normal((n * nA, d)) / np.sqrt(d); D = np.eye(n * nA) / (n * nA)
    Pi = F @ np.linalg.solve(F.T @ D @ F, F.T @ D); I = np.eye(n * nA)
    Psa = np.zeros((n * nA, n * nA))
    for s in range(n):
        for a in range(nA):
            Psa[s * nA + a, np.arange(n) * nA + pis] = P[s, a]
    xi = rng.standard_normal(n); sd = Vs.std()
    pots = {"none": 0 * Vs, "V*": Vs, "half_V*": 0.5 * Vs}
    for e_ in (0.25, 0.5, 1.0, 2.0):
        pots[f"V*+noise{e_}"] = Vs + e_ * sd * xi / xi.std(); pots[f"noise{e_}"] = e_ * sd * xi / xi.std()
    pi_none = None
    for k, p in pots.items():
        pl = np.repeat(p, nA); Rs = R + g * P @ p - p[:, None]; w = np.zeros(d)
        for _ in range(300):
            Qh = (F @ w).reshape(n, nA); y = (Rs + g * P @ Qh.max(1)).ravel(); w = np.linalg.solve(F.T @ D @ F, F.T @ D @ y)
        Qh = (F @ w).reshape(n, nA); pi = Qh.argmax(1)
        if k == "none":
            pi_none = pi.copy()
        Vpi = np.linalg.solve(np.eye(n) - g * P[np.arange(n), pi], R[np.arange(n), pi])
        e = np.linalg.solve(I - g * Pi @ Psa, (I - Pi) @ (pl - Q.ravel())).reshape(n, nA)
        pip = (Q + e).argmax(1)
        Vp = np.linalg.solve(np.eye(n) - g * P[np.arange(n), pip], R[np.arange(n), pip])
        rows.append(dict(inst=inst, potential=k, agree_pred=float(np.mean(pip == pi)), agree_invariance=float(np.mean(pi_none == pi)),
                         flips_pred=float(np.mean(pip != pis)), flips_actual=float(np.mean(pi != pis)),
                         subopt_pred=float(np.mean(Vs - Vp)), subopt_actual=float(np.mean(Vs - Vpi))))
save_csv(R_ / "flip.csv", rows)
ap = np.mean([r["agree_pred"] for r in rows]); ai = np.mean([r["agree_invariance"] for r in rows if r["potential"] != "none"])
ap_s = np.mean([r["agree_pred"] for r in rows if r["potential"] != "none"])
rhos = [spearmanr([r["subopt_pred"] for r in rows if r["inst"] == i], [r["subopt_actual"] for r in rows if r["inst"] == i]).statistic for i in range(N_MDP)]
rho = float(np.nanmedian(rhos))
rf = float(np.corrcoef([r["flips_pred"] for r in rows], [r["flips_actual"] for r in rows])[0, 1])
k5 = ap >= 0.80 and (ap_s - ai) >= 0.10
k6 = rho >= 0.5
txt = (f"K5 predicted greedy action = shaped-FQI greedy action in {ap:.3f} of states (>=0.80); on shaped runs {ap_s:.3f} vs invariance baseline {ai:.3f} (margin >=0.10) -> {k5}. "
       f"K6 median within-MDP Spearman(predicted, actual suboptimality) = {rho:.3f} (>=0.5) -> {k6}. "
       f"(reported) Pearson(predicted, actual fraction of states flipped from pi*) = {rf:.3f}")
line = kill_test(True if (k5 and k6) else (None if (k5 or k6) else False), txt)
(R_ / "flip_verdict.txt").write_text(line + "\n")

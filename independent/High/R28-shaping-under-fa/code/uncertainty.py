"""Bootstrap intervals for the statistics quoted in paper/paper_rlc.md. Reads results/*.csv, trains nothing.

Every interval is a 95% percentile interval from 10,000 bootstrap resamples of the independent unit of the
study (the random process, MDP or environment seed), with all potentials of a resampled unit kept together.
Writes results/uncertainty.txt.

    python code/uncertainty.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
B = 10_000


def load(name):
    rows = list(csv.DictReader(open(RES / name)))
    for r in rows:
        for k, v in r.items():
            if k in ("potential",):
                continue
            if v in ("True", "False"):
                r[k] = v == "True"
            else:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


_WITHIN = {}


def groups(rows, key):
    _WITHIN.clear()  # the cache is keyed by object identity, so it must not outlive the units it was built from
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return [g[k] for k in sorted(g)]


def boot(units, stat, rng):
    """Point estimate on all units and a 95% percentile interval from resampling units with replacement."""
    point = stat(units)
    n = len(units)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = stat([units[i] for i in idx])
        if v == v:
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, lo, hi


def sp(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return float(spearmanr(x, y)[0])


def wsp(m, cx, cy):
    """Spearman of two columns within one unit. A unit's rows do not change under resampling, so the value is cached."""
    key = (id(m), cx, cy)
    if key not in _WITHIN:
        _WITHIN[key] = sp([r[cx] for r in m], [r[cy] for r in m])
    return _WITHIN[key]


def flat(units):
    return [r for u in units for r in u]


def main():
    rng = np.random.default_rng(0)
    out = ["Bootstrap 95% intervals (10,000 resamples of the independent unit; percentile method). "
           "Format: statistic = point [low, high] (unit, number of units).", ""]

    def add(label, units, stat, unit, fmt="{:.3f}"):
        p, lo, hi = boot(units, stat, rng)
        out.append(f"{label} = {fmt.format(p)} [{fmt.format(lo)}, {fmt.format(hi)}] ({unit}, n = {len(units)})")

    # ---- Section 4.1, linear evaluation
    U = groups(load("linear.csv"), "inst")
    out.append("== 4.1 linear evaluation (results/linear.csv)")
    add("K1 Pearson(measured, predicted error) over all cases", U,
        lambda u: float(pearsonr([r["err_measured"] for r in flat(u)], [r["err_predicted"] for r in flat(u)])[0]), "process", "{:.5f}")
    add("K1 median relative deviation |measured - predicted| / predicted over all cases (as registered: predicted floored at 1e-9)", U,
        lambda u: float(np.median([abs(r["err_measured"] - r["err_predicted"]) / max(r["err_predicted"], 1e-9) for r in flat(u)])),
        "process", "{:.5f}")
    for pot in ("none", "V"):
        add(f"median error with potential {pot}", U,
            lambda u, pot=pot: float(np.median([r["err_measured"] for r in flat(u) if r["potential"] == pot])), "process", "{:.4f}")
    ratio = [r["err_measured"] / r["residual"] for r in flat(U) if r["residual"] > 1e-9]
    out.append(f"measured error / residual norm, cases with a nonzero residual ({len(ratio)}): min {min(ratio):.3f}, "
               f"median {np.median(ratio):.3f}, max {max(ratio):.3f}; Corollary 1 allows [1, {1 / np.sqrt(1 - 0.95 ** 2):.3f}]")
    add("median of that ratio", U,
        lambda u: float(np.median([r["err_measured"] / r["residual"] for r in flat(u) if r["residual"] > 1e-9])), "process")
    add("mean error with potential V", U, lambda u: float(np.mean([r["err_measured"] for r in flat(u) if r["potential"] == "V"])), "process", "{:.4f}")
    add("mean error with no potential", U, lambda u: float(np.mean([r["err_measured"] for r in flat(u) if r["potential"] == "none"])), "process")
    out.append("")

    # ---- Section 4.2, linear control
    U = groups(load("control.csv"), "inst")
    out.append("== 4.2 linear control (results/control.csv)")
    out.append(f"runs converged: {sum(r['converged'] for r in flat(U))}/{len(flat(U))}")
    rho = [sp([r["residual"] for r in u], [r["q_err"] for r in u]) for u in U]
    out.append(f"K2 within-MDP Spearman(residual, value error): median {np.median(rho):.3f}, min {min(rho):.3f}, equal to 1 in "
               f"{sum(x > 0.9999 for x in rho)}/{len(rho)} MDPs")
    add("K2 median within-MDP Spearman(residual, value error)", U,
        lambda u: float(np.median([wsp(m, "residual", "q_err") for m in u])), "MDP")
    shaped = lambda m: [r for r in m if r["potential"] != "none"]
    add("median over shaped runs of the fraction of states whose greedy action changed", U,
        lambda u: float(np.median([r["frac_actions_changed"] for m in u for r in shaped(m)])), "MDP")
    add("median value error / residual, runs with a nonzero residual", U,
        lambda u: float(np.median([r["q_err"] / r["residual"] for r in flat(u) if r["residual"] > 1e-9])), "MDP")
    out.append("max value error / residual: %.3f" % max(r["q_err"] / r["residual"] for r in flat(U) if r["residual"] > 1e-9))
    add("median within-MDP Spearman(residual, suboptimality)", U,
        lambda u: float(np.nanmedian([wsp(m, "residual", "subopt") for m in u])), "MDP")

    def vstar(m, col, better):
        none = next(r for r in m if r["potential"] == "none")
        v = next(r for r in m if r["potential"] == "V*")
        return better(v[col], none[col])

    add("share of MDPs where V* lowers the value error", U, lambda u: float(np.mean([vstar(m, "q_err", lambda a, b: a < b) for m in u])), "MDP")
    add("share of MDPs where V* leaves the policy as good or better", U,
        lambda u: float(np.mean([vstar(m, "subopt", lambda a, b: a <= b + 1e-12) for m in u])), "MDP")

    def moved(u):
        v = []
        for m in u:
            none = next(r for r in m if r["potential"] == "none")
            v += [abs(r["subopt"] - none["subopt"]) > 0.1 for r in shaped(m)]
        return float(np.mean(v))

    add("share of (MDP, potential) pairs where suboptimality moves by more than 0.1", U, moved, "MDP")
    out.append("")

    # ---- Section 4.3, small neural critic
    U = groups(load("deep.csv"), "seed")
    out.append("== 4.3 small neural critic (results/deep.csv)")
    add("K3 median per-seed Spearman(supervised residual, value error)", U,
        lambda u: float(np.median([wsp(s, "sup_residual", "q_err") for s in u])), "seed")
    out.append("")

    # ---- Section 5, linear flip criterion
    U = groups(load("flip.csv"), "inst")
    out.append("== 5 linear flip criterion (results/flip.csv)")
    add("K5 agreement of the criterion, all runs", U, lambda u: float(np.mean([r["agree_pred"] for r in flat(u)])), "MDP")
    add("K5 agreement of the criterion, shaped runs", U, lambda u: float(np.mean([r["agree_pred"] for m in u for r in shaped(m)])), "MDP")
    add("K5 agreement of invariance, shaped runs", U, lambda u: float(np.mean([r["agree_invariance"] for m in u for r in shaped(m)])), "MDP")
    add("K5 criterion minus invariance, shaped runs", U,
        lambda u: float(np.mean([r["agree_pred"] - r["agree_invariance"] for m in u for r in shaped(m)])), "MDP")
    add("K6 median within-MDP Spearman(predicted, actual suboptimality)", U,
        lambda u: float(np.nanmedian([wsp(m, "subopt_pred", "subopt_actual") for m in u])), "MDP")
    add("Pearson(predicted, actual fraction of states flipped)", U,
        lambda u: float(pearsonr([r["flips_pred"] for r in flat(u)], [r["flips_actual"] for r in flat(u)])[0]), "MDP")
    out.append("")

    # ---- Section 6.1
    U = groups(load("deepflip.csv"), "seed")
    out.append("== 6.1 neural criterion against a single network (results/deepflip.csv)")
    add("K7 agreement of the criterion, shaped runs", U, lambda u: float(np.mean([r["agree_b"] for m in u for r in shaped(m)])), "seed")
    add("K7 agreement of invariance, shaped runs", U, lambda u: float(np.mean([r["agree_inv"] for m in u for r in shaped(m)])), "seed")
    add("K7 criterion minus invariance, shaped runs", U, lambda u: float(np.mean([r["agree_b"] - r["agree_inv"] for m in u for r in shaped(m)])), "seed")
    add("agreement of a replicate learner, shaped runs", U, lambda u: float(np.mean([r["agree_replicate"] for m in u for r in shaped(m)])), "seed")
    add("K8 median within-seed Spearman(predicted, actual suboptimality)", U,
        lambda u: float(np.nanmedian([wsp(m, "subopt_pred_b", "subopt_actual") for m in u])), "seed")
    out.append("")

    # ---- Sections 6.2 and 6.3
    for name, title in (("ensflip.csv", "6.2 in-loop criterion against an ensemble"), ("valuerank.csv", "6.3 rankings on fresh environments")):
        U = groups(load(name), "seed")
        out.append(f"== {title} (results/{name})")
        add("agreement of the criterion, shaped runs", U, lambda u: float(np.mean([r["agree_C"] for m in u for r in shaped(m)])), "seed")
        add("agreement of invariance, shaped runs", U, lambda u: float(np.mean([r["agree_inv"] for m in u for r in shaped(m)])), "seed")
        add("criterion minus invariance, shaped runs", U, lambda u: float(np.mean([r["agree_C"] - r["agree_inv"] for m in u for r in shaped(m)])), "seed")
        add("agreement of a replicate ensemble, shaped runs", U, lambda u: float(np.mean([r["agree_replicate_ens"] for m in u for r in shaped(m)])), "seed")
        add("median within-seed Spearman(predicted, actual suboptimality)", U,
            lambda u: float(np.nanmedian([wsp(m, "subopt_pred_C", "subopt_actual") for m in u])), "seed")
        add("pooled Spearman(predicted, actual suboptimality)", U,
            lambda u: sp([r["subopt_pred_C"] for r in flat(u)], [r["subopt_actual"] for r in flat(u)]), "seed")
        add("predicted / actual mean suboptimality", U,
            lambda u: float(np.mean([r["subopt_pred_C"] for r in flat(u)]) / np.mean([r["subopt_actual"] for r in flat(u)])), "seed")
        add("pooled Spearman(predictor error norm, value error)", U, lambda u: sp([r["e_C"] for r in flat(u)], [r["q_err"] for r in flat(u)]), "seed")
        add("median within-seed Spearman(predictor error norm, value error)", U,
            lambda u: float(np.nanmedian([wsp(m, "e_C", "q_err") for m in u])), "seed")
        if name == "valuerank.csv":
            add("supervised residual: pooled Spearman with value error", U, lambda u: sp([r["e_S"] for r in flat(u)], [r["q_err"] for r in flat(u)]), "seed")
            add("supervised residual: median within-seed Spearman with value error", U,
                lambda u: float(np.nanmedian([wsp(m, "e_S", "q_err") for m in u])), "seed")
            for pot in ("none", "V*+0.5iid", "V*+1iid", "smooth", "checker"):
                add(f"mean ensemble suboptimality, {pot}", U,
                    lambda u, pot=pot: float(np.mean([r["subopt_actual"] for r in flat(u) if r["potential"] == pot])), "seed", "{:.4f}")
        out.append("")

    text = "\n".join(out) + "\n"
    (RES / "uncertainty.txt").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

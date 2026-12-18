"""AdaStop (Mathieu et al., 2023) as a comparator on the paper's streams.

AdaStop is a group-sequential permutation test: K interims, n new runs per agent at each, a
linear alpha-spending schedule, and boundaries computed from the permutation distribution of
the summed block mean differences, conditional on not having rejected earlier. It is
distribution-free, but its null is that the two score distributions are equal (the runs of an
interim are exchangeable between the agents), not that the mean difference is zero, and it needs
the maximum budget nK in advance. It takes the two agents' scores, not paired differences.

`adastop_two` implements Algorithm 1 of the paper for two agents and equal n, vectorised over
permutations. The released package (adastop 0.1.3) loops over permutations in Python and
overflows for n > 31 per interim, so it cannot run the budgets used here; `--check-package` compares
the two at n = 5, K = 5, the package's own regime.

Each setting draws both agents' scores. The paper's paired tests are run on the difference of
the same draws (s4_extensions.run_setting), so every column of a row sees the same data source.
AdaStop is given the group-sequential designs' budget: nmax = max(10, 2 * n80 of the one-look
t-test), five interims. Nulls are run at two budgets, 5 x 5 and 5 x 20 runs per agent.

    python code/s4_adastop.py [--quick] [--workers 6] [--check-package]
Writes results/adastop_summary.json and results/adastop_table.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
from s4_extensions import load_bbf, run_setting  # noqa: E402

OUT = PROJECT / "results"


def adastop_two(a: np.ndarray, b: np.ndarray, n: int, K: int, B: int, alpha: float, rng: np.random.Generator) -> int:
    """Interim (1-based) at which AdaStop rejects equality of the two agents, or 0. Two-sided, no early accept."""
    level_spent = 0.0
    cum = None  # signed sum of block mean differences for the permutations not yet rejected; identity first
    for k in range(K):
        z = np.concatenate([a[k * n:(k + 1) * n], b[k * n:(k + 1) * n]])
        m = B if cum is None else len(cum)
        idx = np.argsort(rng.random((m, 2 * n)), axis=1)[:, :n]  # a uniform random half of the block
        idx[0] = np.arange(n)
        d = (2.0 * z[idx].sum(1) - z.sum()) / n
        cum = d if cum is None else cum + d
        stat = np.abs(cum)
        values = np.sort(stat)
        tail = np.arange(len(values))[::-1] / B  # share of all B permutations still in play and above the value
        ok = level_spent + tail <= alpha * (k + 1) / K
        if ok.any():
            j = int(np.flatnonzero(ok)[0])
            bound, spend = values[j], tail[j]
        else:
            bound, spend = np.inf, 0.0
        if stat[0] > bound:
            return k + 1
        level_spent += spend
        cum = cum[stat <= bound]
    return 0


def _ada_worker(args):
    a, b, n, K, B, alpha, seed = args
    return adastop_two(a, b, n, K, B, alpha, np.random.default_rng(seed))


def adastop_setting(draw_ab, n: int, K: int, B: int, alpha: float, paths: int, pool: Pool, rng: np.random.Generator) -> dict:
    jobs = []
    for _ in range(paths):
        a, b = draw_ab(rng)
        jobs.append((np.asarray(a, float)[:n * K], np.asarray(b, float)[:n * K], n, K, B, alpha, int(rng.integers(0, 2**31))))
    stops = np.array(pool.map(_ada_worker, jobs, chunksize=8))
    by_k = [float(np.mean((stops > 0) & (stops <= k))) for k in range(1, K + 1)]
    hit = [k for k in range(1, K + 1) if by_k[k - 1] >= 0.8]
    return {"n": n, "K": K, "budget": n * K, "B": B, "paths": paths, "reject_rate": float(np.mean(stops > 0)),
            "reject_by_interim": by_k, "n80": n * hit[0] if hit else None,
            "mean_n": float(np.where(stops > 0, stops * n, n * K).mean())}


# ---------------------------------------------------------------------------- two-agent draws


def beta_ab(total: float, gap: float):
    a = 0.5 * (1.0 + gap) * total
    b = total - a
    return lambda rng: (rng.beta(a, b, size=400), rng.beta(b, a, size=400))


def bbf_ab(left, right):
    games = sorted(set(left["game"]) & set(right["game"]))
    lp = [left.loc[left["game"] == g, "clipped"].to_numpy() for g in games]
    rp = [right.loc[right["game"] == g, "clipped"].to_numpy() for g in games]

    def draw(rng):
        al, ar = np.zeros(400), np.zeros(400)
        for pl, pr in zip(lp, rp):
            al += pl[rng.integers(0, len(pl), size=400)]
            ar += pr[rng.integers(0, len(pr), size=400)]
        return al / len(games), ar / len(games)

    return draw


def bootstrap_ab(pa: np.ndarray, pb: np.ndarray):
    return lambda rng: (pa[rng.integers(0, len(pa), size=400)], pb[rng.integers(0, len(pb), size=400)])


def split_null_ab(p: np.ndarray):
    """One agent's pool split at random into two disjoint halves: an exact null from independent runs."""
    def draw(rng):
        q = rng.permutation(p)
        h = len(q) // 2
        return q[:h], q[h:2 * h]

    return draw


def diff_draw(draw_ab):
    def draw(rng):
        a, b = draw_ab(rng)
        return np.clip(np.asarray(a) - np.asarray(b), -1.0, 1.0)

    return draw


def fmt(s: dict, cap: int) -> str:
    return str(s["n80"]) if s["n80"] is not None else f">{cap} ({100 * s.get('reject_rate', s.get('reject_rate_at_cap', 0)):.0f}%)"


def check_package(B: int, reps: int) -> None:
    from adastop import MultipleAgentsComparator

    rng = np.random.default_rng(0)
    for label, shift in (("null", 0.0), ("gap of one sd", 0.07), ("gap of two sd", 0.14)):
        ours, pack = [], []
        for r in range(reps):
            a, b = rng.normal(shift, 0.07, 25), rng.normal(0, 0.07, 25)
            ours.append(adastop_two(a, b, 5, 5, B, 0.05, np.random.default_rng(r)))
            c = MultipleAgentsComparator(n=5, K=5, B=B, alpha=0.05, seed=r)
            for k in range(5):
                c.partial_compare({"A": a[:(k + 1) * 5], "B": b[:(k + 1) * 5]}, verbose=False)
                if c.is_finished:
                    break
            pack.append(k + 1 if list(c.decisions.values())[0] != "equal" else 0)
        ours, pack = np.array(ours), np.array(pack)
        print(f"{label:14s} n=5 K=5 alpha=0.05, {reps} paths: rejection rate ours {np.mean(ours > 0):.3f}, package {np.mean(pack > 0):.3f}; "
              f"same decision on {np.mean((ours > 0) == (pack > 0)):.3f} of paths; rejections by interim ours "
              f"{np.bincount(ours, minlength=6)[1:].tolist()}, package {np.bincount(pack, minlength=6)[1:].tolist()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--check-package", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.check_package:
        check_package(args.B, 200 if args.quick else 1000)
        return
    alpha, cap, K = 0.05, 200, 5
    paths, null_paths = (100, 300) if args.quick else (400, 1000)
    rng = np.random.default_rng(0)
    bbf = load_bbf("RR2_BBF")
    power, nulls = [], []
    for total in (8.0, 24.0, 80.0):
        power.append((f"beta, conc. {total:g}", beta_ab(total, 0.14)))
    for other, lab in (("RR2_BBF-SPR", "−SPR"), ("RR2_BBF-Resets", "−Resets"), ("RR2_BBF-WD", "−WD"), ("RR2_BBF+sticky_100k", "+sticky"), ("RR8_BBF", "RR8")):
        power.append((f"BBF vs {lab}, aggregate", bbf_ab(bbf, load_bbf(other))))
    for total in (8.0, 24.0, 80.0):
        nulls.append((f"beta, conc. {total:g}", "equal distributions", beta_ab(total, 0.0)))
    nulls.append(("Gaussian, sd 0.1", "equal distributions", lambda r: (r.normal(0, 0.1 / np.sqrt(2), 400), r.normal(0, 0.1 / np.sqrt(2), 400))))
    nulls.append(("BBF vs BBF, aggregate", "equal distributions", bbf_ab(bbf, bbf)))
    # Equal means, unequal distributions: the paper's null holds, AdaStop's does not.
    nulls.append(("skewed (exponential, sd 0.1) vs tight (sd 0.01)", "equal means only",
                  lambda r: (0.3 + 0.1 * (r.exponential(size=400) - 1.0), 0.3 + r.normal(0, 0.01, 400))))
    nulls.append(("solves 20% of runs vs always scores 0.2 (sd 0.02)", "equal means only",
                  lambda r: ((r.random(400) < 0.2).astype(float), 0.2 + r.normal(0, 0.02, 400))))
    nulls.append(("Gaussian sd 0.1 vs Gaussian sd 0.01", "equal means only",
                  lambda r: (r.normal(0.5, 0.1, 400), r.normal(0.5, 0.01, 400))))
    try:
        from s4_real_data import fresh_pool, load_fresh

        fresh = load_fresh("enlarged")
        envs = [e for e in ("acrobot", "breakout", "asterix", "freeway", "seaquest") if (fresh["env"] == e).any()]
        for env in envs:
            pools = {ag: fresh_pool(fresh, env, ag) for ag in ("dqn", "ddqn", "dqn_lr3e-4")}
            for left, right in (("dqn", "ddqn"), ("dqn", "dqn_lr3e-4"), ("ddqn", "dqn_lr3e-4")):
                power.append((f"fresh {env}, {left} vs {right}, bootstrap", bootstrap_ab(pools[left], pools[right])))
            nulls.append((f"fresh {env}, DQN pool split in two ({len(pools['dqn'])} runs)", "equal distributions", split_null_ab(pools["dqn"])))
    except Exception as exc:  # the fresh pools are optional
        print("fresh pools not used:", repr(exc))

    t0 = time.time()
    out = {"alpha": alpha, "cap": cap, "K": K, "B": args.B, "power": [], "nulls": []}
    with Pool(args.workers) as pool:
        for name, draw_ab in power:
            s = run_setting(name, diff_draw(draw_ab), -1.0, 1.0, alpha, cap, paths, 1.0, pool, rng)
            nmax = s["gs_design"]["nmax"]
            n = math.ceil(nmax / K)
            if s["t_fixed"]["n80"] is None:  # no test resolves the gap within the cap
                continue
            s["adastop"] = adastop_setting(draw_ab, n, K, args.B, alpha, paths, pool, rng)
            out["power"].append(s)
            print(f"   AdaStop n={n} K={K}: n80 {fmt(s['adastop'], n * K)}  E[n] {s['adastop']['mean_n']:.0f}  ({time.time() - t0:.0f}s)", flush=True)
        for name, kind, draw_ab in nulls:
            a0, _ = draw_ab(rng)
            s = run_setting("null " + name, diff_draw(draw_ab), -1.0, 1.0, alpha, min(cap, len(a0)), null_paths, 1.0, pool, rng, is_null=True)
            s["kind"] = kind
            s["adastop"] = [adastop_setting(draw_ab, n, K, args.B, alpha, null_paths, pool, rng) for n in (5, 20) if n * K <= len(a0)]
            out["nulls"].append(s)
            print("   AdaStop " + "; ".join(f"{d['n']}x{K}: {d['reject_rate']:.3f}" for d in s["adastop"]) + f"  ({time.time() - t0:.0f}s)", flush=True)
    for s in out["power"] + out["nulls"]:
        s["t_fixed_at10"] = s["t_fixed"]["reject_rate_curve"][9]
        for k in ("t_fixed", "bet_fixed"):
            s[k].pop("reject_rate_curve", None)
    (OUT / "adastop_summary.json").write_text(json.dumps(out, indent=1))

    md = ["# AdaStop on the paper's streams (generated by code/s4_adastop.py)", "",
          f"alpha = {alpha}, K = {K} interims, B = {args.B} permutations, {paths} paths per power setting and {null_paths} per null.", "",
          "## Seeds per agent to 80% power", "",
          "| Setting | gap | sd | one-look t | Pocock | anytime t | betting | AdaStop (budget) | E[n]: anytime t / betting / AdaStop |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for s in out["power"]:
        ad = s["adastop"]
        md.append(f"| {s['name']} | {s['data_mean']:+.3f} | {s['data_sd']:.3f} | {fmt(s['t_fixed'], cap)} | {fmt(s['gs_pocock'], cap)} | {fmt(s['seq_t'], cap)} | "
                  f"{fmt(s['bet_plugin'], cap)} | {fmt(ad, ad['budget'])} ({ad['budget']}) | {s['seq_t']['mean_n']:.0f} / {s['bet_plugin']['mean_n']:.0f} / {ad['mean_n']:.0f} |")
    md += ["", "## Rejection rate when the mean difference is zero", "",
           "| Null | what is equal | sd of difference | peek t | Pocock | anytime t | betting | one-look t (n = 10) | AdaStop 5×5 | AdaStop 5×20 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in out["nulls"]:
        ad = {d["n"]: f"{d['reject_rate']:.3f}" for d in s["adastop"]}
        md.append(f"| {s['name'][5:]} | {s['kind']} | {s['data_sd']:.3f} | {s['t_peek']['reject_rate']:.3f} | {s['gs_pocock']['reject_rate']:.3f} | "
                  f"{s['seq_t']['reject_rate']:.3f} | {s['bet_plugin']['reject_rate']:.3f} | {s['t_fixed_at10']:.3f} | {ad.get(5, '–')} | {ad.get(20, '–')} |")
    (OUT / "adastop_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote results/adastop_summary.json and results/adastop_table.md in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

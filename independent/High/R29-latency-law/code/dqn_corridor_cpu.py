"""CPU extension of the 3080 online-DQN corridor: 8 seeds and a second length.

Imports run_q and fit_eta from gpu_3080.py unchanged (same corridor, network, eps = 0.2, batch 64,
replay 50,000, warmup 1,000, Adam 1e-3, front read every 100 updates). One-hot features, episodes
reset to a random state. Hard target K in {50, 200, 800}; Polyak tau in {0.05, 0.01, 0.002}.

Law: hard arrival ~ (L-1)*K + intercept, Polyak arrival ~ (L-1)/tau + intercept.
Outputs results/dqn_cpu/runs.csv and fits.csv.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[0]
OUT = ROOT / "results" / "dqn_cpu"


def work(cfg):
    import torch
    torch.set_num_threads(1)
    import gpu_3080 as g
    kind, L, knob, seed, max_u = cfg
    return g.run_q(kind, L, "onehot", knob, seed, max_u, "random", lambda m: print(m, flush=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", default="40,80")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    import gpu_3080 as g
    Ls = [int(x) for x in args.Ls.split(",")]
    cfgs = []
    for L in Ls:
        max_u = 2 * (L - 1) * 800 + 20_000
        for K, sd in itertools.product([50, 200, 800], range(args.seeds)):
            cfgs.append(("dqn", L, K, 1000 + sd, max_u))
        for tau, sd in itertools.product([0.05, 0.01, 0.002], range(args.seeds)):
            cfgs.append(("polyak", L, tau, 2000 + sd, max_u))
    cfgs.sort(key=lambda c: -(c[1] * (c[2] if c[0] == "dqn" else 1 / c[2])))
    out = OUT / args.tag if args.tag else OUT
    rows = []
    t0 = time.time()
    with Pool(args.procs) as pool:
        for row in pool.imap_unordered(work, cfgs):
            rows.append(row)
            g.save_csv(out / "runs.csv", sorted(rows, key=lambda r: (r["L"], r["kind"], r["knob"], r["seed"])))
    fits = []
    for L in Ls:
        sub = [r for r in rows if r["L"] == L]
        for kind in ("dqn", "polyak"):
            f = g.fit_eta(sub, kind, "onehot", "random", L)
            if f:
                f = dict(L=L, **f)
                f["n_runs"] = sum(1 for r in sub if r["kind"] == kind)
                f["n_solved"] = sum(r["solved"] for r in sub if r["kind"] == kind)
                fits.append(f)
                print(f"FIT L={L} {kind}: slope={f['slope']:.2f} (law {L - 1}) eta={f['eta']:.3f} "
                      f"R2={f['r2']:.4f} intercept={f['intercept']:.0f}", flush=True)
    g.save_csv(out / "fits.csv", [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in f.items()} for f in fits])
    (out / "config.txt").write_text(f"command: python code/dqn_corridor_cpu.py --Ls {args.Ls} --seeds {args.seeds} "
                                    f"--procs {args.procs}\nruns: {len(rows)}  wall seconds: {time.time() - t0:.0f}\n")


if __name__ == "__main__":
    main()

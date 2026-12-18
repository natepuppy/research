"""Runs too slow for the CPU machine (see README, "GPU runs to do on the 3080").

  cnn       MinAtar Breakout and Space Invaders with the MinAtar reference CNN (132k parameters), no target
            network unless noted, gamma 0.99, 100,000 steps, epsilon annealed over the first 5,000:
            SGD lr 1e-2 and 3e-2; Adam lr 1e-3 and 3e-4; Adam lr 1e-3 with a Polyak target (tau 0.005).
            10 seeds each -> results/gpu_cnn_runs.json
  classic   Acrobot-v1 and MountainCar-v0, MLP as in the paper, SGD lr 1e-3 and 3e-3, no target, 1,000,000 steps,
            measurement every 1,000 steps, 10 seeds -> results/gpu_classic_1m_runs.json (CPU-bound: small MLP;
            run it on the 3080 box's CPU cores with --device cpu)

    python code/n1_gpu_runs.py --part cnn --device cuda --workers 4
    python code/n1_gpu_runs.py --part classic --device cpu --workers 8

Each output file is rewritten after every finished run; --resume skips runs already present.
Summarise with: python code/analyze_rlc_runs.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"

import n1_deep_envs as deep  # noqa: E402

OUT = {"cnn": RES / "gpu_cnn_runs.json", "classic": RES / "gpu_classic_1m_runs.json"}


def jobs_for(part: str, device: str, seeds: int) -> list[dict]:
    jobs = []
    if part == "cnn":
        for env in ("breakout", "space_invaders"):
            for opt, lr, tau in (("sgd", 1e-2, 1.0), ("sgd", 3e-2, 1.0), ("adam", 1e-3, 1.0), ("adam", 3e-4, 1.0), ("adam", 1e-3, 0.005)):
                for seed in range(seeds):
                    jobs.append(dict(env_name=env, seed=seed, lr=lr, tau=tau, damp_k=0, gamma=0.99, steps=100_000, eps_decay=5000, optimizer=opt, arch="minatar_cnn", device=device))
    elif part == "classic":
        for env in ("acrobot", "mountaincar"):
            for lr in (1e-3, 3e-3):
                for seed in range(seeds):
                    jobs.append(dict(env_name=env, seed=seed, lr=lr, tau=1.0, damp_k=0, gamma=0.99, steps=1_000_000, eps_decay=5000, measure_every=1000, device=device))
    return jobs


def key(d: dict) -> tuple:
    return (d.get("env_name", d.get("env")), d["seed"], d["lr"], d["tau"], d.get("optimizer", "sgd"))


def _run(kw: dict) -> dict:
    t0 = time.time()
    try:
        res = deep.diagnostic_run(**kw)
    except Exception as exc:
        res = {"env": kw["env_name"], **{k: v for k, v in kw.items() if k != "env_name"}, "error": repr(exc), "log": [], "diverged_at": None, "final_return": float("nan")}
    res["measure_every"] = kw.get("measure_every", 100)
    res["wall_seconds"] = time.time() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=sorted(OUT), required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=None, help="override the step budget (smoke tests)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    jobs = jobs_for(args.part, args.device, args.seeds)
    if args.steps:
        for j in jobs:
            j["steps"] = args.steps
    out_path = OUT[args.part] if not args.steps else OUT[args.part].with_name(OUT[args.part].stem + "_smoke.json")
    runs = json.loads(out_path.read_text())["runs"] if args.resume and out_path.exists() else []
    done = {key(r) for r in runs}
    jobs = [j for j in jobs if key(j) not in done]
    print(f"{len(jobs)} jobs, {args.workers} workers, device {args.device}", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_run, jobs, chunksize=1)):
            runs.append(res)
            out_path.write_text(json.dumps({"runs": runs}))
            last = res["log"][-1] if res.get("log") else {}
            print(
                f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {res['env']} {res.get('optimizer')} lr {res['lr']:g} tau {res['tau']:g} seed {res['seed']}: "
                f"div {res['diverged_at']} |Q| {last.get('q_abs', float('nan')):.2f} ({res['wall_seconds']:.0f}s) {res.get('error', '')}",
                flush=True,
            )


if __name__ == "__main__":
    main()

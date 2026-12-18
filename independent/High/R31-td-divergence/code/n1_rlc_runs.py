"""Additional deep-RL runs for the RLC version (all CPU, plain multiprocessing).

Parts:
  long   Acrobot-v1 and MountainCar-v0, no target, gamma 0.99, SGD lr 1e-3 and 3e-3, seeds 0-9,
         100,000 steps; epsilon anneals over the first 5,000 steps exactly as in the 10,000-step runs.
         -> results/long_runs.json
  seeds  More seeds for the Section 6 / 7.4 tables, same code paths as the original runs:
         CartPole (n1_extensions.cartpole_run) seeds 5-9 of every configuration -> results/cartpole_runs_extra.json;
         Acrobot / MountainCar / Breakout / Space Invaders (n1_deep_envs.diagnostic_run) seeds 8-9 of every
         configuration, and seeds 10-19 of the MinAtar lr 1e-2 and 3e-2 no-target and SD-DQN rows
         -> results/deep_envs_runs_extra.json
  adam   Adam (betas 0.9/0.999, eps 1e-8) on CartPole, Breakout, Space Invaders: no target at lr 1e-3, 3e-4, 1e-4,
         and a Polyak target (tau 0.005) at lr 1e-3; seeds 0-9, 10,000 steps -> results/adam_runs.json
  fine   Growth-onset measurement every 10 steps instead of 100: Space Invaders lr 3e-2 seeds 0-19, Breakout
         lr 3e-2 seeds 0-9 (no target, SGD) -> results/fine_onset_runs.json
  adam_long  Adam, no target, lr 1e-3 and 3e-4, CartPole / Breakout / Space Invaders, seeds 0-9, 100,000 steps
         (epsilon over the first 5,000), measurement every 500 steps -> results/adam_long_runs.json

    python code/n1_rlc_runs.py --parts long,seeds,adam,fine --workers 4
    python code/n1_rlc_runs.py --parts adam_long --workers 4

Each output file is rewritten after every finished run, so an interrupted sweep keeps what it has;
--resume skips runs already present.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROJECT = HERE.parent
RES = PROJECT / "results"

import n1_deep_envs as deep  # noqa: E402
import n1_extensions as n1  # noqa: E402

OUT_FILES = {
    "long": RES / "long_runs.json",
    "cartpole_extra": RES / "cartpole_runs_extra.json",
    "deep_extra": RES / "deep_envs_runs_extra.json",
    "adam": RES / "adam_runs.json",
    "fine": RES / "fine_onset_runs.json",
    "adam_long": RES / "adam_long_runs.json",
}
MINATAR = ("breakout", "space_invaders")


def build_jobs(parts: list[str]) -> list[tuple[str, str, dict]]:
    """(output key, runner, kwargs) triples; runner is 'cartpole' or 'deep'."""
    jobs = []
    if "long" in parts:
        for env in ("acrobot", "mountaincar"):
            for lr in (1e-3, 3e-3):
                for seed in range(10):
                    jobs.append(("long", "deep", dict(env_name=env, seed=seed, lr=lr, tau=1.0, damp_k=0, gamma=0.99, steps=100_000, eps_decay=5000)))
    if "seeds" in parts:
        for cfg in n1.CARTPOLE_CONFIGS:
            for seed in range(5, 10):
                jobs.append(("cartpole_extra", "cartpole", dict(seed=seed, steps=10_000, **cfg)))
        for env in ("acrobot", "mountaincar", "breakout", "space_invaders"):
            mult = 10.0 if env in MINATAR else 1.0
            for cfg in deep.CONFIGS:
                cfg = {**cfg, "lr": cfg["lr"] * mult}
                seeds = list(range(8, 10))
                priority = env in MINATAR and cfg["tau"] == 1.0 and cfg["gamma"] == 0.99
                if priority:
                    seeds += list(range(10, 20))
                for seed in seeds:
                    jobs.append(("deep_extra", "deep", dict(env_name=env, seed=seed, steps=10_000, **cfg)))
    if "adam" in parts:
        for env in ("cartpole", "breakout", "space_invaders"):
            for lr, tau in ((1e-3, 1.0), (3e-4, 1.0), (1e-4, 1.0), (1e-3, 0.005)):
                for seed in range(10):
                    jobs.append(("adam", "deep", dict(env_name=env, seed=seed, lr=lr, tau=tau, damp_k=0, gamma=0.99, steps=10_000, optimizer="adam")))
    if "adam_long" in parts:
        for env in ("cartpole", "breakout", "space_invaders"):
            for lr in (1e-3, 3e-4):
                for seed in range(10):
                    jobs.append(("adam_long", "deep", dict(env_name=env, seed=seed, lr=lr, tau=1.0, damp_k=0, gamma=0.99, steps=100_000, eps_decay=5000, optimizer="adam", measure_every=500)))
    if "fine" in parts:
        for env, seeds in (("space_invaders", range(20)), ("breakout", range(10))):
            for seed in seeds:
                jobs.append(("fine", "deep", dict(env_name=env, seed=seed, lr=3e-2, tau=1.0, damp_k=0, gamma=0.99, steps=10_000, measure_every=10)))
    return jobs


def job_key(kw: dict) -> tuple:
    return (kw.get("env_name", "cartpole"), kw["seed"], kw["lr"], kw["tau"], kw["gamma"], kw["damp_k"], kw.get("optimizer", "sgd"), kw.get("measure_every", 100), kw["steps"])


def result_key(r: dict) -> tuple:
    return (r.get("env", "cartpole"), r["seed"], r["lr"], r["tau"], r["gamma"], r["damp_k"], r.get("optimizer", "sgd"), r.get("measure_every", 100), r.get("steps", 10_000))


def _run(job):
    out_key, runner, kw = job
    t0 = time.time()
    try:
        if runner == "cartpole":
            res = n1.cartpole_run(**kw)
            res["env"] = "cartpole"
            res["steps"] = kw["steps"]
        else:
            res = deep.diagnostic_run(**kw)
        res["measure_every"] = kw.get("measure_every", 100)
    except Exception as exc:  # keep the sweep alive; record the failure
        res = {"env": kw.get("env_name", "cartpole"), **{k: v for k, v in kw.items() if k != "env_name"}, "error": repr(exc), "log": [], "diverged_at": None, "final_return": float("nan")}
    res["wall_seconds"] = time.time() - t0
    return out_key, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="long,seeds,adam,fine")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    jobs = build_jobs(args.parts.split(","))
    store: dict[str, list] = {k: [] for k in OUT_FILES}
    if args.resume:
        for k, path in OUT_FILES.items():
            if path.exists():
                store[k] = json.loads(path.read_text())["runs"]
        done = {result_key(r) for runs in store.values() for r in runs}
        jobs = [j for j in jobs if job_key(j[2]) not in done]
    # longest first so the pool drains evenly
    jobs.sort(key=lambda j: -j[2]["steps"] * (10 if j[2].get("measure_every", 100) == 10 else 1))
    print(f"{len(jobs)} jobs on {args.workers} workers", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, (out_key, res) in enumerate(pool.imap_unordered(_run, jobs, chunksize=1)):
            store[out_key].append(res)
            OUT_FILES[out_key].write_text(json.dumps({"runs": store[out_key]}))
            last = res["log"][-1] if res.get("log") else {}
            print(
                f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {out_key:14s} {res.get('env', 'cartpole'):14s} {res.get('optimizer', 'sgd')} lr {res['lr']:g} "
                f"tau {res['tau']:g} g {res['gamma']:g} k {res['damp_k']} seed {res['seed']} steps {res.get('steps')}: div {res['diverged_at']} "
                f"|Q| {last.get('q_abs', float('nan')):.2f} lr*sh {last.get('lr_times_sharpness', float('nan')):.3f} "
                f"ret {res['final_return']:.1f} ({res['wall_seconds']:.0f}s) {res.get('error', '')}",
                flush=True,
            )
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

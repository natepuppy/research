"""Batched version of s4_fresh_runs.py for one GPU: every (agent, seed) of one MinAtar game trains at once.

The agents, hyperparameters, schedules, evaluation and output columns are those of s4_fresh_runs.train.
Each member keeps its own environment, its own numpy generator seeded as in the sequential code, and
its own network initialised from torch.manual_seed(seed), and draws the same random numbers in the
same order (exploration test, random action, replay indices). What differs is arithmetic: the
networks are stacked and evaluated with batched matrix products, on the GPU, so a member's run can
part from the sequential run of the same seed once a rounding difference changes an argmax.
`--check` measures that on short runs.

    python code/s4_fresh_runs_gpu.py --envs asterix --agents dqn,ddqn,dqn_lr3e-4 \
        --seed-start 0 --seed-stop 100 --out fresh_runs_minatar3_100.csv --device cuda
    python code/s4_fresh_runs_gpu.py --check        # sequential (cpu) against batched, 1,500-step runs

Rows are appended to data/fresh/<out>; members already in the file are skipped. `seconds` is the
batch's wall time divided by the number of members. Replay observations are stored bit-packed in
host memory (MinAtar states are boolean).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
from s4_fresh_runs import ENV_STEPS, MINATAR, make_env, normalize, train  # noqa: E402

FIELDS = ["env", "agent", "seed", "steps", "eval_return", "score", "last10_train_return", "seconds", "error"]


def init_params(obs_dim, hidden, n_actions, seeds):
    """Stacked parameters, each member initialised exactly as s4_fresh_runs.train initialises q."""
    import torch
    import torch.nn as nn

    cols = [[] for _ in range(6)]
    for seed in seeds:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_actions))
        for k, p in enumerate(net.parameters()):
            cols[k].append(p.detach().clone())
    out = []
    for ps in cols:
        t = torch.stack(ps)
        out.append(t.transpose(1, 2).contiguous() if t.dim() == 3 else t.unsqueeze(1).contiguous())
    return out  # W [N, in, out], b [N, 1, out], three times


def forward(p, x):
    import torch
    import torch.nn.functional as F

    h = F.silu(torch.baddbmm(p[1], x, p[0]))
    h = F.silu(torch.baddbmm(p[3], h, p[2]))
    return torch.baddbmm(p[5], h, p[4])


def train_batch(env_name: str, members: list, steps: int, device: str = "cuda", log_every: int = 10000) -> list:
    import torch
    import torch.nn.functional as F

    assert env_name in MINATAR, "bit-packed replay assumes boolean MinAtar states"
    t0 = time.time()
    dev = torch.device(device)
    N = len(members)
    envs = [make_env(env_name, seed) for _, seed in members]
    rngs = [np.random.default_rng(seed) for _, seed in members]
    obs_dim, n_actions = envs[0].obs_dim, envs[0].n_actions
    gamma, tau, B, cap, warm, hidden = 0.99, 0.005, 64, 50000, 1000, 128
    b1, b2 = 0.9, 0.999
    lr = torch.tensor([3e-4 if a == "dqn_lr3e-4" else 1e-3 for a, _ in members], device=dev).view(N, 1, 1)
    double = torch.tensor([a == "ddqn" for a, _ in members], device=dev).view(N, 1)
    params = [p.to(dev).requires_grad_(True) for p in init_params(obs_dim, hidden, n_actions, [s for _, s in members])]
    targ = [p.detach().clone() for p in params]
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    nb = (obs_dim + 7) // 8
    buf_s = np.zeros((N, cap, nb), np.uint8)
    buf_sp = np.zeros((N, cap, nb), np.uint8)
    buf_a = np.zeros((N, cap), np.int64)
    buf_r = np.zeros((N, cap), np.float32)
    buf_d = np.zeros((N, cap), np.float32)
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    rows = np.arange(N)[:, None]

    def unpack(x):  # uint8 [N, B, nb] -> float [N, B, obs_dim]
        bits = (x.to(dev).unsqueeze(-1) >> shifts) & 1
        return bits.flatten(2)[..., :obs_dim].float()

    def greedy_actions(S):
        with torch.no_grad():
            return forward(params, torch.from_numpy(S).to(dev).unsqueeze(1)).squeeze(1).argmax(1).cpu().numpy()

    S = np.stack([e.reset() for e in envs])
    SP = np.zeros_like(S)
    A = np.zeros(N, np.int64)
    R = np.zeros(N, np.float32)
    Dn = np.zeros(N, np.float32)
    ep_ret = np.zeros(N)
    train_returns = [[] for _ in range(N)]
    n = ptr = step = 0
    for t in range(steps):
        eps = max(0.05, 1.0 - t / (0.4 * steps))
        greedy = greedy_actions(S)
        packed_s = np.packbits(S > 0, axis=1)
        for i in range(N):
            g = rngs[i]
            a = int(g.integers(0, n_actions)) if g.random() < eps else int(greedy[i])
            sp, r, term, trunc = envs[i].step(a)
            A[i], R[i], Dn[i], SP[i] = a, r, float(term), sp
            ep_ret[i] += r
            if term or trunc:
                train_returns[i].append(ep_ret[i])
                ep_ret[i] = 0.0
                S[i] = envs[i].reset()
            else:
                S[i] = sp
        buf_s[:, ptr], buf_sp[:, ptr] = packed_s, np.packbits(SP > 0, axis=1)
        buf_a[:, ptr], buf_r[:, ptr], buf_d[:, ptr] = A, R, Dn
        ptr = (ptr + 1) % cap
        n = min(n + 1, cap)
        if n < warm:
            continue
        idx = np.stack([g.integers(0, n, size=B) for g in rngs])
        bs, bsp = unpack(torch.from_numpy(buf_s[rows, idx])), unpack(torch.from_numpy(buf_sp[rows, idx]))
        ba = torch.from_numpy(buf_a[rows, idx]).to(dev)
        br = torch.from_numpy(buf_r[rows, idx]).to(dev)
        bd = torch.from_numpy(buf_d[rows, idx]).to(dev)
        with torch.no_grad():
            qt = forward(targ, bsp)
            a_star = forward(params, bsp).argmax(2, keepdim=True)
            boot = torch.where(double, qt.gather(2, a_star).squeeze(2), qt.max(2).values)
            target = br + gamma * (1 - bd) * boot
        pred = forward(params, bs).gather(2, ba.unsqueeze(2)).squeeze(2)
        loss = F.smooth_l1_loss(pred, target, reduction="none").mean(1).sum()  # members are independent terms
        grads = torch.autograd.grad(loss, params)
        step += 1
        with torch.no_grad():
            norm = torch.sqrt(sum((g * g).flatten(1).sum(1) for g in grads))
            coef = torch.clamp(10.0 / (norm + 1e-6), max=1.0).view(N, 1, 1)  # clip_grad_norm_(10) per member
            for p, g, mk, vk, pt in zip(params, grads, m, v, targ):  # Adam with torch's defaults, per member
                g = g * coef
                mk.mul_(b1).add_(g, alpha=1 - b1)
                vk.mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = (vk.sqrt() / math.sqrt(1 - b2 ** step)).add_(1e-8)
                p.sub_(lr / (1 - b1 ** step) * mk / denom)
                pt.mul_(1 - tau).add_(p, alpha=tau)
        if log_every and (t + 1) % log_every == 0:
            print(f"  {env_name}: step {t + 1}/{steps}, {N} members, {time.time() - t0:.0f}s", flush=True)

    eval_envs = [make_env(env_name, seed + 10_000) for _, seed in members]
    S = np.stack([e.reset() for e in eval_envs])
    ret = np.zeros(N)
    rets = [[] for _ in range(N)]
    active = np.ones(N, bool)
    while active.any():
        greedy = greedy_actions(S)
        for i in np.flatnonzero(active):
            g = rngs[i]
            a = int(g.integers(0, n_actions)) if g.random() < 0.05 else int(greedy[i])
            s, r, term, trunc = eval_envs[i].step(a)
            ret[i] += r
            if term or trunc:
                rets[i].append(ret[i])
                ret[i] = 0.0
                if len(rets[i]) == 10:
                    active[i] = False
                else:
                    S[i] = eval_envs[i].reset()
            else:
                S[i] = s
    seconds = round((time.time() - t0) / N, 1)
    out = []
    for i, (agent, seed) in enumerate(members):
        r = float(np.mean(rets[i]))
        out.append({"env": env_name, "agent": agent, "seed": seed, "steps": steps, "eval_return": r,
                    "score": normalize(env_name, r),
                    "last10_train_return": float(np.mean(train_returns[i][-10:])) if train_returns[i] else float("nan"),
                    "seconds": seconds, "error": ""})
    return out


def check(device: str) -> None:
    """Short runs, sequential on cpu against batched on `device`, same seeds."""
    steps = 1500
    members = [(a, s) for s in (0, 1, 2, 3) for a in ("dqn", "ddqn", "dqn_lr3e-4")]
    same, total = 0, 0
    for env in ("breakout", "asterix"):
        batch = train_batch(env, members, steps, device, log_every=0)
        for (agent, seed), b in zip(members, batch):
            s = train(env, agent, seed, steps)
            eq = abs(s["eval_return"] - b["eval_return"]) < 1e-9 and abs(s["last10_train_return"] - b["last10_train_return"]) < 1e-9
            same += eq
            total += 1
            print(f"{env:9s} {agent:11s} seed {seed}: sequential eval {s['eval_return']:.2f} train {s['last10_train_return']:.2f} | "
                  f"batched eval {b['eval_return']:.2f} train {b['last10_train_return']:.2f} {'same' if eq else 'DIFFERENT'}", flush=True)
    print(f"identical evaluation and training returns in {same}/{total} members ({steps} steps, batched on {device})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="asterix,freeway,seaquest")
    ap.add_argument("--agents", default="dqn,ddqn,dqn_lr3e-4")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-stop", type=int, default=100)
    ap.add_argument("--out", default="fresh_runs_minatar3_100.csv")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=300, help="members trained at once")
    ap.add_argument("--quick", action="store_true", help="one tenth of the steps")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    print(f"device={args.device} torch={torch.__version__}", flush=True)
    if args.check:
        check(args.device)
        return
    out_path = PROJECT / "data" / "fresh" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        with out_path.open() as f:
            for row in csv.DictReader(f):
                if row.get("score") not in (None, "", "nan"):
                    done.add((row["env"], row["agent"], int(row["seed"])))
    for env in args.envs.split(","):
        steps = ENV_STEPS[env] // (10 if args.quick else 1)
        members = [(a, s) for s in range(args.seed_start, args.seed_stop) for a in args.agents.split(",") if (env, a, s) not in done]
        for k in range(0, len(members), args.chunk):
            part = members[k:k + args.chunk]
            print(f"{env}: training {len(part)} members for {steps} steps", flush=True)
            t0 = time.time()
            rows = train_batch(env, part, steps, args.device)
            new = not out_path.exists()
            with out_path.open("a", newline="") as f:  # several games may append to one file
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerows(rows)
            sc = np.array([r["score"] for r in rows])
            print(f"{env}: wrote {len(rows)} rows to {out_path.name} in {time.time() - t0:.0f}s, mean score {sc.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()

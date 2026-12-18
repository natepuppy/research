"""Hard-target law on a standard benchmark: DQN on MiniGrid-Empty-NxN (sparse reward).

Environment: gymnasium.make("MiniGrid-Empty-{size}x{size}-v0") with minigrid's FullyObsWrapper and
ImgObsWrapper (full grid, object/colour/state channels). Actions restricted to left, right, forward.
The agent starts at (1, 1) facing east and the goal is the opposite corner, so the decision is
D = 2*(size-3) + 1 actions from the reward (11 for 8x8, 27 for 16x16). Reward (--reward):
"binary" (default) pays 1 on reaching the goal; "minigrid" is MiniGrid's own 1 - 0.9*steps/max_steps,
which depends on the step count, which the observation does not contain. Truncation at max_steps
bootstraps.

Learner: DQN, MLP 2x256 on the flattened grid scaled by 1/10, Adam, Huber loss, batch 32, replay
100,000, one gradient update per environment step after --warmup (default 1,000) uniform-random steps, epsilon linear from
1 to 0.1 over the first 10,000 updates, uncorrected n-step returns, hard target every K updates.

Clock: gradient updates. Measured per run:
  t_disc   update at which the first reward enters the buffer (0 if during warm-up)
  t_greedy first evaluation (every --eval-every updates) at which the greedy policy from the start
           reaches the goal within 4D steps
  front    largest d such that every state (cell, heading) at action distance <= d from the goal has
           max_a Q >= 0.5 * gamma**(d-1) * r_min (capped at D); r_min = 1 for the binary reward and
           1 - 0.9*D/max_steps for the minigrid reward
  t_front  first evaluation at which front >= D, i.e. the value front over all states reaches the start
  t_path   the same front read only on the start's own shortest path (east along the top row, turn,
           south): the corridor measurement of the paper, inside the room
  t_start  first evaluation at which the start state alone has max_a Q above its threshold
Law: t_greedy - t_disc and t_front - t_disc against (ceil(D/n) - 1)*K.

CPU (reduced): size 8, 3 seeds. GPU (full): size 16, 5 seeds. See README.
Written for PyTorch >= 1.8 (no torch.compile, no inference_mode, no huber_loss), minigrid >= 2.0.
Outputs results/minigrid/<tag>/runs.csv and fronts.csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "minigrid"
GAMMA = 0.99
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # minigrid: 0 east, 1 south, 2 west, 3 north


def save_csv(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def make_env(size):
    import gymnasium as gym
    import minigrid  # noqa: F401  registers the environments
    from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
    if size in (5, 6, 8, 16):
        base = gym.make(f"MiniGrid-Empty-{size}x{size}-v0")
    else:  # same EmptyEnv, unregistered size (max_steps = 4 * size**2 as for the registered ones)
        base = gym.make("MiniGrid-Empty-8x8-v0", size=size)
    assert base.unwrapped.width == size and base.unwrapped.max_steps == 4 * size * size
    return ImgObsWrapper(FullyObsWrapper(base))


def distances(size):
    """Action distance to the goal for every (x, y, dir) in the interior. Actions: 0 left, 1 right, 2 fwd."""
    goal = (size - 2, size - 2)
    inner = [(x, y) for x in range(1, size - 1) for y in range(1, size - 1) if (x, y) != goal]
    d = {(x, y, k): math.inf for (x, y) in inner for k in range(4)}
    changed = True
    while changed:
        changed = False
        for (x, y, k) in d:
            best = d[(x, y, k)]
            best = min(best, 1 + d[(x, y, (k - 1) % 4)], 1 + d[(x, y, (k + 1) % 4)])
            nx, ny = x + DIRS[k][0], y + DIRS[k][1]
            if (nx, ny) == goal:
                best = 1
            elif 1 <= nx <= size - 2 and 1 <= ny <= size - 2:
                best = min(best, 1 + d[(nx, ny, k)])
            if best < d[(x, y, k)]:
                d[(x, y, k)] = best
                changed = True
    return d


def canonical_path(size):
    """The start's shortest path, goal side first: east along the top row, turn right, south."""
    p = [(size - 2, y, 1) for y in range(size - 3, 1, -1)]
    p.append((size - 2, 1, 1))
    p += [(x, 1, 0) for x in range(size - 2, 0, -1)]
    return p


def state_obs(env, states):
    """Full-grid observation for each (x, y, dir), built the way FullyObsWrapper builds it."""
    from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
    u = env.unwrapped
    base = u.grid.encode()
    out = np.zeros((len(states),) + base.shape, np.uint8)
    for i, (x, y, k) in enumerate(states):
        g = base.copy()
        g[x][y] = np.array([OBJECT_TO_IDX["agent"], COLOR_TO_IDX["red"], k])
        out[i] = g
    return out


class NStepReplay:
    def __init__(self, cap, obs_shape, n):
        self.o = np.zeros((cap,) + obs_shape, np.uint8)
        self.o2 = np.zeros((cap,) + obs_shape, np.uint8)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.disc = np.zeros(cap, np.float32)
        self.cap, self.n, self.i, self.size = cap, n, 0, 0
        self.pending = []

    def _write(self, o, a, R, o2, disc):
        self.o[self.i], self.a[self.i], self.r[self.i], self.o2[self.i], self.disc[self.i] = o, a, R, o2, disc
        self.i = (self.i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def add(self, o, a, r, o2, term, trunc):
        self.pending.append((o, a, r))
        if len(self.pending) == self.n or term or trunc:
            while self.pending:
                R = sum((GAMMA ** j) * p[2] for j, p in enumerate(self.pending))
                m = len(self.pending)
                disc = 0.0 if term else GAMMA ** m
                o0, a0, _ = self.pending[0]
                if m == self.n or term or trunc:
                    self._write(o0, a0, R, o2, disc)
                    self.pending.pop(0)
                    if not (term or trunc):
                        break
                else:
                    break

    def sample(self, B, rng):
        idx = rng.integers(0, self.size, B)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.disc[idx]


def run(cfg):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from minigrid.core.constants import OBJECT_TO_IDX
    AGENT_IDX, N_OBJ = OBJECT_TO_IDX["agent"], max(OBJECT_TO_IDX.values()) + 1

    dev = torch.device(cfg["device"])
    if dev.type == "cpu":
        torch.set_num_threads(1)
    size, K, n, seed, max_u, every = cfg["size"], cfg["K"], cfg["n"], cfg["seed"], cfg["max_updates"], cfg["eval_every"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(size)
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    D = 2 * (size - 3) + 1
    dist = distances(size)
    start = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
    assert dist[start] == D, (dist[start], D)
    states = sorted(dist)
    dvec = np.array([dist[s] for s in states], np.float64)
    binary = cfg.get("reward", "binary") == "binary"
    r_min = 1.0 if binary else 1 - 0.9 * D / u.max_steps
    thresh = torch.as_tensor(0.5 * GAMMA ** (dvec - 1) * r_min, dtype=torch.float32, device=dev)
    probe = state_obs(env, [start])[0]
    assert np.array_equal(probe, obs), "state_obs does not match FullyObsWrapper"
    path = canonical_path(size)
    assert [dist[s] for s in path] == list(range(1, D + 1)), "canonical path is not a shortest path"
    path_idx = np.array([states.index(s) for s in path])
    start_idx = states.index(start)

    if cfg.get("obs", "scaled") == "onehot":
        def enc(o):
            t = torch.as_tensor(o, device=dev).long()
            obj = t[..., 0]
            agent = (obj == AGENT_IDX).long()
            direction = (t[..., 2] * agent).sum((1, 2))
            return torch.cat([F.one_hot(obj, N_OBJ).float().flatten(1), F.one_hot(direction, 4).float()], 1)
    else:
        def enc(o):
            return torch.as_tensor(o, device=dev).float().flatten(1) / 10.0

    S_obs = enc(state_obs(env, states))
    fin = S_obs.shape[1]

    def net():
        return nn.Sequential(nn.Linear(fin, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3)).to(dev)

    online, target = net(), net()
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    buf = NStepReplay(100_000, obs.shape, n)

    @torch.no_grad()
    def greedy_success():
        e = make_env(size)
        o, _ = e.reset(seed=seed)
        for _ in range(4 * D):
            a = int(online(enc(o[None])).argmax(1))
            o, r, term, trunc, _ = e.step(a)
            if term:
                return True
            if trunc:
                return False
        return False

    @torch.no_grad()
    def front():
        q = online(S_obs).max(1).values
        ok = (q >= thresh).cpu().numpy()
        bad = dvec[~ok]
        f_all = int(min(bad.min() - 1, D)) if bad.size else D
        okp = ok[path_idx]
        f_path = int(np.argmin(okp)) if not okp.all() else D
        qn = q.cpu().numpy()
        diag.append("%.3f/%.3f/%d" % (qn[d1_idx].max(), qn[start_idx], int(np.sum(buf.disc[:buf.size] == 0))))
        return f_all, f_path, bool(ok[start_idx])

    t_disc = t_greedy = t_front = t_path = t_start = -1
    fronts, pfronts, diag = [], [], []
    d1_idx = np.flatnonzero(dvec == 1)
    steps, upd, episodes = 0, 0, 0
    t0 = time.time()
    while upd < max_u:
        eps = max(0.1, 1.0 - 0.9 * upd / 10_000)
        if rng.random() < eps:
            a = int(rng.integers(0, 3))
        else:
            with torch.no_grad():
                a = int(online(enc(obs[None])).argmax(1))
        o2, r, term, trunc, _ = env.step(a)
        if binary:
            r = 1.0 if term else 0.0
        buf.add(obs, a, r, o2, term, trunc)
        steps += 1
        if term and t_disc < 0:
            t_disc = upd
        if term or trunc:
            episodes += 1
            obs, _ = env.reset()
        else:
            obs = o2
        if steps < cfg.get("warmup", 1000):
            continue
        o_b, a_b, r_b, o2_b, d_b = buf.sample(32, rng)
        with torch.no_grad():
            y = torch.as_tensor(r_b, device=dev) + torch.as_tensor(d_b, device=dev) * target(enc(o2_b)).max(1).values
        q = online(enc(o_b)).gather(1, torch.as_tensor(a_b, device=dev).view(-1, 1)).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 10.0)
        opt.step()
        upd += 1
        if upd % K == 0:
            target.load_state_dict(online.state_dict())
        if upd % every == 0:
            fr, fp, st = front()
            fronts.append(fr)
            pfronts.append(fp)
            if t_greedy < 0 and greedy_success():
                t_greedy = upd
            if t_front < 0 and fr >= D:
                t_front = upd
            if t_path < 0 and fp >= D:
                t_path = upd
            if t_start < 0 and st:
                t_start = upd
            if min(t_greedy, t_front, t_path, t_start) > 0:
                break
    cap = lambda t: t if t > 0 else max_u
    row = dict(size=size, D=D, K=K, n=n, seed=seed, lr=cfg["lr"], reward="binary" if binary else "minigrid",
               obs=cfg.get("obs", "scaled"), warmup=cfg.get("warmup", 1000),
               law=(math.ceil(D / n) - 1) * K, t_disc=t_disc,
               t_greedy=cap(t_greedy), t_front=cap(t_front), t_path=cap(t_path), t_start=cap(t_start),
               greedy_hit=int(t_greedy > 0), front_hit=int(t_front > 0), path_hit=int(t_path > 0),
               start_hit=int(t_start > 0), disc_hit=int(t_disc >= 0),
               final_front=fronts[-1] if fronts else 0, final_path_front=pfronts[-1] if pfronts else 0,
               updates=upd, env_steps=steps, episodes=episodes, seconds=round(time.time() - t0, 1))
    print(f"size={size} K={K} n={n} seed={seed} law={row['law']} disc={t_disc} greedy={row['t_greedy']} "
          f"path={row['t_path']} start={row['t_start']} front={row['t_front']} ({row['final_front']}/{D}) "
          f"{row['seconds']}s", flush=True)
    return row, (fronts, pfronts, diag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="cpu")
    ap.add_argument("--size", type=int, default=8)
    ap.add_argument("--Ks", default="250,1000,4000")
    ap.add_argument("--ns", default="1,3,10")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=7000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--reward", default="binary", choices=["binary", "minigrid"])
    ap.add_argument("--obs", default="scaled", choices=["scaled", "onehot"],
                    help="scaled: grid codes / 10; onehot: one-hot object per cell plus one-hot heading")
    ap.add_argument("--warmup", type=int, default=1000, help="uniform-random environment steps before the first update")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--slack", type=int, default=40_000, help="max updates = 2 * law + slack")
    ap.add_argument("--device", default="cuda", help="falls back to cpu when CUDA is unavailable")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    print(f"device={args.device} torch={torch.__version__}", flush=True)
    D = 2 * (args.size - 3) + 1
    cfgs = []
    for K, n, sd in itertools.product([int(x) for x in args.Ks.split(",")], [int(x) for x in args.ns.split(",")],
                                      range(args.seeds)):
        law = (math.ceil(D / n) - 1) * K
        cfgs.append(dict(size=args.size, K=K, n=n, seed=args.seed_base + sd, lr=args.lr, reward=args.reward, obs=args.obs, warmup=args.warmup,
                         max_updates=2 * law + args.slack, eval_every=args.eval_every, device=args.device))
    cfgs.sort(key=lambda c: -c["max_updates"])
    out = OUT / args.tag
    rows, fr_rows = [], []
    t0 = time.time()
    if args.procs > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn" if args.device == "cuda" or os.name == "nt" else "fork")  # no fork on Windows
        it = ctx.Pool(args.procs).imap_unordered(run, cfgs)
    else:
        it = map(run, cfgs)
    for row, fronts in it:
        rows.append(row)
        fr_rows.append(dict(K=row["K"], n=row["n"], seed=row["seed"], fronts=" ".join(map(str, fronts[0])),
                            path_fronts=" ".join(map(str, fronts[1])),
                            q1_qstart_goalcount=" ".join(fronts[2])))
        key = lambda r: (r["K"], r["n"], r["seed"])
        save_csv(out / "runs.csv", sorted(rows, key=key))
        save_csv(out / "fronts.csv", sorted(fr_rows, key=key))
    (out / "config.txt").write_text(
        "command: python code/minigrid_dqn.py " + " ".join("--%s %s" % (k.replace("_", "-"), v) for k, v in vars(args).items())
        + "\nruns: %d  wall seconds: %.0f\n" % (len(rows), time.time() - t0))
    print("done %d runs in %.0fs" % (len(rows), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

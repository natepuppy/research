"""Hard-target law in a MiniGrid room with walls: DQN on MiniGrid-SimpleCrossingS{size}N{walls}-v0, one fixed layout.

Same learner, reward, clock and measurements as code/minigrid_dqn.py (its replay buffer and constants are
imported; the Empty-room code is not changed). What differs:
  * the environment has `walls` wall segments, each with one gap, placed by minigrid's generator from a
    layout seed; every episode is reset with that seed, so the layout is fixed for a run and for a tag;
  * D is the action distance from the start to the goal by breadth-first search over (cell, heading)
    with walls, and the path front is read along one BFS shortest path from the start.
Outputs results/minigrid/<tag>/runs.csv and fronts.csv in the columns of minigrid_dqn.py, so
code/analyse_minigrid.py reads them unchanged.

    python code/minigrid_crossing_dqn.py --layouts            # prints D for the candidate layouts, trains nothing
    python code/minigrid_crossing_dqn.py --tag cross9n1 --size 9 --walls 1 --layout 0 --seeds 5 --seed-base 8000
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minigrid_dqn import DIRS, GAMMA, OUT, NStepReplay, save_csv, state_obs  # noqa: E402


def make_env(size, walls, layout):
    import gymnasium as gym
    import minigrid  # noqa: F401
    from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper

    class FixedLayout(gym.Wrapper):
        def reset(self, *, seed=None, options=None):
            return self.env.reset(seed=layout)

    base = gym.make(f"MiniGrid-SimpleCrossingS{size}N{walls}-v0")
    assert base.unwrapped.width == size and base.unwrapped.max_steps == 4 * size * size
    return FixedLayout(ImgObsWrapper(FullyObsWrapper(base)))


def distances(u):
    """Action distance to the goal for every (x, y, dir) on a free cell. Actions: 0 left, 1 right, 2 forward."""
    free, goal = set(), None
    for x in range(u.width):
        for y in range(u.height):
            c = u.grid.get(x, y)
            if c is None:
                free.add((x, y))
            elif c.type == "goal":
                goal = (x, y)
    d = {}
    q = deque()
    for (x, y) in free:  # states one forward step from the goal
        for k in range(4):
            if (x + DIRS[k][0], y + DIRS[k][1]) == goal:
                d[(x, y, k)] = 1
                q.append((x, y, k))
    while q:  # backward BFS: predecessors by a turn, or by a forward step into this cell
        x, y, k = q.popleft()
        prev = [(x, y, (k - 1) % 4), (x, y, (k + 1) % 4)]
        px, py = x - DIRS[k][0], y - DIRS[k][1]
        if (px, py) in free:
            prev.append((px, py, k))
        for s in prev:
            if s not in d:
                d[s] = d[(x, y, k)] + 1
                q.append(s)
    return d, free, goal


def shortest_path(d, free, goal, start):
    """One shortest path from the start, goal side first (distances 1..D). Ties: forward, then left, then right."""
    path, s = [], start
    while True:
        path.append(s)
        if d[s] == 1:
            break
        x, y, k = s
        nxt = [(x + DIRS[k][0], y + DIRS[k][1], k), (x, y, (k - 1) % 4), (x, y, (k + 1) % 4)]
        s = next(t for t in nxt if t in d and d[t] == d[s] - 1)
    return path[::-1]


def run(cfg):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device(cfg["device"])
    if dev.type == "cpu":
        torch.set_num_threads(1)
    size, K, n, seed, max_u, every = cfg["size"], cfg["K"], cfg["n"], cfg["seed"], cfg["max_updates"], cfg["eval_every"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(size, cfg["walls"], cfg["layout"])
    obs, _ = env.reset()
    u = env.unwrapped
    dist, free, goal = distances(u)
    start = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
    D = dist[start]
    states = sorted(dist)
    dvec = np.array([dist[s] for s in states], np.float64)
    thresh = torch.as_tensor(0.5 * GAMMA ** (dvec - 1), dtype=torch.float32, device=dev)
    assert np.array_equal(state_obs(env, [start])[0], obs), "state_obs does not match FullyObsWrapper"
    path = shortest_path(dist, free, goal, start)
    assert [dist[s] for s in path] == list(range(1, D + 1))
    path_idx = np.array([states.index(s) for s in path])
    start_idx = states.index(start)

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
    eval_env = make_env(size, cfg["walls"], cfg["layout"])

    @torch.no_grad()
    def greedy_success():
        o, _ = eval_env.reset()
        for _ in range(4 * D):
            a = int(online(enc(o[None])).argmax(1))
            o, r, term, trunc, _ = eval_env.step(a)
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
        if steps < cfg["warmup"]:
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
    row = dict(size=size, D=D, K=K, n=n, seed=seed, lr=cfg["lr"], reward="binary", obs="scaled", warmup=cfg["warmup"],
               law=(math.ceil(D / n) - 1) * K, t_disc=t_disc,
               t_greedy=cap(t_greedy), t_front=cap(t_front), t_path=cap(t_path), t_start=cap(t_start),
               greedy_hit=int(t_greedy > 0), front_hit=int(t_front > 0), path_hit=int(t_path > 0),
               start_hit=int(t_start > 0), disc_hit=int(t_disc >= 0),
               final_front=fronts[-1] if fronts else 0, final_path_front=pfronts[-1] if pfronts else 0,
               updates=upd, env_steps=steps, episodes=episodes, seconds=round(time.time() - t0, 1))
    print(f"S{size}N{cfg['walls']} layout={cfg['layout']} D={D} K={K} n={n} seed={seed} law={row['law']} disc={t_disc} "
          f"greedy={row['t_greedy']} path={row['t_path']} start={row['t_start']} front={row['t_front']} "
          f"({row['final_front']}/{D}) {row['seconds']}s", flush=True)
    return row, (fronts, pfronts, diag)


def show_layouts():
    for size, walls in ((9, 1), (9, 2), (9, 3), (11, 5)):
        for layout in range(3):
            env = make_env(size, walls, layout)
            env.reset()
            u = env.unwrapped
            dist, free, goal = distances(u)
            start = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
            path = shortest_path(dist, free, goal, start)
            turns = sum(1 for a, b in zip(path, path[1:]) if a[2] != b[2])
            print(f"S{size}N{walls} layout {layout}: D = {dist[start]} (empty room of this size: {2 * (size - 3) + 1}), "
                  f"{len(dist)} states, {turns} turns on the path, max distance of any state {max(dist.values())}")
            print("\n".join("   " + "".join("#" if u.grid.get(x, y) is not None and u.grid.get(x, y).type == "wall" else
                                              ("G" if (x, y) == goal else ("S" if (x, y) == start[:2] else "."))
                                              for x in range(u.width)) for y in range(u.height)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", action="store_true")
    ap.add_argument("--tag", default="cross")
    ap.add_argument("--size", type=int, default=9)
    ap.add_argument("--walls", type=int, default=1)
    ap.add_argument("--layout", type=int, default=0, help="seed of minigrid's layout generator; fixed for the tag")
    ap.add_argument("--Ks", default="250,1000,4000")
    ap.add_argument("--ns", default="1,3,10")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--slack", type=int, default=40_000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    if args.layouts:
        show_layouts()
        return
    env = make_env(args.size, args.walls, args.layout)
    env.reset()
    u = env.unwrapped
    D = distances(u)[0][(int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))]
    cfgs = []
    for K, n, sd in itertools.product([int(x) for x in args.Ks.split(",")], [int(x) for x in args.ns.split(",")], range(args.seeds)):
        law = (math.ceil(D / n) - 1) * K
        cfgs.append(dict(size=args.size, walls=args.walls, layout=args.layout, K=K, n=n, seed=args.seed_base + sd, lr=args.lr,
                         warmup=args.warmup, max_updates=2 * law + args.slack, eval_every=args.eval_every, device=args.device))
    cfgs.sort(key=lambda c: -c["max_updates"])
    out = OUT / args.tag
    rows, fr_rows = [], []
    t0 = time.time()
    if args.procs > 1:
        import multiprocessing as mp
        it = mp.get_context("spawn").Pool(args.procs).imap_unordered(run, cfgs)
    else:
        it = map(run, cfgs)
    for row, fronts in it:
        rows.append(row)
        fr_rows.append(dict(K=row["K"], n=row["n"], seed=row["seed"], fronts=" ".join(map(str, fronts[0])),
                            path_fronts=" ".join(map(str, fronts[1])), q1_qstart_goalcount=" ".join(fronts[2])))
        key = lambda r: (r["K"], r["n"], r["seed"])
        save_csv(out / "runs.csv", sorted(rows, key=key))
        save_csv(out / "fronts.csv", sorted(fr_rows, key=key))
    (out / "config.txt").write_text(
        "command: python code/minigrid_crossing_dqn.py " + " ".join("--%s %s" % (k.replace("_", "-"), v) for k, v in vars(args).items())
        + "\nD: %d\nruns: %d  wall seconds: %.0f\n" % (D, len(rows), time.time() - t0))
    print("done %d runs in %.0fs" % (len(rows), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

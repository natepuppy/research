"""Neural actor-critic with GAE on the R19 fork, on CPU.

Task (as R19): a start state s0 chooses corridor A or B; each corridor has D-1 positions; action 1
moves forward, action 0 stays. Reaching the end of A pays 1, the end of B pays 0. gamma = 1, so the
law's (1 - gamma*lambda) is (1 - lambda). Episodes are capped at 3D steps; 32 episodes per iteration.

Learner: separate actor and critic, each 2x64 tanh MLP on one-hot state, Adam. The actor takes the
CleanRL PPO step (4 epochs x 4 minibatches, clip 0.2, entropy 0.01, normalised advantages,
lr 2.5e-4, grad-norm 0.5). The critic is fit to the lambda-returns with its own epochs and lr.
Segment length T cuts the GAE recursion and bootstraps from V (T = 0 means the episode cap).

Measurements, read after every iteration:
  t_V      first iteration with V(s0) >= 0.25 (R19's threshold; on-policy V(s0) starts near 0.5)
  t_front  first iteration at which every corridor-A position has V >= 0.25 (value front at the fork)
  t_pi     first iteration at which the exact success probability of the policy is >= 0.75
  t_choice first iteration at which the decision itself has moved: pi(A | s0) >= 0.75
  front    the contiguous run of corridor-A positions, from the goal, with V >= 0.25, every iteration

Law under test: t = a * D * ((1 - lambda) + 1/T_eff) + c critic fits, a = 1 by the derivation,
a = 1.25 and T_eff(16) = 6.1 with the exact critic of R19. c is the neural fit delay.

Outputs results/gae_neural/<tag>/runs.csv and fronts.csv. Nothing is written by hand.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gae_neural"
N_EP = 32
V_THRESH = 0.25
PI_THRESH = 0.75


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


def success_prob(pf, p_a, cap):
    """Exact P(reach the end of A within cap steps). pf: forward probs at A positions 1..D-1."""
    dm1 = len(pf)
    dist = np.zeros(dm1 + 1)
    dist[0] = 1.0
    for _ in range(cap - 1):
        move = dist[:dm1] * pf
        new = np.zeros_like(dist)
        new[:dm1] += dist[:dm1] - move
        new[1:] += move
        new[dm1] += dist[dm1]
        dist = new
    return p_a * dist[dm1]


def run(cfg):
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    D, lam, T, seed = cfg["D"], cfg["lam"], cfg["T"], cfg["seed"]
    max_iter, c_epochs, c_lr = cfg["max_iter"], cfg["critic_epochs"], cfg["critic_lr"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    S = 1 + 2 * (D - 1)
    cap = 3 * D
    Tseg = T if T > 0 else 10 ** 9

    def mlp(out):
        return nn.Sequential(nn.Linear(S, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))

    actor, critic = mlp(2), mlp(1)
    opt_a = torch.optim.Adam(actor.parameters(), lr=2.5e-4, eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=c_lr, eps=1e-5)
    eye = torch.eye(S)

    def tables():
        with torch.no_grad():
            logits = actor(eye)
            pi = torch.softmax(logits, -1).numpy().astype(np.float64)
            v = critic(eye).squeeze(-1).numpy().astype(np.float64)
        return pi, v

    t_V = t_front = t_pi = t_choice = -1
    fronts = []
    t0 = time.time()
    it = 0
    for it in range(1, max_iter + 1):
        pi, V = tables()
        s = np.zeros(N_EP, np.int64)
        alive = np.ones(N_EP, bool)
        Sh = np.zeros((cap, N_EP), np.int64)
        Ah = np.zeros((cap, N_EP), np.int64)
        Rw = np.zeros((cap, N_EP))
        Dn = np.zeros((cap, N_EP), bool)
        Vd = np.zeros((cap, N_EP), bool)
        S2 = np.zeros((cap, N_EP), np.int64)
        for k in range(cap):
            a = (rng.random(N_EP) < pi[s, 1]).astype(np.int64)
            at0 = s == 0
            inA = (s >= 1) & (s <= D - 1)
            pos = np.where(inA, s, s - (D - 1))
            fwd = a == 1
            newpos = np.where(fwd, pos + 1, pos)
            reach = fwd & (pos == D - 1) & ~at0
            sn = np.where(at0, np.where(a == 0, 1, D), np.where(inA, newpos, newpos + (D - 1)))
            sn = np.where(reach, 0, sn)
            Sh[k], Ah[k], Rw[k] = s, a, (reach & inA).astype(float)
            Dn[k], Vd[k], S2[k] = reach & alive, alive, sn
            alive = alive & ~reach
            s = np.where(alive, sn, 0)
            if not alive.any():
                Sh, Ah, Rw, Dn, Vd, S2 = Sh[:k + 1], Ah[:k + 1], Rw[:k + 1], Dn[:k + 1], Vd[:k + 1], S2[:k + 1]
                break
        nk = Sh.shape[0]
        Vs, Vn = V[Sh], V[S2]
        adv = np.zeros((nk, N_EP))
        last = np.zeros(N_EP)
        for k in range(nk - 1, -1, -1):
            boundary = ((k + 1) % Tseg == 0) or (k == cap - 1)
            nxt = np.where(Dn[k], 0.0, Vn[k])
            delta = Rw[k] + nxt - Vs[k]
            carry = np.where(Dn[k] | boundary, 0.0, lam * last)
            adv[k] = delta + carry
            last = adv[k]
        ret = adv + Vs
        m = Vd.reshape(-1)
        sb = torch.as_tensor(Sh.reshape(-1)[m])
        ab = torch.as_tensor(Ah.reshape(-1)[m])
        rb = torch.as_tensor(ret.reshape(-1)[m], dtype=torch.float32)
        advb = torch.as_tensor(adv.reshape(-1)[m], dtype=torch.float32)
        old = torch.as_tensor(np.log(pi[Sh.reshape(-1)[m], Ah.reshape(-1)[m]] + 1e-12), dtype=torch.float32)
        nb = sb.numel()
        xb = eye[sb]
        mb = max(nb // 4, 1)
        for _ in range(4):
            perm = torch.randperm(nb)
            for j in range(0, nb, mb):
                idx = perm[j:j + mb]
                av = advb[idx]
                av = (av - av.mean()) / (av.std() + 1e-8) if idx.numel() > 1 else av * 0
                dist = torch.distributions.Categorical(logits=actor(xb[idx]))
                ratio = torch.exp(dist.log_prob(ab[idx]) - old[idx])
                pol = -torch.min(ratio * av, torch.clamp(ratio, 0.8, 1.2) * av).mean()
                loss = pol - 0.01 * dist.entropy().mean()
                opt_a.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt_a.step()
        for _ in range(c_epochs):
            perm = torch.randperm(nb)
            for j in range(0, nb, mb):
                idx = perm[j:j + mb]
                loss = 0.5 * ((critic(xb[idx]).squeeze(-1) - rb[idx]) ** 2).mean()
                opt_c.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_c.step()
        pi_n, V_n = tables()
        vA = V_n[1:D]
        ok = vA >= V_THRESH
        fr = 0
        for q in range(D - 2, -1, -1):
            if not ok[q]:
                break
            fr += 1
        fronts.append(fr)
        if t_V < 0 and V_n[0] >= V_THRESH:
            t_V = it
        if t_front < 0 and fr >= D - 1:
            t_front = it
        if t_pi < 0 and success_prob(pi_n[1:D, 1], pi_n[0, 0], cap) >= PI_THRESH:
            t_pi = it
        if t_choice < 0 and pi_n[0, 0] >= PI_THRESH:
            t_choice = it
        if t_V > 0 and t_front > 0 and t_pi > 0 and t_choice > 0:
            break
    row = dict(D=D, lam=lam, T=T, seed=seed, critic_epochs=c_epochs, critic_lr=c_lr,
               t_V=t_V if t_V > 0 else max_iter, t_front=t_front if t_front > 0 else max_iter,
               t_pi=t_pi if t_pi > 0 else max_iter, t_choice=t_choice if t_choice > 0 else max_iter,
               V_hit=int(t_V > 0), front_hit=int(t_front > 0), pi_hit=int(t_pi > 0),
               choice_hit=int(t_choice > 0), iters=it, final_front=fronts[-1] if fronts else 0,
               seconds=round(time.time() - t0, 1))
    print(f"D={D} lam={lam} T={T} seed={seed} ce={c_epochs} t_V={row['t_V']} t_front={row['t_front']} "
          f"t_pi={row['t_pi']} t_choice={row['t_choice']} {row['seconds']}s", flush=True)
    return row, fronts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--Ds", default="32,64,128")
    ap.add_argument("--lams", default="0.8,0.9,0.95,0.99,1.0")
    ap.add_argument("--Ts", default="0,16,64")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--critic-epochs", type=int, default=4)
    ap.add_argument("--critic-lr", type=float, default=2.5e-4)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    Ds = [int(x) for x in args.Ds.split(",")]
    lams = [float(x) for x in args.lams.split(",")]
    Ts = [int(x) for x in args.Ts.split(",")]
    cfgs = [dict(D=D, lam=l, T=T, seed=args.seed_base + sd, max_iter=args.max_iter,
                 critic_epochs=args.critic_epochs, critic_lr=args.critic_lr)
            for D, l, T, sd in itertools.product(Ds, lams, Ts, range(args.seeds))]
    cfgs.sort(key=lambda c: -c["D"])
    out = OUT / args.tag
    rows, fr_rows = [], []
    t0 = time.time()
    with Pool(args.procs) as pool:
        for row, fronts in pool.imap_unordered(run, cfgs):
            rows.append(row)
            fr_rows.append(dict(D=row["D"], lam=row["lam"], T=row["T"], seed=row["seed"],
                                fronts=" ".join(map(str, fronts))))
            save_csv(out / "runs.csv", sorted(rows, key=lambda r: (r["D"], r["lam"], r["T"], r["seed"])))
            save_csv(out / "fronts.csv", sorted(fr_rows, key=lambda r: (r["D"], r["lam"], r["T"], r["seed"])))
    flags = " ".join("--%s %s" % (k.replace("_", "-"), v) for k, v in vars(args).items())
    (out / "config.txt").write_text(
        f"command: python code/gae_neural.py {flags}\n"
        f"runs: {len(rows)}  wall seconds: {time.time() - t0:.0f}  procs: {args.procs}\n")
    print(f"done {len(rows)} runs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

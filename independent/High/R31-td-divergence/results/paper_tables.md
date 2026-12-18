## Table: SGD, 10,000 steps (Section 6)

| Environment, configuration | Diverged | Divergence step | Pre-divergence lr × sharp., median (range) | \(|Q|\) growth in that window, median | lr × sharp., run median | Final \(|Q|\) | Return |
|---|---:|---|---|---:|---:|---:|---:|
| CartPole, lr \(10^{-3}\) | 9/10 | 4,500–5,900 | 0.30 (0.21–0.42) | 5.3 | 0.049 | 19 | 7.4 |
| CartPole, lr \(3 \times 10^{-3}\) | 10/10 | 1,500–1,900 | 0.19 (0.14–0.26) | 21 | 0.16 | — | — |
| CartPole, lr \(10^{-2}\) | 10/10 | 500–700 | 0.21 (0.022–0.51) | 32 | 0.41 | — | — |
| CartPole, target net, lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.15 | 35 | 384 |
| CartPole, \(\gamma = 0.9\), lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.067 | 9.8 | 474 |
| Acrobot, lr \(10^{-3}\) | 0/10 | — | — | — | 0.78 | 88 | -485 |
| Acrobot, lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 2.69 | 82 | -500 |
| Acrobot, target net, lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.29 | 31 | -234 |
| Acrobot, \(\gamma = 0.9\), lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.14 | 9.7 | -357 |
| MountainCar, lr \(10^{-3}\) | 0/10 | — | — | — | 0.42 | 81 | -200 |
| MountainCar, lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 2.23 | 87 | -200 |
| MountainCar, target net, lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.31 | 34 | -200 |
| MountainCar, \(\gamma = 0.9\), lr \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.13 | 9.8 | -200 |
| Breakout, lr \(10^{-2}\) | 0/20 | — | — | — | 0.67 | 2.0 | 2.3 |
| Breakout, lr \(3 \times 10^{-2}\) | 17/20 | 1,600–9,800 | 1.62 (1.12–1.82) | 1.3 | 1.16 | 2.4 | 2.1 |
| Breakout, target net, lr \(3 \times 10^{-2}\) | 0/10 | — | — | — | 0.62 | 1.5 | 2.6 |
| Breakout, \(\gamma = 0.9\), lr \(3 \times 10^{-2}\) | 0/10 | — | — | — | 0.92 | 0.6 | 2.2 |
| Space Invaders, lr \(10^{-2}\) | 20/20 | 500–2,200 | 0.27 (0.072–0.95) | 18 | 0.52 | — | — |
| Space Invaders, lr \(3 \times 10^{-2}\) | 20/20 | 300–400 | n.a. (see 10-step runs) | — | 1.18 | — | — |
| Space Invaders, target net, lr \(3 \times 10^{-2}\) | 0/10 | — | — | — | 0.45 | 3.3 | 6.5 |
| Space Invaders, \(\gamma = 0.9\), lr \(3 \times 10^{-2}\) | 0/10 | — | — | — | 0.66 | 1.1 | 6.4 |

Totals: 360 runs, 357 with a finite measurement; tracked lambda_max(S) > 0 at some measurement in 357, at the first in 347. By env: {'acrobot': [50, 50], 'breakout': [80, 80], 'cartpole': [100, 100], 'mountaincar': [50, 50], 'space_invaders': [77, 77]}.

## Table: 10-step measurement interval, SGD lr 3e-2, no target

| Environment | Diverged | Divergence step | Pre-divergence lr × sharp. | growth | Whole finite trace: lr × sharp. (excl. last), median (range) | \(|Q|\) growth first → last finite, median (range) | old growth-onset rule: lr × sharp. median (range), onset step | Steps from plateau (\(|Q| \le 2\times\) window median) to non-finite |
|---|---:|---|---|---:|---|---|---|---|
| Breakout | 10/10 | 2,740–8,310 | 1.50 (1.29–1.65), 10 runs | 1.5 | 1.13 (0.97–1.29) | 69 (17–271) | 0.50 (0.25–1.25), step 285 | 20 (10–40) |
| Space Invaders | 20/20 | 290–380 | 0.12 (0.12–0.12), 1 runs | 2.3 | 0.32 (0.15–0.50) | 51 (9.7–1,717) | 0.35 (0.11–0.90), step 280 | 100 (100) |

## Table: 100,000 steps, SGD, no target, gamma 0.99 (Acrobot, MountainCar)

| Environment, lr | Diverged | Divergence step | Pre-divergence lr × sharp. | growth | lr × sharp., per-run median range | second half, median | share of measurements > 2, median (range) | Final \(|Q|\), median (range) | Return |
|---|---:|---|---|---|---|---:|---|---|---:|
| Acrobot, \(10^{-3}\) | 0/10 | — | — | — | 0.29–0.75 | 0.39 | 0.00 (0.00–0.00) | 53 (33–100) | -281 |
| Acrobot, \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.49–3.47 | 2.67 | 0.88 (0.015–0.98) | 93 (30–100) | -500 |
| MountainCar, \(10^{-3}\) | 0/10 | — | — | — | 0.13–1.03 | 0.23 | 0.00 (0.00–0.067) | 46 (39–100) | -151 |
| MountainCar, \(3 \times 10^{-3}\) | 2/10 | 72,100, 81,500 | 1.89 (1.89–1.89) | 0.37–0.83 | 0.44–3.15 | 0.89 | 0.38 (0.12–0.96) | 40 (15–94) | -132 |

## Table: Adam, 10,000 steps

| Environment, configuration | Diverged | Pre-divergence lr × precond. sharp. (growth) | lr × precond. sharp., run median (per-run range) | at peak \(|Q|\) | Peak \(|Q|\), median (range) | Peak step | Runs with \(|Q| > 1/(1-\gamma)\) | Final \(|Q|\) | \(|Q|\) final / midpoint | Median effective step: first measurement → at peak | Return |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---|---:|
| Breakout, lr \(10^{-4}\) | 0/10 | — | 0.40 (0.34–0.57) | 0.44 | 3.0 (2.5–5.3) | 7,900 | 0/10 | 2.4 | 1.09 | 1.1e-01 → 3.4e-02 | 3.0 |
| Breakout, lr \(3 \times 10^{-4}\) | 0/10 | — | 1.12 (0.83–1.42) | 1.22 | 12 (6.9–14) | 4,450 | 0/10 | 4.9 | 0.50 | 3.2e-01 → 1.1e-02 | 3.1 |
| Breakout, target net, lr \(10^{-3}\) | 0/10 | — | 3.63 (3.07–3.90) | 2.86 | 4.2 (3.6–4.7) | 9,750 | 0/10 | 4.1 | 1.71 | 1.4e+00 → 5.2e-01 | 5.0 |
| Breakout, lr \(10^{-3}\) | 0/10 | — | 1.20 (0.84–1.65) | 1.68 | 111 (48–198) | 2,950 | 6/10 | 8.8 | 0.31 | 8.4e-01 → 1.3e-03 | 3.8 |
| CartPole, lr \(10^{-4}\) | 0/10 | — | 0.034 (0.029–0.038) | 0.040 | 89 (74–101) | 9,850 | 1/10 | 89 | 2.19 | 4.0e-02 → 4.1e-04 | 332 |
| CartPole, lr \(3 \times 10^{-4}\) | 0/10 | — | 0.090 (0.078–0.10) | 0.088 | 259 (187–390) | 6,450 | 10/10 | 189 | 0.81 | 1.2e-01 → 2.0e-04 | 327 |
| CartPole, target net, lr \(10^{-3}\) | 0/10 | — | 0.53 (0.43–0.69) | 0.50 | 42 (39–44) | 9,800 | 0/10 | 42 | 1.90 | 4.5e-01 → 1.8e-02 | 408 |
| CartPole, lr \(10^{-3}\) | 0/10 | — | 0.18 (0.12–0.35) | 0.20 | 3,449 (1,552–5,332) | 4,750 | 10/10 | 594 | 0.22 | 3.3e-01 → 1.2e-05 | 387 |
| Space Invaders, lr \(10^{-4}\) | 0/10 | — | 0.20 (0.16–0.22) | 0.17 | 18 (14–24) | 3,800 | 0/10 | 10.0 | 0.68 | 7.7e-02 → 8.8e-03 | 5.7 |
| Space Invaders, lr \(3 \times 10^{-4}\) | 0/10 | — | 0.30 (0.21–0.51) | 0.34 | 110 (49–182) | 2,450 | 6/10 | 22 | 0.53 | 2.2e-01 → 1.1e-03 | 5.7 |
| Space Invaders, target net, lr \(10^{-3}\) | 0/10 | — | 1.44 (1.33–1.64) | 1.13 | 7.7 (6.7–8.4) | 9,700 | 0/10 | 7.4 | 1.72 | 1.2e+00 → 7.2e-01 | 13 |
| Space Invaders, lr \(10^{-3}\) | 0/10 | — | 0.60 (0.28–0.82) | 0.70 | 527 (180–1,479) | 1,400 | 10/10 | 88 | 0.54 | 4.7e-01 → 3.8e-04 | 4.4 |

## Table: Adam, 100,000 steps, no target

| Environment, configuration | Diverged | Pre-divergence lr × precond. sharp. (growth) | lr × precond. sharp., run median (per-run range) | at peak \(|Q|\) | Peak \(|Q|\), median (range) | Peak step | Runs with \(|Q| > 1/(1-\gamma)\) | Final \(|Q|\) | \(|Q|\) final / midpoint | Median effective step: first measurement → at peak | Return |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---|---:|
| Breakout, lr \(3 \times 10^{-4}\) | 0/10 | — | 1.39 (1.11–1.88) | 1.09 | 12 (7.9–13) | 41,750 | 0/10 | 8.1 | 1.66 | 3.2e-01 → 2.4e-02 | 10 |
| Breakout, lr \(10^{-3}\) | 0/10 | — | 1.22 (0.80–1.90) | 1.57 | 172 (15–357) | 3,000 | 8/10 | 13 | 1.24 | 3.1e-01 → 5.6e-04 | 12 |
| CartPole, lr \(3 \times 10^{-4}\) | 0/10 | — | 0.43 (0.14–0.74) | 0.11 | 973 (228–2,218) | 82,750 | 10/10 | 118 | 1.13 | 5.5e-02 → 7.1e-05 | 446 |
| CartPole, lr \(10^{-3}\) | 3/10 (36,500, 78,500, 90,000) | 1.60 (0.33–4.32; growth 0.9) | 1.19 (0.30–2.07) | 0.12 | 5,491 (3,185–35,387) | 33,250 | 10/10 | 174 | 0.89 | 1.7e-02 → 5.7e-06 | 389 |
| Space Invaders, lr \(3 \times 10^{-4}\) | 0/10 | — | 0.84 (0.69–1.04) | 0.34 | 95 (52–169) | 2,500 | 5/10 | 11 | 1.09 | 9.8e-02 → 1.5e-03 | 18 |
| Space Invaders, lr \(10^{-3}\) | 0/10 | — | 1.17 (0.92–1.51) | 0.72 | 517 (248–1,690) | 2,000 | 10/10 | 14 | 0.73 | 5.0e-02 → 4.5e-04 | 14 |

## Table: SD-DQN (k = 2) against DQN, 10,000 steps, SGD

| Environment, lr | DQN no target | SD-DQN k = 2 | SD-DQN k = 1 | Target net | SD-DQN pre-div. lr × sharp. | SD-DQN final \(|Q|\), median (range) | DQN no-target final \(|Q|\) | Return SD-DQN k = 2 (target net) |
|---|---:|---:|---:|---:|---|---|---:|---|
| CartPole, \(10^{-3}\) | 9/10 | 0/10 | 0/10 | — | — | 19 (9.5–26) | 19 | 152 (—) |
| CartPole, \(3 \times 10^{-3}\) | 10/10 | 1/10 | 2/10 | 0/10 | 0.32 (0.32–0.32) | 31 (28–43) | — | 214 (384) |
| Acrobot, \(3 \times 10^{-3}\) | 0/10 | 0/10 | — | 0/10 | — | 4.9 (3.0–11) | 82 | -493 (-234) |
| MountainCar, \(3 \times 10^{-3}\) | 0/10 | 0/10 | — | 0/10 | — | 7.1 (3.4–15) | 87 | -200 (-200) |
| Breakout, \(3 \times 10^{-2}\) | 17/20 | 2/20 | — | 0/10 | 1.32 (1.15–1.50) | 1.5 (0.5–2.3) | 2.4 | 2.1 (2.6) |
| Space Invaders, \(3 \times 10^{-2}\) | 20/20 | 11/20 | — | 0/10 | 0.17 (0.14–0.49) | 1.3 (0.9–2.3) | — | 4.3 (6.5) |

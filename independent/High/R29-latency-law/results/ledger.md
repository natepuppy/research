# Numbers used in `paper/paper_rlc.md` and `paper/main.md`

The tabular and fixed-dataset sections are copied from the pilot verdicts and drafts. Nothing there
was re-fit. The online sections are produced by the scripts named under each heading; the files
listed are the scripts' own outputs.

## Hard targets — `R12-bootstrap-speed-limit`

- Law: t = (⌈L/n⌉ − 1)·K + c·⌈L/n⌉·L/B.
- Pre-registered max() form: killed (SGD R² 0.883).
- Target-limited cells, median t / ((h−1)K): 1.002 (SGD), 1.004 (Adam). L = 64, K = 1000, n = 1: 63 003 and 63 005 against 63 000.
- Confirmation grid, c fixed at 2.63 (SGD) and 4.21 (Adam): identity-fit R² 0.997 and 0.971.
- Source: `../R12-bootstrap-speed-limit/paper/main.md` §§4.2–4.3, `results/verdict.txt`.

## Polyak — `R21-soft-target-horizon`

- h(t) ≈ n·t / (1/τ + 1/α). Slope within 0.98–1.10 of prediction in 18/18 cells, R² = 1.000.
- Switch time: 54/54 within [0.79, 1.03]×, log–log slope 1.011, R² = 0.9997.
- τ = α = 0.01 doubles the latency of α = 1 (19 750 vs 9 855). 12/12.
- Hard K = 100 matches τ = 0.01 (9 901 vs 9 855).
- At τ = 0.01, α = 1, n = 1: horizon 2, 11, 31, 100 at updates 100, 1 000, 3 000, 10 000.
- Source: `../R21-soft-target-horizon/paper/main.md` §4.

## GAE — `R19-gae-speed-limit`

- t_V = 1.25·D(1 − λ) + 1.9 on 30 cells, R² = 0.999. Slopes 0.95 (D) and 0.88 (1 − λ).
- λ = 1: t_V = 1 at every depth through 128.
- Spearman(t_π, t_V) = 0.99 over 70 cells. All 70 cells eventually solve.
- Critic frozen: λ = 0.95 fails at D = 128 (final success 0.16).
- Rollouts: 1/h = (1 − λ) + 1/T_eff, T_eff = 6.1, R² = 0.998. The pre-registered min() form was worse.
- D = 128 exact-critic rows of Table 5 (81, 38, 21, 11, 3, 1 and 85, 48, 36, 30, 26, 25): `../R19-gae-speed-limit/results/summary.csv`, read by `code/make_tables.py`.
- Source: `../R19-gae-speed-limit/paper/main.md` §4.

## Neural critics — `R22-generalisation-hops`

- η = 1.02–1.03 for one-hot, random, thermometer, coordinate. Slopes of T_p on K: 38.9–39.1. R² ≥ 0.99998.
- L = 40, K = 800: T_p = 31 250 for every encoding.
- Gap (states 15–24 empty): coordinate within 1% of V* at the full-coverage time; one-hot values 24% high.
- Policy shortcut: coordinate greedy-correct at update 250, values at 7 850.
- Table 2: [arrival times](../R22-generalisation-hops/results/summary.csv) and [fitted rates](../R22-generalisation-hops/results/fits.csv), read by `code/make_tables.py`. The rate column uses 40 divided by the fitted slope, not a single K.
- [Gap runs](../R22-generalisation-hops/results/gap/summary.csv), [diagnostics](../R22-generalisation-hops/results/posthoc.txt) and [study notes, §4](../R22-generalisation-hops/paper/main.md). Both tests were INCONCLUSIVE: locality did not double the rate, and one-hot inputs did not stall at the gap.

## Choosing n — `R24-nstep-rule`

- 1 344 learners. Spearman of time-to-correct on (⌈21/n⌉ − 1)K + 1: 1.00 over 66 cells. Median T/law = 1.05.
- Learned value vs closed-form bias: r = 0.985, RMSE 0.029, 168 cells.
- Largest safe n within one grid step of n* in 9/12 cells; the three misses have predicted margins 0.026, 0.005, 0.001 against seed noise 0.06. Same n̂ at K = 200 and K = 2000 in 12/12.
- ε = 0.01, K = 2000, gap ≥ 0.2: T = 40 200 at n = 1 and 2 200 at n = 12, 8/8 seeds.
- Source: `../R24-nstep-rule/results/verdict.txt`, `results/posthoc.txt`, `paper/main.md` §3.

## Exploration — `R20-exploration-is-propagation`

- K = 2000, n = 1: discovery 346 / 1 862 / 9 324 and propagation 18 154 / 37 716 / 57 648 at depth 10 / 20 / 30. Shares 0.98 / 0.95 / 0.86.
- Two-term fit: coefficient 0.96 on (⌈D/n⌉ − 1)K, R² = 0.996.
- Count bonus shortens discovery in 5/18 cells, lengthens propagation in 16/18, worsens total time in 16/18. The pre-registered "bonus halves discovery" test failed.
- Source: `../R20-exploration-is-propagation/paper/main.md` §4.

## Online DQN and Polyak on a 3080 — `code/gpu_3080.py`

- One-hot, random reset: medians 3 100 / 8 900 / 32 100 at K = 50 / 200 / 800; slope 38.67, η 1.034, R² 1.000, intercept 1 167. Start reset: 3 150 / 8 900 / 32 100; slope 38.62, η 1.036, R² 0.999998, intercept 1 200. 24/24 one-hot runs solved.
- Coordinate, random reset: slope 38.24, η 1.046, R² 0.985; one seed at 1 200 (K = 50) and 3 000 (K = 200). Coordinate, start reset: 11/12 solved; one seed at K = 800 front 0 after 80 000 updates.
- Polyak, one-hot: 1 850 / 4 900 / 20 050 at τ = 0.05 / 0.01 / 0.002; slope 37.90, R² 0.999999, intercept 1 100. Coordinate: 1 950 / 5 250 / 20 750; slope 39.03, R² 0.99992, intercept 1 250.
- Length-16 PPO grid: median iterations 12 (λ ∈ {1, 0.95}, T = 64), 14 (λ ∈ {1, 0.95}, T = 16), 16 (λ = 0.8); 24/24 solved.
- Source: `results/gpu/runs.csv`, `results/gpu/fits.csv`, `results/gpu/ppo_summary.csv`.

## Online DQN and Polyak on CPU, 8 seeds, L = 40 and 80 — `code/dqn_corridor_cpu.py`, `code/analyse_dqn_cpu.py`

- Command: `python code/dqn_corridor_cpu.py --Ls 40,80 --seeds 8 --procs 4` (seeds 1000–1007 hard, 2000–2007 Polyak), 96 runs, 348 s on 4 cores. Then `python code/analyse_dqn_cpu.py`.
- L = 40 hard: medians 3 450 / 8 900 / 32 100 (leading 1 950 / 7 800 / 31 200); slope 38.33, R² 0.9999, η 1.043, intercept 1 400. Per-seed slopes median 38.71, range 36.00–40.86.
- L = 40 Polyak: 3 350 / 5 800 / 21 450; slope 38.17, R² 0.9990, intercept 2 312. Per-seed slopes median 38.33, range 29.98–40.10.
- L = 80 hard: 7 350 / 17 000 / 64 100 (leading 3 950 / 15 800 / 63 200); slope 76.48, R² 0.9991, η 1.046, intercept 2 717. Per-seed slopes median 76.90, range 40.14–79.24; one run at 33 800 (K = 800); runs below 0.75× leading term: 1 at K = 200 (each L) and 1 at K = 800 (L = 80).
- L = 80 Polyak: 4 200 / 10 100 / 41 750; slope 78.52, R² 0.9999, intercept 2 456. Per-seed slopes median 78.46, range 73.25–97.18.
- 96/96 runs solved.
- Source: `results/dqn_cpu/runs.csv`, `fits.csv`, `analysis.txt`, `config.txt`; Table 3–4 rows in `results/tables.md`; figure `figures/dqn_corridor.png`.

## Neural actor–critic with GAE — `code/gae_neural.py`, `code/analyse_gae_neural.py`

- Commands: `python code/gae_neural.py --tag main --lams 0.5,0.8,0.9,0.95,0.99,1.0 --seeds 8 --max-iter 600 --procs 4` (613 s) and the same with `--tag strong --critic-epochs 16 --critic-lr 1e-3` (1 609 s). Seeds 5000–5007. 432 runs each. Then `python code/analyse_gae_neural.py`.
- Strong critic, T = episode, 18 cells: t_V = 1.137·D(1−λ) + 3.00, R² 0.987; value front 1.138·D(1−λ) + 1.57, R² 0.996. λ ≥ 0.8 only: 1.390·x + 1.83, R² 0.983.
- Strong, λ = 1, T = episode: t_V = 1 at D = 32, 64, 128. λ = 1, T = 16: 7, 13, 25 (log–log slope 0.92).
- Strong joint fit, 54 cells: 1.057·D(1−λ) + 0.1356·D[T=16] + 0.0380·D[T=64] + 3.37, R² 0.984; T_eff 7.8 (T = 16), 27.8 (T = 64).
- Strong decision: Spearman(t_choice, t_V) 0.99 over 54 cells; lag median 5.0, range [−13, 9]; median 2.0 at λ ≤ 0.8, 6.0 at λ ≥ 0.95; λ = 1 decision 7, 7, 10. Success measure censored in 9 cells (all λ ≥ 0.95).
- Strong front speed × (1 − λ), D ∈ {64, 128}, λ ∈ {0.5, 0.8, 0.9}: 0.89, 0.75, 0.64, 0.92, 0.77, 0.68.
- Main (CleanRL) critic, T = episode, 18 cells: t_V = 1.894·D(1−λ) − 0.27, R² 0.972; λ ≥ 0.8 only: 1.596·x + 1.72, R² 0.968. λ = 1: 2.5, 2.5, 3.0 at D = 32, 64, 128 (log–log slope 0.13). λ = 1, T = 16: 6.0, 13.5, 20.5. Joint fit: a = 1.650, T_eff 10.6 (T = 16), 127.9 (T = 64), R² 0.951.
- Main decision: Spearman 0.94 over 53 cells; lag median −0.5 at λ ≤ 0.8, 14.5 at λ ≥ 0.95; range [−86, 20]; λ = 1 decision 13, 15, 18.
- Table 5 (D = 128): `results/gae_neural/{strong,main}/summary.csv` via `code/make_tables.py` → `results/tables.md`. Slowest cell: main, λ = 0.5, T = 16, 401.5 (strong 82.5); λ = 0.5, T = episode: main 131.5, strong 73; decision 45 (main).
- First grid with λ = 0 (`results/gae_neural/main_v1/`): λ = 0 value arrives at 48 (D = 32, 8/8), 360 (D = 64, 4/8), never in 600 (D = 128, 0/8).
- Predictions and the post-hoc amendment: `results/gae_neural/PREDICTIONS.md`. All text: `results/gae_neural/analysis.txt`. Figures: `figures/gae_neural_tV.png`, `figures/gae_neural_fronts.png`.

## MiniGrid DQN — `code/minigrid_dqn.py`, `code/analyse_minigrid.py`

Source: `results/minigrid/analysis.txt` (written by `python code/analyse_minigrid.py` with every tag, as in `code/gpu_runs.sh`), per-run rows in `results/minigrid/<tag>/runs.csv`, tables in `results/tables.md`. K ∈ {250, 1000, 4000} × n ∈ {1, 3, 10}, 3 seeds (7000–7002), lr 5e-4, CPU. All times are updates after the first reward. "Law" is (⌈D/n⌉ − 1)·K.

| number | value | source line |
|---|---|---|
| 8×8 binary reward: path front vs law | slope 1.045, intercept 8521, R² 0.922, 9 cells | `cpu8` `path_post` |
| 8×8 binary: start state vs law | slope 1.049, intercept 8264, R² 0.917 | `cpu8` `start_post` |
| 8×8 binary: all-state front vs law | slope 1.111, intercept 10153, R² 0.856 | `cpu8` `front_post` |
| 8×8 binary: greedy success vs law | slope 1.293, intercept 9680, R² 0.289, 8 cells | `cpu8` `greedy_post` |
| 8×8 binary: post-hoc a·law + b·K + c | a 0.826, b 2.53, c 5875, R² 0.982 | `cpu8` post hoc |
| 8×8 binary: greedy before path front | 13 of 24 runs | `cpu8` |
| 8×8 binary: K = 4000, n = 1 ratio to law | path 1.21, greedy 3.00 (greedy 1 of 3 seeds) | `cpu8` |
| 8×8 MiniGrid reward: path front vs law | slope 1.026, intercept 11680, R² 0.903 | `cpu8_mgreward` `path_post` |
| 8×8 MiniGrid reward: greedy vs law | slope 0.219, R² 0.348 | `cpu8_mgreward` `greedy_post` |
| 8×8 MiniGrid reward: post hoc | a 0.832, b 2.25, c 9333, R² 0.951 | `cpu8_mgreward` post hoc |
| 8×8 MiniGrid reward: greedy before path front | 20 of 26 runs | `cpu8_mgreward` |
| wall time 8×8 binary / MiniGrid reward | 475 s / 386 s, 4 processes | `<tag>/config.txt` |
| 10×10: path front vs law | slope 1.129, intercept 15177, R² 0.935, 27/27 runs reached the start | `cpu10` `path_post`; `results/tables.md` size table |
| 10×10: post hoc | a 0.957, b 2.92, c 11986, R² 0.971 | `cpu10` post hoc |
| 10×10: greedy vs law | slope 2.420, R² 0.930; before path front in 15/24 runs | `cpu10` |
| 10×10: goal-adjacent Q within 0.005 of start Q | 51/4417 evaluations | `cpu10` diagnostics line |
| 12×12: path front vs law | slope 1.244, intercept 22686, R² 0.934; 20/27 runs reached the start | `cpu12` `path_post` |
| 12×12: post hoc | a 1.068, b 3.81, c 18597, R² 0.964 | `cpu12` post hoc |
| 12×12: greedy vs law | slope 0.794, R² 0.285; before path front in 12/17 runs | `cpu12` |
| 12×12: failures | 7 runs, all seed 7001, all with first reward after warm-up; 18/18 runs with first reward during warm-up arrived, 2/9 others | `cpu12` warm-up line; `cpu12/runs.csv` |
| 8–12 rooms: runs with reward during warm-up that reached the start | 72/72 (27 + 27 + 18) | warm-up lines of `cpu8`, `cpu10`, `cpu12` |
| 16×16: path front reached the start | 0/27 runs; front moved at all in 8/27; max 0.195 hops per sync; K = 4000, n = 1 final path fronts 12, 10, 7 | `cpu16` |
| 16×16, K = 250 diagnostics (scaled grid) | goal-adjacent Q within 0.005 of start Q in 773/776 evaluations; final max Q at distance 1 median 0.283 | `diag16` |
| 16×16, K = 250 diagnostics (one-hot cells) | 776/776; final max Q at distance 1 median 0.300 | `diag16_onehot` |
| 16×16, warm-up 20,000, K ∈ {250, 1000} | 0/12 reached the start; front moved in 2/12; 2271/2640 evaluations within 0.005 | `cpu16_warm` |
| wall times 10×10 / 12×12 / 16×16 / 16×16 warm-up | 802 s / 1267 s / 2742 s / 794 s; diag16 215 s, diag16_onehot 513 s | `<tag>/config.txt` |
| CPU speed per process | 10×10 2.5 ms/update, 16×16 4.1 ms/update (median over runs) | `seconds / updates` in `cpu10/runs.csv`, `cpu16/runs.csv` |

Commands are in each `results/minigrid/<tag>/config.txt`.

## MiniGrid confirmation runs — `code/confirm_minigrid.py`, `results/minigrid/PREDICTIONS.md`

Predictions M1–M6 and X1–X4 were written to `results/minigrid/PREDICTIONS.md` before the runs. The runs use seeds 8000 up (10 per cell in `conf10`, `conf12`; 5 per cell in `long16` and the three SimpleCrossing rooms), the configuration above, on CPU. Commands: `code/gpu_runs.sh`. Outcomes: `results/minigrid/confirmation.md` (written by `python code/confirm_minigrid.py`). Per-cell medians: `results/tables.md`. Diagnostics: `results/minigrid/analysis.txt`.

| number | value | source |
|---|---|---|
| 10×10 (`conf10`), 90 runs | path front 1.104·law + 14,581, R² 0.927, 9/9 cells, 89/90 runs arrived; slope interval [0.997, 1.413], intercept [13,419, 16,160] | `confirmation.md` M1 |
| 12×12 (`conf12`), 90 runs | 1.360·law + 20,797, R² 0.992, 5/9 cells, 57/90 arrived; slope [1.075, 1.692], intercept [16,800, 32,465] | `confirmation.md` M1 |
| frozen fits out of sample (M2) | three-term 6.8% / 5.9% median error; plain 18.0% / 10.7% | `confirmation.md` M2 |
| three-term refits (M3, X2) | 10×10: 0.887·law + 3.68·K + 10,556, R² 0.987, a [0.764, 1.201], b [2.69, 4.62]. 12×12: 1.222·law + 2.75·K + 19,887, R² 0.993, a [0.179, 1.958], b [−14.40, 21.95]. S9N1: 1.059·law + 5.57·K + 10,906, R² 0.979, b [2.34, 8.87]. S9N2: 0.726·law + 7.71·K + 13,266, R² 0.970, b [4.62, 10.43] | `confirmation.md` |
| warm-up discovery (M4) | 10×10: 54/54 arrived, 35/36 of the others. 12×12: 25/27, 32/63 of the others | `confirmation.md` M4 |
| greedy success (M5) | R² 0.834 (10×10) and 0.972 (12×12) against the path front's 0.927 and 0.992; before the path front in 49/80 and 33/48 runs, 82/128 pooled | `confirmation.md` M5 |
| 12×12 runs that did not arrive | 33/90; front never moved in 17 | `analysis.txt`, `conf12` |
| largest cell, measured over law | 74,283 / 56,000 = 1.33 (10×10); 117,648 / 72,000 = 1.63 (12×12), K = 4000, n = 1 | `tables.md`, `conf10`, `conf12` |
| 16×16 (`long16`), cap 2·law + 300,000, 45 runs (M6) | 11/45 arrived; at most 2/5 in a cell; 0/9 cells fitted | `confirmation.md` M6 |
| 16×16 arrivals | seed 8000 in 5 cells, 8003 in 4, 8002 in 2; all 11 from the 18 runs with the first reward during warm-up (9 runs) or 273–289 updates after it (9 runs); 0 of the 27 runs with the first reward 712–8,068 updates after warm-up | `long16/runs.csv` (`t_disc`, `path_hit`) |
| 16×16 arrival times | 34,250–439,977 updates after the first reward; 3.0–11.6 × law at n ≤ 3, 8.5–89.5 × law at n = 10 | `long16/runs.csv` (`t_path − t_disc`) |
| 16×16 runs that did not arrive | 34; final path front 0 in 31, and 9, 12, 20 states in three; one arrived run (K = 4000, n = 3, seed 8003) reached the start at 360,250 and ended at 12 | `analysis.txt`, `long16/runs.csv` |
| 16×16 diagnostics | goal-adjacent Q within 0.005 of start Q in 42,786/53,700 evaluations; final max Q at distance 1 median 0.313; final goal transitions in replay median 1,209 (10×10: 1,072; 12×12: 1,018); greedy success in 13/45 runs, before the path front in 9/10 | `analysis.txt`, `long16` |
| S9N1 (`cross9n1`), 45 runs (X1, X3) | 1.422·law + 16,857, R² 0.888, slope [1.058, 1.846], intercept [14,519, 24,153]; 40/45 arrived; greedy fit R² 0.421, greedy arrived 31/45, before the path front 21/29 | `confirmation.md` |
| S9N2 (`cross9n2`), 45 runs (X1, X3) | 1.227·law + 21,493, R² 0.769, slope [1.030, 2.413], intercept [15,963, 24,720]; 39/45 arrived; greedy fit R² 0.841, greedy arrived 31/45, before the path front 24/29 | `confirmation.md` |
| S9N1, S9N2 late discovery | first reward after warm-up in 18/45 runs in each room; 13 of the 18 arrived in each | `confirmation.md` |
| S11N5 (`cross11n5`), 45 runs (X4) | 2/45 arrived (seed 8002, K = 250, n = 1 and 3; 28,750 and 29,500 updates after the first reward); first reward after warm-up in 36/45; front moved in 13/43 of the others, at most 16 of 21 states; goal-adjacent Q within 0.005 of start Q in 7,599/12,967 evaluations; final max Q at distance 1 median 0.049; goal transitions in replay median 27 (S9N1: 381; S9N2: 564) | `confirmation.md`, `analysis.txt` |
| outcome | held: M1, M2, M5, M6, X4. failed: M3 (ordering), M4, X1 (S9N2), X2, X3 (S9N2) | `confirmation.md` |
| wall time | conf10 2,586 s; conf12 5,270 s; long16 16,970 s (9 processes); cross9n1 4,124 s; cross9n2 4,053 s; cross11n5 6,766 s (4 processes) | `<tag>/config.txt` |
| speed, cpu against cuda | 352 against 217 updates/s per process, four processes, 2×256 MLP, batch 32 | `PREDICTIONS.md` |

## Bootstrap intervals — `code/uncertainty.py`

`python code/uncertainty.py` writes `results/uncertainty.txt`: 95% percentile intervals from 5,000 resamples of the runs within each cell, with the cell medians and the fit recomputed. The MiniGrid intervals are computed the same way by `code/confirm_minigrid.py`.

- Corridor, hard target: slope 38.33 [36.86, 40.29] at L = 40 and 76.48 [72.48, 79.71] at L = 80; hops per sync [0.993, 1.085] and [1.004, 1.104]; intercepts 1,400 [750, 2,833] and 2,717 [267, 9,033].
- Corridor, Polyak: 38.17 [34.73, 40.21] and 78.52 [76.47, 88.99]; intercepts 2,313 [1,138, 3,806] and 2,456 [894, 5,081].
- Coordinate features, GPU, random reset: 38.24 [35.62, 50.57].
- Neural GAE, strong critic: t_V coefficient 1.137 [1.104, 1.253], intercept 3.00 [2.39, 3.38]; λ ≥ 0.8 only 1.390 [1.328, 1.433]; value front 1.138 [1.092, 1.231]; T_eff at T = 16: 7.8 [5.4, 10.4]; at T = 64: 27.8 [21.4, unbounded].
- Neural GAE, CleanRL critic budget: 1.894 [1.579, 7.506]; λ ≥ 0.8 only 1.596 [1.258, 1.736]; runs at the 600-iteration cap: 1 of 8 at D = 64, λ = 0.5 and 2 of 8 at D = 128, λ = 0.5.

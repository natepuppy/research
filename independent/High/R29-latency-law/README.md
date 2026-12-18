# R29: Credit assignment is a count of iterations (formerly `latency-law`)

**Question.** How many training updates does a reward D steps from a decision need before that decision can use it, and what sets the number?

**Claim.** The number is set by the target mechanism. A hard target refreshed every K updates takes (⌈D/n⌉ − 1)·K updates. A Polyak target of rate τ takes (⌈D/n⌉ − 1)/τ + ⌈D/n⌉/α. GAE takes about D·((1 − γλ) + 1/T_eff) critic fits. n divides all three, and it has a ceiling set by the bias of uncorrected n-step returns.

**Status (18 Dec 2026).** The RLJ manuscript is `paper/paper_rlc.md`, built into `paper/latex/main.pdf`: 16 pages, of which one cover page, 9 pages of main text (limit 12), references, and 5 pages of supplementary material. Every number is listed with its source in `results/ledger.md`. `paper/main.md` is an older, longer draft and is not maintained.

## What the evidence says

- **Tables** (pilots in the subfolders): the three counts hold with leading coefficient 1, not fitted. Hard-target ratio median 1.002–1.004 on 60 cells; Polyak horizon within 0.98–1.10 of the closed form in 18 of 18 cells.
- **Network on a fixed dataset** (R22): 1.02–1.03 hops per sync under four encodings.
- **Online DQN on corridors** (`results/gpu/`, `results/dqn_cpu/`): slopes 38.3 [36.9, 40.3] and 76.5 [72.5, 79.7] against 39 and 79 at lengths 40 and 80; Polyak 78.5 [76.5, 89.0] against 79.
- **Neural actor–critic with GAE** (`results/gae_neural/`): value arrives in 1.14 [1.10, 1.25]·D(1 − λ) + 3.0 iterations with a critic that fits its targets; with CleanRL's critic budget the coefficient is poorly determined ([1.58, 7.5]).
- **MiniGrid, pre-registered** (`results/minigrid/`): ten predictions were written to `results/minigrid/PREDICTIONS.md` before the confirmation runs on new seeds. Five held and five failed (table below). The slope on the count is 1.10 [1.00, 1.41] at 10×10 and 1.36 [1.08, 1.69] at 12×12. The count is the smaller part of the wait at most settings: an intercept of 14,600–20,800 updates is not explained. The slope is claimed for empty rooms only. In the 16×16 room and in SimpleCrossing S11N5 the front reached the start in 11 and 2 of 45 runs.

Not run: MinAtar, Atari, MuJoCo, TD3, SAC, a large PPO benchmark. The paper says so, and its TD3/SAC paragraph is marked as implied, not tested.

### The registered MiniGrid predictions

| | prediction | outcome |
|---|---|---|
| M1 | slope in [0.90, 1.45], R² ≥ 0.85 at 10×10 and 12×12 | held (1.10, 0.927; 1.36, 0.992) |
| M2 | frozen three-term fit predicts new medians within 15% and better than the frozen plain fit | held (6.8% against 18.0%; 5.9% against 10.7%) |
| M3 | coefficient on K in [1.5, 5.0] and at least as large at 12×12 | failed: 3.68 then 2.75. No term in K is claimed |
| M4 | ≥ 95% of runs that found the goal during warm-up arrive; fewer than half of the others at 12×12 | failed: 54/54 and 25/27; 32/63 |
| M5 | greedy success fits the count less well than the path front and precedes it in 40–80% of runs | held (82/128) |
| M6 | at 16×16 with cap 2·count + 300,000, fewer than half of the runs arrive and no cell has a majority | held: 11/45, at most 2 of 5 in a cell |
| X1 | M1's slope test in SimpleCrossing S9N1 and S9N2 | failed in S9N2 (R² 0.769); passed in S9N1 (1.42, 0.888) |
| X2 | three-term form with a in [0.8, 1.2], b in [1.5, 5.0] in both | failed in both (b 5.57, 7.71) |
| X3 | greedy success fits less well than the path front in both | failed in S9N2 (0.84 against 0.77) |
| X4 | in S11N5 most runs find the goal after warm-up and fewer than half arrive | held (36/45; 2/45) |

`code/confirm_minigrid.py` applies the tests as written and writes `results/minigrid/confirmation.md`.

## Things to check before submitting

- **Hyperparameter selection.** The paper says each learner uses one configuration set by hand, and that the grids vary only K, n, τ, λ, T, D and the critic budget. Confirm that no configuration was tuned on the reported runs.
- **Registration timing.** Appendix C says the bootstrap intervals and the X tests were added to `confirm_minigrid.py` while the 12×12 runs were in progress, after the 10×10 tests had been read, and that no M threshold changed. `PREDICTIONS.md` records the same. Keep both if the text is edited.
- **Piché et al.** The reference cites arXiv v1 for the chain example and notes that the TMLR version does not contain it. Re-check against both versions.
- **Anonymity.** The PDF says "Anonymous authors". Appendix D names code folders and an RTX 3080, nothing else. Supply the code as an anonymised archive.
- **Room in the page budget.** Three pages are free under the 12-page limit. Table 8 (per-cell confirmation medians) or the Appendix C table could move into the main text.

## Where the numbers come from

| section of the paper | source | verdict |
|---|---|---|
| 3, hard targets | [R12-bootstrap-speed-limit](R12-bootstrap-speed-limit/README.md) | first form killed; additive form confirmed on a disjoint grid, R² 0.997 / 0.971 |
| 3, Polyak targets | [R21-soft-target-horizon](R21-soft-target-horizon/README.md) | supported, all four tests |
| 3, GAE with an exact critic | [R19-gae-speed-limit](R19-gae-speed-limit/README.md) | supported (R² 0.999); the registered rollout form was replaced by additive rates |
| 4, fixed dataset | [R22-generalisation-hops](R22-generalisation-hops/README.md) | 1.02–1.03 hops per sync for all four encodings; the predicted speed-up failed |
| 5.1–5.2, corridors | `code/gpu_3080.py`, `code/dqn_corridor_cpu.py` | about one hop per sync at L = 40 and 80, hard and Polyak |
| 5.3, neural GAE | `code/gae_neural.py`, `results/gae_neural/` | front follows (1 − λ); coefficient set by the critic budget; policy lags the value |
| 5.4, MiniGrid | `code/minigrid_dqn.py`, `code/minigrid_crossing_dqn.py`, `results/minigrid/` | five of ten registered predictions held |
| 6, ceiling on n | [R24-nstep-rule](R24-nstep-rule/README.md) | supported at the threshold (9 of 12) |
| 6, where the time goes | [R20-exploration-is-propagation](R20-exploration-is-propagation/README.md) | propagation share passed; the count-bonus prediction failed |
| intervals | `code/uncertainty.py`, `results/uncertainty.txt` | 95% percentile bootstrap, 5,000 resamples of runs within cells |

## Layout

| path | contents |
|---|---|
| `paper/paper_rlc.md` | the manuscript (source) |
| `paper/latex/main.tex`, `main.pdf` | RLJ-template build |
| `results/ledger.md` | every number, with its source file and command |
| `results/tables.md` | tables generated by `code/make_tables.py` |
| `results/uncertainty.txt` | bootstrap intervals for the corridor and GAE fits |
| `results/minigrid/PREDICTIONS.md`, `confirmation.md` | the registration and its outcomes |
| `results/minigrid/<tag>/` | `runs.csv`, `fronts.csv`, `summary.csv`, `config.txt` for each run tag |
| `code/gpu_3080.py` | online DQN corridor and a length-16 PPO grid, run on the 3080 (`results/gpu/`) |
| `code/dqn_corridor_cpu.py`, `code/analyse_dqn_cpu.py` | corridor at L = 40 and 80 (`results/dqn_cpu/`) |
| `code/gae_neural.py`, `code/analyse_gae_neural.py` | neural GAE actor–critic; predictions in `results/gae_neural/PREDICTIONS.md` |
| `code/minigrid_dqn.py`, `code/minigrid_crossing_dqn.py` | MiniGrid DQN in empty rooms and in SimpleCrossing layouts |
| `code/analyse_minigrid.py`, `code/confirm_minigrid.py` | per-tag analysis; the registered tests |
| `code/gpu_runs.sh` | the confirmation runs as they were run |
| `logs/` | run logs of the confirmation runs |

## Reproducing

Run from this folder. Python 3.10+, torch, numpy, matplotlib, gymnasium 1.4.0, minigrid 3.2.0. `minigrid_dqn.py` asserts at start-up that its state encoding matches `FullyObsWrapper`, so a version that changes observations fails at once.

Exploratory runs (seeds 7000–7002; wall times on 4 CPU processes):

```bash
python code/dqn_corridor_cpu.py --Ls 40,80 --seeds 8 --procs 4                      # 348 s
python code/analyse_dqn_cpu.py
python code/gae_neural.py --tag main --Ds 32,64,128 --lams 0.5,0.8,0.9,0.95,0.99,1.0 --Ts 0,16,64 \
    --seeds 8 --seed-base 5000 --max-iter 600 --critic-epochs 4 --critic-lr 0.00025 --procs 4   # 613 s
python code/gae_neural.py --tag strong --Ds 32,64,128 --lams 0.5,0.8,0.9,0.95,0.99,1.0 --Ts 0,16,64 \
    --seeds 8 --seed-base 5000 --max-iter 600 --critic-epochs 16 --critic-lr 0.001 --procs 4    # 1609 s
python code/analyse_gae_neural.py
python code/minigrid_dqn.py --tag cpu8 --size 8 --seeds 3 --procs 4                    # 475 s
python code/minigrid_dqn.py --tag cpu8_mgreward --size 8 --seeds 3 --reward minigrid --procs 4  # 386 s
python code/minigrid_dqn.py --tag cpu10 --size 10 --seeds 3 --procs 4                  # 802 s
python code/minigrid_dqn.py --tag cpu12 --size 12 --seeds 3 --procs 4                  # 1267 s
python code/minigrid_dqn.py --tag cpu16 --size 16 --seeds 3 --procs 4                  # 2742 s
python code/minigrid_dqn.py --tag cpu16_warm --size 16 --Ks 250,1000 --seeds 2 --warmup 20000 --procs 4   # 794 s
python code/minigrid_dqn.py --tag diag16 --size 16 --Ks 250 --ns 1,3 --seeds 2 --procs 4                 # 215 s
python code/minigrid_dqn.py --tag diag16_onehot --size 16 --Ks 250 --ns 1,3 --seeds 2 --obs onehot --procs 4   # 513 s
```

Confirmation runs (seeds 8000 up; i9-10850K, wall times as run):

```bash
python code/minigrid_dqn.py --tag conf10 --size 10 --seeds 10 --seed-base 8000 --device cpu --procs 9                  # 2,586 s
python code/minigrid_dqn.py --tag conf12 --size 12 --seeds 10 --seed-base 8000 --device cpu --procs 9                  # 5,270 s
python code/minigrid_dqn.py --tag long16 --size 16 --seeds 5 --seed-base 8000 --slack 300000 --device cpu --procs 9    # 16,970 s
python code/minigrid_crossing_dqn.py --tag cross9n1 --size 9 --walls 1 --layout 0 --seeds 5 --seed-base 8000 --device cpu --procs 4    # 4,124 s
python code/minigrid_crossing_dqn.py --tag cross9n2 --size 9 --walls 2 --layout 0 --seeds 5 --seed-base 8000 --device cpu --procs 4    # 4,053 s
python code/minigrid_crossing_dqn.py --tag cross11n5 --size 11 --walls 5 --layout 0 --seeds 5 --seed-base 8000 --device cpu --procs 4  # 6,766 s
```

Analysis, tests, intervals and tables (seconds each):

```bash
python code/analyse_minigrid.py cpu8 cpu8_mgreward cpu10 cpu12 cpu16 cpu16_warm diag16 diag16_onehot conf10 conf12 long16 cross9n1 cross9n2 cross11n5
python code/confirm_minigrid.py
python code/uncertainty.py
python code/make_tables.py
```

`analyse_minigrid.py` writes `results/minigrid/analysis.txt` for the tags it is given and nothing else, so pass every tag. `results/minigrid/cpu8_mgreward/` was produced under the tag `cpu8` before the `--reward` flag existed; its `config.txt` records this. `cpu8` and `cpu16` predate the per-evaluation Q diagnostics in `fronts.csv`.

**Why the MiniGrid runs are on CPU.** The machine has an RTX 3080. For a 2×256 MLP at batch 32, one run per process, the card gave 217 updates per second per process and a CPU core 352 (four processes each), so the confirmation runs used `--device cpu`. The corridor runs in `results/gpu/` were made on the 3080.

## Building the PDF

```powershell
cd independent
.\tools\build_rlj.ps1 -Paper High\R29-latency-law
```

`tools/md2rlj.py` turns `paper/paper_rlc.md` into `paper/latex/main.tex` in the RLJ template (cover page from the `## Cover page` block, sections after `## References` as supplementary material), and tectonic compiles it. Check after a build that the main text ends by numbered page 12 and that the cover fits on one page; the RLJ style file stops the build if the cover overflows.

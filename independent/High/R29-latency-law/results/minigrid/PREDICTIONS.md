# MiniGrid confirmation runs: predictions written before the runs

Written on 2026-12-17, after the 3-seed CPU runs `cpu8`, `cpu10`, `cpu12`, `cpu16` (seeds 7000–7002,
`results/minigrid/analysis.txt`) and before any of `conf10`, `conf12`, `long16` was started. The only
runs made on this machine before this file were two 4-run timing benchmarks in the 8×8 room
(`K = 250`, `n = 3`, seeds 7000–7003, cuda and cpu), a configuration that was already in `cpu8`.
`code/confirm_minigrid.py` applies the tests below as written and prints PASS or FAIL for each.

## Runs

Same code and settings as the CPU runs (`code/minigrid_dqn.py`, binary reward, scaled observation,
warm-up 1,000, `K ∈ {250, 1000, 4000}` × `n ∈ {1, 3, 10}`), on seeds the earlier runs did not use.

| tag | room | seeds | update cap | runs |
|---|---|---|---|---:|
| `conf10` | 10×10, D = 15 | 8000–8009 | 2·law + 40,000 | 90 |
| `conf12` | 12×12, D = 19 | 8000–8009 | 2·law + 40,000 | 90 |
| `long16` | 16×16, D = 27 | 8000–8004 | 2·law + 300,000 | 45 |

Changes from the plan in the README (`gpu10`, `gpu12`, `gpu16`), all made before the runs:

- **Seeds 8000 up, not 7000 up.** Seeds 7000–7002 produced the fits being tested, so a run that
  reused them would not be out of sample.
- **Device.** On this machine (RTX 3080, i9-10850K, PyTorch 2.6.0+cu124) the 2×256 network at batch
  32 runs 217 updates/s per process on cuda and 352 on cpu, four processes each. The runs therefore
  use `--device cpu`, and the tags do not say `gpu`.

## Quantities frozen from the 3-seed runs

Path front, median updates after the first reward, per cell:

| room | plain fit | three-term fit |
|---|---|---|
| 10×10 | 1.129·law + 15,177 | 0.957·law + 2.92·K + 11,986 |
| 12×12 | 1.244·law + 22,686 | 1.068·law + 3.81·K + 18,597 |

## Predictions

Cells are `(K, n)` pairs; a cell enters a fit when the path front reached the start in more than
half of its seeds, as in `analyse_minigrid.py`.

- **M1 (slope).** Refit on the new runs, the path front's slope on the law is in [0.90, 1.45] with
  R² ≥ 0.85, in both rooms.
- **M2 (frozen fits, out of sample).** With no refitting, the three-term fit above predicts the new
  cell medians with median absolute relative error ≤ 15% and identity R² ≥ 0.85 in both rooms, and
  its median error is smaller than the frozen plain fit's in both rooms. If the plain fit does as
  well or better in either room, the term in `K` is dropped from the paper.
- **M3 (extra syncs).** Refit on the new runs, the coefficient on `K` is in [1.5, 5.0] in both
  rooms, and it is at least as large at 12×12 as at 10×10.
- **M4 (discovery during warm-up).** Of the runs whose first reward came during warm-up, at least
  95% reach the start, in both rooms. In the 12×12 room, of the runs whose first reward came after
  warm-up, fewer than half reach the start.
- **M5 (greedy success).** The fit of greedy success on the law has a lower R² than the path
  front's fit, in both rooms. Greedy success precedes the path front in 40–80% of the runs in which
  both arrive, pooled over the two rooms.
- **M6 (16×16, longer budget).** The path front reaches the start in fewer than half of the 45
  runs, and in no cell does it reach the start in a majority of seeds. The 3-seed runs give the
  reason for expecting this: the front moved at most 0.2 hops per sync, and the values of
  goal-adjacent states were not separated from the start's.

## Addendum: rooms with walls (written before those runs)

Written on 2026-12-17 while `conf10` was running. Of the confirmation runs, the only results read
before this addendum were the first log lines of `conf10` (runs at `K = 4000`, `n = 1`).

Every MiniGrid room so far is empty. `code/minigrid_crossing_dqn.py` runs the same learner in
`MiniGrid-SimpleCrossingS9N1-v0`, `S9N2-v0` and `S11N5-v0`, which add 1, 2 and 5 wall segments with
one gap each. The layout is the one minigrid's generator gives for layout seed 0 in each
environment, the first it gives, and is fixed across episodes and runs. `D` is the breadth-first
action distance from the start to the goal with the walls: 14, 14 and 21. The path front is read on
one shortest path. Printing the layouts and distances (`--layouts`) trained nothing.

| tag | environment | D | reachable states | seeds | runs |
|---|---|---:|---:|---|---:|
| `cross9n1` | SimpleCrossingS9N1, layout 0 | 14 | 168 | 8000–8004 | 45 |
| `cross9n2` | SimpleCrossingS9N2, layout 0 | 14 | 144 | 8000–8004 | 45 |
| `cross11n5` | SimpleCrossingS11N5, layout 0 | 21 | 80 | 8000–8004 | 45 |

- **X1 (slope).** In `cross9n1` and `cross9n2` the path front's slope on the law is in [0.90, 1.45]
  with R² ≥ 0.85, the thresholds of M1.
- **X2 (three-term form).** In the same two rooms the refit `a·law + b·K + c` has `a` in [0.8, 1.2]
  and `b` in [1.5, 5.0].
- **X3 (greedy success).** In the same two rooms the fit of greedy success on the law has a lower
  R² than the path front's.
- **X4 (`cross11n5`).** The reachable part of this layout is a winding corridor of 20 cells. I
  expect the first reward to come after warm-up in most runs and the path front to reach the start
  in fewer than half of the 45 runs. If a majority of seeds arrives in at least five cells, X1's
  test is applied with the interval [0.90, 1.60].

If X1 fails in either 9×9 room, the paper says the slope holds in empty rooms only. If X4's
expectation fails, the paper reports the fit; if it holds, the paper reports the room as a case
where discovery, not propagation, decides the outcome. The intercepts are reported, not predicted.

## What each outcome does to the paper

- M1 or M2's first part fails in either room: the abstract and Section 7.4 stop saying the value
  front follows the law on MiniGrid, and report the fits as they came out.
- M2's comparison or M3 fails: the three-term fit is removed, and the extra cost is reported as an
  unexplained intercept.
- M4 fails: the sentence about runs that found the goal during warm-up is replaced by the counts.
- M5 fails: the statement that greedy success does not follow the law is restricted to the rooms
  where it holds.
- M6 fails (a majority arrives in at least one cell): the statement that the network never
  separated the states is replaced by the budget at which it did, and M1's test is applied to the
  16×16 room with the interval [0.90, 1.60].

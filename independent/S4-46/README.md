# S4-46: Anytime validity is nearly free; distribution-free validity is what costs seeds

**Question.** When comparing RL algorithms across seeds, do anytime-valid tests cut the seed budget without inflating false positives, and where does the remaining cost come from?

**Status.** Conference version `paper/paper_rlc.md` (main deliverable), full manuscript with proofs `paper/paper.md`. Verdict of the original kill test: `KILL TEST: SUPPORTED` (`results/verdict.txt`). Proposition 2 (the betting test's seed count) is now formal: clip-binding condition, rate, and a lower bound for every clipped wager, with proofs in `paper.md` Appendix D and a check against every power setting (`results/prop2_check.json`).

## Key results (from `results/paper_tables.md`)

- Anytime validity costs 1× inside the betting family (one-look and first-crossing betting have equal \(n_{80}\) on every row) and 1.6–2.0× inside the parametric family.
- The betting test's distribution-free price: on all 52 settings it resolves, the clip binds and the measured count is at or above Proposition 2's lower bound; the first-passage approximation is within 6 seeds on the 36 settings with \(|\delta|/\sigma \ge 1\) and 12% low in the median below that.
- Retrained Breakout pool (100 seeds per agent): on 100-pair genuine streams the betting test needs 67–74 seeds, the anytime t-test 10–13, the one-look t-test 6–7. Proposition 2 gives lower bound 58–61 and first-passage 69–76. On the original 30-pair pools the lower bound (61–68) exceeded the cap and the betting test never finished.
- Fresh exact nulls: peeking t-test 18–32% within 15–50 looks; every valid test at or below \(\alpha\) within Monte Carlo error.

## Layout

| folder | contents |
|---|---|
| `code/` | `s4_anytime.py` (beta and gridworld runs), `s4_extensions.py` (synthetic + BBF), `s4_real_data.py` (TD-MPC2 and fresh runs), `s4_fresh_runs.py` (trains the DQN runs in `data/fresh/`), `s4_prop2.py` (Proposition 2 against every power setting), `s4_paper_tables.py` (writes `results/paper_tables.md`, the generated tables the paper quotes), `make_figures.py`, `make_figures_real.py`, `run_local_3080.sh` (follow-up runs, below); `code/lib/` is the vendored shared library (`lib/anytime.py` is the `BettingCS` tool) |
| `data/` | `bbf/`, `tdmpc2/` (published per-seed scores), `fresh/`: `fresh_runs.csv` (480 runs: 60/40/40 seeds per agent on CartPole and Acrobot, 40/30/30 on MinAtar Breakout and Space Invaders) and `fresh_runs_breakout100.csv` (Breakout retrained from seed 0 on one machine, 100 seeds per agent) |
| `results/` | `extensions_summary.json`, `real_data_summary.json` (enlarged Breakout pool), `real_data_summary_pool_original.json` (original 30–40-seed Breakout pool, kept as a replicate), `prop2_check.{json,csv}`, `paper_tables.md`, `verdict.txt` |
| `paper/` | `paper_rlc.md`, `paper.md`, `paper_short.md` (earlier condensed draft, not updated), `figures/` (written by the two `make_figures*.py` scripts) |

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python code/s4_anytime.py            # --smoke / --full
.venv/bin/python code/s4_extensions.py
# Breakout pool, 100 seeds per agent (300 runs; about 130 s per run with 4 workers on a 4-vCPU VM, 2.7 h):
.venv/bin/python code/s4_fresh_runs.py --envs breakout --agents dqn,ddqn,dqn_lr3e-4 \
    --seed-start 0 --seed-stop 100 --out fresh_runs_breakout100.csv --workers 4
.venv/bin/python code/s4_real_data.py                                   # enlarged pool
.venv/bin/python code/s4_real_data.py --fresh-pool original --out real_data_summary_pool_original.json
.venv/bin/python code/s4_prop2.py
.venv/bin/python code/s4_paper_tables.py
.venv/bin/python code/make_figures.py && .venv/bin/python code/make_figures_real.py
```

`s4_real_data.py` with the default `--fresh-pool enlarged` takes each environment's runs from the largest extra pool file `data/fresh/fresh_runs_*.csv` that covers it, falling back to `fresh_runs.csv`. DQN runs are not bit-reproducible across machines or torch builds (seed 0 of DQN on Breakout scored 0.120 in `fresh_runs.csv` and 0.146 in the retrained pool), so an enlarged pool is always retrained from seed 0 on one machine rather than appended. `results/paper_tables.md` Section E compares the two Breakout pools.

## GPU runs to do on the 3080

These are small-MLP DQN runs, so they are CPU-bound; the 3080 machine is useful for its cores, and `--device cuda` is available if `bench` shows it is faster. CUDA was not tested here, because the cloud machine has no GPU. Nothing in the paper depends on these runs. Each adds rows to tables that already exist, and the paper's claims are stated for the runs already done.

```bash
bash code/run_local_3080.sh bench                 # ~3 min; prints seconds for 8 short runs on cpu and cuda
WORKERS=12 DEVICE=cpu bash code/run_local_3080.sh g1
WORKERS=12 DEVICE=cpu bash code/run_local_3080.sh g2
WORKERS=12 bash code/run_local_3080.sh analyse    # s4_real_data, s4_prop2, s4_paper_tables, make_figures_real
```

| Run | What it trains | Expected runtime | What it fills in `paper/paper_rlc.md` |
|---|---|---|---|
| `g1` | MinAtar Breakout, DQN / Double DQN / DQN lr \(3\times10^{-4}\), seeds 0–199, retrained on one machine → `data/fresh/fresh_runs_breakout200.csv` (600 runs) | 600 × ~130 s of one core-equivalent at 4-way parallelism here; ≈ 22 core-hours, ≈ 1.8 h at 12 workers | Section 8 fresh-seed table (Breakout rows become genuine 200-pair streams, so the full betting power curve, not just its 80% point, is checked without resampling); Section 5 fresh-null row (100-pair exact nulls); Section 7 Proposition 2 table (fresh group); Limitation (i) |
| `g2` | MinAtar Asterix, Freeway, Seaquest, same three agents, seeds 0–99 → `data/fresh/fresh_runs_minatar3_100.csv` (900 runs) | per-run time for these games not measured here; if like Breakout/Space Invaders (130–160 s), ≈ 35–40 core-hours, ≈ 3–3.5 h at 12 workers | Section 8 fresh-seed table (new rows wherever a gap is detectable), Section 5 fresh-null row, Figure 2 regime map, Section 7 Proposition 2 table; Limitation (ii) ("four small environments") |
| `analyse` | re-runs `s4_real_data.py` (568 s at 4 workers here), `s4_prop2.py` (seconds), `s4_paper_tables.py`, `make_figures_real.py` | ≈ 5–10 min at 12 workers | regenerates `results/real_data_summary.json`, `results/prop2_check.json`, `results/paper_tables.md` (Sections A–G; G lists every number the prose quotes), `fig5`–`fig7`. Paste the changed rows and numbers of `paper_tables.md` into the paper |

All three commands resume: re-running skips runs already in the output file.

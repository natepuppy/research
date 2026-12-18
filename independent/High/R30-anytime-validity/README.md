# R30: Anytime validity is nearly free; distribution-free validity is what costs seeds (formerly `S4-46`)

**Question.** When comparing RL algorithms across seeds, do anytime-valid tests cut the seed budget without inflating false positives, and where does the remaining cost come from?

**Status.** Submission draft for RLJ: `paper/paper_rlc.md`, built into the RLJ template at `paper/latex/main.pdf` (19 pages: one cover page, 11 pages of main text, references, supplementary appendices A–D). `paper/paper.md` and `paper/paper_short.md` are older manuscripts and do not have the numbers below. Verdict of the original kill test: `KILL TEST: SUPPORTED` (`results/verdict.txt`).

The seed-count result is **Proposition 1** in `paper_rlc.md`. File names keep its earlier number (`s4_prop2.py`, `prop2_check.json`).

## Key results (from `results/paper_tables.md` and `results/adastop_table.md`)

- Anytime validity cost 1× inside the betting family (one-look and first-crossing betting have equal \(n_{80}\) on every row) and 1.6–2.0× inside the parametric family.
- The betting test's distribution-free price: on all 54 settings it resolved, the clip binds and the measured count is at or above Proposition 1's lower bound. The first-passage approximation is within 6 seeds on the 36 settings with \(|\delta|/\sigma \ge 1\) and 11% low in the median below that. On 23 of the 39 unresolved settings the lower bound is above the cap.
- Fresh runs: 1,880 DQN runs on seven environments. On the 200-seed Breakout pool, genuine 200-pair streams: betting test 77–78 pairs, anytime t-test 14, one-look t-test 8; Proposition 1 gives lower bound 62–63 and first-passage 78–79. On Freeway (100 pairs) the lower bound is 98 and 109 and the betting test rejected on no pairing.
- Fresh exact nulls (14 of them, 15–100 disjoint pairs): peeking t-test 16–38%; every valid test at or below 0.065.
- AdaStop (own two-agent implementation): 1.2–2.0× the one-look t-test, within one interim of Pocock, level 0.039–0.059 on ten nulls with equal distributions, 11–32% rejections at five runs per interim on three constructed nulls with equal means and unequal distributions.
- Genuine disjoint-pairing streams agree with bootstrap streams only while the count is small against the pool (within 6 seeds when the genuine count is at most half the pool). Near the pool size a genuine stream is optimistic, because a pairing that uses the whole pool has the same mean whatever the pairing.

## Things to check before submitting

- The reference "Leite, Ospina, and Ferraz (2026)" (`seqbench`) has no initials; fill them in from the CRAN page.
- The paper says the agents' hyperparameters were set once by hand and not tuned, and that the tests' settings were not tuned on the data. Confirm both.
- Appendix B reports that the `adastop` 0.1.3 package rejected a Gaussian null at 0.102 where our implementation rejected at 0.040 (`logs/adastop_package_null.log`), and says we have not established whether that is the package or our call of it. Either settle it or keep the sentence as written.
- The proofs of Proposition 1 are in the supplementary material (after the references), with a proof sketch in the main text. Moving them before the references would count against the 12-page limit; there is about one page of room.

## Layout

| folder | contents |
|---|---|
| `code/` | `s4_anytime.py` (beta and gridworld runs), `s4_extensions.py` (synthetic and BBF), `s4_real_data.py` (TD-MPC2 and fresh runs), `s4_fresh_runs.py` (run-by-run DQN trainer), `s4_fresh_runs_gpu.py` (batched trainer: 300 agents at once on one GPU), `s4_prop2.py` (Proposition 1 against every power setting), `s4_adastop.py` (AdaStop next to the other tests), `s4_paper_tables.py` (writes `results/paper_tables.md`, the generated tables the paper quotes), `make_figures.py`, `make_figures_real.py`, `run_local_3080.sh`; `code/lib/` is the vendored shared library (`lib/anytime.py` is the `BettingCS` tool) |
| `data/` | `bbf/`, `tdmpc2/` (published per-seed scores), `fresh/`: `fresh_runs.csv` (480 runs: 60/40/40 seeds per agent on CartPole and Acrobot, 40/30/30 on MinAtar Breakout and Space Invaders), `fresh_runs_breakout100.csv` (300 runs, run-by-run trainer on CPU), `fresh_runs_breakout200.csv` (600 runs, batched trainer), `fresh_runs_minatar3_100.csv` (900 runs on Asterix, Freeway, Seaquest, batched trainer) |
| `results/` | `extensions_summary.json`, `real_data_summary.json`, `prop2_check.{json,csv}`, `paper_tables.md`, `adastop_summary.json`, `adastop_table.md`, `verdict.txt`. Earlier pools, kept as replicates: `real_data_summary_pool_original.json` (30–40-seed Breakout pool), `real_data_summary_pool_cpu100.json`, `prop2_check_cpu100.json`, `paper_tables_cpu100.md` (100-seed CPU Breakout pool, before the batched pools existed), `adastop_table_quick.md` |
| `logs/` | training logs (`g1_breakout.log`, `g2_*.log`), `gpu_trainer_check.log` (batched against run-by-run trainer), analysis logs (`*_gpu200.log`, `adastop_full.log`), package comparison (`adastop_check_package.log`, `adastop_package_null.log`) |
| `paper/` | `paper_rlc.md`, `latex/` (generated `main.tex`, `main.pdf`), `figures/`, `paper.md` and `paper_short.md` (older, not updated) |

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python code/s4_anytime.py            # --smoke / --full
.venv/bin/python code/s4_extensions.py
# fresh pools on one GPU (RTX 3080: 14 s per run for 300 Breakout runs alone, 20-24 s per run with four games sharing the card)
.venv/bin/python code/s4_fresh_runs_gpu.py --check        # batched against run-by-run on 1,500-step runs
.venv/bin/python code/s4_fresh_runs_gpu.py --envs breakout --seed-start 0 --seed-stop 200 --out fresh_runs_breakout200.csv
.venv/bin/python code/s4_fresh_runs_gpu.py --envs asterix,freeway,seaquest --seed-start 0 --seed-stop 100 --out fresh_runs_minatar3_100.csv
# analysis (CPU; here 31 min, seconds, seconds, and 20 min for s4_adastop.py at 6 workers)
.venv/bin/python code/s4_real_data.py
.venv/bin/python code/s4_prop2.py
.venv/bin/python code/s4_paper_tables.py
.venv/bin/python code/s4_adastop.py            # --quick for a short run, --check-package to compare with adastop 0.1.3
.venv/bin/python code/make_figures.py && .venv/bin/python code/make_figures_real.py
```

`s4_real_data.py` with the default `--fresh-pool enlarged` takes each environment's runs from the largest extra pool file `data/fresh/fresh_runs_*.csv` that covers it, falling back to `fresh_runs.csv`.

**Trainers and reproducibility.** `logs/gpu_trainer_check.log`: on 1,500-step runs the batched trainer and the run-by-run trainer gave identical evaluation and training returns in 24 of 24 agents. Over 100,000 steps they do not: floating-point differences change individual runs (Breakout seeds 0–99: mean absolute score change 0.008–0.033) while the score distributions agree (KS \(p\) 0.15–0.91). The same holds for one trainer on two machines. A pool is therefore always trained from seed 0 by one trainer on one machine, never appended. `results/paper_tables.md` Section E compares the Breakout pools.

**Where the GPU helped.** The run-by-run trainer is CPU-bound (small MLPs; 135–142 s per run at four workers on the machine that trained the 100-seed CPU pool, so roughly 57 worker-hours for 1,500 runs). The batched trainer keeps one MinAtar environment per agent on the CPU and stacks the 300 networks of a game into one set of tensors on the card, so every gradient step is one batched matrix product. The 1,500 runs took 2 h 47 min of wall time on the RTX 3080 with up to four games sharing it (per batch of 300 runs: Breakout 97 min and then 70 min, Asterix 99 min, Freeway and Seaquest 119 min each).

## Build the paper

```powershell
# from independent\ ; needs pandoc, the RLJ template and tectonic (see the header of tools\build_rlj.ps1)
powershell -File tools\build_rlj.ps1 -Paper High\R30-anytime-validity
```

Edit `paper/paper_rlc.md`, not `paper/latex/main.tex`. The script prints the page on which the references start; RLJ allows 12 pages of main text and the cover page must fit on one page.

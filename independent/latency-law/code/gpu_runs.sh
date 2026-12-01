#!/usr/bin/env bash
# Runs left for the RTX 3080. Run from independent/latency-law/.
# Requires: PyTorch >= 1.8 with CUDA, numpy, matplotlib, gymnasium, minigrid (tested with minigrid 3.2.0 /
# gymnasium 1.4.0 on CPU; on Python 3.8 with PyTorch 1.8 use minigrid 2.3.1 and gymnasium 0.29.1).
# minigrid_dqn.py asserts that its state encoding matches FullyObsWrapper, so a version mismatch fails loudly.
set -euo pipefail

# 1. MiniGrid-Empty-16x16, binary reward, K in {250, 1000, 4000} x n in {1, 3, 10}, 5 seeds (45 runs),
#    update cap 2*law + 300,000 (the CPU run used 2*law + 40,000 and no run reached the start).
#    Fills the 16x16 row of Table 7 and the 16x16 paragraph of Section 7.4.
python code/minigrid_dqn.py --tag gpu16 --size 16 --seeds 5 --slack 300000 --device cuda --procs 4

# 2. 10x10 and 12x12 at 10 seeds (seeds 7000-7009), same settings as the CPU runs.
#    Fills the 10x10 and 12x12 rows of Table 7 with more seeds.
python code/minigrid_dqn.py --tag gpu10 --size 10 --seeds 10 --device cuda --procs 4
python code/minigrid_dqn.py --tag gpu12 --size 12 --seeds 10 --device cuda --procs 4

# Analysis and tables (CPU, seconds). make_tables.py picks up the gpu tags when their results exist.
python code/analyse_minigrid.py cpu8 cpu10 cpu12 cpu16 gpu10 gpu12 gpu16
python code/make_tables.py

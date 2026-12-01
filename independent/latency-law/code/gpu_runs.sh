#!/usr/bin/env bash
# Runs left for the RTX 3080. Run from independent/latency-law/.
# Requires: PyTorch >= 1.8 with CUDA, numpy, matplotlib, gymnasium, minigrid (tested with minigrid 3.2.0 /
# gymnasium 1.4.0 on CPU; on Python 3.8 with PyTorch 1.8 use minigrid 2.3.1 and gymnasium 0.29.1).
# minigrid_dqn.py asserts that its state encoding matches FullyObsWrapper, so a version mismatch fails loudly.
set -euo pipefail

# 1. MiniGrid-Empty-16x16, binary reward, K in {250, 1000, 4000} x n in {1, 3, 10}, 10 seeds (90 runs).
#    Fills the 16x16 row of Section 7.4 (Table 6) and the MiniGrid sentence of the abstract.
python code/minigrid_dqn.py --tag gpu16 --size 16 --seeds 10 --device cuda --procs 4

# 2. Same grid with MiniGrid's own reward, 5 seeds (45 runs). Fills the reward-variant sentence of 7.4.
python code/minigrid_dqn.py --tag gpu16_mgreward --size 16 --seeds 5 --reward minigrid --device cuda --procs 4

# Analysis and tables (CPU, seconds).
python code/analyse_minigrid.py cpu8 cpu16 gpu16 gpu16_mgreward
python code/make_tables.py

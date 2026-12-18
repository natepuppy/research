#!/usr/bin/env bash
# Confirmation runs of results/minigrid/PREDICTIONS.md, as run on 17-18 Dec 2026 on the RTX 3080 machine
# (i9-10850K, Windows 10, Python 3.12, PyTorch 2.6.0+cu124, gymnasium 1.4.0, minigrid 3.2.0).
# Run from independent/High/R29-latency-law/. The commands are plain python and were run from PowerShell.
#
# Device: cpu. For these 2x256 MLPs with batch 32 a single run is faster on a CPU core than on the GPU
# (352 against 217 updates per second per process, four processes each), so the GPU was left to the
# batched jobs of the other two papers. The file keeps its old name.
# minigrid_dqn.py asserts that its state encoding matches FullyObsWrapper, so a version mismatch fails loudly.
set -euo pipefail

# 1. Empty rooms, tests M1-M6. Seeds 8000+ (the 3-seed runs behind the frozen fits used 7000-7002).
python code/minigrid_dqn.py --tag conf10 --size 10 --seeds 10 --seed-base 8000 --device cpu --procs 9
python code/minigrid_dqn.py --tag conf12 --size 12 --seeds 10 --seed-base 8000 --device cpu --procs 9
python code/minigrid_dqn.py --tag long16 --size 16 --seeds 5 --seed-base 8000 --slack 300000 --device cpu --procs 9

# 2. Rooms with walls, tests X1-X4 (addendum of PREDICTIONS.md).
python code/minigrid_crossing_dqn.py --tag cross9n1 --size 9 --walls 1 --layout 0 --seeds 5 --seed-base 8000 --device cpu --procs 4
python code/minigrid_crossing_dqn.py --tag cross9n2 --size 9 --walls 2 --layout 0 --seeds 5 --seed-base 8000 --device cpu --procs 4
python code/minigrid_crossing_dqn.py --tag cross11n5 --size 11 --walls 5 --layout 0 --seeds 5 --seed-base 8000 --device cpu --procs 4

# 3. Analysis, tests and tables (seconds).
python code/analyse_minigrid.py cpu8 cpu8_mgreward cpu10 cpu12 cpu16 cpu16_warm diag16 diag16_onehot conf10 conf12 long16 cross9n1 cross9n2 cross11n5
python code/confirm_minigrid.py
python code/make_tables.py

#!/usr/bin/env bash
# Follow-up runs for the local RTX 3080 machine (README, "GPU runs to do on the 3080").
# The DQN agents are tiny MLPs, so these runs are CPU-bound; the 3080 machine is used for its cores.
# `bench` times both devices first; pick the faster with DEVICE=cpu|cuda.
#
#   bash code/run_local_3080.sh bench      # ~3 min: 8 short Breakout runs on cpu and on cuda
#   bash code/run_local_3080.sh g1         # Breakout, 200 seeds per agent (600 runs)
#   bash code/run_local_3080.sh g2         # MinAtar Asterix, Freeway, Seaquest, 100 seeds per agent (900 runs)
#   bash code/run_local_3080.sh analyse    # re-run every analysis that reads the fresh pools, tables, figures
#
# Environment: PY (default .venv/bin/python), WORKERS (default: number of cores), DEVICE (default cpu).
# All runs resume: re-running a command skips (env, agent, seed) rows already in its output file.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-$(nproc)}
DEVICE=${DEVICE:-cpu}

case "${1:-}" in
  bench)
    for dev in cpu cuda; do
      start=$(date +%s)
      "$PY" code/s4_fresh_runs.py --envs breakout --agents dqn --seed-start 1000 --seed-stop 1008 \
        --out "bench_${dev}.csv" --workers 8 --device "$dev" --quick
      echo "device $dev: $(( $(date +%s) - start )) s for 8 runs at 10k steps"
    done
    rm -f data/fresh/bench_cpu.csv data/fresh/bench_cuda.csv
    ;;
  g1)
    # Retrained from seed 0 on one machine: runs are not bit-reproducible across machines and torch builds.
    "$PY" code/s4_fresh_runs.py --envs breakout --agents dqn,ddqn,dqn_lr3e-4 \
      --seed-start 0 --seed-stop 200 --out fresh_runs_breakout200.csv --workers "$WORKERS" --device "$DEVICE"
    ;;
  g2)
    "$PY" code/s4_fresh_runs.py --envs asterix,freeway,seaquest --agents dqn,ddqn,dqn_lr3e-4 \
      --seed-start 0 --seed-stop 100 --out fresh_runs_minatar3_100.csv --workers "$WORKERS" --device "$DEVICE"
    ;;
  analyse)
    "$PY" code/s4_real_data.py --workers "$WORKERS"
    "$PY" code/s4_prop2.py
    "$PY" code/s4_paper_tables.py > /dev/null
    "$PY" code/make_figures_real.py
    ;;
  *)
    sed -n '2,13p' "$0"
    exit 1
    ;;
esac

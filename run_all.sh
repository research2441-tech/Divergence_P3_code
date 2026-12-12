#!/usr/bin/env bash
# Runs every experiment, the statistics and the figures of Paper 3. Outputs are written into this folder.
set -euo pipefail
cd "$(dirname "$0")"

python exp_bench.py                        # manuscript E1 (coupling bench) and E2 (flow conditions)
python run_pool.py 0 2 240 & python run_pool.py 1 2 240; wait   # 480 simulated riders (E3-E8)
python exp_real3.py                        # manuscript E9, needs MFC_DIR (see README)
python exp_timing3.py                      # computational cost
python exp_delay3.py                       # manuscript E10 (assumed delay)
python analysis3.py                        # collects every number into numbers3.json
python figs3.py                            # Figures 1-10 (grayscale PNG)

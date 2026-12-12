# When activation and force asymmetries diverge: multimodal bilateral EMG, pedal force and NIRS framework

Code for the manuscript *When Activation and Force Asymmetries Diverge: An Identifiable Multimodal Framework
Coupling Bilateral EMG, Three-Dimensional Pedal Forces and Muscle Oxygenation in Trained and Untrained Cyclists*.

All files sit in this one folder, and every script reads and writes its results (CSV, JSON, NPZ, PNG) in the
same folder. The results used in the manuscript are included, so `analysis3.py` and `figs3.py` can be run
directly without repeating the simulations.

## Files

| File | Purpose |
|---|---|
| `nmsim.py` | Two-leg neuromechanical simulator: nine muscles per leg with split electrode pairs, 3-D pedal forces, knee frontal-plane excursion, vastus lateralis SmO2, drive and technique asymmetry, fast asymmetry fluctuations with neural or mechanical origin, dominance test battery. |
| `est.py` | The estimators: activation and force asymmetry indices, index of effectiveness, reliability-corrected coupling index, Gaussian transfer entropy from autocovariances with time-reversal differencing and jackknife, divergence detector, Rogan-Gladen correction, ramp, hinge, CUSUM and threshold onset estimators, dominance composite. |
| `participant.py` | Analysis of one simulated rider (incremental and constant-power tests). |
| `run_pool.py` | Simulates and analyses the 480-rider pool (`python run_pool.py <part> <n_parts> <n_per_group>`); writes `pool_part*.csv`, `windows_part*.csv`, `profiles_part*.npz`. |
| `exp_bench.py` | E1 coupling against EMG noise, E2 flow direction against record length, signal quality and stream misalignment. |
| `exp_real3.py` | E9 checks on the public pedalling recordings (noise level, false-direction rate, extensor balance). |
| `exp_delay3.py` | E10 sensitivity of the coupling index to the assumed electromechanical delay. |
| `exp_timing3.py` | Computational cost. |
| `analysis3.py` | Calibration/evaluation split, divergence prevalence, onset lead, dominance, modality AUC, cohort resampling (20 + 20, 500 draws); writes `numbers3.json`. |
| `figs3.py`, `fig_schematic3.py` | Figures 1-10 (grayscale). |
| `run_all.sh` | Runs everything in order. |

Some file names keep the numbering used during development: `e8_real*` files hold the manuscript's E9 and
`e9_timing.json` the computational cost.

## Data

E9 needs the CSV files of the public data set https://huggingface.co/datasets/YominE/Muscle_Fatigue_Cycling.
Download them into a folder and set `MFC_DIR`:

```bash
export MFC_DIR=/path/to/Muscle_Fatigue_Cycling
```

All other experiments are simulation-only and fully determined by the seeds in the scripts (trained riders
10000-10239, untrained 20000-20239; riders with odd seeds form the evaluation half).

## Running

```bash
pip install -r requirements.txt
bash run_all.sh          # full run
python analysis3.py      # numbers only, from the included results
python figs3.py          # figures only
```

# TASR

Threshold-aware sweep–rollout planning for multi-UAV crowdsensing under an AoI threshold. TASR needs no training and no communication among the UAVs. It runs on the released DRL-UCS environment with its Beijing and San Francisco datasets.

## Install

```sh
git clone https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold.git   # environment and datasets (commit ca57bb8)
git clone https://github.com/wujia-xyz/TASR.git
cd TASR
conda create -n tasr python=3.8 -y && conda activate tasr
pip install torch==1.11.0+cpu -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
export DRLUCS_ROOT=$PWD/../DRL-UCS-AoI-Threshold/DRL_UCS_AoI
```

The environment code is used as released; nothing in it is changed.

## Usage

```sh
sh scripts/run_tasr.sh 8     # both cities, AoI thresholds 40-120 slots, seeds 0-4, 8 processes
```

The script appends one JSON line per episode to `logs/tasr.jsonl` and prints the mean and standard deviation of the five metrics (T-AoI, episodic AoI, violation ratio, collection ratio, energy consumption ratio). An episode takes about one minute on one CPU core.

Other settings:

```sh
NUM_UAV=2 DATASETS=beijing AOITHS=100 sh scripts/run_tasr.sh    # fleet size (rollout alone for U != 3)
DELTA=1.4 DATASETS=beijing AOITHS=100 sh scripts/run_tasr.sh    # data amount
```

A single episode, or the rollout alone without the sweep (`--scr '{"sweep": "off"}' --par '{}'`), is run with `tasr/run_reh.py`. Its options are listed at the top of that file.

## Code

| File | Content |
|---|---|
| `replica.py` | replica of the collection dynamics of the released environment |
| `planners.py` | truncated rollout (P-roll), path follower, cycle tour |
| `planners_dec.py` | territory partition, local belief, rollout per UAV (the rollout alone, "variant 1") |
| `scr_core.py`, `planners_scr.py`, `taro_core.py` | sweep tour and sweep-consistent rollout |
| `par_core.py`, `planners_par.py` | lap-aware gate |
| `planners_reh.py`, `run_reh.py` | planner class and episode runner |
| `reh_core.py`, `audit_dec.py` | optional extensions and an input audit, not used by TASR |

## License

GPL-3.0, the license of the DRL-UCS environment that this code builds on.

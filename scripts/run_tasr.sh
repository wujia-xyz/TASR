#!/bin/sh
# TASR with the settings of the paper: rates = each PoI's mean arrival rate; default 3 UAVs, data amount 1.
# Default grid: both cities x AoI thresholds 40-120 slots x seeds 0-4 (50 episodes, CPU only).
# Usage: DRLUCS_ROOT=/path/to/DRL-UCS-AoI-Threshold/DRL_UCS_AoI sh scripts/run_tasr.sh [nproc]
# Optional: DATASETS, AOITHS, SEEDS, NUM_UAV, DELTA, LOG (results, JSON lines), PYTHON.
set -e
cd "$(dirname "$0")/.."
: "${DRLUCS_ROOT:?set DRLUCS_ROOT to the folder DRL_UCS_AoI of the DRL-UCS repository}"
export DRLUCS_ROOT
PY=${PYTHON:-python}
NP=${1:-4}
DATASETS=${DATASETS:-"beijing sanfrancisco"}
AOITHS=${AOITHS:-"40 60 80 100 120"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
NUM_UAV=${NUM_UAV:-3}
DELTA=${DELTA:-1.0}
LOG=${LOG:-logs/tasr.jsonl}
mkdir -p "$(dirname "$LOG")"
# planner constants (identical for every city, threshold, fleet size and data amount)
PLAN="ncand=8 every=10 R_hop=4.0 fol=v3 n_s=4 H=10"
# sweep: per-packet time scales with the data amount (0.18 s per packet at 1 Mbit)
TPKT=$($PY -c "print(round(0.18 * $DELTA, 6))")
SCR="{\"sweep\": \"always\", \"switch_margin\": 1.0, \"ahead\": 1, \"fresh\": 0.3, \"skip_empty\": true, \"max_tries\": 2, \"near_m\": 500, \"r_cluster_m\": 300, \"t_pkt_s\": $TPKT}"
# lap-aware gate (rule A): sweep a territory iff 0.9 L <= threshold <= 1.55 L
PAR='{"gate": "static", "gate_lo": 0.9, "gate_hi": 1.55, "lap_model": "l1", "lap_scale": 1.2, "steady": "sweep"}'
# the band of the gate was set with three UAVs; other fleet sizes run the rollout alone
if [ "$NUM_UAV" != "3" ]; then SCR='{"sweep": "off"}'; PAR='{}'; fi
EXTRA=""
[ "$DELTA" = "1.0" ] || EXTRA="delta=$DELTA"
JOBS=$(mktemp)
for d in $DATASETS; do for a in $AOITHS; do for s in $SEEDS; do
  echo "$PY tasr/run_reh.py $d rowmean $s $LOG $PLAN aoith=$a $EXTRA tag=tasr --num-uav $NUM_UAV --scr '$SCR' --par '$PAR' --reh '{}'" >> "$JOBS"
done; done; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "running $(wc -l < "$JOBS") episodes with $NP processes -> $LOG"
xargs -d '\n' -P "$NP" -I{} sh -c '{} > /dev/null' < "$JOBS"
rm -f "$JOBS"
$PY scripts/summarize.py "$LOG"

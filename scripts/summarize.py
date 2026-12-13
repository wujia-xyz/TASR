"""Mean and standard deviation of the five metrics per city, threshold, fleet size and data amount.
Usage: python scripts/summarize.py logs/tasr.jsonl"""
import json
import sys
from collections import defaultdict

import numpy as np

METRICS = ["T-AoI", "episodic_aoi", "violation_ratio", "collection_ratio", "consumption_ratio"]
groups = defaultdict(list)
with open(sys.argv[1]) as f:
    for line in f:
        r = json.loads(line)
        if "T-AoI" not in r:
            continue
        env = r.get("env", {})
        key = (r["dataset"], env.get("num_uav", 3), env.get("user_data_amount", 1.0), env.get("emergency_threshold", 100))
        groups[key].append(r)
print(f"{'dataset':13s} {'U':>2s} {'delta':>5s} {'aoith':>5s} {'n':>2s}  " + "  ".join(f"{m:>17s}" for m in METRICS))
for key in sorted(groups):
    rows = groups[key]
    cells = []
    for m in METRICS:
        v = np.array([r[m] for r in rows], dtype=float)
        cells.append(f"{v.mean():9.4f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:6.4f}")
    print(f"{key[0]:13s} {key[1]:2d} {key[2]:5.1f} {key[3]:5d} {len(rows):2d}  " + "  ".join(cells))

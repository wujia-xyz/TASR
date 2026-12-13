"""Load the released DRL-UCS environment (BIT-MCS/DRL-UCS-AoI-Threshold, commit ca57bb8) without changing its code.

Set DRLUCS_ROOT to the folder DRL_UCS_AoI of that repository.  Only change: dataset_config['data_file'] is made
absolute (the repository uses a path relative to the working directory).
"""
import os
import sys

REPO = os.environ.get("DRLUCS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir,
                                                  "DRL-UCS-AoI-Threshold", "DRL_UCS_AoI"))
UTIL = os.path.join(REPO, "adept", "env", "env_ucs", "util")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import adept.env.env_ucs.util.Beijing.env_config as _bj  # noqa: E402
import adept.env.env_ucs.util.Sanfrancisco.env_config as _sf  # noqa: E402

_bj.dataset_config["data_file"] = os.path.join(UTIL, "Beijing")
_sf.dataset_config["data_file"] = os.path.join(UTIL, "Sanfrancisco")

from adept.env.env_ucs.env_ucs import EnvUCS  # noqa: E402

# released random_test.py settings (test_mode False only stops the pickle dump; dynamics unchanged)
RANDOM_TEST_ARGS = {
    "test_mode": False,
    "save_path": ".",
    "controller_mode": True,
    "seed": 1,
    "action_mode": 3,
    "weighted_mode": True,
    "mip_mode": False,
    "noisy_power": -90,
    "tx_power": 20,
    "render_mode": True,
    "user_data_amount": 1,
    "num_uav": 3,
    "emergency_threshold": 100,
    "collect_range": 500,
}

METRICS = {
    "collection_ratio": "a_poi_collect_ratio",
    "violation_ratio": "b_emergency_violation_ratio",
    "episodic_aoi": "e_weighted_aoi",
    "T-AoI": "f_weighted_bar_aoi",
    "consumption_ratio": "h_energy_consuming_ratio",
}


def make_env(dataset="beijing", **over):
    args = dict(RANDOM_TEST_ARGS)
    args["dataset"] = dataset
    args.update(over)
    return EnvUCS(args)


def read_metrics(info):
    return {k: float(info[v]) for k, v in METRICS.items()}

"""Information audit of the territory planner (planners_dec): one episode with the planner limited to its inputs.

The planner gets an environment proxy, passed to act / after_step and installed as spec.env before the planner is
built, that forwards only step_count, uav_energy (a copy), get_obs_agent (global_view forced False; every other UAV's
position slot set to NaN), config('init_position') and the static data-rate helper _get_data_rate; any other read
raises, and so does any write.  The observation is reduced to {'available_actions'}.  The metrics, the number of
decisions and the planner info must equal those of the normal run bit for bit.  Also logs how many PoIs each UAV has
in view per observed step (500 m agent field).  run_reh.py --audit uses EnvProxy from here.

Usage: python audit_dec.py <dataset> <rowmean|online> <seed> <aoith> <scored_jsonl> <tag> <out_jsonl> [key=value ...]
"""
import datetime
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import c1_common  # noqa: E402
import planners_dec as PD  # noqa: E402
import replica as R  # noqa: E402

FLOATS = {"R_hop", "prior_m", "r_terr"}
INTS = {"H", "ncand", "every", "n_s"}
PROP = 7


class EnvProxy:
    ALLOWED = ("step_count", "uav_energy", "get_obs_agent", "config", "_get_data_rate")

    def __init__(self, env):
        d = self.__dict__
        d["_env"], d["_U"], d["_N"] = env, env.NUM_UAV, env.POI_NUM
        d["n_view"], d["attrs"], d["cfg_keys"], d["gv_requested"] = [], set(), set(), False

    def __getattr__(self, name):  # reached only for names not in the instance dict or the class
        if name not in EnvProxy.ALLOWED:
            raise AttributeError("audit: planner read env.%s" % name)
        self.attrs.add(name)
        if name == "get_obs_agent":
            return self._audit_obs
        if name == "config":
            return self._audit_config
        if name == "uav_energy":
            return np.array(self._env.uav_energy, dtype=np.float64, copy=True)
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        raise AttributeError("audit: planner wrote env.%s" % name)

    def _audit_config(self, key):
        if key != "init_position":
            raise AttributeError("audit: planner read env.config(%r)" % (key,))
        self.cfg_keys.add(key)
        return self._env.config(key)

    def _audit_obs(self, u, global_view=False):
        if global_view:
            self.__dict__["gv_requested"] = True
        o = np.array(self._env.get_obs_agent(u, global_view=False), dtype=np.float64, copy=True)
        U, N = self._U, self._N
        assert o.shape[0] == 2 * U + PROP * N + 1, o.shape
        for v in range(U):
            if v != u:  # teammates' position slots: the planner must never need them
                o[2 * v] = np.nan
                o[2 * v + 1] = np.nan
        blk = o[2 * U: 2 * U + PROP * N].reshape(N, PROP)
        self.n_view.append(int(np.count_nonzero((blk[:, 0] != 0) | (blk[:, 1] != 0))))
        return o


def main():
    ds, rates, seed, aoith = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    scored, tag, out = sys.argv[5], sys.argv[6], sys.argv[7]
    kw = {}
    for a in sys.argv[8:]:
        k, v = a.split("=", 1)
        kw[k] = float(v) if k in FLOATS else int(v) if k in INTS else v
    env = c1_common.make_env(ds, action_mode=0, max_episode_step=240, emergency_threshold=aoith)
    obs = env.reset()
    spec = R.Spec(env)  # static data only (replica.Spec)
    # declared static input, computed by the runner exactly as run_reh.py does
    rowmean = env._poi_arrival.mean(1).astype(np.float64) if rates == "rowmean" else None
    proxy = EnvProxy(env)
    spec.env = proxy  # before the planner is built: every later spec.env read goes through the proxy
    planner = PD.TerritoryPRoll(spec, rates=rates, rowmean=rowmean, test=False, seed=seed, **kw)
    t0 = time.time()
    info = None
    while True:
        acts = planner.act(proxy, {"available_actions": obs["available_actions"]})
        obs, rew, done, info = env.step({"Discrete": acts})
        if done:
            break
        planner.after_step(proxy)
    planner.finish()
    m = c1_common.read_metrics(info)
    rows = [json.loads(line) for line in open(scored) if line.strip()]
    ref = [r for r in rows if r["tag"] == tag and r["seed"] == seed
           and r["env"].get("emergency_threshold", 100) == aoith]
    assert len(ref) == 1, len(ref)
    ref = ref[0]
    same_metrics = {k: bool(m[k] == ref[k]) for k in m}
    nv = np.array(proxy.n_view)
    rec = {"utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": "audit_dec",
           "check": "env proxy + NaN teammate slots + obs={available_actions}", "dataset": ds, "rates": rates,
           "seed": seed, "aoith": aoith, "tag_ref": tag, "planner": planner.name,
           "planner_same": planner.name == ref["planner"], "kappa": m["T-AoI"], "kappa_ref": ref["T-AoI"],
           "metrics_bit_identical": all(same_metrics.values()), "metrics_cmp": same_metrics,
           "n_dec": planner.n_dec, "n_dec_ref": ref["n_dec"], "info_identical": planner.info == ref["info"],
           "env_attrs_read": sorted(proxy.attrs), "config_keys": sorted(proxy.cfg_keys),
           "global_view_requested": proxy.gv_requested,
           "pois_in_view_per_uav_step": {"n": int(nv.size), "mean": round(float(nv.mean()), 2),
                                         "p99": float(np.percentile(nv, 99)), "max": int(nv.max()),
                                         "of": int(spec.N)},
           "sec": round(time.time() - t0, 1)}
    rec["pass"] = bool(rec["metrics_bit_identical"] and rec["info_identical"] and rec["planner_same"]
                       and rec["n_dec"] == rec["n_dec_ref"] and not rec["global_view_requested"])
    print(json.dumps(rec), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()

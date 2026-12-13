"""Run one episode of TASR (or of a variant) in the released DRL-UCS env (action_mode 0, masks respected) and append
the result to a JSON-lines log.

Usage: python run_reh.py <dataset> <rowmean|online> <seed> <log_jsonl> [key=value ...] [--scr J] [--par J] [--reh J]
       [--num-uav U] [--gaps F] [--revisit F] [--audit F] [--model-world E]
  dataset         beijing | sanfrancisco
  rowmean         the planner gets each PoI's mean arrival rate, a static input computed here from the env's table
                  (the only place the table is touched); online: each UAV estimates the rates from its own sightings
  keys            planner: H, ncand, every, n_s, R_hop, prior_m, fol, r_terr, release; env: aoith (AoI threshold in
                  slots), U (number of UAVs), delta (data amount, env user_data_amount), T (episode length);
                  tag (copied to the record); stop (end after this many slots, no metrics)
  --scr '<JSON>'  sweep settings (scr_core.SweepConfig); '{"sweep": "off"}' = variant 1 (rollout alone)
  --par '<JSON>'  gate settings (par_core.PhaseConfig); rule A = the lap-aware gate of TASR
  --reh '<JSON>'  optional extensions of planners_reh; TASR uses '{}'
  --num-uav U     number of UAVs, passed to make_env as num_uav (same as key U=; not both)
  --gaps F        after the episode: every PoI's collection times = env.poi_collect_time (seconds) / TS, with wn,
                  each PoI's territory, threshold, seed and the five metrics; one JSON object, written with mode 'x'
                  (never overwrites).  Measured by the runner, never seen by the planner.  The env appends TOTAL_TIME
                  once per packet still queued when the episode ends; those entries are counted per PoI in
                  n_end_flush (they stay in collect_slots, which is the env's list as it is).
  --revisit F     revisit statistics per territory, appended to F together with the episode metrics
  --audit F       information check: the planner gets audit_dec.EnvProxy (installed as spec.env before the planner
                  is built) and obs = {available_actions}; the full episode is run but no metrics are written, only
                  the env items read; appended to F
  --model-world E rehearsal episode in model world E: the arrival table is redrawn from the row means of the real
                  table and the env is reset on it; the planner gets the row means of the real table.  The seed must
                  equal E and the log must be reh_rehearsal_bj.jsonl (model rows are never mixed with real rows)
The record carries the five metrics, the number of decisions n_dec, and the shares of hover (action 0), 150 m moves
(1-8) and 400 m hops (>= 9) over all UAV-slots.
"""
import datetime
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import c1_common  # noqa: E402
import planners_reh as PR  # noqa: E402
import replica as R  # noqa: E402

FLOATS = {"R_hop", "prior_m", "r_terr", "delta"}
REHEARSAL_LOG = "reh_rehearsal_bj.jsonl"
INTS = {"H", "ncand", "every", "n_s", "T", "aoith", "test", "stop", "U"}


def revisit_stats(events, owner, wn, T, aoith):
    """events[i]: collection times of PoI i in slots (one per slot with >= 1 packet collected, the env's last
    collection time of that slot).  Segments = [0, e1], [e1, e2], ..., [em, T] (the env counts a never-collected PoI's
    clock from 0).  Per PoI: p_eff = sum g^2 / sum g (= 2 x time-averaged violation clock; equals the period of a
    periodic visit pattern whatever happens inside a visit), interior gaps e_{k+1} - e_k, time share with clock > AoIth.
    Per territory: wn-weighted means over its PoIs; CV and share > AoIth of the pooled interior gaps.
    Visit level: a visit is a run of collections <= m slots apart
    (m = 3 primary; 6 and 10 reported); visit gap = start of a visit to the start of the next one; per PoI mean visit
    gap, wn-weighted over PoIs with >= 2 visits; pooled visit-gap CV and share > AoIth; share of interior gaps <= 3."""
    out = []
    for u in sorted(set(owner.tolist())):
        idx = np.flatnonzero(owner == u)
        p_eff, over_t, mean_gap, w_gap, gaps_all, n_ev = [], [], [], [], [], []
        vis = {m: ([], [], []) for m in (3, 6, 10)}  # per-PoI mean visit gap, its weight, pooled visit gaps
        for i in idx:
            e = np.asarray(events[i], dtype=float)
            seg = np.diff(np.concatenate([[0.0], e, [float(T)]]))
            p_eff.append(float(np.sum(seg ** 2) / np.sum(seg)))
            over_t.append(float(np.sum(np.maximum(seg - aoith, 0.0)) / np.sum(seg)))
            g = np.diff(e)
            n_ev.append(len(e))
            if len(g):
                mean_gap.append(float(g.mean()))
                w_gap.append(float(wn[i]))
                gaps_all.extend(g.tolist())
                for m, (mg, wg, pool) in vis.items():
                    starts = e[np.concatenate([[True], g > m])]
                    vg = np.diff(starts)
                    if len(vg):
                        mg.append(float(vg.mean()))
                        wg.append(float(wn[i]))
                        pool.extend(vg.tolist())
        w = wn[idx]
        ga = np.asarray(gaps_all)
        vstat = {}
        for m, (mg, wg, pool) in vis.items():
            pa = np.asarray(pool)
            vstat["visit_gap_wmean_m%d" % m] = round(float(np.sum(np.asarray(wg) * np.asarray(mg)) / np.sum(wg)), 3) \
                if wg else None
            if m == 3:
                vstat["visit_gap_pooled_cv_m3"] = round(float(pa.std() / pa.mean()), 3) if pa.size else None
                vstat["visit_gap_share_gt_aoith_m3"] = round(float(np.mean(pa > aoith)), 4) if pa.size else None
        out.append({"territory": int(u), "n_poi": int(len(idx)), **vstat,
                    "short_gap_share_le3": round(float(np.mean(ga <= 3)), 4) if ga.size else None,
                    "p_eff_wmean": round(float(np.sum(w * np.asarray(p_eff)) / np.sum(w)), 3),
                    "p_eff_median": round(float(np.median(p_eff)), 3),
                    "gap_mean_wmean": round(float(np.sum(np.asarray(w_gap) * np.asarray(mean_gap)) / np.sum(w_gap)), 3)
                    if w_gap else None,
                    "gap_pooled_mean": round(float(ga.mean()), 3) if ga.size else None,
                    "gap_pooled_cv": round(float(ga.std() / ga.mean()), 3) if ga.size else None,
                    "gap_share_gt_aoith": round(float(np.mean(ga > aoith)), 4) if ga.size else None,
                    "time_share_clock_gt_aoith_wmean": round(float(np.sum(w * np.asarray(over_t)) / np.sum(w)), 4),
                    "events_per_poi_mean": round(float(np.mean(n_ev)), 2),
                    "never_collected": int(sum(1 for k in n_ev if k == 0))})
    return out


def main():
    argv = sys.argv[1:]
    opts = {}
    for flag in ("--scr", "--par", "--reh", "--model-world", "--num-uav", "--audit", "--revisit", "--gaps"):
        if flag in argv:
            j = argv.index(flag)
            opts[flag] = argv[j + 1]
            del argv[j:j + 2]
    scr = json.loads(opts.get("--scr", "{}"))
    par = json.loads(opts.get("--par", "{}"))
    reh = json.loads(opts.get("--reh", "{}"))
    world = int(opts["--model-world"]) if "--model-world" in opts else None
    audit_out, revisit_out, gaps_out = opts.get("--audit"), opts.get("--revisit"), opts.get("--gaps")
    assert not (audit_out and revisit_out) and not (audit_out and gaps_out)
    if gaps_out:
        assert not os.path.exists(gaps_out), "refusing to overwrite " + gaps_out
    ds, rates, seed, log = argv[0], argv[1], int(argv[2]), argv[3]
    if world is not None:
        assert os.path.basename(log) == REHEARSAL_LOG, "model-world rows go to " + REHEARSAL_LOG + " only"
        assert seed == world, "rehearsal: planner seed = model world"
        assert rates == "rowmean", "rehearsal uses the declared row means"
    else:
        assert os.path.basename(log) != REHEARSAL_LOG, "real rows never go to " + REHEARSAL_LOG
    kw = {}
    for a in argv[4:]:
        k, v = a.split("=", 1)
        kw[k] = float(v) if k in FLOATS else int(v) if k in INTS else v
    T = kw.pop("T", 240)
    tag = kw.pop("tag", None)
    test = bool(kw.pop("test", 0))
    stop = kw.pop("stop", None)
    env_over = {}
    if "aoith" in kw:
        env_over["emergency_threshold"] = kw.pop("aoith")
    if "U" in kw:
        env_over["num_uav"] = kw.pop("U")
    if "delta" in kw:
        env_over["user_data_amount"] = kw.pop("delta")
    if "--num-uav" in opts:
        assert "num_uav" not in env_over, "give U= or --num-uav, not both"
        env_over["num_uav"] = int(opts["--num-uav"])
    env = c1_common.make_env(ds, action_mode=0, max_episode_step=T, **env_over)
    obs = env.reset()
    original = None
    if world is not None:  # before replica.Spec and before the planner is built
        env_args = dict(c1_common.RANDOM_TEST_ARGS, **env_over)
        rowmean, original, obs = PR.enter_model_world(env, world, env_args["num_uav"], env_args["emergency_threshold"])
    spec = R.Spec(env)
    if world is None:
        rowmean = env._poi_arrival.mean(1).astype(np.float64) if rates == "rowmean" else None  # static per-PoI means
    proxy = None
    if audit_out:
        import audit_dec  # audit proxy
        proxy = audit_dec.EnvProxy(env)
        spec.env = proxy  # before the planner is built
    planner = PR.TerritoryRehearsed(spec, scr=scr, par=par, reh=reh, rates=rates, rowmean=rowmean, test=test, seed=seed,
                                    **kw)
    env_in = proxy if proxy is not None else env
    events = [[] for _ in range(spec.N)] if revisit_out else None
    ncol = [0] * spec.N
    t0 = time.time()
    hops = 0
    hovers = 0
    blocked = 0
    info = None
    while True:
        o_in = {"available_actions": obs["available_actions"]} if proxy is not None else obs
        acts = planner.act(env_in, o_in)
        hops += sum(a >= 9 for a in acts)
        hovers += sum(a == 0 for a in acts)
        prev = env.uav_position.copy()
        obs, rew, done, info = env.step({"Discrete": acts})
        blocked += sum(1 for u in range(spec.U) if acts[u] != 0 and np.array_equal(prev[u], env.uav_position[u]))
        if events is not None:  # runner-side measurement, never seen by the planner
            for i in range(spec.N):
                ct = env.poi_collect_time[i]
                if len(ct) > ncol[i]:
                    events[i].append(float(ct[-1]) / spec.TS)
                    ncol[i] = len(ct)
        if done or (stop is not None and env.step_count >= stop):
            break
        planner.after_step(env_in)
    planner.finish()
    utc = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    wrec = {"world": "real"}
    if world is not None:  # runner-side checks on the model world, never seen by the planner
        n_read = int(env.step_count) if done else int(env.step_count) + 1  # reset reads column 0, step k reads k
        wrec = {"world": "model", "model_world": world,
                "arrivals": {"columns_read": n_read,
                             "queued_by_env": int(sum(len(env.poi_arrive_time[i]) - 1 for i in range(spec.N))),
                             "model_table_sum": int((np.asarray(env._poi_arrival)[:, :n_read] > 0).sum()),
                             "real_table_sum": int((original[:, :n_read] > 0).sum()),
                             "rowmean_maxdiff": float(np.max(np.abs(np.asarray(planner.rowmean) - original.mean(1))))}}
    if audit_out:
        nv = np.array(proxy.n_view)
        rec = {"utc": utc, "kind": "check_audit_reh", "check": "T1-d-7 / T2-b-3 env proxy + NaN teammate slots + "
               "obs={available_actions}; full episode, metrics not written", "dataset": ds, "rates": rates,
               "seed": seed, "env": env_over, "scr": scr, "par": par, "reh": reh, **wrec, "planner": planner.name,
               "env_attrs_read": sorted(proxy.attrs), "config_keys": sorted(proxy.cfg_keys),
               "global_view_requested": proxy.gv_requested, "n_dec": planner.n_dec,
               "scr_usage": planner.info.get("scr_usage"), "scr_state": planner.info.get("scr_state"),
               "par_phase": planner.info.get("par_phase"), "reh_usage": planner.info.get("reh_usage"),
               "reh_active": planner.info.get("reh_active"),
               "pois_in_view_per_uav_step": {"n": int(nv.size), "mean": round(float(nv.mean()), 2),
                                             "max": int(nv.max()), "of": int(spec.N)},
               "sec": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        with open(audit_out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return
    rec = {"utc": utc, "dataset": ds, "planner": planner.name, "kind": "terr_reh", "rates": rates, "test": test,
           "tag": tag, "params": kw, "scr": scr, "par": par, "reh": reh, "env": env_over, "seed": seed, "T": T, **wrec}
    if stop is None:
        rec.update(c1_common.read_metrics(info))
    else:
        rec["stopped_at"] = env.step_count
    n_us = spec.U * env.step_count
    rec.update({"hop_share": hops / n_us, "hover_share": hovers / n_us, "step_share": (n_us - hops - hovers) / n_us,
                "blocked_moves": blocked,
                "sec": round(time.time() - t0, 1), "n_dec": planner.n_dec, "info": planner.info})
    if gaps_out and stop is None:
        total = float(env.step_count) * float(spec.TS)
        gp = {"utc": utc, "kind": "reh_gaps", "dataset": ds, "rates": rates, "seed": seed, "tag": tag, "scr": scr, "par": par,
              "reh": reh, **wrec, "params": kw, "env": env_over, "aoith": env_over.get("emergency_threshold", 100),
              "T": int(env.step_count), "TS": float(spec.TS), "planner": planner.name,
              "metrics": c1_common.read_metrics(info),
              "wn": [float(x) for x in spec.wn], "territory": [int(x) for x in planner.owner],
              "collect_slots": [[float(c) / float(spec.TS) for c in env.poi_collect_time[i]] for i in range(spec.N)],
              "n_end_flush": [int(sum(1 for c in env.poi_collect_time[i] if float(c) >= total))
                              for i in range(spec.N)]}
        with open(gaps_out, "x") as f:
            f.write(json.dumps(gp) + "\n")
    if revisit_out:
        aoith = env_over.get("emergency_threshold", 100)
        rv = {"utc": utc, "kind": "check_revisit", "dataset": ds, "rates": rates, "seed": seed, "env": env_over,
              "scr": scr, "par": par, "reh": reh, **wrec, "tag": tag, "params": kw, "planner": planner.name, "n_dec": planner.n_dec,
              "metrics": {k: rec[k] for k in c1_common.read_metrics(info)} if stop is None else None,
              "revisit": revisit_stats(events, planner.owner, spec.wn, env.step_count, aoith),
              "sec": rec["sec"]}
        print(json.dumps(rv), flush=True)
        with open(revisit_out, "a") as f:
            f.write(json.dumps(rv) + "\n")
        return
    print(json.dumps(rec), flush=True)
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()

"""Sweep-consistent rollout (SCR) on top of the territory planner (planners_dec.TerritoryPRoll, variant 1).

Relative to variant 1 only the set of PoIs a UAV may target changes, and only in a territory whose sweep is active
(scr_core.build_sweep_plan).
  decide()         candidates = top-ncand G-rate among the DUE PoIs in the pointer cluster and the `ahead`
                   clusters after it
  _retarget_scr()  in-rollout retargeting = G-rate argmax under the same rule, read on the simulated state
                   (the rollout's base policy is the sweep itself); falls back to the territory when the
                   simulated window is empty
  the pointer      earliest tour position that still holds a due PoI (scr_core.sync_pointer); it moves only
                   at real decisions, never inside a rollout
Belief, sampling streams, rollout, objective, follower v3, release rule, H, n_s, every, ncand, R_hop: unchanged.
Reads nothing variant 1 does not read, plus static inputs (PoI positions, weights, per-PoI mean arrival rate,
threshold, slot constants).  No message is sent; the pointer is each UAV's own.

Settings that reproduce variant 1 bit for bit:
  {"sweep": "off"}                                                           sweep code not entered
  {"sweep": "always", "ahead": 1000000, "fresh": 0.0, "skip_empty": false, "max_tries": 1000000000}
                                                                             sweep code entered, window = territory
"""
import argparse
import dataclasses
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import c1_common as common          # noqa: E402
import planners as old              # noqa: E402
import planners_dec as dec          # noqa: E402
import replica as sim               # noqa: E402
import taro_core as core            # noqa: E402
import scr_core                     # noqa: E402


class TerritorySweep(dec.TerritoryPRoll):
    """Variant 1 with sweep-consistent targeting."""

    def __init__(self, spec, scr=None, **kwargs):
        super().__init__(spec, **kwargs)
        self.scfg = scr_core.SweepConfig(**(scr or {}))
        single = self.spec1
        self.cm = core.CostModel.from_spec(single)
        if kwargs.get('rowmean') is None:
            raise ValueError('SCR gate B uses the declared static mean arrival rates (rates="rowmean")')
        rates = np.asarray(kwargs['rowmean'], dtype=float)
        self.xy_m = np.asarray(single.poi100, dtype=float)          # metres
        self.wn = np.asarray(single.wn, dtype=float)
        self.terr_mask = [np.asarray(self.terr[u], dtype=bool) for u in range(self.spec.U)]
        self.sw_plans = [scr_core.build_sweep_plan(self.xy_m, self.terr_mask[u], self.wn, rates, self.cm, self.scfg)
                         for u in range(self.spec.U)]
        self.sw_state = [scr_core.SweepState(int(single.N)) for _ in range(self.spec.U)]
        self.scr_usage = Counter()
        self.cur_agent = 0
        self.cur_swept = False          # True while the decision being evaluated is a swept one
        if any(plan.active for plan in self.sw_plans):
            self.name = self.name.replace('TerrPRoll', 'TerrSCR', 1)

    # ------------------------------------------------------------------------------------ sweep hooks
    def _due(self, u, state):
        """Due PoIs of UAV u, read on `state`: its belief at a decision, or a simulated state in a rollout.
        The clock is the state's own slot counter, the one planners.grate uses for its ages."""
        clock = float(state.t)
        age = core.slots_since(state.last, clock, self.cm.ts, True)
        has_data = None
        if self.scfg.skip_empty:
            has_data = np.fromiter((len(q) > 0 for q in state.q), dtype=bool, count=int(self.spec1.N))
        return scr_core.due_mask(self.sw_plans[u], self.sw_state[u], age, clock, self.scfg, has_data)

    def scr_candidates(self, u, state0):
        """Candidate targets of UAV u.  With the sweep inactive this is exactly the variant-1 ranking:
        sc = grate(...); sc[~terr] = -inf; argsort(-sc, stable)[:ncand]; isfinite filter."""
        base = np.array(old.grate(self.spec1, state0, state0.upos[0]), dtype=float)
        plan, st = self.sw_plans[u], self.sw_state[u]
        self.cur_swept = False
        self.scr_usage['decisions'] += 1
        if plan.active:
            due = self._due(u, state0)
            pos_m = np.asarray(state0.upos[0], dtype=float) * float(self.spec1.SCALE)
            if scr_core.sync_pointer(plan, st, due, pos_m, float(state0.t)):
                targets = scr_core.window(plan, st.ptr, due, self.scfg.ahead)
                windowed = base.copy()
                windowed[~targets] = -np.inf
                cand = np.argsort(-windowed, kind='stable')[:self.ncand]
                cand = cand[np.isfinite(windowed[cand])]
                if len(cand):
                    self.cur_swept = True
                    self.scr_usage['swept'] += 1
                    self.scr_usage['window_targets'] += int(targets.sum())
                    return cand
            self.scr_usage['fallback'] += 1
        base[~self.terr_mask[u]] = -np.inf
        cand = np.argsort(-base, kind='stable')[:self.ncand]
        return cand[np.isfinite(base[cand])]

    def _retarget_scr(self, s, tgt, u):
        """Copy of planners_dec.TerritoryPRoll._retarget_terr.  Inside a swept decision the argmax is first
        taken over the sweep window of the simulated state `s` (same pointer, simulated clocks)."""
        sc = np.array(old.grate(self.spec1, s, s.upos[u]), dtype=float)
        others = [tgt[k] for k in range(self.spec1.U) if k != u and tgt[k] >= 0]
        agent = self.cur_agent
        if self.cur_swept:
            self.scr_usage['roll_retargets'] += 1
            win = scr_core.window(self.sw_plans[agent], self.sw_state[agent].ptr, self._due(agent, s),
                                  self.scfg.ahead)
            windowed = sc.copy()
            windowed[~win] = -np.inf
            windowed[others] = -np.inf
            if np.isfinite(windowed).any():
                return int(np.argmax(windowed))
            self.scr_usage['roll_fallbacks'] += 1
        sc[~self.terr_mask[agent]] = -np.inf
        sc[others] = -np.inf
        return int(np.argmax(sc))

    def _rollout_scr(self, s0, tgt0, cols, n_tot_est):
        """Copy of planners.PRoll.rollout (cont='grate', beta=0) restricted to the
        territory, without a terminal cost and with _retarget_scr."""
        ro = self.roller
        spec = ro.spec
        s = s0.copy()
        tgt = tgt0.copy()
        for u in range(spec.U):
            if tgt[u] < 0:
                tgt[u] = self._retarget_scr(s, tgt, u)
        for h in range(len(cols)):
            acts = [ro._fol(spec, ro.router, s.upos[u], ro.router.poi_aim[tgt[u]], ro.R_hop,
                            lambda a, u=u: spec.avail(s.upos[u], a)) for u in range(spec.U)]
            qb = [len(s.q[tgt[u]]) for u in range(spec.U)]
            sim.step(spec, s, acts, cols[h])
            if s.done:
                break
            for u in range(spec.U):
                if old.served(spec, s, u, tgt[u], qb[u], ro.router.poi_aim):
                    tgt[u] = -1
            for u in range(spec.U):
                if tgt[u] < 0:
                    tgt[u] = self._retarget_scr(s, tgt, u)
        end_time = spec.TOTAL if s.done else s.t * spec.TS
        return sim.kappa_num(spec, s, end_time) / ro.denom

    def scr_note(self, u, state0, new):
        """Bookkeeping after UAV u chose PoI `new` in a swept decision."""
        if not self.cur_swept:
            return
        plan, st = self.sw_plans[u], self.sw_state[u]
        near = float(self.spec1.dist_all(state0.upos[0])[new]) <= self.scfg.near_m
        before = st.set_aside
        scr_core.note_target(plan, st, int(new), float(state0.t),
                             float(np.asarray(state0.last, dtype=float)[new]), near, self.scfg)
        self.scr_usage['set_aside'] += st.set_aside - before

    # ------------------------------------------------------------------------------------- decision
    def decide(self, t):
        """Copy of planners_dec.TerritoryPRoll.decide; changed: the candidate
        ranking (scr_candidates), the rollout (_rollout_scr) and the bookkeeping call (scr_note)."""
        spec = self.spec
        if t % self.every == 0:
            self.need[:] = True
        if not self.need.any():
            return
        assert ro_ok(self.roller)
        steps = min(self.H, spec.T - t)
        draws = [self.rng.random((steps, spec.N)) for _ in range(self.n_s)]
        for u in range(spec.U):
            if not self.need[u]:
                continue
            lam = self._lam(u)
            states = [self._state(u, t, lam) for _ in range(self.n_s)]
            cols_list = [(d < lam[None, :]).astype(np.int64) for d in draws]
            n_tot_est = states[0].n_arr + float(lam.sum()) * (spec.T - 1 - t)
            self.roller.cur_terr = self.terr[u]
            self.cur_agent = u
            cands = self.scr_candidates(u, states[0])
            vals = []
            for c in cands:
                tg = np.array([c], np.int64)
                vals.append(np.mean([self._rollout_scr(s, tg, cols, n_tot_est)
                                     for s, cols in zip(states, cols_list)]))
            new = int(cands[int(np.argmin(vals))])
            self.scr_note(u, states[0], new)
            if new != self.tgt[u]:
                if self.tgt[u] >= 0:
                    self.holds.append(int(self.since[u]))
                self.since[u] = 0
            self.tgt[u] = new
            self.need[u] = False
            self.n_dec += 1
        self.cur_swept = False

    def finish(self):
        super().finish()
        self.info['scr_cfg'] = dataclasses.asdict(self.scfg)
        self.info['scr_plan'] = [plan.summary() for plan in self.sw_plans]
        self.info['scr_state'] = [dict(ptr=int(st.ptr), passes=int(st.passes), advances=int(st.advances),
                                       set_aside=int(st.set_aside),
                                       lap_slots=[float(x) for x in np.diff(st.lap_marks)])
                                  for st in self.sw_state]
        self.info['scr_usage'] = dict(self.scr_usage)


def ro_ok(roller):
    """The copied rollout assumes the variant-1 roller settings."""
    return roller.cont == 'grate' and roller.beta == 0.0 and roller.spec.U == 1


# -------------------------------------------------------------------------------------------- checks
def plan_table(city='beijing', thresholds=(40, 60, 80, 100, 120), scr=None):
    """Static sweep plans only (no episode is run): one summary per territory and threshold."""
    out = []
    for threshold in thresholds:
        env = common.make_env(city, action_mode=0, max_episode_step=240, emergency_threshold=threshold)
        env.reset()
        spec = sim.Spec(env)
        table = env._poi_arrival                    # row means only: the declared static input
        params = dict(seed=0, rates='rowmean', rowmean=table.mean(1).astype(np.float64),
                      H=10, ncand=8, n_s=4, every=10, R_hop=4., fol='v3')
        policy = TerritorySweep(spec, scr=scr, **params)
        for agent, plan in enumerate(policy.sw_plans):
            out.append(dict(city=city, threshold=threshold, agent=agent, **plan.summary()))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['plan'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--city', default='beijing')
    parser.add_argument('--scr', default='{}', help='JSON dict of SweepConfig fields')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refusing to overwrite output')
    result = plan_table(args.city, scr=json.loads(args.scr))
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(args.kind, 'written', args.output, flush=True)

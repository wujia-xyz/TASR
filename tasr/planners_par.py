"""Territory planner with the sweep and the lap-aware gate, built on planners_scr.TerritorySweep.

Relative to the sweep planner only WHETHER and WHEN the sweep is on changes.
  rule A  par {"gate": "static", "steady": "sweep"}   (TASR) a territory is swept for the whole episode iff
          gate_lo * L <= threshold <= gate_hi * L, with L its lap estimated before take-off; else variant 1.
  rule B  par {"gate": "none", "steady": "band"}      every territory whose sweep is active is swept until the
          pointer has gone once round the tour (cover phase); at that decision the UAV takes the length of its first
          lap L1 and either keeps sweeping (band_lo * L1 <= threshold <= band_hi * L1) or switches its plan off,
          which makes every later decision of that UAV a variant-1 decision.  Not used by TASR.
  Both rules are used with scr "sweep": "always", so that the threshold enters only through the rule.
Knobs: "empty_vote" (how a queue is read at a decision), "tour": "l1" (cluster order for axis-aligned hops).
Belief, sampling streams, rollout, objective, follower v3, release rule, H, n_s, every, ncand, R_hop and every
sweep constant: unchanged.  Reads nothing variant 1 does not read, plus the static inputs the sweep already uses.

Settings that reproduce the parent planners bit for bit:
  scr {"sweep": "off"}, any par                         -> variant 1
  rule A where the gate is on for every UAV / for none  -> the sweep in every territory / variant 1
"""
import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import c1_common as common          # noqa: E402
import planners as old              # noqa: E402
import replica as sim               # noqa: E402
import taro_core as core            # noqa: E402
import scr_core                     # noqa: E402
import planners_scr as pscr         # noqa: E402
import par_core                     # noqa: E402


class TerritoryPhase(pscr.TerritorySweep):
    """SCR with a regime gate (rule A) and phases (rule B)."""

    def __init__(self, spec, scr=None, par=None, **kwargs):
        super().__init__(spec, scr=scr, **kwargs)
        self.pcfg = par_core.PhaseConfig(**(par or {}))
        self.par_tour, self.lap_hat = [], []
        for u in range(self.spec.U):
            if self.pcfg.tour != 'frozen':
                self.sw_plans[u], lengths = par_core.reorder_plan(self.sw_plans[u], self.pcfg.tour)
                self.par_tour.append(lengths)
            plan = self.sw_plans[u]
            tour_l1 = par_core.tour_length(plan.centers, plan.order, 'l1')
            self.lap_hat.append(par_core.lap_estimate(plan.polling_period, tour_l1, self.cm.hop_m, plan.cap, self.pcfg))
            if self.pcfg.gate == 'static' and plan.active:
                plan.active = par_core.in_band(self.cm.viol_onset, self.lap_hat[u],
                                               self.pcfg.gate_lo, self.pcfg.gate_hi)
        self.ph = [par_core.PhaseState(plan.active) for plan in self.sw_plans]
        self._stash = []                 # the belief samples of the decision in progress (empty_vote only)
        if any(plan.active for plan in self.sw_plans):
            if self.pcfg.steady != 'sweep' or self.pcfg.gate != 'none':
                self.name = self.name.replace('TerrSCR', 'TerrPAR', 1)
        else:
            self.name = self.name.replace('TerrSCR', 'TerrPRoll', 1)      # no territory is swept: variant 1

    # --------------------------------------------------------------------------------------- hooks
    def _state(self, *args, **kwargs):
        """Unchanged belief sampling; keeps a reference to the last n_s samples for the vote."""
        state = super()._state(*args, **kwargs)
        self._stash.append(state)
        del self._stash[:-self.n_s]
        return state

    def _due_decision(self, u, state0):
        """Due PoIs at a real decision.  With empty_vote = 0 this is SCR's _due (queue read on sample 0)."""
        k = self.pcfg.empty_vote
        if k <= 0 or not self.scfg.skip_empty:
            return self._due(u, state0)
        assert len(self._stash) == self.n_s and self._stash[0] is state0, 'belief samples out of step'
        n = int(self.spec1.N)
        has_data = par_core.vote_has_data(
            (np.fromiter((len(q) > 0 for q in s.q), dtype=bool, count=n) for s in self._stash), k)
        clock = float(state0.t)
        age = core.slots_since(state0.last, clock, self.cm.ts, True)
        return scr_core.due_mask(self.sw_plans[u], self.sw_state[u], age, clock, self.scfg, has_data)

    def scr_candidates(self, u, state0):
        """SCR's candidate rule plus the phase switch.  For an inactive plan this is the frozen method
        (variant-1 ranking).  For an active plan the lines are those of the frozen method, with the end of
        the cover phase checked right after the pointer has been synchronised."""
        plan, st, ph = self.sw_plans[u], self.sw_state[u], self.ph[u]
        if not plan.active:
            return super().scr_candidates(u, state0)
        base = np.array(old.grate(self.spec1, state0, state0.upos[0]), dtype=float)
        self.cur_swept = False
        self.scr_usage['decisions'] += 1
        clock = float(state0.t)
        due = self._due_decision(u, state0)
        pos_m = np.asarray(state0.upos[0], dtype=float) * float(self.spec1.SCALE)
        if scr_core.sync_pointer(plan, st, due, pos_m, clock):
            if ph.t0 is None:
                ph.t0 = clock
            if ph.phase == 'cover':
                done, capped = par_core.cover_done(plan.K, st.advances, clock - ph.t0, plan.polling_period, self.pcfg)
                if done:
                    ph.lap1, ph.t_switch, ph.capped = clock - ph.t0, clock, capped
                    ph.phase = par_core.steady_choice(self.cm.viol_onset, ph.lap1, self.pcfg)
                    self.scr_usage['steady_' + ph.phase] += 1
                    if ph.phase == 'greedy':
                        plan.active = False                   # from here on this UAV is variant 1
                        self.scr_usage['decisions'] -= 1      # the frozen method counts this decision itself
                        return super().scr_candidates(u, state0)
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

    def finish(self):
        super().finish()
        self.info['par_cfg'] = dataclasses.asdict(self.pcfg)
        self.info['par_phase'] = [ph.summary() for ph in self.ph]
        self.info['par_lap_hat'] = [round(float(x), 2) for x in self.lap_hat]
        self.info['par_tour'] = self.par_tour


# -------------------------------------------------------------------------------------------- checks
def lap_table(city='beijing', num_uav=None, thresholds=(40, 60, 80, 100, 120), scr=None, par=None):
    """Static only (no episode is run).  Per territory: SCR's polling period, the L1 and L2 lengths of
    the frozen cluster tour and of the re-ordered one, the lap estimate of rule A, and for each threshold the
    ratio threshold / lap estimate and whether the static gate is on."""
    pcfg = par_core.PhaseConfig(**(par or {}))
    extra = {} if num_uav is None else dict(num_uav=int(num_uav))
    env = common.make_env(city, action_mode=0, max_episode_step=240, emergency_threshold=int(thresholds[0]), **extra)
    env.reset()
    spec = sim.Spec(env)
    table = env._poi_arrival                        # row means only: the declared static input
    params = dict(seed=0, rates='rowmean', rowmean=table.mean(1).astype(np.float64),
                  H=10, ncand=8, n_s=4, every=10, R_hop=4., fol='v3')
    policy = TerritoryPhase(spec, scr=dict(scr or {}, sweep='always'), par=dict(par or {}, gate='none', steady='sweep'),
                            **params)
    out = []
    for agent, plan in enumerate(policy.sw_plans):
        _, lengths = par_core.reorder_plan(plan, 'l1')
        lap = policy.lap_hat[agent]
        row = dict(city=city, num_uav=int(spec.U), agent=agent)
        row.update(plan.summary())
        row.update(lengths)
        row.update(lap_hat=round(float(lap), 2),
                   lap_l1_reordered=round(lengths['l1_after'] / policy.cm.hop_m / plan.cap, 2),
                   ratio={int(th): round(float(th) / lap, 3) if lap > 0 else None for th in thresholds},
                   gate_on={int(th): par_core.in_band(float(th), lap, pcfg.gate_lo, pcfg.gate_hi) for th in thresholds})
        out.append(row)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['lap'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--city', default='beijing')
    parser.add_argument('--num-uav', type=int, default=None)
    parser.add_argument('--thresholds', default='40,60,80,100,120')
    parser.add_argument('--scr', default='{}', help='JSON dict of SweepConfig fields')
    parser.add_argument('--par', default='{}', help='JSON dict of PhaseConfig fields')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refusing to overwrite output')
    result = lap_table(args.city, args.num_uav, tuple(int(x) for x in args.thresholds.split(',')),
                       json.loads(args.scr), json.loads(args.par))
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(args.kind, 'written', args.output, flush=True)

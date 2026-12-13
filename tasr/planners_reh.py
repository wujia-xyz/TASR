"""Planner class used by run_reh.py: planners_par.TerritoryPhase plus two optional extensions.

With reh {} (TASR) this is planners_par.TerritoryPhase with the same scr / par settings, bit for bit.  The two
extensions are not used by TASR.  Belief, sampling streams, objective, follower v3, release rule, H, n_s, every,
ncand, R_hop and every sweep / gate constant: unchanged.  Reads nothing variant 1 does not read.

  reh {"choice": ["sweep", "greedy", ...]}   one entry per UAV: the base policy of that UAV's territory for the
      whole episode, fixed before take-off (e.g. reh_core.select on rehearsal episodes).  Use with scr "sweep":
      "always" and par {"gate": "none", "steady": "sweep"}: every sweep plan is built, then switched on or off
      here.  A territory that is off is variant 1.
  reh {"modes": ["go", "dwell1", ...]}       stop-and-go candidates.  Every candidate target is evaluated
      once per mode; the mode is a prefix executed before the UAV follows to the target:
        dwell<k>  hover k slots         slow<k>  k slots of 150 m steps towards the target (no hop)
      During a prefix, in the rollout and in the real episode alike, the target is not released and no new
      decision is taken; a release or a forced re-decision that falls inside it takes effect when it ends.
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
import replica as sim               # noqa: E402
import par_core                     # noqa: E402
import planners_scr as pscr         # noqa: E402
import planners_par as ppar         # noqa: E402
import reh_core                     # noqa: E402

MODEL_WORLD_SEED = 20261203


class TerritoryRehearsed(ppar.TerritoryPhase):
    """PAR / SCR / variant 1 with a per-territory base policy fixed before take-off and stop-and-go candidates."""

    def __init__(self, spec, scr=None, par=None, reh=None, **kwargs):
        super().__init__(spec, scr=scr, par=par, **kwargs)
        self.rcfg = reh_core.RehConfig(**(reh or {}))
        n_uav = int(self.spec.U)
        if self.rcfg.choice is not None:
            if len(self.rcfg.choice) != n_uav:
                raise ValueError(f'reh choice needs one entry per UAV ({n_uav}), got {len(self.rcfg.choice)}')
            if self.scfg.sweep != 'always' or self.pcfg.gate != 'none' or self.pcfg.steady != 'sweep':
                raise ValueError('reh choice needs scr "sweep": "always" and par {"gate": "none", "steady": "sweep"}')
            for u in range(n_uav):
                self.sw_plans[u].active = self.rcfg.choice[u] == 'sweep'
                self.ph[u] = par_core.PhaseState(self.sw_plans[u].active)
        self.reh_modes = reh_core.parse_modes(self.rcfg.modes)
        self.reh_modes_on = len(self.reh_modes) > 1
        self.reh_prefix = [reh_core.PrefixState() for _ in range(n_uav)]
        self.reh_usage = Counter()
        if self.rcfg.choice is not None or self.reh_modes_on:
            for tag in ('TerrPAR', 'TerrSCR', 'TerrPRoll'):
                if tag in self.name:
                    self.name = self.name.replace(tag, 'TerrREH', 1)
                    break

    # ------------------------------------------------------------------------------- stop-and-go modes
    def _follow(self, spec, s, u, target, slow):
        """One follower action of UAV u towards PoI `target` on the simulated state s.  slow = False is the
        frozen call of planners.PRoll.rollout.  slow = True: the same follower with an infinite hop radius."""
        ro = self.roller
        r_hop = np.inf if slow else ro.R_hop
        return ro._fol(spec, ro.router, s.upos[u], ro.router.poi_aim[target], r_hop,
                       lambda a, u=u: spec.avail(s.upos[u], a))

    def _rollout_modes(self, s0, tgt0, cols, n_tot_est, mode):
        """Copy of planners_scr.TerritorySweep._rollout_scr with a prefix of mode.k steps.  With mode "go"
        (k = 0) the loop is that of _rollout_scr: served targets are released and retargeted at every step."""
        ro = self.roller
        spec = ro.spec
        s = s0.copy()
        tgt = tgt0.copy()
        for u in range(spec.U):
            if tgt[u] < 0:
                tgt[u] = self._retarget_scr(s, tgt, u)
        hit = [False] * spec.U
        for h in range(len(cols)):
            kind = reh_core.prefix_step(mode, h)
            if kind == 'hover':
                acts = [int(self.rcfg.hover_action) for _ in range(spec.U)]
            else:
                acts = [self._follow(spec, s, u, tgt[u], kind == 'slow') for u in range(spec.U)]
            qb = [len(s.q[tgt[u]]) for u in range(spec.U)]
            sim.step(spec, s, acts, cols[h])
            if s.done:
                break
            for u in range(spec.U):
                if old.served(spec, s, u, tgt[u], qb[u], ro.router.poi_aim):
                    hit[u] = True
            if h + 1 < mode.k:
                continue                              # still inside the prefix: no release, no retarget
            for u in range(spec.U):
                if hit[u]:
                    tgt[u] = -1
                    hit[u] = False
            for u in range(spec.U):
                if tgt[u] < 0:
                    tgt[u] = self._retarget_scr(s, tgt, u)
        end_time = spec.TOTAL if s.done else s.t * spec.TS
        return sim.kappa_num(spec, s, end_time) / ro.denom

    def mode_action(self, u, default_action, pos=None, avail=None):
        """The action UAV u executes in this real slot.  default_action: what the frozen code
        computed; pos: the UAV's position as the frozen follower takes it; avail: callable a -> bool for the
        real environment.  Call exactly once per slot and UAV (it counts the prefix down)."""
        kind, target = self.reh_prefix[u].next()
        if kind == 'hover':
            self.reh_usage['exec_hover'] += 1
            return int(self.rcfg.hover_action)
        if kind == 'slow':
            self.reh_usage['exec_slow'] += 1
            ro = self.roller
            return ro._fol(ro.spec, ro.router, pos, ro.router.poi_aim[target], np.inf, avail)      # slow: no hops
        return default_action

    # ------------------------------------------------------------------------------------- decision
    def decide(self, t):
        """With modes off: the parent's decide, untouched.  With modes on: a copy of
        planners_scr.TerritorySweep.decide; changed: a UAV whose prefix is running does not decide, every
        candidate is evaluated once per mode (_rollout_modes), and the chosen mode starts its prefix."""
        if not self.reh_modes_on:
            return super().decide(t)
        spec = self.spec
        if t % self.every == 0:
            self.need[:] = True
        if not self.need.any():
            return
        todo = [u for u in range(spec.U) if self.need[u] and self.reh_prefix[u].left <= 0]
        self.reh_usage['deferred'] += int(self.need.sum()) - len(todo)
        if not todo:
            return
        assert pscr.ro_ok(self.roller)
        steps = min(self.H, spec.T - t)
        draws = [self.rng.random((steps, spec.N)) for _ in range(self.n_s)]
        for u in todo:
            lam = self._lam(u)
            states = [self._state(u, t, lam) for _ in range(self.n_s)]
            cols_list = [(d < lam[None, :]).astype(np.int64) for d in draws]
            n_tot_est = states[0].n_arr + float(lam.sum()) * (spec.T - 1 - t)
            self.roller.cur_terr = self.terr[u]
            self.cur_agent = u
            cands = self.scr_candidates(u, states[0])
            best_val, new, best_mode = np.inf, None, None
            for c in cands:
                tg = np.array([c], np.int64)
                for mode in self.reh_modes:               # "go" first: a mode must be strictly better
                    val = float(np.mean([self._rollout_modes(s, tg, cols, n_tot_est, mode)
                                         for s, cols in zip(states, cols_list)]))
                    if val < best_val:
                        best_val, new, best_mode = val, int(c), mode
            assert new is not None, 'no candidate with a finite rollout value'
            self.scr_note(u, states[0], new)
            if new != self.tgt[u]:
                if self.tgt[u] >= 0:
                    self.holds.append(int(self.since[u]))
                self.since[u] = 0
            self.tgt[u] = new
            self.need[u] = False
            self.n_dec += 1
            self.reh_prefix[u].start(best_mode, new)
            self.reh_usage['mode_' + best_mode.name] += 1
        self.cur_swept = False

    # ------------------------------------------------------------------------------------ real action
    def act(self, env, obs):
        """Copy of planners_dec.TerritoryPRoll.act (SCR and PAR do not override
        it); the only change is that each UAV's follower action goes through mode_action once per slot.  With
        modes off mode_action returns its input, so this is the frozen method.  During a prefix the target is
        not released (decide() defers), so the default action below is never derived from a released target."""
        self.observe(env)
        t = self.t_obs
        self.decide(t)
        if t == 0:
            self.info["tgt_t0"] = [int(x) for x in self.tgt]
        if t == 10:
            self.info["tgt_t10"] = [int(x) for x in self.tgt]
        spec = self.spec
        av = np.asarray(obs["available_actions"])
        self._qb = [len(self.bq[u][self.tgt[u]]) for u in range(spec.U)]  # believed queue before the step
        self.since += 1
        acts = []
        for u in range(spec.U):
            legal = (lambda a, u=u: av[u][a] == 1)
            a = self._fol(spec, self.router, self.pos_own[u], self.router.poi_aim[self.tgt[u]], self.R_hop, legal)
            acts.append(self.mode_action(u, a, self.pos_own[u], legal))
        return acts

    def finish(self):
        super().finish()
        self.info['reh_cfg'] = dataclasses.asdict(self.rcfg)
        self.info['reh_active'] = [bool(plan.active) for plan in self.sw_plans]
        self.info['reh_usage'] = dict(self.reh_usage)


# ------------------------------------------------------------------------------- model world and checks
def enter_model_world(env, world, num_uav, threshold, base_seed=MODEL_WORLD_SEED):
    """Call right after env.reset(), before the first step and before the planner is built.
    Replaces the environment's arrival table by model world number `world` (reh_core.resample_arrivals) and
    returns (rowmean, original, obs): the planner must be given `rowmean`, the row means of the ORIGINAL table,
    exactly as in a real run; `original` is for the checks only and must not reach the planner; `obs` replaces
    the observation of the caller's reset.
    env.reset() already read column 0 of the table (check_arrival(0) queues the slot-0
    packets), so after the swap the environment is reset once more; the env draws no random numbers in reset,
    and the table swapped for its own copy through this same path reproduces the real rows.  The
    env reads columns 0 .. T-1 (delta_step = 240 - MAX_EPISODE_STEP = 0) and queues one packet per column > 0."""
    original = np.array(env._poi_arrival)
    rowmean = original.mean(1).astype(np.float64)
    rng = np.random.default_rng([int(base_seed), int(num_uav), int(threshold), int(world)])
    env._poi_arrival = reh_core.resample_arrivals(original, rng)
    obs = env.reset()
    return rowmean, original, obs


def arrival_stats(city='beijing', num_uav=None, threshold=100):
    """Static (no episode is run): how far the real arrival table is from independent draws at the
    row means, and which sampling the model worlds will use."""
    extra = {} if num_uav is None else dict(num_uav=int(num_uav))
    env = common.make_env(city, action_mode=0, max_episode_step=240, emergency_threshold=int(threshold), **extra)
    env.reset()
    table = np.asarray(env._poi_arrival)
    out = dict(city=city, num_uav=None if num_uav is None else int(num_uav), threshold=int(threshold),
               dtype=str(table.dtype))
    out.update(reh_core.table_stats(table))
    world = reh_core.resample_arrivals(table, np.random.default_rng([MODEL_WORLD_SEED, 0, int(threshold), 0]))
    out['model_world_0'] = reh_core.table_stats(world)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['stats'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--city', default='beijing')
    parser.add_argument('--num-uav', type=int, default=None)
    parser.add_argument('--threshold', type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refusing to overwrite output')
    result = arrival_stats(args.city, args.num_uav, args.threshold)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(args.kind, 'written', args.output, flush=True)

"""Territory planner ("variant 1", the rollout alone): a decentralized planner under DRL-UCS's own observations.

Inputs: each UAV's own obs row env.get_obs_agent(u) at the 500 m agent field (decoded here; teammate slots are never
read), its own position / battery / the clock, its own history, and static data (map, no-fly zones, PoI positions and
weights, and, with rates='rowmean', each PoI's mean arrival rate).  No messages.

Offline (static): the cycle baseline's closed tour (greedy 300 m disk cover + TSP, length L) is cut into U arcs of
length L/U at its phase points; every PoI goes to the arc of its nearest tour waypoint, so the territories are a
partition.  UAV u owns arc u.

Online, per UAV, on its own territory only: belief = last collection time (decoded), queue (in view: decoded count and
revealed stamps; hidden stamps by continuity - arrivals happen only at slot stamps, so one extra packet while the PoI
stayed in view is stamped t*TS, and a lone hidden packet left after a collection this step is new; otherwise hidden
packets go to evenly spaced slot stamps after the last known one).  Out of view: last sighting plus arrivals sampled
in the unseen slots.  n_s samples (each = one past fill + one future draw) are averaged in every candidate's value.
Choice = the candidate search and rollout of planners.PRoll (unchanged), restricted to the territory, with a one-UAV
rollout.  Release rule: the target is in view and its queue is empty, or it was collected this step and no packet
known to be older than this slot is left.

rates='rowmean': static mean rates passed in by the runner.  rates='online': own windowed estimate from the UAV's own
sightings, lambda = (sum packets + m * pooled) / (sum slots + m).
test=True (plumbing check only, U = 1, territory = all PoIs): global view, hidden fields / area / emerg / online
rates from the env, original release rule; must equal planners.PRoll at U = 1 bit for bit.
"""
import copy
import math

import numpy as np

import planners as P
import replica as R

PROP = 7  # PoI block length in the obs row


def territories(spec, r_cov=3.0):
    """Static partition: U arcs of the Cycle row's tour (same tour, same phase points); PoI -> arc of the nearest
    waypoint. Returns (owner [N] in 0..U-1, info dict)."""
    cyc = P.Cycle(spec, r_cov=r_cov)
    W, idx, U = cyc.W, list(cyc.idx), spec.U
    nW = len(W)
    assert len(set(idx)) == U, idx
    arc_of_wp = np.empty(nW, np.int64)
    starts = sorted(range(U), key=lambda u: idx[u])
    for j, u in enumerate(starts):
        a, b = idx[u], idx[starts[(j + 1) % U]]
        k = a
        while True:
            arc_of_wp[k] = u
            k = (k + 1) % nW
            if k == b or (U == 1 and k == a):
                break
    d = np.sqrt(((spec.poi[:, None, :] - W[None, :, :]) ** 2).sum(-1))
    owner = arc_of_wp[np.argmin(d, axis=1)]
    seg = np.sqrt(((W - np.roll(W, -1, 0)) ** 2).sum(1))
    arc_len = [float(seg[arc_of_wp == u].sum()) for u in range(U)]
    return owner, {"tour_len": float(seg.sum()), "arc_len": arc_len, "n_wp": nW}


class TerritoryPRoll(P.PRoll):
    def __init__(self, spec, rates="rowmean", rowmean=None, test=False, release="new", seed=0, r_terr=3.0, **kw):
        assert rates in ("rowmean", "online")
        assert release in ("new", "frozen")
        super().__init__(spec, seed=seed, rates="online", **kw)  # frozen fields (H, ncand, every, n_s, R_hop, beta, fol)
        assert self.beta == 0.0 and self.cont == "grate"
        self.rates_src, self.test, self.release = rates, test, release
        if test:
            assert spec.U == 1 and release == "frozen"
        self.rowmean = None if rowmean is None else np.asarray(rowmean, np.float64)
        assert rates != "rowmean" or self.rowmean is not None
        self.rng_b = np.random.default_rng([seed, 2])  # past-slot fills; future draws keep self.rng as in the frozen class
        U, N = spec.U, spec.N
        self.owner, tinfo = territories(spec, r_terr)
        self.terr = [self.owner == u for u in range(U)]
        assert np.all(sum(t.astype(int) for t in self.terr) == 1)  # partition: every PoI has exactly one owner
        # one-UAV rollout engine: the frozen PRoll on a U = 1 view of the same spec, sharing the path memo
        self.spec1 = copy.copy(spec)
        self.spec1.U = 1
        self.roller = P.PRoll(self.spec1, H=self.H, ncand=self.ncand, every=self.every, n_s=self.n_s, R_hop=self.R_hop,
                              beta=self.beta, rates="online", prior_m=self.m, fol=kw.get("fol", "v1"))
        self.roller.router = self.router
        self.roller.cur_terr = np.ones(N, bool)
        self.roller._retarget = self._retarget_terr
        # beliefs (one per UAV, own sightings only)
        self.seen = np.full((U, N), -1, np.int64)
        self.bq = [[[] for _ in range(N)] for _ in range(U)]
        self.bprev = [[-1] * N for _ in range(U)]
        self.blast = np.full((U, N), np.nan)
        self.win = [[dict() for _ in range(N)] for _ in range(U)]
        self.pos_own = np.array(spec.env.config("init_position")[:U], dtype=np.float16)
        self.energy_own = np.full(U, float(spec.E0))
        self.t_obs = -1
        self.fe = None
        self.lam_test = None
        self.got = np.zeros(U, bool)
        self.since = np.zeros(U, np.int64)
        self.holds = []
        self._qb = [0] * U
        fol = kw.get("fol", "v1")
        self.name = "TerrPRoll-%s%s-H%d-c%d-e%d-ns%d-hop%.0f-rel%s%s" % (
            rates, "-TEST" if test else "", self.H, self.ncand, self.every, self.n_s, self.R_hop * 100, release,
            "" if fol == "v1" else "-f" + fol)
        lam_static = self.rowmean if self.rowmean is not None else np.zeros(N)
        self.info = {"terr_n": [int(t.sum()) for t in self.terr], "terr_arc_len": [round(x, 2) for x in tinfo["arc_len"]],
                     "tour_len": round(tinfo["tour_len"], 2),
                     "terr_w_rate": [round(float((spec.wn * lam_static)[t].sum()), 3) for t in self.terr],
                     "tgt_t0": None, "tgt_t10": None}

    # ------------------------------------------------------------------ the only place the env is read
    def observe(self, env):
        t = env.step_count
        if t == self.t_obs:
            return
        self.t_obs = t
        spec = self.spec
        U, N = spec.U, spec.N
        if self.test:
            self.fe = R.from_env(spec, env, exact=False)
            self.lam_test = P.PRoll.lam(self, env)
        for u in range(U):
            o = np.asarray(env.get_obs_agent(u, global_view=self.test), dtype=np.float64)
            assert o.shape[0] == 2 * U + PROP * N + 1
            self.pos_own[u] = (o[2 * u] * spec.MAP_X, o[2 * u + 1] * spec.MAP_Y)  # own slot only
            self.energy_own[u] = float(env.uav_energy[u])
            if self.test:
                assert np.array_equal(self.pos_own[u], np.asarray(env.uav_position[u], dtype=np.float16))
            blk = o[2 * U: 2 * U + PROP * N].reshape(N, PROP)
            vis = np.flatnonzero((blk[:, 0] != 0) | (blk[:, 1] != 0))
            if self.test:
                assert len(vis) == N
            for i in vis:
                self._sight(u, int(i), blk[int(i)], t)

    def _sight(self, u, i, blk, t):
        spec = self.spec
        TS, TOT = spec.TS, spec.TOTAL
        n_q = int(round(blk[2] * 240))
        ct = t * TS - blk[3] * TOT
        collected = ct > 1e-6  # 'never collected' shows t*TS, same as a collection at time 0 (equivalent for AoI)
        st = [int(round(x * TOT)) for x in blk[4:7]]
        nk = max(0, min(n_q, 3) - 1)
        known = st[1:1 + nk]
        just = collected and ct >= (t - 1) * TS - 1e-6  # collected during the step that ended at t
        old_q = self.bq[u][i]
        if n_q >= 1:
            prev = st[0] if collected else -1
        else:
            prev = max([self.bprev[u][i]] + list(old_q)) if collected else -1
            if collected and prev < 0:
                prev = int(math.floor(ct / TS)) * TS
        if n_q == 0:
            q = []
        elif just and n_q == 1:
            q = [t * TS]  # lone hidden packet after a collection: the new arrival of this slot
        elif self.seen[u, i] == t - 1 and not just and n_q in (len(old_q), len(old_q) + 1):
            q = list(old_q) + ([t * TS] if n_q == len(old_q) + 1 else [])  # stayed in view: only slot-stamp arrivals
            q[:nk] = known
        else:  # hidden packets: expected uniform order statistics in (lo, t*TS], on distinct slot stamps
            lo = known[-1] if known else prev  # exact: a revealed stamp, the revealed predecessor, or -1
            nh = n_q - nk
            base = int(math.floor(lo / TS))  # last slot that cannot hold a hidden packet
            a = t - base  # slots available for the hidden packets (>= nh, one arrival per slot)
            assert a >= nh, (i, t, lo, n_q, nk)
            if a == nh:
                slots = list(range(base + 1, t + 1))
            else:
                slots = [base + int(math.ceil((j + 1) * a / (nh + 1))) for j in range(nh)]
            q = list(known) + [s_ * TS for s_ in slots]
        last = ct if collected else np.nan
        if self.test:
            fe = self.fe
            assert n_q == len(fe.q[i]) and known == list(fe.q[i][:nk]), (i, n_q, known, fe.q[i])
            assert n_q == 0 or prev == fe.prev[i], (i, prev, fe.prev[i])
            if collected:
                assert abs(fe.last[i] - ct) < 1e-6, (i, ct, fe.last[i])
            else:
                assert np.isnan(fe.last[i]) or fe.last[i] == 0, (i, fe.last[i])
            q, prev, last = list(fe.q[i]), fe.prev[i], fe.last[i]
        self.seen[u, i] = t
        self.bq[u][i] = q
        self.bprev[u][i] = prev
        self.blast[u, i] = last
        key = round(ct, 3) if collected else -1.0
        n_in = n_q - (sum(1 for a in known if a <= ct) if collected else 0)
        sl = (t - int(math.floor(ct / TS))) if collected else t + 1
        self.win[u][i][key] = (n_in, sl)

    # ------------------------------------------------------------------ beliefs -> planner inputs
    def _lam(self, u):
        if self.test:
            return self.lam_test
        if self.rates_src == "rowmean":
            return self.rowmean
        n = np.array([sum(c for c, _ in w.values()) for w in self.win[u]], np.float64)
        sl = np.array([sum(s for _, s in w.values()) for w in self.win[u]], np.float64)
        pooled = n.sum() / sl.sum() if sl.sum() > 0 else 0.0
        return (n + self.m * pooled) / (sl + self.m)

    def _state(self, u, t, lam):
        spec = self.spec
        s = R.State.__new__(R.State)
        s.t, s.done, s.exact = t, False, False
        s.upos = np.array([self.pos_own[u]], dtype=np.float16)
        s.energy = np.array([self.energy_own[u]], dtype=np.float64)
        s.last = self.blast[u].copy()
        s.q, s.prev = [], []
        for i in range(spec.N):
            q = list(self.bq[u][i])
            if self.seen[u, i] < t:  # slots not seen since the last sighting (all slots if never seen)
                first = int(self.seen[u, i]) + 1
                hits = np.flatnonzero(self.rng_b.random(t - first + 1) < lam[i])
                q.extend(int((first + h) * spec.TS) for h in hits)
            s.q.append(q)
            s.prev.append(self.bprev[u][i])
        if self.test:
            fe = self.fe
            s.area, s.emerg, s.em_list, s.e_used = fe.area.copy(), fe.emerg.copy(), fe.em_list, fe.e_used.copy()
            s.n_coll, s.n_arr = fe.n_coll, fe.n_arr
        else:  # constant across candidates
            s.area, s.emerg, s.em_list = np.zeros(spec.N), np.zeros(spec.N, np.int64), 0.0
            s.e_used, s.n_coll, s.n_arr = np.zeros(1), 0, 0
        s.aoi_lists = None
        return s

    def _retarget_terr(self, s, tgt, u):
        """Rollout re-targeting (frozen _retarget's rule) restricted to the planned UAV's territory."""
        sc = P.grate(self.spec1, s, s.upos[u])
        sc[~self.roller.cur_terr] = -np.inf
        others = [tgt[k] for k in range(self.spec1.U) if k != u and tgt[k] >= 0]
        sc[others] = -np.inf
        return int(np.argmax(sc))

    def decide(self, t):
        spec = self.spec
        if t % self.every == 0:
            self.need[:] = True
        if not self.need.any():
            return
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
            sc = P.grate(self.spec1, states[0], states[0].upos[0])
            sc[~self.terr[u]] = -np.inf
            cands = np.argsort(-sc, kind="stable")[: self.ncand]
            cands = cands[np.isfinite(sc[cands])]
            vals = []
            for c in cands:
                tg = np.array([c], np.int64)
                vals.append(np.mean([self.roller.rollout(s, tg, cols, n_tot_est)
                                     for s, cols in zip(states, cols_list)]))
            new = int(cands[int(np.argmin(vals))])
            if new != self.tgt[u]:  # a target is held from the switch to it until the switch away from it
                if self.tgt[u] >= 0:
                    self.holds.append(int(self.since[u]))
                self.since[u] = 0
            self.tgt[u] = new
            self.need[u] = False
            self.n_dec += 1

    # ------------------------------------------------------------------ interface used by the runner
    def act(self, env, obs):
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
        return [self._fol(spec, self.router, self.pos_own[u], self.router.poi_aim[self.tgt[u]], self.R_hop,
                          lambda a, u=u: av[u][a] == 1) for u in range(spec.U)]

    def after_step(self, env):
        self.observe(env)
        t = self.t_obs
        spec = self.spec
        ap = self.router.poi_aim
        for u in range(spec.U):
            i = self.tgt[u]
            if self.seen[u, i] != t:
                continue  # target not in own view
            q = self.bq[u][i]
            if self.release == "frozen":  # test mode: the frozen rule (equivalent to it under full information)
                left = len(q) > 0 and q[0] < t * spec.TS
                near = math.hypot(ap[i, 0] - float(self.pos_own[u][0]), ap[i, 1] - float(self.pos_own[u][1])) < 1.5
                if (not left) and (self._qb[u] > 0 or near):
                    self.need[u] = True
                continue
            just = (not np.isnan(self.blast[u, i])) and self.blast[u, i] >= (t - 1) * spec.TS - 1e-6
            older = len(q) > 0 and q[0] < t * spec.TS
            if len(q) == 0 or (just and not older):
                self.need[u] = True

    def finish(self):
        self.info["hold_mean"] = round(float(np.mean(self.holds)), 2) if self.holds else None
        self.info["n_switch"] = len(self.holds)
        self.info["n_dec"] = self.n_dec

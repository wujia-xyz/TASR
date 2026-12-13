"""Rollout planner (P-roll), path follower and the open-loop cycle baseline on the lean replica.

Both act in the released env (action_mode 0) through the same path follower and respect the env's availability mask.
P-roll:
  - each UAV holds a target PoI; it re-picks when the target is served or every `every` slots;
  - candidates = top `ncand` PoIs by the G-rate score w (A + tau) / (tau + 1) (others' targets excluded);
  - each candidate is scored by an H-slot rollout of the replica (others keep their targets, then G-rate),
    objective = the env's own kappa accounting closed at the rollout end (+ optional collection weight beta);
  - future arrivals in rollouts are sampled from estimated rates (common random numbers across candidates).
The planner reads a snapshot of the current env state (replica.from_env) and the arrival counts so far;
it never reads the arrival table, except in the 'rowmean' variant (each PoI's mean rate, a static input).
The territory planner of TASR (planners_dec) uses this rollout with one UAV per territory.
"""
import math

import numpy as np

import replica as R

HOP = 4.0  # map units per 400 m hop


# ---------------------------------------------------------------- obstacle-aware aim point
class Router:
    def __init__(self, spec, margin=0.5):
        self.spec = spec
        polys = [np.array(vec, dtype=np.float64) for vec, *_ in spec.obst]
        self.polys = polys
        E = []
        for P in polys:
            for k in range(4):
                E.append((P[k], P[(k + 1) % 4]))
        self.E0 = np.array([e[0] for e in E])  # [M,2]
        self.E1 = np.array([e[1] for e in E])
        nodes = []
        for P in polys:
            c = P.mean(0)
            for v in P:
                d = v - c
                n = v + d / np.linalg.norm(d) * margin
                n = np.clip(n, [0.05, 0.05], [spec.MAP_X - 0.05, spec.MAP_Y - 0.05])
                if not any(self._inside(n, Q) for Q in polys):
                    nodes.append(n)
        self.nodes = np.array(nodes)
        K = len(self.nodes)
        self.ND = np.full((K, K), np.inf)
        for a in range(K):
            for b in range(a + 1, K):
                if self.visible(self.nodes[a], self.nodes[b]):
                    self.ND[a, b] = self.ND[b, a] = np.linalg.norm(self.nodes[a] - self.nodes[b])
        # aim point per PoI: the PoI itself, or (PoI inside a no-fly polygon) the nearest outside point + margin
        self.poi_aim = spec.poi.copy()
        self.inside = np.zeros(spec.N, bool)
        for i in range(spec.N):
            for P in polys:
                if self._inside(spec.poi[i], P):
                    self.inside[i] = True
                    self.poi_aim[i] = self._exit_point(spec.poi[i], P, margin=0.3)
                    break
        # caches for the v2 follower: exact keys (float16 position bytes, float64 target bytes)
        self.memo, self.dg_cache, self.mv_cache = {}, {}, {}
        self.n_illegal = 0

    def _exit_point(self, p, P, margin):
        best, bd = None, np.inf
        c = P.mean(0)
        for k in range(4):
            a, b = P[k], P[(k + 1) % 4]
            e = b - a
            t = np.clip(np.dot(p - a, e) / np.dot(e, e), 0.0, 1.0)
            q = a + t * e
            nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            if np.dot(nrm, q - c) < 0:
                nrm = -nrm
            cand = np.clip(q + nrm * margin, [0.05, 0.05], [self.spec.MAP_X - 0.05, self.spec.MAP_Y - 0.05])
            d = np.linalg.norm(cand - p)
            if d < bd and not any(self._inside(cand, Q) for Q in self.polys):
                best, bd = cand, d
        return best if best is not None else p

    @staticmethod
    def _inside(p, P):
        s = None
        for k in range(4):
            a, b = P[k], P[(k + 1) % 4]
            c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            if s is None:
                s = c > 0
            elif (c > 0) != s:
                return False
        return True

    def visible(self, a, b):
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
        d = b - a
        e = self.E1 - self.E0
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        w = self.E0 - a
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
            s = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
        hit = (np.abs(den) > 1e-12) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
        if hit.any():
            return False
        m = (a + b) / 2
        return not any(self._inside(m, P) for P in self.polys)

    def aim(self, p, g, reach=1.0):
        """Next point to fly to: g if visible, else the first corner node of the shortest visibility-graph path that
        is not already within `reach` of p (a node within reach counts as reached)."""
        if len(self.nodes) == 0 or self.visible(p, g):
            return g
        K = len(self.nodes)
        dist = np.full(K, np.inf)
        pred = np.full(K, -2)
        near = np.hypot(self.nodes[:, 0] - p[0], self.nodes[:, 1] - p[1]) < reach
        for k in range(K):
            if near[k] or self.visible(p, self.nodes[k]):
                dist[k] = np.linalg.norm(self.nodes[k] - p); pred[k] = -1
        done = np.zeros(K, bool)
        best, best_k = np.inf, -1
        while True:
            cand = np.where(done, np.inf, dist)
            k = int(np.argmin(cand))
            if not np.isfinite(cand[k]):
                break
            done[k] = True
            if self.visible(self.nodes[k], g):
                tot = dist[k] + np.linalg.norm(g - self.nodes[k])
                if tot < best:
                    best, best_k = tot, k
            nd = dist[k] + self.ND[k]
            upd = nd < dist
            dist[upd] = nd[upd]; pred[upd] = k
        if best_k < 0:
            return g
        path = [best_k]
        while pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        path.reverse()
        for k in path:
            if not near[k]:
                return self.nodes[k]
        return g

    # ------------------------------------------------------------ v2 follower helpers
    def vis_many(self, A, B):
        """visible(a, b) for every pair of A [n,2] x B [m,2] -> [n,m] bool (same arithmetic as visible())."""
        A = np.asarray(A, np.float64)
        B = np.asarray(B, np.float64)
        e = self.E1 - self.E0  # [M,2]
        d = B[None, :, :] - A[:, None, :]  # [n,m,2]
        w = self.E0[None, :, :] - A[:, None, :]  # [n,M,2]
        den = d[:, :, None, 0] * e[None, None, :, 1] - d[:, :, None, 1] * e[None, None, :, 0]  # [n,m,M]
        tn = (w[:, :, 0] * e[None, :, 1] - w[:, :, 1] * e[None, :, 0])[:, None, :]  # [n,1,M]
        sn = w[:, None, :, 0] * d[:, :, None, 1] - w[:, None, :, 1] * d[:, :, None, 0]  # [n,m,M]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = tn / den
            s = sn / den
        hit = (np.abs(den) > 1e-12) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
        ok = ~hit.any(-1)
        mid = (A[:, None, :] + B[None, :, :]) / 2  # [n,m,2]
        for P in self.polys:
            a, b = P, np.roll(P, -1, 0)
            c = (b[:, 0] - a[:, 0]) * (mid[..., None, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (mid[..., None, 0] - a[:, 0])
            pos = c > 0
            ok &= ~(pos.all(-1) | (~pos).all(-1))
        return ok

    def _dg(self, g):
        """Shortest visibility-graph path length from every node to target g (inf if none)."""
        kb = g.tobytes()
        D = self.dg_cache.get(kb)
        if D is None:
            K = len(self.nodes)
            vg = self.vis_many(self.nodes, g[None, :])[:, 0]
            D = np.where(vg, np.hypot(self.nodes[:, 0] - g[0], self.nodes[:, 1] - g[1]), np.inf)
            done = np.zeros(K, bool)
            while True:
                cand = np.where(done, np.inf, D)
                k = int(np.argmin(cand))
                if not np.isfinite(cand[k]):
                    break
                done[k] = True
                D = np.minimum(D, D[k] + self.ND[k])
            self.dg_cache[kb] = D
        return D

    def phi(self, Q, g):
        """Remaining path length from each point of Q [n,2] to g: straight line if visible, else via a visible node."""
        Q = np.asarray(Q, np.float64)
        direct = np.hypot(Q[:, 0] - g[0], Q[:, 1] - g[1])
        if len(self.nodes) == 0:
            return direct
        D = self._dg(g)
        V = self.vis_many(Q, np.vstack([self.nodes, g[None, :]]))  # [n,K+1]
        dq = np.hypot(Q[:, None, 0] - self.nodes[None, :, 0], Q[:, None, 1] - self.nodes[None, :, 1])
        via = np.where(V[:, :-1], dq + D[None, :], np.inf).min(1)
        return np.where(V[:, -1], direct, via)

    def moves(self, p16):
        """Usable actions at a float16 position: [(a, landing)] for a = 1..12 in ascending order, with the env mask
        open and the step's own obstacle test passed."""
        kb = p16.tobytes()
        mv = self.mv_cache.get(kb)
        if mv is None:
            spec = self.spec
            mv = []
            for a in range(1, spec.A):
                if spec.avail(p16, a):
                    r = land(spec, p16, a)
                    if r is not None:
                        mv.append((a, r))
            if len(self.mv_cache) > 2_000_000:
                self.mv_cache.clear()
            self.mv_cache[kb] = mv
        return mv

    def search(self, p16, g, D, zone=None):
        """Rule 2 of the v2 follower: shortest sequence of usable 150 m moves (depth <= D) ending < 1.0 from g. Breadth-first,
        actions ascending, positions deduplicated (first visit kept), pruned when out of reach in the remaining depth
        and (v3) when a position is >= zone from g. Returns the first action (goal ties: closest to g, then
        first found) or None."""
        frontier = [(p16, 0)]
        seen = {p16.tobytes()}
        for depth in range(1, D + 1):
            rad = (D - depth) * 1.5 + 1.0 + 0.25  # 0.25: float16 rounding slack over up to 4 steps
            nxt, goals = [], []
            for q, first in frontier:
                for a, r in self.moves(q):
                    if a > 8:
                        break  # 9..12 are the 400 m hops
                    kb = r.tobytes()
                    if kb in seen:
                        continue
                    seen.add(kb)
                    dr = math.hypot(g[0] - float(r[0]), g[1] - float(r[1]))
                    if dr > rad or (zone is not None and dr >= zone):
                        continue
                    f = first or a
                    if dr < 1.0:
                        goals.append((dr, len(goals), f))
                    nxt.append((r, f))
            if goals:
                return min(goals)[2]
            frontier = nxt
        return None


def land(spec, p16, a):
    """Landing point of action a from float16 position p16, exactly as replica.step moves a UAV (float64 add,
    float16 store); None if the step's own obstacle/border test blocks it."""
    dx, dy = spec.table[a]
    nxt = p16 + [dx, dy]
    if spec.judge(p16, (nxt[0], nxt[1])):
        return None
    return np.array(nxt, dtype=np.float16)


FOLLOW_D = 4  # v2 / v3 search depth


def follow_v2(spec, router, prow, target, R_hop, legal):
    """v2 follower: depends only on (position, target); cannot cycle."""
    return _follow_cached(spec, router, prow, target, R_hop, legal, "v2")


def follow_v3(spec, router, prow, target, R_hop, legal):
    """v3 follower (TASR): v2 with the search only inside R_hop and never leaving it; cannot cycle."""
    return _follow_cached(spec, router, prow, target, R_hop, legal, "v3")


def _follow_cached(spec, router, prow, target, R_hop, legal, ver):
    p16 = np.array([prow[0], prow[1]], dtype=np.float16)
    g = np.asarray(target, np.float64)
    key = (ver, p16.tobytes(), g.tobytes(), R_hop)
    a = router.memo.get(key)
    if a is None:
        a = _follow_v2(spec, router, p16, g, R_hop, ver)
        if len(router.memo) > 1_000_000:
            router.memo.clear()
        router.memo[key] = a
    if a != 0 and not legal(a):  # cannot happen while the env mask equals spec.avail (replica tests: 0 mismatches)
        router.n_illegal += 1
        return 0
    return a


def _follow_v2(spec, router, p16, g, R_hop, ver="v2"):
    d = math.hypot(g[0] - float(p16[0]), g[1] - float(p16[1]))
    mv = router.moves(p16)
    if d < 1.0:  # rule 1: closest landing among hover and 150 m moves, strictly closer to move
        best, bd = 0, d
        for a, r in mv:
            if a > 8:
                break
            dr = math.hypot(g[0] - float(r[0]), g[1] - float(r[1]))
            if dr < bd:
                best, bd = a, dr
        return best
    if ver == "v2":
        if d <= FOLLOW_D * 1.5 + 1.0:  # v2 rule 2: shortest 150 m sequence into the 1.0 disc
            a = router.search(p16, g, FOLLOW_D)
            if a is not None:
                return a
    elif d < R_hop:  # v3 rule 2: same search, only inside R_hop and pruned at R_hop
        a = router.search(p16, g, FOLLOW_D, zone=R_hop)
        if a is not None:
            return a
    # rule 3: strict descent of the remaining path length; hops only while it is >= R_hop
    phi0 = float(router.phi(p16.astype(np.float64)[None, :], g)[0])
    cand = [(a, r) for a, r in mv if a <= 8 or phi0 >= R_hop]
    if not cand:
        return 0
    ph = router.phi(np.array([r for _, r in cand], np.float64), g)
    k = int(np.argmin(ph))
    return cand[k][0] if ph[k] < phi0 - 1e-9 else 0


def follow(spec, router, prow, target, R_hop, legal):
    """Action toward `target` (map units): hops allowed when the aim point is >= R_hop away, else hover / 150 m."""
    p = np.array([float(prow[0]), float(prow[1])])
    g = router.aim(p, np.asarray(target, np.float64))
    d_aim = math.hypot(g[0] - p[0], g[1] - p[1])
    acts = range(spec.A) if d_aim >= R_hop else range(9)
    order = sorted(acts, key=lambda a: (math.hypot(g[0] - p[0] - spec.table[a][0], g[1] - p[1] - spec.table[a][1]), a))
    if d_aim > 1.0:  # never hover-lock while the aim point is still away
        order = [a for a in order if a != 0] + [0]
    for a in order:
        if legal(a):
            return a
    return 0


# ---------------------------------------------------------------- G-rate score
def grate(spec, s, prow):
    age = np.where(np.isnan(s.last), s.t * spec.TS, s.t * spec.TS - s.last) / spec.TS  # slots since last collection
    dh = np.hypot(spec.poi[:, 0] - float(prow[0]), spec.poi[:, 1] - float(prow[1]))
    tau = dh / HOP
    return spec.wn * (age + tau) / (tau + 1.0)


def served(spec, s, u, i, qlen_before, aim_pt):
    """Target served in the slot just stepped: no packet that arrived before the slot end is left (packets stamped
    at the slot end are new arrivals and cannot be collected in that slot)."""
    q = s.q[i]
    if len(q) > 0 and q[0] < s.t * spec.TS:
        return False
    if qlen_before > 0:
        return True
    return math.hypot(aim_pt[i, 0] - float(s.upos[u][0]), aim_pt[i, 1] - float(s.upos[u][1])) < 1.5


# ---------------------------------------------------------------- Cycle (open loop, static information)
def greedy_cover(P, r):
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    unc = np.ones(len(P), bool)
    centres = []
    while unc.any():
        cov = ((D <= r) & unc[None, :]).sum(1)
        c = int(np.argmax(cov))
        centres.append(c)
        unc &= ~(D[c] <= r)
    return np.array(centres)


def tsp_tour(P, start=None):
    """Closed tour by nearest neighbour + 2-opt."""
    n = len(P)
    if n <= 2:
        return list(range(n))
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    cur = int(np.argmin(((P - (start if start is not None else P.mean(0))) ** 2).sum(1)))
    order, left = [cur], set(range(n)) - {cur}
    while left:
        l = np.array(sorted(left))
        cur = int(l[np.argmin(D[cur, l])])
        order.append(cur); left.remove(cur)
    order = np.array(order)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = order[i], order[i + 1]
            j = np.arange(i + 2, n)
            if len(j) == 0:
                continue
            c, d = order[j], order[(j + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            if i == 0:
                delta[j == n - 1] = 0.0
            m = int(np.argmin(delta))
            if delta[m] < -1e-9:
                jj = j[m]
                order[i + 1:jj + 1] = order[i + 1:jj + 1][::-1]
                improved = True
    return list(order)


class Cycle:
    """Shared form: one closed tour over a disk cover of the PoIs, UAVs spaced L/U apart;
    each UAV first flies to its phase point, then follows the tour. No runtime state is read."""

    def __init__(self, spec, r_cov=3.0, R_hop=4.0, r_adv=1.0, fol="v1"):
        self.spec, self.R_hop, self.r_adv = spec, R_hop, r_adv
        self._fol = {"v1": follow, "v2": follow_v2, "v3": follow_v3}[fol]
        self.router = Router(spec)
        W = self.router.poi_aim[greedy_cover(spec.poi, r_cov)]
        start = np.array(spec.env.config("init_position")[0], np.float64)
        order = tsp_tour(W, start)
        self.W = W[order]
        seg = np.sqrt(((self.W - np.roll(self.W, -1, 0)) ** 2).sum(1))
        arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.L = float(seg.sum())
        self.idx = [int(np.argmin(np.abs(arc - u * self.L / spec.U))) for u in range(spec.U)]
        self.name = "Cycle-shared-r%.0f" % (r_cov * 100) + ("" if fol == "v1" else "-f" + fol)
        self.since = [0] * spec.U
        self.info = {"waypoints": len(W), "tour_km": self.L / 10}

    def act(self, env, obs):
        av = np.asarray(obs["available_actions"])
        acts = []
        for u in range(self.spec.U):
            p = env.uav_position[u]
            w = self.W[self.idx[u]]
            self.since[u] += 1
            if math.hypot(w[0] - float(p[0]), w[1] - float(p[1])) < self.r_adv or self.since[u] > 15:
                self.idx[u] = (self.idx[u] + 1) % len(self.W)
                w = self.W[self.idx[u]]
                self.since[u] = 0
            acts.append(self._fol(self.spec, self.router, p, w, self.R_hop, lambda a, u=u: av[u][a] == 1))
        return acts

    def after_step(self, env):
        pass


# ---------------------------------------------------------------- P-roll (ported)
class PRoll:
    def __init__(self, spec, H=60, ncand=8, every=10, n_s=1, R_hop=4.0, beta=0.0, rates="online", prior_m=10.0,
                 seed=0, rowmean=None, true_table=None, cont="grate", r_cov_cont=3.0, fol="v1"):
        self.spec, self.H, self.ncand, self.every, self.n_s = spec, H, ncand, every, n_s
        self.R_hop, self.beta, self.rates, self.m = R_hop, beta, rates, prior_m
        self.rng = np.random.default_rng(seed)
        self._fol = {"v1": follow, "v2": follow_v2, "v3": follow_v3}[fol]  # path follower: v1 original, v2, v3 (TASR)
        self.router = Router(spec)
        self.tgt = np.full(spec.U, -1, np.int64)
        self.need = np.ones(spec.U, bool)
        self.rowmean = rowmean  # only for the labelled 'rowmean' variant
        self.true_table = true_table  # only for the labelled privileged 'truecols' diagnostic
        self.cont = cont  # in-rollout continuation: 'grate' (TASR) or 'cycle'
        if cont == "cycle":
            self.cyc = Cycle(spec, r_cov=r_cov_cont)  # same tour as the Cycle row
        self.name = "P-roll-H%d-c%d-e%d-ns%d-hop%.0f-b%g-%s" % (H, ncand, every, n_s, R_hop * 100, beta, rates)
        if cont == "cycle":
            self.name += "-contcycle-r%.0f" % (r_cov_cont * 100)
        if fol != "v1":
            self.name += "-f" + fol
        self.denom = spec.N * spec.TOTAL * spec.TS
        self.n_dec = 0

    # rates the planner may use
    def lam(self, env):
        if self.rates == "truecols":
            return np.zeros(self.spec.N)
        if self.rates == "rowmean":
            return self.rowmean
        n = np.array([len(a) - 1 for a in env.poi_arrive_time], np.float64)  # arrivals seen in slots 0..t
        t1 = env.step_count + 1
        pooled = n.sum() / (self.spec.N * t1)
        return (n + self.m * pooled) / (t1 + self.m)

    def _retarget(self, s, tgt, u):
        sc = grate(self.spec, s, s.upos[u])
        others = [tgt[k] for k in range(self.spec.U) if k != u and tgt[k] >= 0]
        sc[others] = -np.inf
        return int(np.argmax(sc))

    def rollout(self, s0, tgt0, cols, n_tot_est):
        if self.cont == "cycle":
            return self.rollout_cycle(s0, tgt0, cols, n_tot_est)
        spec = self.spec
        s = s0.copy()
        tgt = tgt0.copy()
        for u in range(spec.U):
            if tgt[u] < 0:
                tgt[u] = self._retarget(s, tgt, u)
        for h in range(len(cols)):
            acts = [self._fol(spec, self.router, s.upos[u], self.router.poi_aim[tgt[u]], self.R_hop,
                           lambda a, u=u: spec.avail(s.upos[u], a)) for u in range(spec.U)]
            qb = [len(s.q[tgt[u]]) for u in range(spec.U)]
            R.step(spec, s, acts, cols[h])
            if s.done:
                break
            for u in range(spec.U):
                if served(spec, s, u, tgt[u], qb[u], self.router.poi_aim):
                    tgt[u] = -1
            for u in range(spec.U):
                if tgt[u] < 0:
                    tgt[u] = self._retarget(s, tgt, u)
        end_time = spec.TOTAL if s.done else s.t * spec.TS
        J = R.kappa_num(spec, s, end_time) / self.denom
        if self.beta:
            J += self.beta * 100.0 * sum(len(x) for x in s.q) / n_tot_est
        return J

    def rollout_cycle(self, s0, tgt0, cols, n_tot_est):
        """'cycle' continuation: targets are kept until served; a UAV without a target joins the tour at the waypoint nearest to
        its position (ties -> lower tour index) and follows it with the Cycle row's rules (advance when < r_adv or
        after 15 slots). No re-targeting inside the rollout."""
        spec, W, r_adv = self.spec, self.cyc.W, self.cyc.r_adv
        s = s0.copy()
        tgt = tgt0.copy()
        idx = [-1] * spec.U
        since = [0] * spec.U

        def join(u):
            p = s.upos[u]
            d = np.hypot(W[:, 0] - float(p[0]), W[:, 1] - float(p[1]))
            idx[u] = int(np.argmin(d))
            since[u] = 0

        for u in range(spec.U):
            if tgt[u] < 0:
                join(u)
        for h in range(len(cols)):
            acts = []
            for u in range(spec.U):
                if tgt[u] >= 0:
                    aim = self.router.poi_aim[tgt[u]]
                else:
                    since[u] += 1
                    w = W[idx[u]]
                    p = s.upos[u]
                    if math.hypot(w[0] - float(p[0]), w[1] - float(p[1])) < r_adv or since[u] > 15:
                        idx[u] = (idx[u] + 1) % len(W)
                        since[u] = 0
                        w = W[idx[u]]
                    aim = w
                acts.append(self._fol(spec, self.router, s.upos[u], aim, self.R_hop, lambda a, u=u: spec.avail(s.upos[u], a)))
            qb = [len(s.q[tgt[u]]) if tgt[u] >= 0 else 0 for u in range(spec.U)]
            R.step(spec, s, acts, cols[h])
            if s.done:
                break
            for u in range(spec.U):
                if tgt[u] >= 0 and served(spec, s, u, tgt[u], qb[u], self.router.poi_aim):
                    tgt[u] = -1
                    join(u)
        end_time = spec.TOTAL if s.done else s.t * spec.TS
        J = R.kappa_num(spec, s, end_time) / self.denom
        if self.beta:
            J += self.beta * 100.0 * sum(len(x) for x in s.q) / n_tot_est
        return J

    def decide(self, env):
        spec = self.spec
        t = env.step_count
        if t % self.every == 0:
            self.need[:] = True
        if not self.need.any():
            return
        s = R.from_env(spec, env, exact=False)
        lam = self.lam(env)
        steps = min(self.H, spec.T - t)
        n_tot_est = s.n_arr + float(lam.sum()) * (spec.T - 1 - t)
        if self.rates == "truecols":  # privileged diagnostic: true future columns
            z = np.zeros(spec.N, np.int64)
            cols_list = [np.stack([self.true_table[:, t + 1 + h] if t + 1 + h < spec.T else z for h in range(steps)])]
        else:
            draws = [self.rng.random((steps, spec.N)) for _ in range(self.n_s)]
            cols_list = [(d < lam[None, :]).astype(np.int64) for d in draws]
        for u in range(spec.U):
            if not self.need[u]:
                continue
            others = self.tgt.copy(); others[u] = -1
            sc = grate(spec, s, s.upos[u])
            taken = others[others >= 0]
            sc[taken] = -np.inf
            cands = np.argsort(-sc, kind="stable")[: self.ncand]
            cands = cands[np.isfinite(sc[cands])]
            vals = []
            for c in cands:
                tg = others.copy(); tg[u] = c
                vals.append(np.mean([self.rollout(s, tg, cols, n_tot_est) for cols in cols_list]))
            self.tgt[u] = int(cands[int(np.argmin(vals))])
            self.need[u] = False
            self.n_dec += 1

    def act(self, env, obs):
        self.decide(env)
        av = np.asarray(obs["available_actions"])
        self._qb = [len(env.poi_value[self.tgt[u]]) for u in range(self.spec.U)]
        return [self._fol(self.spec, self.router, env.uav_position[u], self.router.poi_aim[self.tgt[u]], self.R_hop,
                       lambda a, u=u: av[u][a] == 1) for u in range(self.spec.U)]

    def after_step(self, env):
        spec = self.spec
        for u in range(spec.U):
            i = self.tgt[u]
            ap = self.router.poi_aim
            q = env.poi_value[i]
            left = len(q) > 0 and q[0] < env.step_count * spec.TS
            if (not left) and (self._qb[u] > 0 or math.hypot(
                    ap[i, 0] - float(env.uav_position[u][0]), ap[i, 1] - float(env.uav_position[u][1])) < 1.5):
                self.need[u] = True

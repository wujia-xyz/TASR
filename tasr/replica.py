"""Lean replica of the released EnvUCS dynamics (BIT-MCS/DRL-UCS-AoI-Threshold @ ca57bb8), action_mode 0.

Mirrors env_ucs.EnvUCS.step operation by operation (same dtypes: float16 UAV positions, float16 mask arithmetic),
without observations, torch preprocessing or logging. Per PoI it keeps the queue (arrival times of uncollected
packets) and `prev` = arrival time of the packet just before the queue head (-1 at start), which is all the env's
y_n / t_n accounting needs.

Arrivals are passed in per step as a 0/1 column, so the same class serves the exactness test (true column) and the
planner (sampled columns; the planner never sees the arrival table).
"""
import math

import numpy as np

import c1_common  # noqa: F401  (puts the repo on sys.path, patches data paths)
from adept.env.env_ucs.util.utils import IsIntersec


class Spec:
    """Static data copied from a released env instance."""

    def __init__(self, env):
        assert env.ACTION_MODE == 0
        self.env = env  # only for the exact scalar helper _get_data_rate
        self.U, self.N = env.NUM_UAV, env.POI_NUM
        self.MAP_X, self.MAP_Y = env.MAP_X, env.MAP_Y
        self.SCALE, self.TS, self.V = env.SCALE, env.TIME_SLOT, env.UAV_SPEED
        self.T, self.TOTAL = env.MAX_EPISODE_STEP, env.TOTAL_TIME
        self.Pf, self.Ph = env.Power_flying, env.Power_hovering
        self.E0, self.EPS = env.INITIAL_ENERGY, env.EPSILON
        self.CR, self.UPD, self.RT = env.COLLECT_RANGE, env.UPDATE_NUM, env.RATE_THRESHOLD
        self.AMT, self.WM, self.BAR = env.USER_DATA_AMOUNT, env.WEIGHTED_MODE, env.EMERGENCY_BAR
        self.poi = np.array(env.poi_position[0], dtype=np.float64)  # [N,2], map units
        self.poi100 = self.poi * self.SCALE  # same op as pos1[0] * self.SCALE (float64)
        self.w = np.array(env._poi_weight, dtype=np.float64)
        self.wn = self.w / np.mean(self.w)  # summary_info's poi_weights
        self.em_coef = 480 * self.TS * 1000 / (self.TS * self.N)
        self.table = [env._get_vector_by_action(a) for a in range(env.ACTION_ROOT)]
        self.A = env.ACTION_ROOT
        self.obst = []
        for o in env.OBSTACLE:
            vec = [[o[0], o[1]], [o[2], o[3]], [o[4], o[5]], [o[6], o[7]]]
            xs, ys = [v[0] for v in vec], [v[1] for v in vec]
            self.obst.append((vec, min(xs), max(xs), min(ys), max(ys)))
        # per-action move distance and energy (same expressions as _cal_uav_next_pos / _cal_energy_consuming)
        self.dist, self.ecost = [], []
        for dx, dy in self.table:
            distance = np.sqrt(np.power(dx * self.SCALE, 2) + np.power(dy * self.SCALE, 2))
            moving_time = distance / self.V
            hover_time = self.TS - moving_time
            self.dist.append(distance)
            self.ecost.append(self.Pf * moving_time + self.Ph * hover_time)

    # ------------------------------------------------------------------ geometry (exact copies)
    def judge(self, cur, nxt):
        """env._judge_obstacle for action_mode 0. Obstacle bbox prefilter is exact w.r.t. IsIntersec's own test."""
        if cur is not None:
            sx0, sx1 = min(cur[0], nxt[0]), max(cur[0], nxt[0])
            sy0, sy1 = min(cur[1], nxt[1]), max(cur[1], nxt[1])
            for vec, ox0, ox1, oy0, oy1 in self.obst:
                if sx1 < ox0 or ox1 < sx0 or sy1 < oy0 or oy1 < sy0:
                    continue
                if IsIntersec(cur, nxt, vec[0], vec[1]):
                    return True
                if IsIntersec(cur, nxt, vec[1], vec[2]):
                    return True
                if IsIntersec(cur, nxt, vec[2], vec[3]):
                    return True
                if IsIntersec(cur, nxt, vec[3], vec[0]):
                    return True
        if (0 <= nxt[0] <= self.MAP_X) and (0 <= nxt[1] <= self.MAP_Y):
            return False
        return True

    def avail(self, upos_row, a):
        """env.get_avail_agent_actions entry for one action (float16 arithmetic, as in the env)."""
        temp_x, temp_y = upos_row
        dx, dy = self.table[a]
        return not self.judge((temp_x, temp_y), (dx + temp_x, dy + temp_y))

    def avail_all(self, upos_row):
        return np.array([1 if self.avail(upos_row, a) else 0 for a in range(self.A)])

    def dist_all(self, upos_row):
        """env._cal_distance(poi_position, uav_position) for every PoI, vectorised."""
        ux = upos_row[0] * self.SCALE  # float16 * int -> float16, as in the env
        uy = upos_row[1] * self.SCALE
        return np.sqrt(np.power(self.poi100[:, 0] - ux, 2) + np.power(self.poi100[:, 1] - uy, 2) + np.power(100, 2))


class State:
    """Snapshot of everything the dynamics and the five metrics depend on."""

    __slots__ = ("t", "upos", "energy", "q", "prev", "last", "area", "emerg", "em_list", "e_used",
                 "n_coll", "n_arr", "done", "aoi_lists", "exact")

    def copy(self):
        s = State.__new__(State)
        s.t, s.done, s.exact = self.t, self.done, False
        s.upos = self.upos.copy()
        s.energy = self.energy.copy()
        s.q = [list(x) for x in self.q]
        s.prev = list(self.prev)
        s.last = self.last.copy()
        s.area = self.area.copy()
        s.emerg = self.emerg.copy()
        assert not self.exact
        s.em_list = self.em_list
        s.e_used = self.e_used.copy()
        s.n_coll, s.n_arr = self.n_coll, self.n_arr
        s.aoi_lists = None
        return s


def initial_state(spec, env, exact=False):
    """State right after env.reset() (arrivals of slot 0 included)."""
    return from_env(spec, env, exact)


def from_env(spec, env, exact=False):
    """Snapshot of a released env (planner side: reads current state only, never the arrival table)."""
    s = State.__new__(State)
    s.t = env.step_count
    s.done = False
    s.exact = exact
    s.upos = np.array(env.uav_position, dtype=np.float16).copy()
    s.energy = np.array(env.uav_energy, dtype=np.float64).copy()
    s.q, s.prev = [], []
    s.last = np.full(spec.N, np.nan)
    s.area = np.zeros(spec.N)
    s.emerg = np.zeros(spec.N, np.int64)
    n_coll = 0
    n_arr = 0
    for i in range(spec.N):
        arr = env.poi_arrive_time[i]
        qv = list(env.poi_value[i])
        head = len(arr) - len(qv)
        assert arr[head:] == qv
        s.q.append(qv)
        s.prev.append(arr[head - 1])
        ct = env.poi_collect_time[i]
        if len(ct) > 0:
            s.last[i] = ct[-1]
        n_coll += len(ct)
        n_arr += len(arr) - 1
        s.area[i] = float(np.sum(env.poi_aoi[i])) if len(env.poi_aoi[i]) else 0.0
        s.emerg[i] = len(env.poi_emergency[i])
    s.n_coll, s.n_arr = n_coll, n_arr
    s.e_used = np.array([float(np.sum(l)) if len(l) else 0.0 for l in env.uav_energy_consuming_list])
    s.em_list = list(env.emergency_ratio_list) if exact else float(np.sum(env.emergency_ratio_list))
    s.aoi_lists = [list(l) for l in env.poi_aoi] if exact else None
    if exact:
        s.e_used = [list(l) for l in env.uav_energy_consuming_list]
    return s


def _rate(spec, upos_row, i):
    return spec.env._get_data_rate(upos_row, spec.poi[i])


def collect(spec, s, u, collect_time):
    """env._collect_data_from_poi(u, 0, collect_time). Returns number of packets collected."""
    n = 0
    if collect_time >= 0:
        row = s.upos[u]
        d = spec.dist_all(row)
        qlen = np.fromiter((len(x) for x in s.q), np.int64, spec.N)
        idx = np.flatnonzero((d < spec.CR) & (qlen > 0))
        idx = idx[np.argsort(d[idx], kind="stable")]
        update_num = min(len(idx), spec.UPD)
        end = (s.t + 1) * spec.TS
        now_time = end - collect_time
        for k in range(update_num):
            i = int(idx[k])
            rate = _rate(spec, row, i)
            if rate <= spec.RT:
                rate = 0
            qi = s.q[i]
            update_user_num = min(50, len(qi))
            delta_t = spec.AMT / rate
            for _ in range(update_user_num):
                if now_time + delta_t >= end:
                    break
                if now_time <= qi[0]:
                    break
                a = qi.pop(0)
                yn = a - s.prev[i]
                tn = max(0, now_time - a)
                assert tn >= 0 and yn > 0
                v = yn * tn + 0.5 * yn * yn
                s.area[i] += v
                if s.exact:
                    s.aoi_lists[i].append(v)
                s.prev[i] = a
                s.last[i] = now_time
                s.n_coll += 1
                n += 1
                now_time += delta_t
                assert now_time <= end + 1
            if now_time >= end:
                break
    return n


def step(spec, s, actions, arrival_col):
    """One env.step. arrival_col: 0/1 array [N] for slot s.t+1 (ignored on the last step). Returns packets collected."""
    ncol = 0
    for u in range(spec.U):
        a = int(actions[u])
        dx, dy = spec.table[a]
        distance = spec.dist[a]
        energy_consume = spec.ecost[a]
        if s.energy[u] >= energy_consume:
            new_x, new_y = s.upos[u] + [dx, dy]
        else:
            new_x, new_y = s.upos[u]
        econs = min(s.energy[u], energy_consume)
        flag = spec.judge(s.upos[u], (new_x, new_y))
        if not flag:
            s.upos[u] = (new_x, new_y)
        # _use_energy
        used = min(econs, s.energy[u])
        if s.exact:
            s.e_used[u].append(used)
        else:
            s.e_used[u] += used
        s.energy[u] = max(s.energy[u] - econs, 0)
        collect_time = max(0, spec.TS - distance / spec.V) if not flag else 0
        ncol += collect(spec, s, u, collect_time)
    # _is_episode_done (before the increment)
    done = (s.t + 1) >= spec.T
    if not done:
        for u in range(spec.U):
            if spec.judge(None, s.upos[u]):
                done = True
                break
    s.t += 1
    if not done:
        tm = s.t * spec.TS
        for i in np.flatnonzero(np.asarray(arrival_col) > 0):
            i = int(i)
            s.q[i].append(tm)
            s.n_arr += 1
    temp_time = s.t * spec.TS
    aoi = np.where(np.isnan(s.last), temp_time, temp_time - s.last)
    em = aoi > spec.BAR * spec.TS
    s.emerg += em
    em_now = int(em.sum())
    if s.exact:
        s.em_list.append(em_now / spec.N)
    else:
        s.em_list += em_now / spec.N
    s.done = done
    return ncol


def pending_area(spec, s, end_time):
    """Area of uncollected packets if they were collected at end_time, with the env's terminal triangle
    (added only for PoIs whose queue is non-empty, as in env.step's done branch). Returns [N]."""
    out = np.zeros(spec.N)
    for i in range(spec.N):
        qi = s.q[i]
        if not qi:
            continue
        prev = s.prev[i]
        tot = 0.0
        tn = 0
        for a in qi:
            yn = a - prev
            tn = end_time - a
            tot += yn * tn + 0.5 * yn * yn
            prev = a
        tot += 0.5 * tn * tn
        out[i] = tot
    return out


def kappa_num(spec, s, end_time):
    """Numerator of f_weighted_bar_aoi if the episode were closed at end_time (s must be at that time)."""
    area = s.area + pending_area(spec, s, end_time)
    return float(np.sum((area + s.emerg * spec.TS * spec.em_coef) * spec.wn))


def finalize_exact(spec, s):
    """env's done branch + summary_info, on an exact-mode state. Returns the five metrics."""
    assert s.exact and s.done
    TOTAL = spec.TOTAL
    aoi_lists = [list(l) for l in s.aoi_lists]
    n_total = s.n_coll
    for i in range(spec.N):
        qi = list(s.q[i])
        prev = s.prev[i]
        while len(qi) > 0:
            a = qi.pop(0)
            n_total += 1
            yn = a - prev
            tn = TOTAL - a
            aoi_lists[i].append(yn * tn + 0.5 * yn * yn)
            if len(qi) == 0:
                aoi_lists[i].append(0.5 * tn * tn)
            prev = a
    poi_weights = spec.w / np.mean(spec.w)
    t_e = np.sum(np.sum(s.e_used))
    denom = spec.N * TOTAL * spec.TS
    weighted_mean_aoi = np.sum([np.sum(p) * poi_weights[k] for k, p in enumerate(aoi_lists)]) / denom
    weighted_bar_aoi = np.sum([(np.sum(p) + s.emerg[k] * spec.TS * spec.em_coef) * poi_weights[k]
                               for k, p in enumerate(aoi_lists)]) / denom
    return {
        "collection_ratio": float(s.n_coll / n_total),
        "violation_ratio": float(np.sum(s.em_list) / s.t),
        "episodic_aoi": float(weighted_mean_aoi),
        "T-AoI": float(weighted_bar_aoi),
        "consumption_ratio": float(t_e / (spec.U * spec.E0)),
    }


def metrics_fast(spec, s):
    """Five metrics from a fast-mode state at episode end (float sums; for planner-side bookkeeping)."""
    assert s.done
    pend = pending_area(spec, s, spec.TOTAL)
    n_pending = sum(len(x) for x in s.q)
    area = s.area + pend
    denom = spec.N * spec.TOTAL * spec.TS
    return {
        "collection_ratio": s.n_coll / (s.n_coll + n_pending),
        "violation_ratio": s.em_list / s.t,
        "episodic_aoi": float(np.sum(area * spec.wn)) / denom,
        "T-AoI": float(np.sum((area + s.emerg * spec.TS * spec.em_coef) * spec.wn)) / denom,
        "consumption_ratio": float(np.sum(s.e_used)) / (spec.U * spec.E0),
    }

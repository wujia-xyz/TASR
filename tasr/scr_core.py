"""Sweep-consistent rollout (SCR) core: clusters, sweep tour, due PoIs and the pointer.  Pure numpy.
Uses taro_core.py for clustering, the nominal tour and the polling budget.

Why a sweep
  For a PoI collected with gaps g over an episode of T slots,
      time-average age = sum(g^2) / (2 T)          violation slots = sum(max(g - theta, 0)).
  Both are convex in the gaps: for a given number of visits, evenly spaced visits are the floor.  The rollout alone
  (variant 1) picks "near and old" first and its visit gaps are uneven.  The sweep only restricts WHICH PoIs may be
  targeted, so that each UAV works through its territory in a fixed cyclic order; belief, rollout, follower,
  release rule and objective stay those of variant 1.

Mechanism
  offline  clusters (300 m disks) -> closed tour over the clusters -> every PoI gets a tour position;
           polling period P = tour flight slots / (1 - rho).  With "auto" a territory is swept only if P fits under
           the threshold; TASR uses "always" and leaves the decision to the gate (par_core, rule A).
  online   a PoI is due when it was last collected at least fresh * P slots ago and has data waiting;
           pointer = earliest tour position that still holds a due PoI (it never passes one);
           targets may only be taken from the pointer cluster and the `ahead` clusters after it.
           The same rule, read on the simulated state, is the base policy inside the rollout.

Units: slots for ages and periods; metres for geometry; time stamps of the replica are in seconds.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

import taro_core as core


# --------------------------------------------------------------------------------------------------
# configuration and static plan
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SweepConfig:
    sweep: str = "auto"         # "auto": sweep a territory iff its polling period fits under the threshold;
                                # "always"; "off" (variant 1)
    switch_margin: float = 1.0  # "auto": sweep iff polling_period <= switch_margin * threshold
    ahead: int = 1              # clusters after the pointer cluster that may be targeted
    fresh: float = 0.3          # not due while collected less than fresh * polling_period slots ago
    skip_empty: bool = True     # not due while its queue is empty in the state at hand (nothing to collect)
    max_tries: int = 2          # picks of a PoI while in range of it, with no collection in between, that are
                                # tolerated before the PoI is set aside
    near_m: float = 500.0       # "in range": 3D distance to the PoI [m] (the collection range)
    r_cluster_m: float = 300.0
    t_pkt_s: float = 0.18       # mean per-packet transmission time at Delta = 1 Mb (measured in Beijing)

    def __post_init__(self):
        if self.sweep not in ("auto", "always", "off"):
            raise ValueError(f"sweep must be 'auto', 'always' or 'off', got {self.sweep!r}")
        if self.ahead < 0 or self.fresh < 0 or self.max_tries < 1:
            raise ValueError("ahead >= 0, fresh >= 0 and max_tries >= 1 are required")


@dataclass
class SweepPlan:
    mask: np.ndarray            # (N,) bool   PoIs of the territory
    cluster_id: np.ndarray      # (N,) int    -1 outside
    tour_pos: np.ndarray        # (N,) int    position of the PoI's cluster on the tour, -1 outside
    K: int                      # clusters on the tour
    order: np.ndarray           # (K,)        cluster id at each tour position
    centers: np.ndarray         # (K, 2) m    indexed by cluster id
    tour_m: float
    rho: float
    cap: float
    polling_period: float       # (tour_m / hop_m) / cap, slots
    active: bool

    def summary(self) -> dict:
        return dict(n_poi=int(self.mask.sum()), n_cluster=int(self.K), tour_m=round(self.tour_m, 1),
                    rho=round(self.rho, 4), cap=round(self.cap, 4),
                    polling_period=round(self.polling_period, 2), active=bool(self.active))


def build_sweep_plan(xy_m, mask, wn, rates, cm: core.CostModel, cfg: SweepConfig) -> SweepPlan:
    """Static plan of one territory.  Same clustering, tour and time budget as taro_core.calibrate_territory."""
    tp = core.calibrate_territory(xy_m, mask, wn, rates, cm,
                                  core.TaroConfig(r_cluster_m=cfg.r_cluster_m, t_pkt_s=cfg.t_pkt_s))
    K = len(tp.T_k)
    rank = np.empty(K, dtype=int)
    rank[tp.order] = np.arange(K)
    tour_pos = np.full(len(tp.mask), -1, dtype=int)
    idx = np.flatnonzero(tp.mask)
    tour_pos[idx] = rank[tp.cluster_id[idx]]
    period = (tp.tour_m / cm.hop_m) / tp.cap
    active = cfg.sweep == "always" or (cfg.sweep == "auto" and period <= cfg.switch_margin * cm.viol_onset)
    return SweepPlan(mask=tp.mask, cluster_id=tp.cluster_id, tour_pos=tour_pos, K=K, order=tp.order,
                     centers=tp.centers, tour_m=float(tp.tour_m), rho=float(tp.rho), cap=float(tp.cap),
                     polling_period=float(period), active=bool(active))


# --------------------------------------------------------------------------------------------------
# online state: one per UAV, built from that UAV's own belief only
# --------------------------------------------------------------------------------------------------
class SweepState:
    def __init__(self, n_poi: int):
        self.ptr = -1                                  # tour position; -1 until the first decision
        self.skip_until = np.zeros(n_poi)              # slot until which a PoI is set aside
        self.tries = np.zeros(n_poi, dtype=int)
        self.pick_stamp = np.full(n_poi, -2.0)         # collection stamp seen at the previous pick
        self.passes = 0                                # times the pointer went past the end of the tour
        self.advances = 0
        self.set_aside = 0
        self.lap_marks = []                            # slot of each pass; differences = realised lap times


def due_mask(plan: SweepPlan, st: SweepState, age, t: float, cfg: SweepConfig, has_data=None):
    """PoIs of the territory that are due.  age: slots since last collection; has_data: queue not empty
    (both read on the belief at a decision, or on the simulated state inside a rollout).
    Early in the episode the limit is t itself, so a PoI that was never collected is due from the start.
    With fresh = 0 and skip_empty off every PoI of the territory is due whatever its age."""
    limit = min(cfg.fresh * plan.polling_period, float(t))
    if limit <= 0.0:
        due = np.ones(len(plan.mask), dtype=bool)
    else:
        due = ~(np.asarray(age, dtype=float) < limit)          # NaN counts as due
    if cfg.skip_empty and has_data is not None:
        due = due & np.asarray(has_data, dtype=bool)
    return plan.mask & due & (float(t) >= st.skip_until)


def sync_pointer(plan: SweepPlan, st: SweepState, due, pos_m, t=None) -> bool:
    """Put the pointer on the earliest tour position (cyclically, from where it is) that holds a due PoI.
    First call: start at the cluster nearest to the UAV.  False if nothing in the territory is due."""
    if not due.any():
        return False
    if st.ptr < 0:
        d = np.hypot(plan.centers[:, 0] - float(pos_m[0]), plan.centers[:, 1] - float(pos_m[1]))
        rank = np.empty(plan.K, dtype=int)
        rank[plan.order] = np.arange(plan.K)
        st.ptr = int(rank[int(np.argmin(d))])
    has = np.zeros(plan.K, dtype=bool)
    has[plan.tour_pos[due]] = True
    for k in range(plan.K):
        if has[(st.ptr + k) % plan.K]:
            if k:
                if st.ptr + k >= plan.K:
                    st.passes += 1
                    if t is not None:
                        st.lap_marks.append(float(t))
                st.advances += k
                st.ptr = (st.ptr + k) % plan.K
            return True
    return False


def window(plan: SweepPlan, ptr: int, due, ahead: int):
    """Due PoIs in the first due cluster at or after tour position `ptr` (cyclically) and in the `ahead`
    clusters after it.  Moves nothing, so the rollout can call it on simulated states."""
    if ptr < 0 or not due.any():
        return np.zeros(len(due), dtype=bool)
    adv = np.where(plan.tour_pos >= 0, (plan.tour_pos - ptr) % plan.K, plan.K + 10 ** 9)
    first = int(adv[due].min())
    return due & (adv <= first + int(ahead))


def note_target(plan: SweepPlan, st: SweepState, i: int, t: float, stamp, near: bool, cfg: SweepConfig) -> None:
    """Bookkeeping after PoI i was chosen.  If it keeps being chosen while the UAV is in range of it and its
    collection stamp does not move (nothing to collect there), set it aside for a while so the sweep goes on."""
    s = -1.0 if (stamp is None or np.isnan(stamp)) else float(stamp)
    if not near or st.pick_stamp[i] != s:
        st.pick_stamp[i] = s
        st.tries[i] = 1 if near else 0
        return
    st.tries[i] += 1
    if st.tries[i] > cfg.max_tries:
        st.skip_until[i] = float(t) + cfg.fresh * plan.polling_period
        st.tries[i] = 0
        st.set_aside += 1


# --------------------------------------------------------------------------------------------------
# probe: what the revisit gaps cost, and what even spacing would give with the same visits
# --------------------------------------------------------------------------------------------------
def merge_visits(slots, merge: float = 3):
    """Collections at most `merge` slots after the previous one belong to the same visit (chained).
    Returns the first slot of each visit."""
    s = np.unique(np.asarray(slots, dtype=float))
    if s.size == 0:
        return s
    return s[np.concatenate(([True], np.diff(s) > merge))]


def _gap_cost(times, T: float, theta: float):
    """(time-average age, violation share) of a clock that restarts at each of `times`, over [0, T]."""
    g = np.diff(np.concatenate(([0.0], times, [T])))
    return float(np.sum(g * g)) / (2.0 * T), float(np.sum(np.maximum(g - theta, 0.0))) / T


def _even_cost(n, T: float, theta: float):
    """(age, violation share) of a PoI visited n times at even spacing: n + 1 equal gaps."""
    gap = T / (np.asarray(n, dtype=float) + 1.0)
    return 0.5 * gap, np.maximum(0.0, 1.0 - theta / gap)


def _best_split(w, budget: int, T: float, theta: float, eps: float):
    """Visits per PoI minimising sum_i w_i * (age_i + eps * viol_i) for a total number of visits, evenly
    spaced.  Each term is convex and decreasing in the number of visits, so greedy is exact."""
    def cost(i, n):
        a, v = _even_cost(n, T, theta)
        return w[i] * (float(a) + eps * float(v))
    n = np.zeros(len(w), dtype=int)
    heap = [(-(cost(i, 0) - cost(i, 1)), i) for i in range(len(w))]
    heapq.heapify(heap)
    for _ in range(int(budget)):
        _, i = heapq.heappop(heap)
        n[i] += 1
        heapq.heappush(heap, (-(cost(i, n[i]) - cost(i, n[i] + 1)), i))
    return n


def gap_decomposition(collect_slots, wn, terr_id, T: float, theta: float, eps_slots: float, merge: float = 3):
    """Clock-based reading of one episode.

    collect_slots: list of N arrays, the times (in slots, 0 < s <= T) at which each PoI was collected.
    wn: (N,) kappa weights; terr_id: (N,) territory of each PoI; theta: threshold [slots]; eps_slots: penalty.

    Returns omega / V / kappa in slots for
      actual               the episode as it happened (every collection restarts the clock)
      visits_only          the same with one restart per visit (collections within `merge` slots merged)
      even_same_visits     every PoI keeps its own number of visits, evenly spaced   (floor of visits_only)
      uniform_same_budget  every PoI of a territory gets the territory's mean number of visits, evenly spaced
      best_same_budget     the territory's visits re-split across PoIs at best, evenly spaced
      before_first_visit   the part of visits_only accrued before each PoI's first visit
    and per-territory gap statistics.  V uses the collection clock, as the environment does; omega here
    restarts at 0, while the environment's AoI restarts at the age of the newest collected packet, so the
    environment's omega is larger by that offset.
    """
    wn = np.asarray(wn, dtype=float)
    terr_id = np.asarray(terr_id, dtype=int)
    N, T = len(wn), float(T)
    wt = wn / wn.sum()
    age, viol = np.zeros(N), np.zeros(N)
    age_v, viol_v = np.zeros(N), np.zeros(N)
    n_vis = np.zeros(N, dtype=int)
    first = np.full(N, T)
    cv, mean_gap = np.full(N, np.nan), np.full(N, np.nan)
    n_gap, n_over = np.zeros(N), np.zeros(N)
    for i in range(N):
        raw = np.unique(np.asarray(collect_slots[i], dtype=float))
        raw = raw[(raw > 0) & (raw <= T)]
        age[i], viol[i] = _gap_cost(raw, T, theta)
        vis = merge_visits(raw, merge)
        age_v[i], viol_v[i] = _gap_cost(vis, T, theta)
        n_vis[i] = len(vis)
        if len(vis):
            first[i] = vis[0]
        iv = np.diff(vis)
        if len(iv) >= 1:
            mean_gap[i], n_gap[i], n_over[i] = iv.mean(), len(iv), float(np.sum(iv > theta))
        if len(iv) >= 2:
            cv[i] = iv.std() / iv.mean()

    even_age, even_viol = _even_cost(n_vis, T, theta)
    uni_age, uni_viol = np.zeros(N), np.zeros(N)
    best_age, best_viol = np.zeros(N), np.zeros(N)
    territories = []
    for u in np.unique(terr_id[terr_id >= 0]):
        idx = np.flatnonzero(terr_id == u)
        a, v = _even_cost(n_vis[idx].mean(), T, theta)
        uni_age[idx], uni_viol[idx] = a, v
        n_best = _best_split(wt[idx], int(n_vis[idx].sum()), T, theta, eps_slots)
        best_age[idx], best_viol[idx] = _even_cost(n_best, T, theta)
        w = wt[idx] / wt[idx].sum()
        ok = np.isfinite(mean_gap[idx])
        okc = np.isfinite(cv[idx])
        territories.append(dict(
            territory=int(u), n_poi=int(len(idx)), visits_per_poi=float(n_vis[idx].mean()),
            visit_gap_wmean=float(np.sum(w[ok] * mean_gap[idx][ok]) / max(w[ok].sum(), 1e-12)),
            within_poi_cv_wmean=float(np.sum(w[okc] * cv[idx][okc]) / max(w[okc].sum(), 1e-12)),
            p_eff=float(2.0 * np.sum(w * age[idx])),
            visit_gaps_over_threshold=float(n_over[idx].sum() / max(n_gap[idx].sum(), 1.0)),
            first_visit_wmean=float(np.sum(w * first[idx])),
            never_visited=int(np.sum(n_vis[idx] == 0))))

    def total(a, v):
        omega, big_v = float(wt @ a), float(eps_slots * (wt @ v))
        return dict(omega=omega, V=big_v, kappa=omega + big_v)

    return dict(actual=total(age, viol),
                visits_only=total(age_v, viol_v),
                even_same_visits=total(even_age, even_viol),
                uniform_same_budget=total(uni_age, uni_viol),
                best_same_budget=total(best_age, best_viol),
                before_first_visit=total(first ** 2 / (2.0 * T), np.maximum(first - theta, 0.0) / T),
                territories=territories, merge=float(merge), threshold=float(theta), T=T)


# --------------------------------------------------------------------------------------------------
# self-test on synthetic data (no environment):  python scr_core.py
# --------------------------------------------------------------------------------------------------
def _selftest(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    N, ts, T = 90, 20.0, 240
    centres = rng.uniform(300, 3900, size=(22, 2))
    xy = centres[rng.integers(0, 22, N)] + rng.normal(0, 110, size=(N, 2))
    w = rng.uniform(0.13, 1.0, N)
    wn = w / w.mean()
    rates = rng.uniform(0.1, 0.5, N)
    mask = np.ones(N, dtype=bool)
    cm = core.CostModel(ts=ts, bar=60.0, aoi_unit=ts * ts, viol_unit=ts * 480000.0 / 244, viol_onset=60.0)
    cfg = SweepConfig(sweep="always")
    plan = build_sweep_plan(xy, mask, wn, rates, cm, cfg)
    # 1. every PoI has a tour position and the positions are a permutation of the clusters
    assert plan.active and plan.K > cfg.ahead + 1 and (plan.tour_pos >= 0).all()
    assert sorted(set(plan.tour_pos.tolist())) == list(range(plan.K))
    assert np.array_equal(plan.order[plan.tour_pos], plan.cluster_id)
    # 2. the switch
    assert not build_sweep_plan(xy, mask, wn, rates, cm, SweepConfig(sweep="off")).active
    auto = build_sweep_plan(xy, mask, wn, rates, cm, SweepConfig(sweep="auto"))
    assert auto.active == (auto.polling_period <= cm.viol_onset)
    assert not build_sweep_plan(xy, mask, wn, rates, cm, SweepConfig(sweep="auto", switch_margin=1e-9)).active
    # 3. a simulated sweep: serve the due PoIs of the pointer cluster, one cluster per step.  The pointer
    #    must go round the tour one position at a time, and the window must stop `ahead` clusters after it.
    st = SweepState(N)
    last = np.full(N, -1.0e9)                      # slots; "never collected"
    step = max(1, int(round(plan.polling_period / plan.K)))
    visited, t = [], 1                             # first collection at slot 1, as in the environment
    for _ in range(3 * plan.K):
        due = due_mask(plan, st, t - last, t, cfg)
        assert sync_pointer(plan, st, due, xy[0], t)
        targets = window(plan, st.ptr, due, cfg.ahead)
        here = due & (plan.tour_pos == st.ptr)
        assert here.any() and (here <= targets).all() and (targets <= due).all()
        assert not targets[plan.tour_pos == (st.ptr + cfg.ahead + 1) % plan.K].any()
        last[here] = t
        visited.append(st.ptr)
        t += step
    assert sorted(visited[:plan.K]) == list(range(plan.K)), visited[:plan.K]
    assert all((b - a) % plan.K == 1 for a, b in zip(visited[:-1], visited[1:])), visited
    assert st.passes >= 2 and len(st.lap_marks) == st.passes
    assert np.all(np.diff(st.lap_marks) == plan.K * step), st.lap_marks
    # 4. the window that contains everything is the plain territory mask, whatever the ages and queues
    wide = SweepConfig(sweep="always", ahead=10 ** 6, fresh=0.0, skip_empty=False, max_tries=10 ** 9)
    part = np.zeros(N, dtype=bool)
    part[: N // 2] = True
    empty = np.zeros(N, dtype=bool)                # "no queue holds data"
    plan2 = build_sweep_plan(xy, part, wn, rates, cm, wide)
    st2 = SweepState(N)
    for clock, ages in ((0, np.zeros(N)), (17, np.full(N, -3.0)), (17, np.full(N, np.nan))):
        due2 = due_mask(plan2, st2, ages, clock, wide, empty)
        assert np.array_equal(due2, part)
        assert sync_pointer(plan2, st2, due2, xy[0], clock)
        assert np.array_equal(window(plan2, st2.ptr, due2, wide.ahead), part)
    #    with skip_empty on, a PoI without data is not due and a territory without data has nothing due
    some = np.ones(N, dtype=bool)
    some[3] = False
    assert due_mask(plan, SweepState(N), np.full(N, 1.0e6), 50, cfg, some).sum() == N - 1
    assert not due_mask(plan, SweepState(N), np.full(N, 1.0e6), 50, cfg, empty).any()
    assert not sync_pointer(plan, SweepState(N), due_mask(plan, SweepState(N), np.full(N, 1.0e6), 50, cfg, empty),
                            xy[0], 50)
    # 5. a PoI that cannot be collected is set aside after max_tries picks in range of it, not before
    st3 = SweepState(N)
    old = np.full(N, 1.0e6)
    for k in range(cfg.max_tries):
        note_target(plan, st3, 5, 10 + k, np.nan, True, cfg)
        assert st3.skip_until[5] == 0.0
    note_target(plan, st3, 5, 20, np.nan, True, cfg)
    assert st3.skip_until[5] > 20 and st3.set_aside == 1
    assert not due_mask(plan, st3, old, 21, cfg)[5] and due_mask(plan, st3, old, 21, cfg).sum() == N - 1
    assert due_mask(plan, st3, old, 21 + cfg.fresh * plan.polling_period, cfg)[5]
    for clock in (20, 30, 40, 50):                              # out of range: never counted
        note_target(plan, st3, 6, clock, 100.0, False, cfg)
    assert st3.skip_until[6] == 0.0
    for clock, stamp in ((20, 100.0), (30, 100.0), (40, 140.0), (50, 140.0)):   # collected in between
        note_target(plan, st3, 7, clock, stamp, True, cfg)
    assert st3.skip_until[7] == 0.0 and st3.set_aside == 1
    # 6. gap decomposition: an evenly served episode is its own floor; an uneven one is above it
    terr = np.zeros(N, dtype=int)
    even = [np.arange(40, T + 1, 40) for _ in range(N)]            # visits at 40, 80, ..., 240
    d = gap_decomposition(even, wn, terr, T, 60.0, cm.eps_slots)
    assert abs(d["actual"]["omega"] - 20.0) < 1e-9 and d["actual"]["V"] == 0.0
    assert abs(d["visits_only"]["kappa"] - d["actual"]["kappa"]) < 1e-9
    assert d["even_same_visits"]["kappa"] <= d["visits_only"]["kappa"] + 1e-9
    uneven = [np.array([10, 20, 30, 40, 50, 150]) for _ in range(N)]
    d2 = gap_decomposition(uneven, wn, terr, T, 60.0, cm.eps_slots, merge=3)
    assert d2["actual"]["V"] > 0 and d2["even_same_visits"]["kappa"] < d2["visits_only"]["kappa"]
    assert d2["best_same_budget"]["kappa"] <= d2["uniform_same_budget"]["kappa"] + 1e-9
    assert abs(d2["territories"][0]["visits_per_poi"] - 6.0) < 1e-12
    burst = [np.array([10, 11, 12, 100, 101]) for _ in range(N)]   # two visits of several collections
    d3 = gap_decomposition(burst, wn, terr, T, 60.0, cm.eps_slots, merge=3)
    assert abs(d3["territories"][0]["visits_per_poi"] - 2.0) < 1e-12
    assert d3["actual"]["kappa"] <= d3["visits_only"]["kappa"]
    assert d3["even_same_visits"]["kappa"] <= d3["visits_only"]["kappa"]
    print("plan", plan.summary())
    print("even  ", {k: round(v, 3) for k, v in d["actual"].items()})
    print("uneven", {k: round(v, 3) for k, v in d2["visits_only"].items()},
          "-> even spacing", {k: round(v, 3) for k, v in d2["even_same_visits"].items()})
    print("scr_core selftest ok")


if __name__ == "__main__":
    _selftest()

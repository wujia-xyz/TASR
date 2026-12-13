"""Lap-aware gate of TASR (rule A), an alternative phase rule (rule B) and cost probes.  Pure numpy.

  rule A (static gate)  a territory is swept for the whole episode iff gate_lo * L <= threshold <= gate_hi * L,
                        with L the lap estimate of its sweep tour, known before take-off; otherwise the territory
                        uses the rollout alone (variant 1).  This is the gate of TASR.
  rule B (cover, then measure)  every UAV sweeps its territory once whatever the threshold; when that first
                        lap is complete it has taken L1 slots, and the UAV keeps sweeping iff
                        band_lo * L1 <= threshold <= band_hi * L1, otherwise it hands over to variant 1.
                        Not used by TASR.
Belief, rollout, follower, release rule, objective and every sweep constant stay those of planners_scr.

Also here: an optional re-ordering of the cluster tour for axis-aligned hops, and probes that split the cost of an
episode at each PoI's first collection or at a time cut.

Units: slots.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PhaseConfig:
    gate: str = "none"        # "none": a territory starts swept as SCR's own `sweep` setting says;
                              # "static" (rule A): it is swept iff gate_lo * L <= threshold <= gate_hi * L
    gate_lo: float = 0.9
    gate_hi: float = 1.55
    lap_model: str = "l1"     # the lap estimate L: "l1" = (L1 length of the cluster tour / hop) / (1 - rho);
                              # "scaled" = lap_scale * SCR's polling period
    lap_scale: float = 1.2
    steady: str = "band"      # after the first lap (rule B): "band" | "greedy" (always hand over) |
                              # "sweep" (never hand over: SCR, and what rule A uses)
    band_lo: float = 0.95     # keep sweeping iff band_lo * L1 <= threshold <= band_hi * L1
    band_hi: float = 1.25
    cover_laps: float = 1.0   # the cover phase ends when the pointer has advanced cover_laps * K positions
    cover_min: float = 0.6    # ... and at least cover_min * polling_period slots have passed (a lap cannot be
                              # shorter than its flight time; guards against a first lap that skips empty queues)
    cover_cap: float = 2.5    # ... or after cover_cap * polling_period slots in any case
    empty_vote: int = 0       # 0: a queue is read on belief sample 0, as SCR does; k > 0: at a decision a PoI
                              # holds data when at least k of the n_s belief samples say so
    tour: str = "frozen"      # "frozen": the Euclidean 2-opt order of taro_core; "l1": re-ordered for
                              # axis-aligned hops (reorder_plan)

    def __post_init__(self):
        if self.gate not in ("none", "static"):
            raise ValueError(f"gate must be 'none' or 'static', got {self.gate!r}")
        if self.lap_model not in ("l1", "scaled"):
            raise ValueError(f"lap_model must be 'l1' or 'scaled', got {self.lap_model!r}")
        if self.steady not in ("band", "greedy", "sweep"):
            raise ValueError(f"steady must be 'band', 'greedy' or 'sweep', got {self.steady!r}")
        if self.tour not in ("frozen", "l1"):
            raise ValueError(f"tour must be 'frozen' or 'l1', got {self.tour!r}")
        if not (0 < self.band_lo <= self.band_hi and 0 < self.gate_lo <= self.gate_hi):
            raise ValueError("0 < band_lo <= band_hi and 0 < gate_lo <= gate_hi are required")
        if self.cover_laps <= 0 or self.cover_cap <= 0 or self.empty_vote < 0 or self.lap_scale <= 0:
            raise ValueError("cover_laps > 0, cover_cap > 0, lap_scale > 0 and empty_vote >= 0 are required")
        if not 0 <= self.cover_min <= self.cover_cap:
            raise ValueError("0 <= cover_min <= cover_cap is required")


class PhaseState:
    """One per UAV."""

    def __init__(self, active: bool = True):
        self.phase = "cover" if active else "off"   # "cover" -> "sweep" | "greedy";  "off": never swept
        self.t0 = None             # slot of the first swept decision
        self.lap1 = None           # slots from t0 to the end of the cover phase
        self.t_switch = None       # slot at which the cover phase ended
        self.capped = False        # the cover phase was ended by the time cap, not by the pointer

    def summary(self) -> dict:
        return dict(phase=self.phase, t0=self.t0, lap1=self.lap1, t_switch=self.t_switch, capped=bool(self.capped))


def in_band(threshold: float, lap: float, lo: float, hi: float) -> bool:
    """The threshold binds: lo * lap <= threshold <= hi * lap."""
    return bool(lo * lap <= threshold <= hi * lap)


def lap_estimate(polling_period: float, tour_l1_m: float, hop_m: float, cap: float, cfg: PhaseConfig) -> float:
    """Lap of the sweep estimated before take-off (rule A).  SCR's polling period counts the tour in straight
    lines; hops are axis-aligned, so "l1" counts it in L1.  "scaled" multiplies SCR's period by a constant."""
    if cfg.lap_model == "l1":
        return float(tour_l1_m / hop_m / cap)
    return float(cfg.lap_scale * polling_period)


def cover_done(n_cluster: int, advances: int, elapsed: float, polling_period: float, cfg: PhaseConfig):
    """(done, capped).  The first lap is complete when the pointer has gone once round the tour (and not
    implausibly fast); the cap stops a lap that never closes."""
    by_pointer = advances >= cfg.cover_laps * n_cluster and elapsed >= cfg.cover_min * polling_period
    by_cap = elapsed >= cfg.cover_cap * polling_period
    return bool(by_pointer or by_cap), bool(by_cap and not by_pointer)


def steady_choice(threshold: float, lap1: float, cfg: PhaseConfig) -> str:
    """'sweep' or 'greedy' for the steady phase (rule B)."""
    if cfg.steady != "band":
        return cfg.steady
    return "sweep" if in_band(threshold, lap1, cfg.band_lo, cfg.band_hi) else "greedy"


def vote_has_data(samples, k: int):
    """samples: one (N,) bool array per belief sample (queue not empty).  True where at least min(k, n)
    samples hold data."""
    stack = np.asarray(list(samples), dtype=bool)
    return stack.sum(axis=0) >= min(int(k), len(stack))


# --------------------------------------------------------------------------------------------------
# tour order for axis-aligned hops (knob "tour": "l1")
# --------------------------------------------------------------------------------------------------
def _dist_matrix(pts, metric: str):
    pts = np.asarray(pts, dtype=float)
    dx = np.abs(pts[:, None, 0] - pts[None, :, 0])
    dy = np.abs(pts[:, None, 1] - pts[None, :, 1])
    return dx + dy if metric == "l1" else np.hypot(dx, dy)


def tour_length(pts, order, metric: str = "l1") -> float:
    D = _dist_matrix(pts, metric)
    order = np.asarray(order, dtype=int)
    return float(D[order, np.roll(order, -1)].sum())


def reorder_tour(pts, start_order, metric: str = "l1", max_rounds: int = 200):
    """2-opt and or-opt (segments of 1-3 clusters, both orientations) on a closed tour, first improvement,
    until neither finds a move.  Deterministic.  Returns (order, length)."""
    D = _dist_matrix(pts, metric)
    tour = [int(v) for v in start_order]
    K = len(tour)
    if K < 5:
        return np.asarray(tour, dtype=int), tour_length(pts, tour, metric)
    for _ in range(max_rounds):
        improved = False
        for i in range(K - 1):                                   # 2-opt
            for j in range(i + 2, K if i > 0 else K - 1):
                a, b, c, d = tour[i], tour[i + 1], tour[j], tour[(j + 1) % K]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
        moved = True
        while moved:                                             # or-opt
            moved = False
            for m in (1, 2, 3):
                for s in range(K):
                    seg = [tour[(s + k) % K] for k in range(m)]
                    rest = [tour[(s + m + k) % K] for k in range(K - m)]     # starts after the segment
                    prev, nxt = rest[-1], rest[0]
                    gain = D[prev, seg[0]] + D[seg[-1], nxt] - D[prev, nxt]
                    for p in range(len(rest) - 1):
                        x, y = rest[p], rest[p + 1]
                        for cand in (seg, seg[::-1]):
                            if D[x, cand[0]] + D[cand[-1], y] - D[x, y] < gain - 1e-9:
                                tour = rest[:p + 1] + cand + rest[p + 1:]
                                moved = improved = True
                                break
                        if moved:
                            break
                    if moved:
                        break
                if moved:
                    break
        if not improved:
            break
    return np.asarray(tour, dtype=int), tour_length(pts, tour, metric)


def reorder_plan(plan, metric: str = "l1"):
    """A copy of a scr_core.SweepPlan with the clusters re-ordered.  Only `order` and `tour_pos` change:
    tour_m and polling_period keep their frozen values, so every SCR constant that is a multiple of the
    polling period means the same as before.  Returns (plan, lengths in metres before and after)."""
    order, _ = reorder_tour(plan.centers, plan.order, metric)
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    tour_pos = np.where(plan.cluster_id >= 0, rank[np.maximum(plan.cluster_id, 0)], -1)
    info = dict(l1_before=round(tour_length(plan.centers, plan.order, "l1"), 1),
                l1_after=round(tour_length(plan.centers, order, "l1"), 1),
                l2_before=round(tour_length(plan.centers, plan.order, "l2"), 1),
                l2_after=round(tour_length(plan.centers, order, "l2"), 1))
    return dataclasses.replace(plan, order=order, tour_pos=tour_pos), info


# --------------------------------------------------------------------------------------------------
# probes (same clock as scr_core.gap_decomposition's `actual`: every collection restarts it at 0).
# Drop the end-of-episode flush entries from collect_slots first.
# --------------------------------------------------------------------------------------------------
def _clean(slots, T: float):
    raw = np.unique(np.asarray(slots, dtype=float))
    return raw[(raw > 0) & (raw <= T)]


def _totals(wt, eps_slots: float, age, viol) -> dict:
    omega, big_v = float(wt @ age), float(eps_slots * (wt @ viol))
    return dict(omega=omega, V=big_v, kappa=omega + big_v)


def first_visit_split(collect_slots, wn, T: float, theta: float, eps_slots: float, late_after: float = 60.0):
    """T-AoI of one episode split at each PoI's first collection.

    before      what accrues from slot 0 to the first collection (never collected: the whole episode)
    after       what accrues from the first collection to T; before + after = `all` = gap_decomposition's actual
    after_rate  `after` per unit of time after the first collection (weighted): the steady level
    plus the weighted mean and rms of the first-collection slot and the share of PoIs first collected after
    `late_after`.
    """
    wn = np.asarray(wn, dtype=float)
    N, T = len(wn), float(T)
    wt = wn / wn.sum()
    first = np.full(N, T)
    b_age, b_viol, a_age, a_viol = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    for i in range(N):
        raw = _clean(collect_slots[i], T)
        if raw.size:
            first[i] = raw[0]
            g = np.diff(np.concatenate((raw, [T])))
            a_age[i] = float(np.sum(g * g)) / (2.0 * T)
            a_viol[i] = float(np.sum(np.maximum(g - theta, 0.0))) / T
        b_age[i] = first[i] ** 2 / (2.0 * T)
        b_viol[i] = max(first[i] - theta, 0.0) / T
    before, after = _totals(wt, eps_slots, b_age, b_viol), _totals(wt, eps_slots, a_age, a_viol)
    after_time = float(wt @ (T - first))
    rate = {k: v * T / after_time for k, v in after.items()} if after_time > 0 else None
    return dict(before=before, after=after, all=_totals(wt, eps_slots, b_age + a_age, b_viol + a_viol),
                after_rate=rate, after_time=after_time,
                first_wmean=float(wt @ first), first_rms=float(np.sqrt(wt @ first ** 2)),
                share_late=float(np.mean(first > late_after)), never=int(np.sum(first >= T)),
                threshold=float(theta), T=T)


def compose(opening: dict, steady: dict) -> float:
    """Predicted kappa (same clock) of 'the opening of one run, then the steady level of another':
    opening.before + steady.after_rate * (time left after the opening's first collections) / T.
    Both arguments are first_visit_split results.  With the same run twice this returns its own `all`."""
    return opening["before"]["kappa"] + steady["after_rate"]["kappa"] * opening["after_time"] / opening["T"]


def time_split(collect_slots, wn, T: float, theta: float, eps_slots: float, t_cut: float):
    """T-AoI of one episode split at a time: what accrues up to slot t_cut (`early`) and after it (`late`),
    early + late = gap_decomposition's actual.  Also the state at the cut: weighted mean clock, and the
    weighted share of PoIs collected at least once by then."""
    wn = np.asarray(wn, dtype=float)
    N, T, cut = len(wn), float(T), float(t_cut)
    wt = wn / wn.sum()
    e_age, e_viol, l_age, l_viol = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    clock, seen = np.zeros(N), np.zeros(N, dtype=bool)
    for i in range(N):
        raw = _clean(collect_slots[i], T)
        edges = np.concatenate(([0.0], raw, [T]))
        for start, end in zip(edges[:-1], edges[1:]):
            g = end - start
            ge = min(max(cut - start, 0.0), g)                   # part of this gap that lies before the cut
            e_age[i] += 0.5 * ge * ge
            l_age[i] += 0.5 * (g * g - ge * ge)
            ve = max(ge - theta, 0.0)
            e_viol[i] += ve
            l_viol[i] += max(g - theta, 0.0) - ve
        prior = raw[raw <= cut]
        seen[i] = prior.size > 0
        clock[i] = cut - (prior[-1] if prior.size else 0.0)
    return dict(early=_totals(wt, eps_slots, e_age / T, e_viol / T), late=_totals(wt, eps_slots, l_age / T, l_viol / T),
                clock_at_cut=float(wt @ clock), seen_at_cut=float(wt @ seen), t_cut=cut, threshold=float(theta), T=T)


# --------------------------------------------------------------------------------------------------
# self-test on synthetic data (no environment):  python par_core.py
# --------------------------------------------------------------------------------------------------
def _selftest(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    cfg = PhaseConfig()
    # 1. the regime rule: Beijing thresholds against laps of 48-63 slots
    assert steady_choice(60.0, 55.0, cfg) == "sweep" and steady_choice(60.0, 63.0, cfg) == "sweep"
    assert steady_choice(60.0, 48.0, cfg) == "sweep" and steady_choice(60.0, 47.0, cfg) == "greedy"   # slack
    assert steady_choice(60.0, 64.0, cfg) == "greedy"                                                 # overloaded
    for lap in (48.0, 55.0, 63.0):
        assert steady_choice(40.0, lap, cfg) == "greedy" and steady_choice(80.0, lap, cfg) == "greedy"
        assert steady_choice(100.0, lap, cfg) == "greedy" and steady_choice(120.0, lap, cfg) == "greedy"
    assert steady_choice(60.0, 55.0, PhaseConfig(steady="greedy")) == "greedy"
    assert steady_choice(100.0, 55.0, PhaseConfig(steady="sweep")) == "sweep"
    #    the static gate at laps of 60.47 / 55.24 / 58.00 slots: on at 60 and 80, off at 40, 100, 120
    for lap in (60.47, 55.24, 58.00):
        got = [in_band(float(th), lap, cfg.gate_lo, cfg.gate_hi) for th in (40, 60, 80, 100, 120)]
        assert got == [False, True, True, False, False], (lap, got)
    assert abs(lap_estimate(49.65, 18000.0, 400.0, 0.75, cfg) - 60.0) < 1e-9
    assert abs(lap_estimate(49.65, 18000.0, 400.0, 0.75, PhaseConfig(lap_model="scaled")) - 59.58) < 1e-9
    # 2. the end of the cover phase
    assert cover_done(23, 22, 50.0, 49.65, cfg) == (False, False)
    assert cover_done(23, 23, 50.0, 49.65, cfg) == (True, False)
    assert cover_done(23, 23, 20.0, 49.65, cfg) == (False, False)    # round the tour too fast to be a lap
    assert cover_done(23, 10, 2.5 * 49.65, 49.65, cfg) == (True, True)
    assert cover_done(1, 0, 0.0, 0.0, cfg) == (True, True)            # a one-cluster territory has no lap
    for bad in (dict(steady="x"), dict(tour="x"), dict(gate="x"), dict(lap_model="x"), dict(band_lo=1.3),
                dict(gate_lo=1.6), dict(cover_laps=0.0), dict(empty_vote=-1), dict(lap_scale=0.0), dict(cover_min=3.0)):
        try:
            PhaseConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    # 3. the vote
    votes = [np.array([1, 1, 0, 0], bool), np.array([1, 0, 0, 0], bool), np.array([1, 1, 1, 0], bool),
             np.array([1, 0, 0, 0], bool)]
    assert vote_has_data(votes, 1).tolist() == [True, True, True, False]
    assert vote_has_data(votes, 2).tolist() == [True, True, False, False]
    assert vote_has_data(votes, 9).tolist() == [True, False, False, False]      # capped at the sample count
    # 4. tour re-ordering: a permutation, never longer under its own metric, deterministic
    pts = rng.uniform(0, 4000, size=(24, 2))
    start = rng.permutation(24)
    for metric in ("l1", "l2"):
        order, length = reorder_tour(pts, start, metric)
        assert sorted(order.tolist()) == list(range(24))
        assert length <= tour_length(pts, start, metric) + 1e-6
        assert abs(length - tour_length(pts, order, metric)) < 1e-6
        again, _ = reorder_tour(pts, start, metric)
        assert np.array_equal(order, again)
    square = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000], [500, -200]], float)
    order, length = reorder_tour(square, [0, 2, 4, 1, 3], "l1")
    assert abs(length - 4400.0) < 1e-6, (order, length)             # the best closed L1 tour of these 5 points

    @dataclass
    class _Plan:                                                    # the fields reorder_plan touches
        centers: np.ndarray
        order: np.ndarray
        cluster_id: np.ndarray
        tour_pos: np.ndarray
        tour_m: float = 0.0
    cid = np.array([0, 0, 1, 2, 3, 4, -1, 4])
    plan = _Plan(centers=square, order=np.array([0, 2, 4, 1, 3]), cluster_id=cid, tour_pos=np.zeros(8, int))
    new, info = reorder_plan(plan, "l1")
    assert info["l1_after"] <= info["l1_before"] and new.tour_m == plan.tour_m
    assert new.tour_pos[6] == -1 and new.tour_pos[0] == new.tour_pos[1] and new.tour_pos[5] == new.tour_pos[7]
    assert np.array_equal(new.order[new.tour_pos[cid >= 0]], cid[cid >= 0])
    # 5. probes on an evenly served episode: visits at 40, 80, ..., 240
    N, T, eps = 30, 240.0, 98.36
    wn = rng.uniform(0.13, 1.0, N)
    even = [np.arange(40, 241, 40) for _ in range(N)]
    s = first_visit_split(even, wn, T, 60.0, eps)
    assert abs(s["before"]["omega"] - 40.0 ** 2 / 480.0) < 1e-9 and s["before"]["V"] == 0.0
    assert abs(s["all"]["omega"] - 20.0) < 1e-9 and abs(s["after_rate"]["omega"] - 20.0) < 1e-9
    assert abs(s["first_wmean"] - 40.0) < 1e-9 and s["share_late"] == 0.0 and s["never"] == 0
    assert abs(compose(s, s) - s["all"]["kappa"]) < 1e-9
    t = time_split(even, wn, T, 60.0, eps, 100.0)
    assert abs(t["early"]["omega"] - 1800.0 / 240.0) < 1e-9 and abs(t["late"]["omega"] - 12.5) < 1e-9
    assert abs(t["clock_at_cut"] - 20.0) < 1e-9 and abs(t["seen_at_cut"] - 1.0) < 1e-9
    #    an uneven episode with late and missing first collections; the two splits add up to the same total
    late = [np.array([90, 130, 230]) if i % 3 == 0 else (np.array([]) if i == 1 else np.array([20, 70, 110, 200]))
            for i in range(N)]
    s2 = first_visit_split(late, wn, T, 60.0, eps)
    t2 = time_split(late, wn, T, 60.0, eps, 60.0)
    assert s2["never"] == 1 and abs(s2["share_late"] - 11 / 30) < 1e-9
    assert abs(s2["before"]["kappa"] + s2["after"]["kappa"] - s2["all"]["kappa"]) < 1e-9
    assert abs(t2["early"]["kappa"] + t2["late"]["kappa"] - s2["all"]["kappa"]) < 1e-9
    assert s2["before"]["V"] > 0 and 0.0 < t2["seen_at_cut"] < 1.0
    try:                                                            # cross-check with the frozen probe if present
        import scr_core
    except ImportError:
        scr_core = None
    if scr_core is not None:
        d = scr_core.gap_decomposition(late, wn, np.zeros(N, int), T, 60.0, eps)
        assert abs(d["actual"]["kappa"] - s2["all"]["kappa"]) < 1e-9
        assert abs(d["before_first_visit"]["kappa"] - s2["before"]["kappa"]) < 1e-9
    print("regime at lap 55:", {th: steady_choice(float(th), 55.0, cfg) for th in (40, 60, 80, 100, 120)})
    print("split  ", {k: round(v, 3) for k, v in s2["before"].items()}, {k: round(v, 3) for k, v in s2["after"].items()})
    print("par_core selftest ok")


if __name__ == "__main__":
    _selftest()

"""Static helpers used by the sweep (scr_core): disk clustering, a nominal closed tour and the time budget of a
territory; also a threshold-aware candidate index and rollout terminal cost, which TASR does not use.
Pure numpy.  No environment import, no arrival table, no future data.  Inputs are static quantities (PoI
positions, weights, per-PoI mean arrival rate, AoI threshold, slot constants) and the belief state the planner holds.

Relaxation
  "One UAV, one place at a time" is relaxed into a time budget.  Each cluster k of a territory then has a
  closed-form revisit period T_k(lam) with three regimes (free / pinned at the threshold / late), and one price
  lam per territory makes the periods fit the flight-collection budget (polling law).

Units
  ages, periods, delays : slots
  cost                  : numerator of replica.kappa_num  (AoI area in s^2, TS*em_coef per violating
                          PoI-slot), already multiplied by the normalised weight wn
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------------------------------
# cost model
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CostModel:
    ts: float                  # slot length [s]
    bar: float                 # AoI threshold [slots]  (spec.BAR)
    aoi_unit: float            # cost per slot per slot of age            (= ts**2)
    viol_unit: float           # cost per violating PoI-slot              (= ts*em_coef)
    viol_onset: float          # v (slots since last collection) from which a slot counts as violating;
                               # default = bar
    hop_m: float = 400.0       # metres per slot when hopping (no collection time left)
    step_m: float = 150.0      # metres per slot when stepping
    step_collect_s: float = 12.5
    hover_collect_s: float = 20.0

    @classmethod
    def from_spec(cls, spec, viol_onset: Optional[float] = None) -> "CostModel":
        ts, bar = float(spec.TS), float(spec.BAR)
        return cls(ts=ts, bar=bar, aoi_unit=ts * ts, viol_unit=ts * float(spec.em_coef),
                   viol_onset=float(bar if viol_onset is None else viol_onset))

    @property
    def eps_slots(self) -> float:
        """Violation penalty in slots of AoI (the paper's epsilon)."""
        return self.viol_unit / self.aoi_unit

    @property
    def slot_per_collect_s(self) -> float:
        """UAV time, in hop-slot equivalents, that one second of collection costs.
        Stepping: a slot gives step_collect_s seconds and step_m of progress instead of hop_m.
        Hovering: a slot gives hover_collect_s seconds and no progress.  Both are 0.05 here."""
        return min((1.0 - self.step_m / self.hop_m) / self.step_collect_s, 1.0 / self.hover_collect_s)


@dataclass(frozen=True)
class TaroConfig:
    index_on: bool = True      # threshold term in candidate ranking and in-rollout retargeting
    terminal_on: bool = True   # relaxation bias as rollout terminal cost
    anticipate: bool = True    # use ages at the anticipated collection time (False: ablation)
    triage: bool = True        # honour planned-late clusters (False: every cluster treated as protected)
    eta: float = 1.0           # weight of the terminal cost (theory: 1)
    margin: float = 0.0        # plan to serve `margin` slots before the violation onset
    lead: float = 1.0          # slots between arriving and the collection taking effect
    n_urgent: int = 4          # candidate slots reserved for distinct urgent clusters
    r_cluster_m: float = 300.0 # disk radius of the static clustering
    r_srv_m: float = 200.0     # nominal distance from which a PoI is served
    t_pkt_s: float = 0.18      # mean per-packet transmission time at Delta = 1 Mb (measured in Beijing)
    cap_scale: float = 1.0     # multiplies the time budget (knob)
    cap_min: float = 0.2
    t_min: float = 1.0
    viol_onset: Optional[float] = None   # None -> spec.BAR
    last_in_seconds: bool = True         # unit of state.last / state.prev


def aoi_area(cm: CostModel, a, d):
    """sum_{k<d} aoi_unit*(a+k+1/2): AoI area added over the next d slots when the AoI clock reads a."""
    return cm.aoi_unit * (a * d + 0.5 * d * d)


def viol_slots(cm: CostModel, v, d):
    """Number of the next d slots that count as violating when the violation clock reads v."""
    return np.maximum(d - np.maximum(cm.viol_onset - v, 0.0), 0.0)


def slots_since(stamp, t_slot: float, ts: float, in_seconds: bool = True):
    """Clock in slots from a time stamp (NaN = never -> counted from 0)."""
    s = np.asarray(stamp, dtype=float)
    s = np.where(np.isnan(s), 0.0, s)
    return t_slot - (s / ts if in_seconds else s)


def hop_slots(dist_m, cm: CostModel, r_srv_m: float):
    """Slots of flight before a PoI at dist_m can be served (optimistic: straight hops)."""
    return np.ceil(np.maximum(np.asarray(dist_m, dtype=float) - r_srv_m, 0.0) / cm.hop_m)


# --------------------------------------------------------------------------------------------------
# single-cluster relaxation: closed form
# --------------------------------------------------------------------------------------------------
def relax_period(x, theta: float, eps: float):
    """Optimal revisit period of one cluster under a price on UAV time.

    Normalised average cost for period T (x = lam*tau/(W*aoi_unit), slots^2):
        j(T) = T/2 + eps*max(T-theta, 0)/T + x/T
    Minimiser:
        free    x <  theta^2/2                     T = sqrt(2x)            (square-root law)
        pinned  theta^2/2 <= x <= theta^2/2+eps*theta   T = theta          (served just in time)
        late    x >  theta^2/2 + eps*theta         T = sqrt(2(x-eps*theta)) (deliberately late)
    T is continuous and non-decreasing in x; the plateau has width eps*theta.
    """
    x = np.asarray(x, dtype=float)
    lo, hi = 0.5 * theta * theta, 0.5 * theta * theta + eps * theta
    t_free = np.sqrt(2.0 * np.maximum(x, 0.0))
    t_late = np.sqrt(2.0 * np.maximum(x - eps * theta, 0.0))
    return np.where(x < lo, t_free, np.where(x <= hi, theta, t_late))


def relax_cost(T, x, theta: float, eps: float):
    """j(T) above (multiply by W*aoi_unit for cost per slot)."""
    T = np.asarray(T, dtype=float)
    return 0.5 * T + eps * np.maximum(T - theta, 0.0) / T + np.asarray(x, dtype=float) / T


def whittle_index(v, theta: float, eps: float):
    """Price (in units of W*aoi_unit/tau) at which serving at age v is optimal: inverse of relax_period.
    v^2/2 below the threshold, plus a jump eps*theta from the threshold on."""
    v = np.asarray(v, dtype=float)
    return 0.5 * v * v + eps * theta * (v >= theta)


def solve_price(W, tau, cap: float, theta: float, eps: float, aoi_unit: float, t_min: float = 1.0,
                iters: int = 200):
    """Price lam with sum_k tau_k/T_k(lam) = cap (time budget).  Returns (lam, T_k)."""
    W = np.maximum(np.asarray(W, dtype=float), 1e-300)
    tau = np.asarray(tau, dtype=float)

    def periods(lam):
        return np.maximum(relax_period(lam * tau / (W * aoi_unit), theta, eps), t_min)

    def load(lam):
        return float(np.sum(tau / periods(lam)))

    if load(0.0) <= cap:                       # no scarcity
        return 0.0, periods(0.0)
    pos = tau > 0
    p0 = tau.sum() / cap                       # uniform period (polling law)
    lam = float(np.mean(W[pos]) * aoi_unit * p0 * p0 / (2.0 * np.mean(tau[pos])))
    lo = hi = lam
    for _ in range(400):                       # load(0+) > cap, so this stops
        if load(lo) > cap:
            break
        lo /= 4.0
    for _ in range(400):                       # load -> 0 as lam grows, so this stops
        if load(hi) <= cap:
            break
        hi *= 4.0
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        if load(mid) > cap:
            lo = mid
        else:
            hi = mid
    return hi, periods(hi)


# --------------------------------------------------------------------------------------------------
# static geometry: clusters and a nominal tour
# --------------------------------------------------------------------------------------------------
def greedy_disk_cover(xy, radius: float):
    """Cover points with disks centred on points: repeatedly take the point covering most uncovered
    points.  Returns labels (n,) and cluster centroids (K, 2).  Deterministic (ties -> lowest index)."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    dist = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    cover = dist <= radius
    free = np.ones(n, dtype=bool)
    labels = np.full(n, -1, dtype=int)
    centers = []
    while free.any():
        gain = (cover & free[None, :]).sum(axis=1)
        pick = int(np.argmax(gain))
        members = cover[pick] & free
        labels[members] = len(centers)
        centers.append(xy[members].mean(axis=0))
        free &= ~members
    return labels, np.asarray(centers, dtype=float).reshape(-1, 2)


def closed_tour(pts):
    """Nearest-neighbour + 2-opt closed tour.  Returns (order, length, detour) with
    detour[k] = d(prev,k)+d(k,next)-d(prev,next): the travel saved by skipping k."""
    pts = np.asarray(pts, dtype=float)
    K = len(pts)
    if K == 1:
        return np.zeros(1, dtype=int), 0.0, np.zeros(1)
    D = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    order, left = [0], set(range(1, K))
    while left:
        nxt = min(left, key=lambda j: (D[order[-1], j], j))
        order.append(nxt)
        left.remove(nxt)
    improved = K > 3
    while improved:
        improved = False
        for i in range(K - 1):
            for j in range(i + 2, K if i > 0 else K - 1):
                a, b, c, d = order[i], order[i + 1], order[j], order[(j + 1) % K]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    order[i + 1:j + 1] = order[i + 1:j + 1][::-1]
                    improved = True
    order = np.asarray(order, dtype=int)
    prv, nxt = np.roll(order, 1), np.roll(order, -1)
    length = float(D[order, nxt].sum())
    detour = np.zeros(K)
    detour[order] = D[prv, order] + D[order, nxt] - D[prv, nxt]
    return order, length, detour


# --------------------------------------------------------------------------------------------------
# territory plan (offline, static inputs only)
# --------------------------------------------------------------------------------------------------
@dataclass
class TerritoryPlan:
    mask: np.ndarray        # (N,) bool   PoIs of this territory
    cluster_id: np.ndarray  # (N,) int    -1 outside the territory
    centers: np.ndarray     # (K, 2) m
    order: np.ndarray       # (K,)        nominal tour over clusters
    tour_m: float
    tau_k: np.ndarray       # (K,) travel price of one visit [slots]; sums to tour_m/hop_m
    W_k: np.ndarray         # (K,) cluster weight
    T_k: np.ndarray         # (K,) planned revisit period [slots]
    T_star: np.ndarray      # (N,) planned period per PoI (inf outside)
    g: np.ndarray           # (N,) planned average cost rate per PoI [cost/slot] (0 outside)
    protect: np.ndarray     # (N,) bool   planned period within the planning threshold
    lam: float              # price of one slot of UAV time [cost]
    rho: float              # share of UAV time that collection needs
    cap: float              # time budget left for flight (after cap_scale)
    theta_plan: float       # planning threshold = viol_onset - margin

    def summary(self) -> dict:
        tol = 1e-6
        free = self.T_k < self.theta_plan - tol
        late = self.T_k > self.theta_plan + tol
        pinned = ~free & ~late
        wsum = float(self.W_k.sum())
        travel = float(self.tau_k.sum())
        return dict(n_poi=int(self.mask.sum()), n_cluster=int(len(self.T_k)), tour_m=round(self.tour_m, 1),
                    travel_slots=round(travel, 3), rho=round(self.rho, 4), cap=round(self.cap, 4),
                    polling_period=round(travel / self.cap, 2), lam=float(self.lam),
                    theta_plan=float(self.theta_plan),
                    n_free=int(free.sum()), n_pinned=int(pinned.sum()), n_late=int(late.sum()),
                    w_share_free=round(float(self.W_k[free].sum()) / wsum, 4),
                    w_share_pinned=round(float(self.W_k[pinned].sum()) / wsum, 4),
                    w_share_late=round(float(self.W_k[late].sum()) / wsum, 4),
                    T_min=round(float(self.T_k.min()), 2), T_median=round(float(np.median(self.T_k)), 2),
                    T_max=round(float(self.T_k.max()), 2),
                    load=round(float(np.sum(self.tau_k / self.T_k)), 4))


def calibrate_territory(xy_m, mask, wn, rates, cm: CostModel, cfg: TaroConfig) -> TerritoryPlan:
    """Offline plan of one territory from static inputs.

    xy_m (N,2) PoI positions in metres; mask (N,) territory; wn (N,) normalised weights (as in
    kappa_num); rates (N,) mean arrivals per slot (declared static input, same source as the planner).
    """
    xy_m = np.asarray(xy_m, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    wn = np.asarray(wn, dtype=float)
    rates = np.asarray(rates, dtype=float)
    N, idx = len(xy_m), np.flatnonzero(mask)
    labels, centers = greedy_disk_cover(xy_m[idx], cfg.r_cluster_m)
    order, tour_m, detour = closed_tour(centers)
    K = len(centers)
    travel = tour_m / cm.hop_m
    share = detour + max(tour_m - float(detour.sum()), 0.0) / K + 1e-9   # own detour + equal backbone
    tau_k = travel * share / share.sum()
    W_k = np.bincount(labels, weights=wn[idx], minlength=K)
    rho = cm.slot_per_collect_s * cfg.t_pkt_s * float(rates[idx].sum())
    cap = cfg.cap_scale * max(1.0 - rho, cfg.cap_min)
    theta = max(cm.viol_onset - cfg.margin, cfg.t_min)
    lam, T_k = solve_price(W_k, tau_k, cap, theta, cm.eps_slots, cm.aoi_unit, cfg.t_min)
    g_k = W_k * cm.aoi_unit * relax_cost(T_k, lam * tau_k / (np.maximum(W_k, 1e-300) * cm.aoi_unit),
                                         theta, cm.eps_slots)
    cluster_id = np.full(N, -1, dtype=int)
    cluster_id[idx] = labels
    T_star = np.full(N, np.inf)
    T_star[idx] = T_k[labels]
    g = np.zeros(N)
    g[idx] = g_k[labels] * wn[idx] / np.maximum(W_k[labels], 1e-300)
    protect = np.zeros(N, dtype=bool)
    protect[idx] = T_k[labels] <= theta + 1e-6
    return TerritoryPlan(mask=mask, cluster_id=cluster_id, centers=centers, order=order, tour_m=tour_m,
                         tau_k=tau_k, W_k=W_k, T_k=T_k, T_star=T_star, g=g, protect=protect,
                         lam=float(lam), rho=float(rho), cap=float(cap), theta_plan=float(theta))


# --------------------------------------------------------------------------------------------------
# online pieces used by the planner
# --------------------------------------------------------------------------------------------------
def threshold_bonus(plan: TerritoryPlan, cm: CostModel, cfg: TaroConfig, w, v, tau):
    """Term to ADD to the G-rate score w*(A+tau)/(tau+1): the threshold part of the T-AoI cost rate at
    the anticipated collection time, w*eps*1{due}/(tau+1).

    w: the weight vector G-rate itself uses; v: slots since last collection (belief); tau: flight slots
    to each PoI.  Zero outside the territory.  With eps -> 0 or index_on False the score is G-rate.
    """
    v = np.asarray(v, dtype=float)
    tau = np.asarray(tau, dtype=float)
    arrive = v + (tau if cfg.anticipate else 0.0) + cfg.lead
    if cfg.triage:      # a planned-late cluster becomes urgent only at its own planned period
        due_age = np.where(plan.protect, plan.theta_plan, np.maximum(plan.T_star, cm.viol_onset))
    else:
        due_age = np.full(len(v), plan.theta_plan)
    on = plan.mask & (arrive >= due_age)
    return np.where(on, np.asarray(w, dtype=float) * cm.eps_slots / (tau + 1.0), 0.0)


def candidate_set(base, bonus, cluster_id, ncand: int, n_urgent: int):
    """Candidate targets.  base: G-rate scores with -inf outside the territory.  bonus: threshold_bonus
    or None.  Without any positive bonus this is exactly argsort(-base, stable)[:ncand] (variant 1).
    Otherwise the best PoI of each of the n_urgent most urgent clusters comes first, then G-rate order."""
    base = np.asarray(base, dtype=float)
    order = np.argsort(-base, kind="stable")
    if bonus is None or n_urgent <= 0 or not np.any(np.asarray(bonus) > 0):
        return order[:ncand]
    bonus = np.asarray(bonus, dtype=float)
    valid = (cluster_id >= 0) & np.isfinite(base)
    mass = np.bincount(cluster_id[valid], weights=bonus[valid], minlength=int(cluster_id.max()) + 1)
    aug = np.where(valid, base + bonus, -np.inf)
    chosen = []
    for k in np.argsort(-mass, kind="stable")[:n_urgent]:
        if mass[k] <= 0:
            break
        members = np.flatnonzero(valid & (cluster_id == k))
        chosen.append(int(members[np.argmax(aug[members])]))
    for i in order:
        if len(chosen) >= ncand:
            break
        if int(i) not in chosen:
            chosen.append(int(i))
    return np.asarray(chosen[:ncand], dtype=int)


def terminal_cost(plan: TerritoryPlan, cm: CostModel, cfg: TaroConfig, wn, a, v, tau, slots_left: float):
    """Relaxation bias at the end of a rollout, in kappa-numerator units (divide by the same
    denominator as the rollout value, then add).

    For each PoI of the territory the next collection is predicted at
        d = max(tau, T* - v)      (not before the UAV can be there, not before the plan serves it)
    capped at the slots left in the episode.  The PoI contributes the cost it accrues until then minus
    its planned average rate:   wn*(AoI area + violation) - g*d.
    PoIs that are on time contribute the same for every end position; PoIs the UAV can no longer reach
    by their planned time pull the end position towards them, with the full threshold penalty once the
    delay crosses the violation onset.

    a: AoI clock (slots since the generation of the last collected packet), v: violation clock (slots
    since last collection), tau: flight slots from the rollout's end position.
    """
    idx = np.flatnonzero(plan.mask)
    a = np.asarray(a, dtype=float)[idx]
    v = np.asarray(v, dtype=float)[idx]
    tau = np.asarray(tau, dtype=float)[idx] if cfg.anticipate else np.zeros(len(idx))
    T = plan.T_star[idx] if cfg.triage else np.minimum(plan.T_star[idx], plan.theta_plan)
    d = np.clip(np.maximum(tau, T - v), 0.0, max(float(slots_left), 0.0))
    cost = np.asarray(wn, dtype=float)[idx] * (aoi_area(cm, a, d) + cm.viol_unit * viol_slots(cm, v, d))
    return cfg.eta * float(np.sum(cost - plan.g[idx] * d))


# --------------------------------------------------------------------------------------------------
# self-test on synthetic data (no environment):  python taro_core.py
# --------------------------------------------------------------------------------------------------
def _selftest(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    N, ts = 120, 20.0
    cl = rng.uniform(300, 3900, size=(30, 2))
    xy = cl[rng.integers(0, 30, N)] + rng.normal(0, 120, size=(N, 2))
    w = rng.uniform(0.13, 1.0, N)
    wn = w / w.sum()
    rates = rng.uniform(0.1, 0.5, N)
    mask = np.ones(N, dtype=bool)
    cfg = TaroConfig()
    for bar in (40.0, 60.0, 100.0):
        cm = CostModel(ts=ts, bar=bar, aoi_unit=ts * ts, viol_unit=ts * 480000.0 / 244, viol_onset=bar)
        plan = calibrate_territory(xy, mask, wn, rates, cm, cfg)
        s = plan.summary()
        # 1. the time budget is met with equality
        assert abs(s["load"] - plan.cap) < 1e-3 * plan.cap, s
        # 2. closed form is the global minimiser: compare with a wide multiplicative grid (plus the kink)
        x = plan.lam * plan.tau_k / (plan.W_k * cm.aoi_unit)
        for k in range(len(plan.T_k)):
            grid = np.maximum(plan.T_k[k] * np.exp(np.linspace(-3.0, 3.0, 12001)), cfg.t_min)
            grid = np.append(grid, plan.theta_plan)
            j = relax_cost(grid, x[k], plan.theta_plan, cm.eps_slots)
            jk = float(relax_cost(plan.T_k[k], x[k], plan.theta_plan, cm.eps_slots))
            assert jk <= j.min() + 1e-9 * max(1.0, abs(jk)), (k, plan.T_k[k], jk, j.min())
        # 3. index is the inverse of the period map outside the plateau (and above the t_min clip)
        free = (plan.T_k < plan.theta_plan - 1e-6) & (plan.T_k > cfg.t_min + 1e-9)
        assert np.allclose(whittle_index(plan.T_k[free], plan.theta_plan, cm.eps_slots), x[free])
        # 4. vectorised cumulative costs = loops
        a, v, d = 7.0, bar - 5.0, 12.0
        loop_area = sum(cm.aoi_unit * (a + k + 0.5) for k in range(12))
        loop_viol = sum(1 for k in range(12) if v + k >= cm.viol_onset)
        assert abs(aoi_area(cm, a, d) - loop_area) < 1e-6 and viol_slots(cm, v, d) == loop_viol
        # 5. terminal cost: being closer to an overdue PoI is never worse, on-time PoIs are indifferent
        v_all = np.minimum(plan.T_star - 10.0, 5.0)           # everybody comfortably on time
        t0 = terminal_cost(plan, cm, cfg, wn, v_all, v_all, np.zeros(N), 240)
        t1 = terminal_cost(plan, cm, cfg, wn, v_all, v_all, np.full(N, 3.0), 240)
        assert abs(t0 - t1) < 1e-9 * max(1.0, abs(t0))
        v_all[0] = plan.T_star[0] + 2.0                        # one PoI overdue
        far = np.zeros(N); far[0] = 6.0
        assert terminal_cost(plan, cm, cfg, wn, v_all, v_all, far, 240) > \
            terminal_cost(plan, cm, cfg, wn, v_all, v_all, np.zeros(N), 240)
        # 6. candidates: no bonus -> G-rate order; with bonus -> urgent cluster first
        base = rng.uniform(0, 10, N)
        assert np.array_equal(candidate_set(base, None, plan.cluster_id, 8, 4),
                              np.argsort(-base, kind="stable")[:8])
        bonus = threshold_bonus(plan, cm, cfg, w, v_all, far)
        cand = candidate_set(base, bonus, plan.cluster_id, 8, 4)
        assert len(cand) == 8 and len(set(cand.tolist())) == 8
        if bonus[0] > 0:
            assert plan.cluster_id[cand[0]] == plan.cluster_id[0]
        off = TaroConfig(index_on=False)
        assert off.index_on is False
        print(f"bar={bar:5.0f}", {k: s[k] for k in ("n_cluster", "travel_slots", "rho", "polling_period",
                                                     "n_free", "n_pinned", "n_late", "w_share_late",
                                                     "T_min", "T_median", "T_max")})
    print("taro_core selftest ok")


if __name__ == "__main__":
    _selftest()

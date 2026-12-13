"""Rehearsal and stop-and-go helpers for planners_reh (optional extensions, not used by TASR).  Pure numpy.

  1. Rehearsal.  Before take-off the fleet flies the mission in model worlds (same dynamics, arrivals drawn from the
     per-PoI mean rates, never the real arrival table) once with every territory greedy and once with every
     territory swept, in the same n model worlds.  Each territory then keeps the base policy that cost it less
     there (select()).
  2. Stop-and-go modes.  A candidate is a (target, mode) pair; the mode is a short prefix executed before the UAV
     follows to the target: "dwell<k>" = hover k slots, "slow<k>" = k slots of 150 m steps towards the target,
     "go" = variant 1.  The prefix runs to its end: no release and no new decision inside it, in the rollout and in
     the real episode alike.
Also here: territory_cost (the T-AoI of an episode split by territory) and two acceptance checks (gate_d1, gate_d2).

Units: slots.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------------------------------
# stop-and-go modes
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Mode:
    name: str
    kind: str        # "go" | "dwell" | "slow"
    k: int           # prefix length in slots; 0 for "go"


M7 = ("go", "dwell1", "dwell2", "dwell3", "dwell5", "slow2", "slow5")      # the stop-and-go set
_MODE_RE = re.compile(r"^(dwell|slow)([1-9][0-9]*)$")


def parse_modes(names) -> tuple:
    """Mode names -> Mode objects.  "go" must come first: equal values resolve to the earliest entry, as
    np.argmin does in variant 1, so a mode has to be strictly better than "go" to be taken."""
    out, seen = [], set()
    for name in names:
        name = str(name)
        if name in seen:
            raise ValueError(f"mode {name!r} is listed twice")
        seen.add(name)
        if name == "go":
            out.append(Mode("go", "go", 0))
            continue
        match = _MODE_RE.match(name)
        if match is None:
            raise ValueError(f"unknown mode {name!r}: use 'go', 'dwell<k>' or 'slow<k>' with k >= 1")
        out.append(Mode(name, match.group(1), int(match.group(2))))
    if not out or out[0].name != "go":
        raise ValueError("the first mode must be 'go'")
    return tuple(out)


def prefix_step(mode: Mode, h: int) -> str:
    """What the UAV does at step h (0-based) after a decision that chose `mode`:
    'hover', 'slow' (a 150 m step towards the target, never a hop) or 'follow' (the frozen follower)."""
    if h < mode.k:
        return "hover" if mode.kind == "dwell" else "slow"
    return "follow"


class PrefixState:
    """One per UAV: the prefix chosen at its last real decision, as it is being executed."""

    def __init__(self):
        self.kind = "go"
        self.left = 0            # slots of the prefix still to execute
        self.target = -1         # the PoI chosen with it (the aim of a "slow" prefix)

    def start(self, mode: Mode, target: int) -> None:
        self.kind, self.left, self.target = mode.kind, int(mode.k), int(target)

    def next(self):
        """Called once per real slot.  Returns (what to do in this slot, target) and counts the slot."""
        if self.left <= 0:
            return "follow", self.target
        self.left -= 1
        return ("hover" if self.kind == "dwell" else "slow"), self.target


@dataclass(frozen=True)
class RehConfig:
    choice: tuple = None        # one entry per UAV, "sweep" | "greedy": the base policy of that territory for the
                                # whole episode, fixed before take-off.  None: leave the parent's setting alone
    modes: tuple = ("go",)      # ("go",) = no stop-and-go candidates (the parent's decision code is used as is)
    hover_action: int = 0       # index of the hover action (action 0 in the replica)

    def __post_init__(self):
        if self.choice is not None:
            choice = tuple(str(c) for c in self.choice)
            if not choice or any(c not in ("sweep", "greedy") for c in choice):
                raise ValueError(f"choice entries must be 'sweep' or 'greedy', got {self.choice!r}")
            object.__setattr__(self, "choice", choice)
        object.__setattr__(self, "modes", tuple(str(m) for m in self.modes))
        parse_modes(self.modes)
        if int(self.hover_action) < 0:
            raise ValueError("hover_action >= 0 is required")


# --------------------------------------------------------------------------------------------------
# the model world: arrivals drawn from the declared mean rates
# --------------------------------------------------------------------------------------------------
def _is_count_table(a) -> bool:
    return bool(a.ndim == 2 and np.all(np.isfinite(a)) and np.all(a >= 0) and np.all(a == np.round(a)))


def table_stats(table, block: int = 10) -> dict:
    """How far an arrival table (rows = PoIs, columns = slots) is from independent draws at each row's mean
    rate, which is what the planner's rollouts and the model worlds assume.
      block_dispersion   variance of the arrivals summed over blocks of `block` slots, divided by its value
                         under independent draws (Bernoulli for a 0/1 table, Poisson otherwise):
                         1 = independent, above 1 = bursty, below 1 = more regular than chance
      lag1               lag-1 autocorrelation of a row
      drift              (mean of the second half - mean of the first half) / row mean
    Medians and 10th / 90th percentiles over the rows with a positive mean."""
    a = np.asarray(table, dtype=float)
    if not _is_count_table(a):
        raise ValueError("the arrival table must be a 2-D array of non-negative integers (packets per slot)")
    n_poi, n_slot = a.shape
    mean = a.mean(axis=1)
    binary = bool(np.all((a == 0) | (a == 1)))
    ok = mean > 0
    n_block = n_slot // int(block)
    sums = a[:, :n_block * int(block)].reshape(n_poi, n_block, int(block)).sum(axis=2)
    iid_var = int(block) * mean * ((1.0 - mean) if binary else 1.0)
    x = a - mean[:, None]
    den = (x * x).sum(axis=1)
    num = (x[:, 1:] * x[:, :-1]).sum(axis=1)
    half = n_slot // 2
    use = ok & (iid_var > 0) & (den > 0)
    disp = sums[use].var(axis=1) / iid_var[use]
    lag1 = num[use] / den[use]
    drift = (a[use][:, half:].mean(axis=1) - a[use][:, :half].mean(axis=1)) / mean[use]

    def spread(v):
        if v.size == 0:
            return None
        return dict(p10=float(np.percentile(v, 10)), median=float(np.median(v)), p90=float(np.percentile(v, 90)))

    return dict(n_poi=int(n_poi), n_slot=int(n_slot), binary=binary, max_per_slot=float(a.max()),
                rows_used=int(use.sum()), rows_without_arrivals=int((~ok).sum()),
                rate_min=float(mean.min()), rate_mean=float(mean.mean()), rate_max=float(mean.max()),
                rate_sum=float(mean.sum()), block=int(block), n_block=int(n_block),
                block_dispersion=spread(disp), lag1=spread(lag1), drift=spread(drift),
                sampling="bernoulli" if binary else "poisson")


def resample_arrivals(table, rng):
    """A model world: an arrival table of the same shape and dtype with independent draws at each row's mean
    rate.  A 0/1 table is redrawn as Bernoulli, any other count table as Poisson.  Only the row means of
    `table` are used (the declared static input of variant 1)."""
    a = np.asarray(table)
    if not _is_count_table(a.astype(float)):
        raise ValueError("the arrival table must be a 2-D array of non-negative integers (packets per slot)")
    mean = a.astype(float).mean(axis=1)
    if np.all((a == 0) | (a == 1)):
        out = rng.random(a.shape) < mean[:, None]
    else:
        out = rng.poisson(np.broadcast_to(mean[:, None], a.shape))
    return out.astype(a.dtype)


# --------------------------------------------------------------------------------------------------
# rehearsal: what each territory paid, and which base policy it keeps
# --------------------------------------------------------------------------------------------------
def territory_cost(collect_slots, wn, terr_id, T: float, theta: float, eps_slots: float) -> dict:
    """T-AoI of one episode split by territory, on the clock of scr_core.gap_decomposition's `actual`
    (every collection restarts it at 0).

    collect_slots: list of N arrays, the slots (0 < s <= T) at which each PoI was collected.
    wn: (N,) kappa weights; terr_id: (N,) territory of each PoI (-1 = none); theta, eps_slots: slots.
    The territory entries add up to `total` (weights are normalised over all PoIs)."""
    wn = np.asarray(wn, dtype=float)
    terr_id = np.asarray(terr_id, dtype=int)
    N, T = len(wn), float(T)
    wt = wn / wn.sum()
    age, viol = np.zeros(N), np.zeros(N)
    for i in range(N):
        raw = np.unique(np.asarray(collect_slots[i], dtype=float))
        raw = raw[(raw > 0) & (raw <= T)]
        g = np.diff(np.concatenate(([0.0], raw, [T])))
        age[i] = float(np.sum(g * g)) / (2.0 * T)
        viol[i] = float(np.sum(np.maximum(g - theta, 0.0))) / T

    def part(idx):
        omega, big_v = float(wt[idx] @ age[idx]), float(eps_slots * (wt[idx] @ viol[idx]))
        return dict(omega=omega, V=big_v, kappa=omega + big_v, weight=float(wt[idx].sum()), n_poi=int(np.sum(idx)))

    territories = [dict(territory=int(u), **part(terr_id == u)) for u in np.unique(terr_id[terr_id >= 0])]
    return dict(territories=territories, total=part(np.ones(N, dtype=bool)), threshold=float(theta), T=T)


def select(cost_default, cost_alt, margin: float = 0.01, labels=("greedy", "sweep")) -> dict:
    """Base policy of each territory from the rehearsal.

    cost_default, cost_alt: (n, U) arrays, territory_cost()['territories'][u]['kappa'] of the n model worlds
    under the default policy (greedy = variant 1) and under the alternative (sweep); row e of both arrays is
    the same model world.  A territory takes the alternative iff its mean paired difference is below
    -margin * (its mean cost under the default).  `fleet_choice` applies the same rule to the fleet as a whole
    (reported as a reference line; the candidate of gate D-1 is the per-territory choice)."""
    d = np.asarray(cost_default, dtype=float)
    a = np.asarray(cost_alt, dtype=float)
    if d.ndim != 2 or d.shape != a.shape or d.shape[0] < 2:
        raise ValueError("cost arrays must have the same shape (n >= 2 model worlds, U territories)")
    if margin < 0:
        raise ValueError("margin >= 0 is required")
    diff = a - d
    base = d.mean(axis=0)
    rel = diff.mean(axis=0) / base
    take = rel < -float(margin)
    fleet_diff = diff.sum(axis=1)
    fleet_rel = float(fleet_diff.mean() / d.sum(axis=1).mean())
    return dict(choice=[labels[1] if t else labels[0] for t in take],
                rel_diff=[float(v) for v in rel],
                sd_rel=[float(v) for v in diff.std(axis=0, ddof=1) / base],
                n_lower=[int(v) for v in (diff < 0).sum(axis=0)],
                fleet_choice=labels[1] if fleet_rel < -float(margin) else labels[0],
                fleet_rel_diff=fleet_rel, fleet_n_lower=int((fleet_diff < 0).sum()),
                margin=float(margin), n_worlds=int(d.shape[0]), labels=list(labels))


def choice_source(choice, labels=("greedy", "sweep")) -> str:
    """'greedy' / 'sweep' when every territory made the same choice (the real rows already exist), else 'mixed'
    (the real rows have to be run with reh {"choice": [...]})."""
    kinds = set(choice)
    if kinds == {labels[0]}:
        return labels[0]
    if kinds == {labels[1]}:
        return labels[1]
    return "mixed"


# --------------------------------------------------------------------------------------------------
# two acceptance checks
# --------------------------------------------------------------------------------------------------
def gate_d1(points, tol: float = 1.01, cap: float = 1.03, win: float = 0.95, zeta_drop: float = 0.010) -> dict:
    """Gate D-1 (rehearsal).  points: one dict per (U, threshold) with the 5-seed means of the REAL episodes:
    v1 (variant 1), sweep (whole-episode sweep), cand (the configuration the rehearsal chose), and, on the
    standard five, zeta_v1 and zeta_cand.
      (a) cand <= tol * v1 at all but at most two points, and cand <= cap * v1 everywhere;
      (b) of the points where sweep <= win * v1, cand <= win * v1 at all but at most one;
      (c) zeta_cand >= zeta_v1 - zeta_drop wherever both are given."""
    ratio = [float(p["cand"]) / float(p["v1"]) for p in points]
    n_ok = int(sum(r <= tol for r in ratio))
    wins = [i for i, p in enumerate(points) if float(p["sweep"]) <= win * float(p["v1"])]
    n_win_ok = int(sum(ratio[i] <= win for i in wins))
    zeta = [float(p["zeta_cand"]) - float(p["zeta_v1"]) for p in points
            if p.get("zeta_cand") is not None and p.get("zeta_v1") is not None]
    a = bool(n_ok >= len(points) - 2 and max(ratio) <= cap)
    b = bool(n_win_ok >= len(wins) - 1)
    c = bool(all(z >= -zeta_drop for z in zeta))
    return dict(a=a, b=b, c=c, passed=bool(a and b and c), n_points=len(points), n_within_tol=n_ok,
                worst_ratio=float(max(ratio)), mean_ratio=float(np.mean(ratio)), n_win_points=len(wins),
                n_win_kept=n_win_ok, zeta_min_diff=float(min(zeta)) if zeta else None,
                ratio=[round(r, 4) for r in ratio])


def gate_d2(points, mean_max: float = 0.98, tol: float = 1.01, zeta_drop: float = 0.010) -> dict:
    """Gate D-2 (stop-and-go modes on one base policy).  points: one dict per threshold with the 5-seed means
    base, cand and zeta_base, zeta_cand.  Adopted iff the mean of cand / base over the points is <= mean_max,
    no point is above tol * base, and zeta_cand >= zeta_base - zeta_drop at every point."""
    ratio = [float(p["cand"]) / float(p["base"]) for p in points]
    zeta = [float(p["zeta_cand"]) - float(p["zeta_base"]) for p in points]
    mean_ok = bool(float(np.mean(ratio)) <= mean_max)
    point_ok = bool(max(ratio) <= tol)
    zeta_ok = bool(min(zeta) >= -zeta_drop)
    return dict(adopted=bool(mean_ok and point_ok and zeta_ok), mean_ratio=float(np.mean(ratio)),
                worst_ratio=float(max(ratio)), zeta_min_diff=float(min(zeta)), mean_ok=mean_ok,
                point_ok=point_ok, zeta_ok=zeta_ok, ratio=[round(r, 4) for r in ratio])


# --------------------------------------------------------------------------------------------------
# self-test on synthetic data (no environment):  python reh_core.py
# --------------------------------------------------------------------------------------------------
def _selftest(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    # 1. modes
    modes = parse_modes(M7)
    assert [m.name for m in modes] == list(M7) and modes[0] == Mode("go", "go", 0)
    assert modes[3] == Mode("dwell3", "dwell", 3) and modes[6] == Mode("slow5", "slow", 5)
    assert [prefix_step(modes[3], h) for h in range(5)] == ["hover", "hover", "hover", "follow", "follow"]
    assert [prefix_step(modes[5], h) for h in range(4)] == ["slow", "slow", "follow", "follow"]
    assert [prefix_step(modes[0], h) for h in range(3)] == ["follow"] * 3
    for bad in (["dwell1"], ["go", "hop3"], ["go", "dwell0"], ["go", "dwell2", "dwell2"], []):
        try:
            parse_modes(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    state = PrefixState()
    assert state.next() == ("follow", -1) and state.left == 0
    state.start(modes[2], 7)                                        # dwell2 chosen together with PoI 7
    assert [state.next() for _ in range(4)] == [("hover", 7), ("hover", 7), ("follow", 7), ("follow", 7)]
    state.start(modes[5], 3)                                        # slow2
    assert state.left == 2 and state.next() == ("slow", 3) and state.left == 1
    cfg = RehConfig(choice=["sweep", "greedy", "sweep"], modes=list(M7))
    assert cfg.choice == ("sweep", "greedy", "sweep") and cfg.modes == M7 and RehConfig().choice is None
    for bad in (dict(choice=["sweep", "tour"]), dict(choice=[]), dict(modes=["dwell1"]), dict(hover_action=-1)):
        try:
            RehConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    # 2. model worlds: same shape, dtype and kind; row means preserved up to sampling noise
    p = rng.uniform(0.05, 0.6, 40)
    bern = (rng.random((40, 4000)) < p[:, None]).astype(np.int64)
    s = table_stats(bern)
    assert s["binary"] and s["sampling"] == "bernoulli" and s["rows_used"] == 40 and s["n_block"] == 400
    assert 0.8 < s["block_dispersion"]["median"] < 1.2 and abs(s["lag1"]["median"]) < 0.05
    assert abs(s["drift"]["median"]) < 0.1 and abs(s["rate_sum"] - bern.mean(axis=1).sum()) < 1e-9
    world = resample_arrivals(bern, np.random.default_rng(1))
    assert world.shape == bern.shape and world.dtype == bern.dtype and set(np.unique(world)) <= {0, 1}
    assert np.max(np.abs(world.mean(axis=1) - bern.mean(axis=1))) < 0.05
    again = resample_arrivals(bern, np.random.default_rng(1))
    assert np.array_equal(world, again) and not np.array_equal(world, bern)
    pois = rng.poisson(np.broadcast_to(p[:, None] * 3.0, (40, 4000))).astype(np.int32)
    s2 = table_stats(pois)
    assert not s2["binary"] and s2["sampling"] == "poisson" and 0.8 < s2["block_dispersion"]["median"] < 1.2
    world2 = resample_arrivals(pois, np.random.default_rng(2))
    assert world2.dtype == pois.dtype and world2.min() >= 0 and world2.max() > 1
    assert np.max(np.abs(world2.mean(axis=1) - pois.mean(axis=1))) < 0.15
    periodic = np.zeros((3, 4000), dtype=np.int64)
    periodic[:, ::4] = 1                                            # one packet every 4 slots: not independent
    assert table_stats(periodic)["block_dispersion"]["median"] < 0.5
    for bad in (np.ones((2, 3)) * 0.5, -np.ones((2, 3)), np.ones(5)):
        try:
            table_stats(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    # 3. territory costs add up to the whole and match the frozen clock
    N, T, eps = 30, 240.0, 98.36
    wn = rng.uniform(0.13, 1.0, N)
    terr = np.array([0] * 12 + [1] * 18)
    even = [np.arange(40, 241, 40) for _ in range(N)]               # visits at 40, 80, ..., 240
    c = territory_cost(even, wn, terr, T, 60.0, eps)
    assert abs(c["total"]["omega"] - 20.0) < 1e-9 and c["total"]["V"] == 0.0
    assert [e["territory"] for e in c["territories"]] == [0, 1] and c["territories"][1]["n_poi"] == 18
    assert abs(sum(e["kappa"] for e in c["territories"]) - c["total"]["kappa"]) < 1e-9
    assert abs(sum(e["weight"] for e in c["territories"]) - 1.0) < 1e-12
    assert abs(c["territories"][0]["kappa"] - 20.0 * c["territories"][0]["weight"]) < 1e-9
    late = [np.arange(40, 241, 40) if terr[i] == 0 else np.array([120]) for i in range(N)]
    c2 = territory_cost(late, wn, terr, T, 60.0, eps)
    w1 = c2["territories"][1]["weight"]
    assert abs(c2["territories"][1]["omega"] - 60.0 * w1) < 1e-9     # two gaps of 120: 2 * 120^2 / 480
    assert abs(c2["territories"][1]["V"] - eps * 0.5 * w1) < 1e-9     # 2 * (120 - 60) / 240
    assert abs(c2["territories"][0]["kappa"] - c["territories"][0]["kappa"]) < 1e-12
    try:                                                            # cross-check with the frozen probe if present
        import scr_core
    except ImportError:
        scr_core = None
    if scr_core is not None:
        d = scr_core.gap_decomposition(late, wn, terr, T, 60.0, eps)
        assert abs(d["actual"]["kappa"] - c2["total"]["kappa"]) < 1e-9
    # 4. the selection rule
    cost_g = np.array([[10.0, 5.0], [12.0, 5.0], [11.0, 5.0]])
    cost_s = np.array([[9.0, 5.2], [11.5, 5.1], [9.5, 4.99]])
    pick = select(cost_g, cost_s, margin=0.01)
    assert pick["choice"] == ["sweep", "greedy"] and pick["n_lower"] == [3, 1] and pick["n_worlds"] == 3
    assert abs(pick["rel_diff"][0] + 1.0 / 11.0) < 1e-12 and pick["fleet_choice"] == "sweep"
    assert choice_source(pick["choice"]) == "mixed" and choice_source(["sweep", "sweep"]) == "sweep"
    assert choice_source(["greedy"]) == "greedy"
    tie = select(cost_g, cost_g * 0.995, margin=0.01)               # half a percent lower: stays with the default
    assert tie["choice"] == ["greedy", "greedy"] and tie["fleet_choice"] == "greedy"
    assert select(cost_g, cost_g * 0.995, margin=0.0)["choice"] == ["sweep", "sweep"]
    for bad in ((cost_g[:1], cost_s[:1]), (cost_g, cost_s[:, :1])):
        try:
            select(*bad)
        except ValueError:
            continue
        raise AssertionError("shape check")
    # 5. the gates
    pts = [dict(v1=100.0, sweep=90.0, cand=90.0, zeta_v1=0.955, zeta_cand=0.977),
           dict(v1=100.0, sweep=105.0, cand=100.0, zeta_v1=0.956, zeta_cand=0.956),
           dict(v1=100.0, sweep=100.0, cand=100.5),
           dict(v1=100.0, sweep=94.0, cand=96.0)]
    g = gate_d1(pts)
    assert g["passed"] and g["n_within_tol"] == 4 and g["n_win_points"] == 2 and g["n_win_kept"] == 1
    assert abs(g["worst_ratio"] - 1.005) < 1e-12 and abs(g["zeta_min_diff"]) < 1e-12
    lost = [dict(p) for p in pts]
    lost[0]["cand"] = 97.0                                          # both win points given away
    assert not gate_d1(lost)["b"] and gate_d1(lost)["a"]
    worse = [dict(p) for p in pts]
    worse[1]["cand"] = 103.5                                        # one point above the cap
    assert not gate_d1(worse)["a"]
    three = [dict(p) for p in pts]
    for i in (1, 2, 3):
        three[i]["cand"] = 102.0                                    # three points above the tolerance
    assert not gate_d1(three)["a"]
    drop = [dict(p) for p in pts]
    drop[0]["zeta_cand"] = 0.94
    assert not gate_d1(drop)["c"] and not gate_d1(drop)["passed"]
    v1 = [44.33, 31.99, 27.61, 26.73, 26.38]
    rows = [dict(base=b, cand=0.97 * b, zeta_base=0.95, zeta_cand=0.96) for b in v1]
    assert gate_d2(rows)["adopted"] and abs(gate_d2(rows)["mean_ratio"] - 0.97) < 1e-12
    rows[2]["cand"] = 1.02 * v1[2]
    assert not gate_d2(rows)["adopted"] and not gate_d2(rows)["point_ok"]
    weak = [dict(base=b, cand=0.985 * b, zeta_base=0.95, zeta_cand=0.95) for b in v1]
    assert not gate_d2(weak)["adopted"] and gate_d2(weak)["point_ok"] and gate_d2(weak)["zeta_ok"]
    thin = [dict(base=b, cand=0.95 * b, zeta_base=0.95, zeta_cand=0.93) for b in v1]
    assert not gate_d2(thin)["adopted"] and not gate_d2(thin)["zeta_ok"]
    print("modes  ", [m.name for m in modes])
    print("select ", pick["choice"], [round(v, 4) for v in pick["rel_diff"]], "fleet", pick["fleet_choice"])
    print("gate D-1", {k: g[k] for k in ("a", "b", "c", "passed")})
    print("reh_core selftest ok")


if __name__ == "__main__":
    _selftest()

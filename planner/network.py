"""Multi-week production & distribution LP for a CPG brand (co-manufacturers -> DCs).

min   sum production cost + transport cost + holding cost + unmet-demand penalty
s.t.  factory capacity per week (shared across SKUs), factories only make their SKUs,
      DC inventory balance: I[t] = I[t-1] + inbound[t] - (demand[t] - unmet[t]), I >= 0,
      lane availability, unmet <= demand.
Solved with OR-Tools GLOP (LP). Deterministic.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

from ortools.linear_solver import pywraplp

WEEKS = list(range(1, 9))


@dataclass
class Network:
    skus: dict[str, str]
    factories: dict[str, dict]  # id -> {name, region, skus, capacity, prod_cost{sku}}
    dcs: dict[str, dict]  # id -> {name, region}
    transport: dict[tuple[str, str], float]  # (factory, dc) -> $/unit
    demand: dict[tuple[str, str, int], float]  # (dc, sku, week)
    init_inv: dict[tuple[str, str], float]
    capacity: dict[tuple[str, int], float] = field(default_factory=dict)  # (factory, week)
    closed_lanes: set[tuple[str, str, int]] = field(default_factory=set)
    holding_cost: float = 0.08
    unmet_penalty: dict[str, float] = field(default_factory=dict)

    def clone(self) -> "Network":
        return copy.deepcopy(self)


def build_network(seed: int = 3) -> Network:
    rng = random.Random(seed)
    skus = {"SKU-BAR": "Protein Bar 12ct", "SKU-DRINK": "Electrolyte Drink 6pk", "SKU-GRAN": "Oat Granola 500g", "SKU-BREW": "Cold Brew 1L"}
    factories = {
        "FAC-ALPHA": {"name": "Alpha Co-Packers", "region": "Newark NJ", "skus": ["SKU-BAR", "SKU-GRAN"], "cap": 7000,
                      "prod_cost": {"SKU-BAR": 6.10, "SKU-GRAN": 2.40}},
        "FAC-BRAVO": {"name": "Bravo Beverages", "region": "Dallas TX", "skus": ["SKU-DRINK", "SKU-BREW"], "cap": 8000,
                      "prod_cost": {"SKU-DRINK": 3.20, "SKU-BREW": 4.60}},
        "FAC-CEDAR": {"name": "Cedar Nutrition", "region": "Fresno CA", "skus": ["SKU-BAR", "SKU-DRINK"], "cap": 4500,
                      "prod_cost": {"SKU-BAR": 6.60, "SKU-DRINK": 3.55}},
        "FAC-DELTA": {"name": "Delta Foods", "region": "Chicago IL", "skus": ["SKU-GRAN", "SKU-BREW"], "cap": 3000,
                      "prod_cost": {"SKU-GRAN": 2.95, "SKU-BREW": 5.30}},
    }
    dcs = {"DC-NJ": {"name": "Newark DC", "region": "US-East"}, "DC-TX": {"name": "Dallas DC", "region": "US-Central"},
           "DC-CA": {"name": "Ontario DC", "region": "US-West"}}
    dist = {  # $/unit freight
        ("FAC-ALPHA", "DC-NJ"): 0.35, ("FAC-ALPHA", "DC-TX"): 0.95, ("FAC-ALPHA", "DC-CA"): 1.55,
        ("FAC-BRAVO", "DC-NJ"): 0.95, ("FAC-BRAVO", "DC-TX"): 0.30, ("FAC-BRAVO", "DC-CA"): 0.90,
        ("FAC-CEDAR", "DC-NJ"): 1.60, ("FAC-CEDAR", "DC-TX"): 0.90, ("FAC-CEDAR", "DC-CA"): 0.30,
        ("FAC-DELTA", "DC-NJ"): 0.70, ("FAC-DELTA", "DC-TX"): 0.65, ("FAC-DELTA", "DC-CA"): 1.20,
    }
    base = {"SKU-BAR": 1300, "SKU-DRINK": 1700, "SKU-GRAN": 1100, "SKU-BREW": 1000}
    share = {"DC-NJ": 0.40, "DC-TX": 0.30, "DC-CA": 0.30}
    demand, init = {}, {}
    for dc in dcs:
        for s in skus:
            lvl = base[s] * share[dc] * 3 * rng.uniform(0.85, 1.15)
            for w in WEEKS:
                season = 1 + 0.12 * (1 if w in (4, 5, 6) else 0)
                demand[(dc, s, w)] = round(lvl * season * rng.uniform(0.93, 1.07))
            init[(dc, s)] = round(lvl * rng.uniform(0.4, 0.9))
    cap = {(f, w): float(d["cap"]) for f, d in factories.items() for w in WEEKS}
    penalty = {"SKU-BAR": 28.0, "SKU-DRINK": 18.0, "SKU-GRAN": 12.0, "SKU-BREW": 22.0}
    return Network(skus, factories, dcs, dist, demand, init, cap, set(), 0.08, penalty)


@dataclass
class Solution:
    status: str
    total_cost: float
    production_cost: float
    transport_cost: float
    holding_cost: float
    penalty_cost: float
    unmet_units: float
    demand_units: float
    production: dict[tuple[str, str], float]  # (factory, sku) total over horizon
    flows: dict[tuple[str, str, str], float]  # (factory, dc, sku) total
    unmet_by: dict[tuple[str, str], float]  # (dc, sku)

    @property
    def service_level(self) -> float:
        return 1 - self.unmet_units / self.demand_units

    def kpis(self) -> dict:
        return {"total_cost": round(self.total_cost, 2), "unmet_units": round(self.unmet_units, 1),
                "service_level": round(self.service_level, 4),
                "cost_breakdown": {"production": round(self.production_cost, 2), "transport": round(self.transport_cost, 2),
                                   "holding": round(self.holding_cost, 2), "stockout_penalty": round(self.penalty_cost, 2)}}


def solve(net: Network) -> Solution:
    s = pywraplp.Solver.CreateSolver("GLOP")
    inf = s.infinity()
    x, y, inv, un = {}, {}, {}, {}
    for f, fd in net.factories.items():
        for k in fd["skus"]:
            for w in WEEKS:
                x[f, k, w] = s.NumVar(0, inf, "")
                for d in net.dcs:
                    ub = 0 if (f, d, w) in net.closed_lanes else inf
                    y[f, d, k, w] = s.NumVar(0, ub, "")
                s.Add(sum(y[f, d, k, w] for d in net.dcs) == x[f, k, w])
        for w in WEEKS:
            s.Add(sum(x[f, k, w] for k in fd["skus"]) <= net.capacity[(f, w)])
    for d in net.dcs:
        for k in net.skus:
            prev = net.init_inv[(d, k)]
            for w in WEEKS:
                dem = net.demand[(d, k, w)]
                inv[d, k, w] = s.NumVar(0, inf, "")
                un[d, k, w] = s.NumVar(0, dem, "")
                inbound = sum(y[f, d, k, w] for f, fd in net.factories.items() if k in fd["skus"])
                s.Add(inv[d, k, w] == prev + inbound - (dem - un[d, k, w]))
                prev = inv[d, k, w]
    prod = sum(net.factories[f]["prod_cost"][k] * v for (f, k, w), v in x.items())
    trans = sum(net.transport[(f, d)] * v for (f, d, k, w), v in y.items())
    hold = sum(net.holding_cost * v for v in inv.values())
    pen = sum(net.unmet_penalty[k] * v for (d, k, w), v in un.items())
    s.Minimize(prod + trans + hold + pen)
    st = s.Solve()
    if st != pywraplp.Solver.OPTIMAL:
        return Solution("INFEASIBLE", 0, 0, 0, 0, 0, 0, 0, {}, {}, {})
    production, flows, unmet_by = {}, {}, {}
    for (f, k, w), v in x.items():
        production[(f, k)] = production.get((f, k), 0) + v.solution_value()
    for (f, d, k, w), v in y.items():
        if v.solution_value() > 1e-6:
            flows[(f, d, k)] = flows.get((f, d, k), 0) + v.solution_value()
    for (d, k, w), v in un.items():
        if v.solution_value() > 1e-6:
            unmet_by[(d, k)] = unmet_by.get((d, k), 0) + v.solution_value()
    return Solution("OPTIMAL", s.Objective().Value(), prod.solution_value(), trans.solution_value(), hold.solution_value(),
                    pen.solution_value(), sum(v.solution_value() for v in un.values()), sum(net.demand.values()),
                    production, flows, unmet_by)


def diff(base: Solution, new: Solution, top: int = 6) -> dict:
    """Deterministic comparison that the LLM explains (it never computes these numbers)."""
    keys = set(base.flows) | set(new.flows)
    changes = sorted(((k, new.flows.get(k, 0) - base.flows.get(k, 0)) for k in keys), key=lambda kv: (-round(abs(kv[1]), 3), kv[0]))  # deterministic ties
    prod_keys = set(base.production) | set(new.production)
    return {
        "baseline": base.kpis(), "scenario": new.kpis(),
        "delta": {"total_cost": round(new.total_cost - base.total_cost, 2), "unmet_units": round(new.unmet_units - base.unmet_units, 1),
                  "service_level_pts": round((new.service_level - base.service_level) * 100, 2),
                  "production_cost": round(new.production_cost - base.production_cost, 2), "transport_cost": round(new.transport_cost - base.transport_cost, 2),
                  "holding_cost": round(new.holding_cost - base.holding_cost, 2), "stockout_penalty": round(new.penalty_cost - base.penalty_cost, 2)},
        "production_change_by_factory": {f: round(sum(new.production.get((f, k), 0) - base.production.get((f, k), 0) for (ff, k) in prod_keys if ff == f), 1)
                                         for f in sorted({f for f, _ in prod_keys})},
        "top_flow_changes": [{"factory": f, "dc": d, "sku": k, "units": round(u, 1)} for (f, d, k), u in changes[:top] if abs(u) > 0.5],
        "unmet_after": [{"dc": d, "sku": k, "units": round(u, 1)} for (d, k), u in sorted(new.unmet_by.items(), key=lambda kv: (-round(kv[1], 3), kv[0]))][:6],
    }

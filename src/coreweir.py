"""CoreWeir controller: plans fabric routes and GPU placement together.

Every number the dashboard shows comes from these functions. The GPU fleet is seeded
for end-to-end validation; fit the risk model on live DCGM / NVML telemetry in production.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.routing import solve_min_congestion_routing

SEED = 20261204
PFC_CEILING = 0.80  # RoCEv2 lossless fabrics start PFC pause storms above ~80% link load
SOH_MIN = 85.0
SRC, DST = "GPU-Pod-A", "GPU-Pod-B"
DEMAND_GBPS = {False: 90.0, True: 155.0}
COMM_SHARE = 0.30  # share of a training step spent in AllReduce (typical for large data-parallel jobs)
HOURS_PER_YEAR = 8760.0

# Reference dual-leaf optical/Ethernet fabric topology: (u, v, capacity_gbps or None for primary trunk, latency_ms).
_FABRIC_EDGES = (
    ("GPU-Pod-A", "Leaf-01", 240.0, 0.4),
    ("GPU-Pod-A", "Leaf-02", 200.0, 0.5),
    ("Leaf-01", "Opt-800G-Pri", None, 1.8),
    ("Leaf-01", "Spine-SRLinux", 140.0, 2.4),
    ("Leaf-02", "Spine-SRLinux", 160.0, 2.2),
    ("Leaf-02", "Opt-800G-Prot", 160.0, 2.9),
    ("Opt-800G-Pri", "GPU-Pod-B", None, 1.2),
    ("Spine-SRLinux", "GPU-Pod-B", 150.0, 1.9),
    ("Opt-800G-Prot", "GPU-Pod-B", 160.0, 2.1),
)

# Weights pre-installed in the switch ASIC tables; used when the controller link is down.
WCMP_PATHS: tuple[tuple[tuple[str, ...], int], ...] = (
    (("GPU-Pod-A", "Leaf-01", "Opt-800G-Pri", "GPU-Pod-B"), 2),
    (("GPU-Pod-A", "Leaf-01", "Spine-SRLinux", "GPU-Pod-B"), 3),
    (("GPU-Pod-A", "Leaf-02", "Opt-800G-Prot", "GPU-Pod-B"), 3),
)

FEATURES = ("thermal_cycles_k", "temp_headroom_c", "ecc_rate_log", "throttle_events_7d", "age_months")
N_NODES, GPUS_PER_NODE = 16, 8


# ---------------------------------------------------------------------------
# Network routing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoutePlan:
    plan_id: str
    label: str
    flows_gbps: dict[tuple[str, str], float]
    capacities_gbps: dict[tuple[str, str], float]
    loads: dict[tuple[str, str], float]
    peak_load: float
    mean_latency_ms: float
    paused_share: float  # share of demand above link capacity: must be paused (PFC) or dropped
    solve_ms: float


def build_fabric(burst: bool) -> nx.DiGraph:
    """Burst scenario: optical OSNR drop cuts the primary 800G trunk from 200 to 110 Gbps."""
    primary_cap = 110.0 if burst else 200.0
    g = nx.DiGraph()
    for u, v, cap, lat in _FABRIC_EDGES:
        g.add_edge(u, v, capacity_gbps=primary_cap if cap is None else cap, latency_ms=lat)
    return g


def evaluate_flows(
    g: nx.DiGraph, flows: dict[tuple[str, str], float], demand: float, plan_id: str, label: str, solve_ms: float = 0.0
) -> RoutePlan:
    flows = {e: float(flows.get(e, 0.0)) for e in g.edges}
    caps = {e: float(g.edges[e]["capacity_gbps"]) for e in g.edges}
    loads = {e: f / caps[e] for e, f in flows.items()}
    excess = max(max(0.0, f - caps[e]) for e, f in flows.items())
    latency = sum(f * g.edges[e]["latency_ms"] for e, f in flows.items()) / demand
    return RoutePlan(plan_id, label, flows, caps, loads, max(loads.values()), latency, excess / demand, solve_ms)


def network_waste(peak_load: float, comm_share: float = COMM_SHARE) -> float:
    # Collectives slow by the bottleneck overload factor; compute waits idle meanwhile.
    return comm_share * max(0.0, peak_load - 1.0)


def path_flows(paths: tuple[tuple[tuple[str, ...], int], ...], demand: float) -> dict[tuple[str, str], float]:
    total = sum(w for _, w in paths)
    flows: dict[tuple[str, str], float] = {}
    for path, w in paths:
        for u, v in zip(path, path[1:]):
            flows[(u, v)] = flows.get((u, v), 0.0) + demand * w / total
    return flows


def route_plans(burst: bool) -> dict[str, RoutePlan]:
    g = build_fabric(burst)
    demand = DEMAND_GBPS[burst]

    shortest = nx.shortest_path(g, SRC, DST, weight="latency_ms")
    ospf = evaluate_flows(g, path_flows(((tuple(shortest), 1),), demand), demand, "ospf", "Static OSPF shortest path")

    t0 = time.perf_counter()
    lp = solve_min_congestion_routing(g, SRC, DST, demand_gbps=demand, max_util_ceiling=PFC_CEILING)
    lp_ms = (time.perf_counter() - t0) * 1000.0
    lp_flows = {tuple(k.split("->")): v for k, v in lp["edge_flows_gbps"].items()}
    lp_plan = evaluate_flows(g, lp_flows, demand, "lp", "LP multi-path split (HiGHS)", lp_ms)

    wcmp = evaluate_flows(g, path_flows(WCMP_PATHS, demand), demand, "wcmp", "Local WCMP 2:3:3 (offline)")
    return {"ospf": ospf, "lp": lp_plan, "wcmp": wcmp}


# ---------------------------------------------------------------------------
# GPU State of Health
# ---------------------------------------------------------------------------

def _simulate_gpus(rng: np.random.Generator, wear: np.ndarray) -> pd.DataFrame:
    """Telemetry driven by one hidden wear level per GPU (0 = new, 1 = worn out)."""
    n = len(wear)
    df = pd.DataFrame({
        "thermal_cycles_k": 2.0 + 18.0 * wear + rng.normal(0.0, 1.5, n),
        "temp_headroom_c": np.clip(24.0 - 22.0 * wear + rng.normal(0.0, 2.0, n), 0.0, None),
        "ecc_rate_log": 0.5 + 4.0 * wear + rng.normal(0.0, 0.6, n),  # log(1 + corrected ECC errors/day)
        "throttle_events_7d": rng.poisson(1.0 + 14.0 * wear),
        "age_months": np.clip(6.0 + 36.0 * wear + rng.normal(0.0, 6.0, n), 1.0, None),
    })
    df["true_fault_p7"] = 1.0 / (1.0 + np.exp(-(-5.5 + 7.0 * wear)))
    return df


def _draw_wear(rng: np.random.Generator, n: int, degraded_share: float) -> np.ndarray:
    degraded = rng.random(n) < degraded_share
    return np.where(degraded, rng.beta(6.0, 3.0, n), rng.beta(2.0, 7.0, n))


@dataclass(frozen=True)
class RiskModel:
    model: Any
    auroc: float
    brier: float
    base_rate: float
    n_train_gpus: int
    n_test_gpus: int
    coefficients: dict[str, float]


def fit_risk_model(seed: int = SEED, n_gpus: int = 500, weeks: int = 12) -> RiskModel:
    """Train a 7-day fault classifier on seeded fleet history; test on GPUs never seen in training."""
    rng = np.random.default_rng(seed)
    wear0 = _draw_wear(rng, n_gpus, degraded_share=0.15)
    frames = []
    for week in range(weeks):
        wear = np.clip(wear0 + 0.01 * week, 0.0, 1.0)
        df = _simulate_gpus(rng, wear)
        df["gpu_id"] = np.arange(n_gpus)
        df["fault_next_7d"] = (rng.random(n_gpus) < df["true_fault_p7"]).astype(int)
        frames.append(df)
    hist = pd.concat(frames, ignore_index=True)

    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, test_idx = next(split.split(hist, groups=hist["gpu_id"]))
    train, test = hist.iloc[train_idx], hist.iloc[test_idx]
    assert set(train["gpu_id"]).isdisjoint(test["gpu_id"]), "GPU leaked across train/test"

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[list(FEATURES)], train["fault_next_7d"])
    p = model.predict_proba(test[list(FEATURES)])[:, 1]
    coefs = model[-1].coef_[0]
    return RiskModel(
        model=model,
        auroc=float(roc_auc_score(test["fault_next_7d"], p)),
        brier=float(brier_score_loss(test["fault_next_7d"], p)),
        base_rate=float(test["fault_next_7d"].mean()),
        n_train_gpus=int(train["gpu_id"].nunique()),
        n_test_gpus=int(test["gpu_id"].nunique()),
        coefficients={f: float(c) for f, c in zip(FEATURES, coefs)},
    )


def throttle_slowdown(headroom_c: np.ndarray) -> np.ndarray:
    # Linear clock-throttle approximation (up to 25% slower at 0 C headroom); calibrate on live NVML/DCGM data.
    return 1.0 + 0.25 * np.clip((6.0 - headroom_c) / 6.0, 0.0, 1.0)


def build_fleet(risk: RiskModel, seed: int = SEED + 1, degraded_share: float = 0.12) -> pd.DataFrame:
    """128-GPU reference fleet (16 nodes x 8 GPUs, Pod A = nodes 0-7, Pod B = nodes 8-15)."""
    rng = np.random.default_rng(seed)
    n = N_NODES * GPUS_PER_NODE
    fleet = _simulate_gpus(rng, _draw_wear(rng, n, degraded_share))
    fleet["node"] = np.repeat(np.arange(N_NODES), GPUS_PER_NODE)
    fleet["slot"] = np.tile(np.arange(GPUS_PER_NODE), N_NODES)
    fleet["gpu"] = [f"{'A' if nd < 8 else 'B'}-n{nd:02d}-g{s}" for nd, s in zip(fleet["node"], fleet["slot"])]
    fleet["p7"] = risk.model.predict_proba(fleet[list(FEATURES)])[:, 1]
    fleet["soh"] = 100.0 * (1.0 - fleet["p7"])  # SoH := 100 x (1 - predicted 7-day fault probability)
    fleet["slowdown"] = throttle_slowdown(fleet["temp_headroom_c"].to_numpy())
    return fleet


# ---------------------------------------------------------------------------
# Task placement
# ---------------------------------------------------------------------------

def place_first_fit(fleet: pd.DataFrame, k: int) -> np.ndarray:
    """Health-blind baseline: fill nodes in rack order, as a plain scheduler does."""
    return np.arange(k)


def place_health_aware(fleet: pd.DataFrame, k: int) -> np.ndarray:
    # If GPU faults are independent, P(no crash) = prod(1 - p_i); the k smallest p_i maximize it exactly.
    return np.sort(np.argsort(fleet["p7"].to_numpy(), kind="stable")[:k])


@dataclass(frozen=True)
class PlacementPlan:
    plan_id: str
    label: str
    gpu_idx: np.ndarray
    min_soh: float
    n_below_soh: int
    crash_prob: float
    expected_crashes: float
    lost_gpu_h: float
    straggler_slowdown: float
    rollback_share: float  # share of the job's GPU-hours lost to crash rollbacks and restarts
    straggler_share: float  # share lost waiting for the slowest (throttled) GPU

    @property
    def wasted_share(self) -> float:
        return min(1.0, self.rollback_share + self.straggler_share)


def evaluate_placement(
    fleet: pd.DataFrame, idx: np.ndarray, plan_id: str, label: str,
    hours: float = 24.0, ckpt_min: float = 60.0, restart_min: float = 10.0,
) -> PlacementPlan:
    sel = fleet.iloc[idx]
    k = len(idx)
    hazard_per_h = -np.log1p(-sel["p7"].to_numpy()) / 168.0
    lam = float(hazard_per_h.sum() * hours)  # expected crashes; one GPU fault stops the synchronous job
    lost_per_crash_h = ckpt_min / 2.0 / 60.0 + restart_min / 60.0  # mean rollback is half a checkpoint interval
    lost_gpu_h = lam * k * lost_per_crash_h
    slowdown = float(sel["slowdown"].max())  # every step waits for the slowest GPU
    return PlacementPlan(
        plan_id, label, idx, float(sel["soh"].min()), int((sel["soh"] < SOH_MIN).sum()),
        1.0 - math.exp(-lam), lam, lost_gpu_h, slowdown, lost_gpu_h / (k * hours), 1.0 - 1.0 / slowdown,
    )


# ---------------------------------------------------------------------------
# Digital safety twin: verify the combined route + placement plan
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanCheck:
    plan_id: str
    label: str
    route: RoutePlan
    placement: PlacementPlan
    needs_controller: bool
    reasons: tuple[str, ...]
    wasted_share: float

    @property
    def passed(self) -> bool:
        return not self.reasons


def verify_plan(
    plan_id: str, label: str, route: RoutePlan, placement: PlacementPlan, needs_controller: bool,
    offline: bool, crash_limit: float, comm_share: float,
) -> PlanCheck:
    reasons = []
    if route.peak_load > PFC_CEILING:
        reasons.append(f"Peak link load {route.peak_load:.1%} > {PFC_CEILING:.0%} RoCEv2 PFC ceiling")
    if placement.n_below_soh:
        reasons.append(f"{placement.n_below_soh} training GPUs below SoH {SOH_MIN:.0f}% (min {placement.min_soh:.1f}%)")
    if placement.crash_prob > crash_limit:
        reasons.append(f"24 h crash risk {placement.crash_prob:.1%} > {crash_limit:.0%} limit")
    if offline and needs_controller:
        reasons.append("Needs controller link (offline mode active)")
    wasted = min(1.0, placement.wasted_share + network_waste(route.peak_load, comm_share))
    return PlanCheck(plan_id, label, route, placement, needs_controller, tuple(reasons), wasted)


@dataclass(frozen=True)
class ControllerRun:
    burst: bool
    offline: bool
    comm_share: float
    routes: dict[str, RoutePlan]
    placements: dict[str, PlacementPlan]
    checks: tuple[PlanCheck, ...]
    selected: PlanCheck
    baseline: PlanCheck
    total_ms: float


def run_controller(
    fleet: pd.DataFrame, burst: bool, offline: bool, k: int = 64, crash_limit: float = 0.35,
    ckpt_min: float = 60.0, comm_share: float = COMM_SHARE,
) -> ControllerRun:
    t0 = time.perf_counter()
    routes = route_plans(burst)
    placements = {
        "first_fit": evaluate_placement(fleet, place_first_fit(fleet, k), "first_fit", "Health-blind first-fit", ckpt_min=ckpt_min),
        "health": evaluate_placement(fleet, place_health_aware(fleet, k), "health", "SoH-aware placement", ckpt_min=ckpt_min),
    }
    specs = (
        ("static", "Static baseline: OSPF + health-blind placement", "ospf", "first_fit", False),
        ("route_only", "Network-only fix: LP split + health-blind placement", "lp", "first_fit", True),
        ("coreweir", "CoreWeir: LP split + SoH-aware placement", "lp", "health", True),
        ("offline", "CoreWeir offline: local WCMP + cached SoH placement", "wcmp", "health", False),
    )
    checks = tuple(
        verify_plan(pid, lbl, routes[r], placements[p], ctrl, offline, crash_limit, comm_share)
        for pid, lbl, r, p, ctrl in specs
    )
    passing = [c for c in checks if c.passed]
    if not passing:
        raise RuntimeError("Safety twin rejected every plan; keep current config and alert operator.")
    selected = min(passing, key=lambda c: (round(c.wasted_share, 6), c.route.peak_load))
    return ControllerRun(
        burst, offline, comm_share, routes, placements, checks, selected,
        baseline=checks[0], total_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Yearly site impact
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SiteAssumptions:
    gpus: int = 1024
    kw_per_gpu: float = 0.98  # all-in site power per GPU (1,024 GPUs ~ 1 MW)
    wue_l_per_kwh: float = 1.5  # evaporative-cooled site
    eur_per_gpu_h: float = 2.2
    burst_duty: float = 0.25  # share of the year with burst + degraded-trunk conditions
    nordic_shift_share: float = 0.20  # share of site energy that is movable batch work
    nordic_wue_l_per_kwh: float = 0.1


def waste_breakdown(check: PlanCheck, burst_routes: dict[str, RoutePlan], comm_share: float,
                    site: SiteAssumptions) -> dict[str, float]:
    """Yearly share of GPU-hours lost, by cause. Bursts happen site.burst_duty of the year."""
    burst_peak = burst_routes[check.route.plan_id].peak_load
    return {
        "Network stalls": site.burst_duty * network_waste(burst_peak, comm_share),
        "Crash rollbacks": check.placement.rollback_share,
        "Thermal stragglers": check.placement.straggler_share,
    }


def site_impact(run: ControllerRun, site: SiteAssumptions) -> dict[str, Any]:
    """Yearly savings if the whole site ran this job mix, CoreWeir vs static baseline."""
    burst_routes = route_plans(True)
    parts_base = waste_breakdown(run.baseline, burst_routes, run.comm_share, site)
    parts_new = waste_breakdown(run.selected, burst_routes, run.comm_share, site)
    base, new = min(1.0, sum(parts_base.values())), min(1.0, sum(parts_new.values()))
    saved = max(0.0, base - new)
    site_kwh = site.gpus * site.kw_per_gpu * HOURS_PER_YEAR
    saved_kwh = site_kwh * saved
    nordic_kwh = site_kwh * site.nordic_shift_share
    return {
        "parts_baseline": parts_base,
        "parts_new": parts_new,
        "baseline_waste": base,
        "new_waste": new,
        "saved_share": saved,
        "saved_gpu_h": site.gpus * HOURS_PER_YEAR * saved,
        "saved_mwh": saved_kwh / 1000.0,
        "saved_water_l": saved_kwh * site.wue_l_per_kwh,
        "saved_eur": site.gpus * HOURS_PER_YEAR * saved * site.eur_per_gpu_h,
        "nordic_water_l": nordic_kwh * max(0.0, site.wue_l_per_kwh - site.nordic_wue_l_per_kwh),
    }


def eda_payload(run: ControllerRun, fleet: pd.DataFrame) -> dict[str, Any]:
    """Transaction the controller hands to Nokia EDA (dry-run preview only)."""
    sel = run.selected
    next_hops: dict[str, dict[str, float]] = {}
    for (u, v), f in sel.route.flows_gbps.items():
        if f > 1e-6:
            next_hops.setdefault(u, {})[v] = round(f, 2)
    return {
        "target": "Nokia EDA transaction -> SR Linux (gNMI set)" if sel.needs_controller else "local SR Linux ASIC tables",
        "plan": sel.plan_id,
        "next_hop_gbps": next_hops,
        "training_gpus": fleet.iloc[sel.placement.gpu_idx]["gpu"].tolist(),
        "pfc_ceiling": PFC_CEILING,
        "dry_run_verified": True,
    }

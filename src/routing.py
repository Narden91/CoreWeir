"""Minimum-congestion multi-path routing LP for CoreWeir.

Kept free of ML and CUDA imports so it also runs in the browser build.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import linprog


def solve_min_congestion_routing(
    graph: nx.DiGraph,
    source: str,
    target: str,
    demand_gbps: float,
    max_util_ceiling: float = 0.80,
) -> dict[str, Any]:
    """Minimize peak link load u + small latency tie-breaker across directed edges."""
    nodes = list(graph.nodes())
    edges = list(graph.edges(data=True))
    n_edges = len(edges)
    lat_scale = 1e-4 / max(demand_gbps, 1.0)
    c = np.array([lat_scale * float(ed["latency_ms"]) for _, _, ed in edges] + [1.0], dtype=float)

    a_eq = np.zeros((len(nodes), n_edges + 1), dtype=float)
    b_eq = np.zeros(len(nodes), dtype=float)
    node_idx = {n: i for i, n in enumerate(nodes)}
    for e_i, (u_n, v_n, _) in enumerate(edges):
        a_eq[node_idx[u_n], e_i] = 1.0
        a_eq[node_idx[v_n], e_i] = -1.0
    b_eq[node_idx[source]] = demand_gbps
    b_eq[node_idx[target]] = -demand_gbps

    a_ub = np.zeros((n_edges, n_edges + 1), dtype=float)
    b_ub = np.zeros(n_edges, dtype=float)
    for e_i, (_, _, ed) in enumerate(edges):
        a_ub[e_i, e_i] = 1.0
        a_ub[e_i, n_edges] = -float(ed["capacity_gbps"])

    bounds = [(0.0, float(ed["capacity_gbps"])) for _, _, ed in edges] + [(0.0, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Routing LP infeasible: {res.message}")

    flows = res.x[:n_edges]
    peak_load = float(res.x[n_edges])
    edge_loads = {
        f"{u}->{v}": round(float(flows[i] / float(ed["capacity_gbps"]) * 100.0), 1)
        for i, (u, v, ed) in enumerate(edges)
    }
    mean_latency = float(
        sum(flows[i] * float(edges[i][2]["latency_ms"]) for i in range(n_edges)) / max(demand_gbps, 1e-9)
    )
    return {
        "peak_load_ratio": peak_load,
        "passes_ceiling": peak_load <= max_util_ceiling,
        "mean_latency_ms": mean_latency,
        "edge_flows_gbps": {
            f"{u}->{v}": round(float(flows[i]), 2)
            for i, (u, v, _) in enumerate(edges)
            if flows[i] > 1e-4
        },
        "edge_loads_pct": edge_loads,
    }


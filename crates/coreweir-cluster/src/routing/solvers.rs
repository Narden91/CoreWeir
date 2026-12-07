//! Fabric flow evaluation and OSPF, lexicographic LP, and WCMP routing solvers.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::time::Instant;

use microlp::{ComparisonOp, OptimizationDirection, Problem, Variable};

use coreweir::error::{CoreWeirError, Result};

use super::graph::{EdgeId, Graph};
use super::PFC_CEILING;

/// Evaluated routing solution across all fabric links.
#[derive(Debug, Clone)]
pub struct RoutePlan {
    /// Short identifier (`"ospf"`, `"lp"`, `"wcmp"`).
    pub plan_id: String,
    /// Human-readable description.
    pub label: String,
    /// Full-precision `f64` flow per edge in Gbps.
    pub flows_gbps: BTreeMap<EdgeId, f64>,
    /// Link capacity per edge in Gbps.
    pub capacities_gbps: BTreeMap<EdgeId, f64>,
    /// Link utilization ratio (`flow / capacity`) per edge.
    pub loads: BTreeMap<EdgeId, f64>,
    /// Maximum utilization across all edges (`max_e f_e / cap_e`).
    pub peak_load: f64,
    /// Flow-weighted mean end-to-end latency in milliseconds.
    pub mean_latency_ms: f64,
    /// Maximum single-edge excess divided by total demand (`max_e max(0, f_e - cap_e) / demand`).
    pub paused_share: f64,
    /// Sum of excess flow above capacity across all congested links in Gbps.
    pub total_excess_gbps: f64,
    /// Edges whose flow exceeds capacity (`f_e - cap_e > 1e-9`).
    pub congested_edges: Vec<EdgeId>,
    /// Whether `peak_load <= PFC_CEILING`.
    pub passes_ceiling: bool,
    /// Solver wall-clock time in milliseconds.
    pub solve_ms: f64,
}

/// Bundle of the three evaluated routing strategies (`OSPF`, `LP`, `WCMP`).
#[derive(Debug, Clone)]
pub struct RoutePlans {
    /// Static shortest-latency OSPF route.
    pub ospf: RoutePlan,
    /// Two-pass lexicographic minimum-congestion LP multi-path split.
    pub lp: RoutePlan,
    /// Capacity-weighted multi-path WCMP split.
    pub wcmp: RoutePlan,
}

impl RoutePlans {
    /// Looks up a plan by `"ospf"`, `"lp"`, or `"wcmp"`.
    #[must_use]
    pub fn get(&self, plan_id: &str) -> Option<&RoutePlan> {
        match plan_id {
            "ospf" => Some(&self.ospf),
            "lp" => Some(&self.lp),
            "wcmp" => Some(&self.wcmp),
            _ => None,
        }
    }
}

/// Computes collective stall waste fraction from bottleneck peak link load.
#[inline]
#[must_use]
pub fn network_waste(peak_load: f64, comm_share: f64) -> f64 {
    comm_share * (peak_load - 1.0).max(0.0)
}

/// Evaluates an edge-flow assignment against `graph` capacities and latencies.
pub fn evaluate_flows(
    graph: &Graph,
    flows: &BTreeMap<EdgeId, f64>,
    demand_gbps: f64,
    plan_id: impl Into<String>,
    label: impl Into<String>,
    solve_ms: f64,
) -> Result<RoutePlan> {
    if !demand_gbps.is_finite() || demand_gbps < 0.0 {
        return Err(CoreWeirError::Routing(format!(
            "demand_gbps must be finite and >= 0, got {demand_gbps}"
        )));
    }
    if !solve_ms.is_finite() || solve_ms < 0.0 {
        return Err(CoreWeirError::Routing(format!(
            "solve_ms must be finite and >= 0, got {solve_ms}"
        )));
    }

    for (&edge_id, &flow) in flows {
        let _ = graph.edge(edge_id)?;
        if !flow.is_finite() || flow < -1e-9 {
            return Err(CoreWeirError::Routing(format!(
                "flow on edge ({}, {}) must be finite and non-negative, got {flow}",
                edge_id.0, edge_id.1
            )));
        }
    }

    let mut full_flows = BTreeMap::new();
    let mut capacities = BTreeMap::new();
    let mut loads = BTreeMap::new();
    let mut peak_load = 0.0_f64;
    let mut max_single_excess = 0.0_f64;
    let mut total_excess_gbps = 0.0_f64;
    let mut congested_edges = Vec::new();
    let mut weighted_lat_sum = 0.0_f64;

    for edge in graph.edges() {
        let id = edge.id();
        let raw_flow = flows.get(&id).copied().unwrap_or(0.0);
        let flow = if raw_flow < 0.0 { 0.0 } else { raw_flow };
        let load = flow / edge.capacity_gbps;
        let excess = (flow - edge.capacity_gbps).max(0.0);

        if load > peak_load {
            peak_load = load;
        }
        if excess > max_single_excess {
            max_single_excess = excess;
        }
        total_excess_gbps += excess;
        if flow - edge.capacity_gbps > 1e-9 {
            congested_edges.push(id);
        }
        weighted_lat_sum += flow * edge.latency_ms;

        full_flows.insert(id, flow);
        capacities.insert(id, edge.capacity_gbps);
        loads.insert(id, load);
    }

    let (mean_latency_ms, paused_share) = if demand_gbps == 0.0 {
        (0.0, 0.0)
    } else {
        (weighted_lat_sum / demand_gbps, max_single_excess / demand_gbps)
    };

    Ok(RoutePlan {
        plan_id: plan_id.into(),
        label: label.into(),
        flows_gbps: full_flows,
        capacities_gbps: capacities,
        loads,
        peak_load,
        mean_latency_ms,
        paused_share,
        total_excess_gbps,
        congested_edges,
        passes_ceiling: peak_load <= PFC_CEILING,
        solve_ms,
    })
}

fn add_flow_conservation_constraints(
    problem: &mut Problem,
    graph: &Graph,
    f_vars: &[Variable],
    source: usize,
    target: usize,
    demand_gbps: f64,
    reject_isolated_terminal: bool,
) -> Result<()> {
    let edges = graph.edges();
    let mut row_buf: Vec<(Variable, f64)> = Vec::new();
    for node in 0..graph.num_nodes() {
        row_buf.clear();
        for (e_idx, edge) in edges.iter().enumerate() {
            if edge.from == node {
                row_buf.push((f_vars[e_idx], 1.0));
            } else if edge.to == node {
                row_buf.push((f_vars[e_idx], -1.0));
            }
        }
        let rhs = if node == source {
            demand_gbps
        } else if node == target {
            -demand_gbps
        } else {
            0.0
        };
        if row_buf.is_empty() {
            if reject_isolated_terminal && rhs.abs() > 0.0 {
                return Err(CoreWeirError::Routing(format!(
                    "node {node} has no incident edges to satisfy flow conservation rhs={rhs}"
                )));
            }
        } else {
            problem.add_constraint(&row_buf, ComparisonOp::Eq, rhs);
        }
    }
    Ok(())
}

/// Solves two-pass lexicographic minimum-congestion multi-path routing via `microlp`.
pub fn solve_min_congestion_routing(
    graph: &Graph,
    source: usize,
    target: usize,
    demand_gbps: f64,
    plan_id: impl Into<String>,
    label: impl Into<String>,
) -> Result<RoutePlan> {
    let n_nodes = graph.num_nodes();
    if source >= n_nodes || target >= n_nodes {
        return Err(CoreWeirError::Routing(format!(
            "source ({source}) or target ({target}) out of range for {n_nodes} nodes"
        )));
    }
    if !demand_gbps.is_finite() || demand_gbps < 0.0 {
        return Err(CoreWeirError::Routing(format!(
            "demand_gbps must be finite and >= 0, got {demand_gbps}"
        )));
    }

    let plan_id = plan_id.into();
    let label = label.into();

    if demand_gbps == 0.0 || source == target {
        return evaluate_flows(graph, &BTreeMap::new(), 0.0, plan_id, label, 0.0);
    }

    let edges = graph.edges();
    if edges.is_empty() {
        return Err(CoreWeirError::Routing(
            "cannot route positive demand on an empty edge set".to_string(),
        ));
    }

    let t0 = Instant::now();

    let mut pass1 = Problem::new(OptimizationDirection::Minimize);
    let f_vars1: Vec<Variable> = (0..edges.len())
        .map(|_| pass1.add_var(0.0, (0.0, f64::INFINITY)))
        .collect();
    let u_var = pass1.add_var(1.0, (0.0, f64::INFINITY));

    add_flow_conservation_constraints(&mut pass1, graph, &f_vars1, source, target, demand_gbps, true)?;

    for (e_idx, edge) in edges.iter().enumerate() {
        let terms = [(f_vars1[e_idx], 1.0), (u_var, -edge.capacity_gbps)];
        pass1.add_constraint(&terms, ComparisonOp::Le, 0.0);
    }

    let outcome1 = pass1
        .solve()
        .map_err(|e| CoreWeirError::Routing(format!("LP pass 1 failed: {e}")))?;
    let sol1 = outcome1
        .into_solution()
        .map_err(|_| CoreWeirError::Routing("LP pass 1 interrupted without solution".into()))?;
    let u_star = sol1.var_value(u_var).max(0.0);

    let mut pass2 = Problem::new(OptimizationDirection::Minimize);
    let mut f_vars2: Vec<Variable> = Vec::with_capacity(edges.len());
    for edge in edges {
        let upper = ((1.0 + 1e-8) * u_star + 1e-9) * edge.capacity_gbps;
        f_vars2.push(pass2.add_var(edge.latency_ms, (0.0, upper)));
    }

    add_flow_conservation_constraints(
        &mut pass2,
        graph,
        &f_vars2,
        source,
        target,
        demand_gbps,
        false,
    )?;

    let outcome2 = pass2
        .solve()
        .map_err(|e| CoreWeirError::Routing(format!("LP pass 2 failed: {e}")))?;
    let sol2 = outcome2
        .into_solution()
        .map_err(|_| CoreWeirError::Routing("LP pass 2 interrupted without solution".into()))?;

    let mut flows = BTreeMap::new();
    for (e_idx, edge) in edges.iter().enumerate() {
        let val = sol2.var_value(f_vars2[e_idx]).max(0.0);
        flows.insert(edge.id(), val);
    }

    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    evaluate_flows(graph, &flows, demand_gbps, plan_id, label, solve_ms)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct DijkstraState {
    cost: f64,
    node: usize,
}

impl Eq for DijkstraState {}

impl Ord for DijkstraState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for DijkstraState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn shortest_path_nodes(
    graph: &Graph,
    start: usize,
    target: usize,
    blocked_node: Option<usize>,
) -> Option<Vec<usize>> {
    let n_nodes = graph.num_nodes();
    if start >= n_nodes || target >= n_nodes || blocked_node == Some(start) {
        return None;
    }
    if start == target {
        return Some(vec![start]);
    }
    let mut dist = vec![f64::INFINITY; n_nodes];
    let mut prev: Vec<Option<usize>> = vec![None; n_nodes];
    let mut heap = BinaryHeap::new();

    dist[start] = 0.0;
    heap.push(DijkstraState {
        cost: 0.0,
        node: start,
    });

    while let Some(DijkstraState { cost, node }) = heap.pop() {
        if cost > dist[node] {
            continue;
        }
        if node == target {
            break;
        }
        for &e_idx in graph.outgoing(node) {
            let edge = &graph.edges()[e_idx];
            if blocked_node == Some(edge.to) {
                continue;
            }
            let next_cost = cost + edge.latency_ms;
            if next_cost < dist[edge.to] {
                dist[edge.to] = next_cost;
                prev[edge.to] = Some(node);
                heap.push(DijkstraState {
                    cost: next_cost,
                    node: edge.to,
                });
            }
        }
    }

    if !dist[target].is_finite() {
        return None;
    }

    let mut path = Vec::new();
    let mut cur = target;
    path.push(cur);
    while cur != start {
        cur = prev[cur]?;
        path.push(cur);
    }
    path.reverse();
    Some(path)
}

fn validate_route_endpoints(graph: &Graph, source: usize, target: usize, demand_gbps: f64) -> Result<()> {
    let n_nodes = graph.num_nodes();
    if source >= n_nodes || target >= n_nodes {
        return Err(CoreWeirError::Routing(format!(
            "source ({source}) or target ({target}) out of range for {n_nodes} nodes"
        )));
    }
    if !demand_gbps.is_finite() || demand_gbps < 0.0 {
        return Err(CoreWeirError::Routing(format!(
            "demand_gbps must be finite and >= 0, got {demand_gbps}"
        )));
    }
    Ok(())
}

/// Computes single-path shortest-latency OSPF routing via Dijkstra's algorithm.
pub fn ospf_route(graph: &Graph, source: usize, target: usize, demand_gbps: f64) -> Result<RoutePlan> {
    validate_route_endpoints(graph, source, target, demand_gbps)?;
    if demand_gbps == 0.0 || source == target {
        return evaluate_flows(
            graph,
            &BTreeMap::new(),
            0.0,
            "ospf",
            "Static OSPF shortest path",
            0.0,
        );
    }

    let path = shortest_path_nodes(graph, source, target, None).ok_or_else(|| {
        CoreWeirError::Routing(format!("no directed path from node {source} to node {target}"))
    })?;

    let mut flows = BTreeMap::new();
    for win in path.windows(2) {
        *flows.entry((win[0], win[1])).or_insert(0.0) += demand_gbps;
    }

    evaluate_flows(
        graph,
        &flows,
        demand_gbps,
        "ospf",
        "Static OSPF shortest path",
        0.0,
    )
}

/// Capacity-weighted multi-path WCMP routing across distinct outgoing paths from `source` to `target`.
pub fn wcmp_route(graph: &Graph, source: usize, target: usize, demand_gbps: f64) -> Result<RoutePlan> {
    validate_route_endpoints(graph, source, target, demand_gbps)?;
    if demand_gbps == 0.0 || source == target {
        return evaluate_flows(
            graph,
            &BTreeMap::new(),
            0.0,
            "wcmp",
            "Local WCMP (offline)",
            0.0,
        );
    }

    let mut candidate_paths: Vec<(Vec<usize>, f64)> = Vec::new();
    for &e_idx in graph.outgoing(source) {
        let first = &graph.edges()[e_idx];
        let tail = if first.to == target {
            Some(vec![target])
        } else {
            shortest_path_nodes(graph, first.to, target, Some(source))
        };
        if let Some(tpath) = tail {
            let mut full = Vec::with_capacity(1 + tpath.len());
            full.push(source);
            full.extend_from_slice(&tpath);
            let mut bottleneck = f64::INFINITY;
            for win in full.windows(2) {
                let cap = graph.edge((win[0], win[1]))?.capacity_gbps;
                bottleneck = bottleneck.min(cap);
            }
            if bottleneck.is_finite() && bottleneck > 0.0 {
                candidate_paths.push((full, bottleneck));
            }
        }
    }

    if candidate_paths.is_empty() {
        return Err(CoreWeirError::Routing(format!(
            "no WCMP path from node {source} to node {target}"
        )));
    }

    let total_weight: f64 = candidate_paths.iter().map(|(_, w)| *w).sum();
    let mut flows = BTreeMap::new();
    for (path, weight) in candidate_paths {
        let share = demand_gbps * (weight / total_weight);
        for win in path.windows(2) {
            *flows.entry((win[0], win[1])).or_insert(0.0) += share;
        }
    }

    evaluate_flows(
        graph,
        &flows,
        demand_gbps,
        "wcmp",
        "Local WCMP (offline)",
        0.0,
    )
}

/// Evaluates `OSPF`, `LP`, and `WCMP` routing plans over `graph` from `source` to `target`.
pub fn route_plans_for_graph(
    graph: &Graph,
    source: usize,
    target: usize,
    demand_gbps: f64,
) -> Result<RoutePlans> {
    let ospf = ospf_route(graph, source, target, demand_gbps)?;
    let lp = solve_min_congestion_routing(
        graph,
        source,
        target,
        demand_gbps,
        "lp",
        "LP multi-path split (microlp)",
    )?;
    let wcmp = wcmp_route(graph, source, target, demand_gbps)?;
    Ok(RoutePlans { ospf, lp, wcmp })
}

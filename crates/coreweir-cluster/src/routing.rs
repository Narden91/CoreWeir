//! Fabric topology and multi-path / shortest-path / WCMP routing for CoreWeir.
//!
//! Fixes audit findings R3-LP-01 through R3-LP-04:
//! - Strict edge and demand validation (no self-loops, duplicate directed edges, or NaNs).
//! - Full `f64` flow precision indexed by typed [`EdgeId`] (`(usize, usize)`).
//! - Two-pass lexicographic LP via `microlp` without artificial `f_e <= cap_e` bounds,
//!   minimizing peak congestion `u*` first and total latency second.
//! - Additive congestion diagnostics (`total_excess_gbps`, `congested_edges`) alongside
//!   `paused_share` parity.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::time::Instant;

use microlp::{ComparisonOp, OptimizationDirection, Problem, Variable};

use coreweir::error::{CoreWeirError, Result};

/// Typed directed edge identifier `(source_node_id, target_node_id)`.
pub type EdgeId = (usize, usize);

/// RoCEv2 lossless fabric PFC pause-storm utilization ceiling (80%).
pub const PFC_CEILING: f64 = 0.80;

/// Share of a training step spent in AllReduce collectives.
pub const COMM_SHARE: f64 = 0.30;

/// Default source pod name in the reference fabric.
pub const SRC_NODE: &str = "GPU-Pod-A";

/// Default destination pod name in the reference fabric.
pub const DST_NODE: &str = "GPU-Pod-B";

/// Normal-mode fabric demand in Gbps.
pub const DEMAND_NORMAL_GBPS: f64 = 90.0;

/// Burst-mode fabric demand in Gbps.
pub const DEMAND_BURST_GBPS: f64 = 155.0;

/// Reference dual-leaf optical/Ethernet fabric edges:
/// `(u, v, capacity_gbps_or_primary_if_none, latency_ms)`.
const FABRIC_EDGES: [(&str, &str, Option<f64>, f64); 9] = [
    ("GPU-Pod-A", "Leaf-01", Some(240.0), 0.4),
    ("GPU-Pod-A", "Leaf-02", Some(200.0), 0.5),
    ("Leaf-01", "Opt-800G-Pri", None, 1.8),
    ("Leaf-01", "Spine-SRLinux", Some(140.0), 2.4),
    ("Leaf-02", "Spine-SRLinux", Some(160.0), 2.2),
    ("Leaf-02", "Opt-800G-Prot", Some(160.0), 2.9),
    ("Opt-800G-Pri", "GPU-Pod-B", None, 1.2),
    ("Spine-SRLinux", "GPU-Pod-B", Some(150.0), 1.9),
    ("Opt-800G-Prot", "GPU-Pod-B", Some(160.0), 2.1),
];

/// Pre-installed switch ASIC WCMP path weights `(path, weight)` used in offline mode.
pub const WCMP_PATHS: [(&[&str], u32); 3] = [
    (&["GPU-Pod-A", "Leaf-01", "Opt-800G-Pri", "GPU-Pod-B"], 2),
    (&["GPU-Pod-A", "Leaf-01", "Spine-SRLinux", "GPU-Pod-B"], 3),
    (&["GPU-Pod-A", "Leaf-02", "Opt-800G-Prot", "GPU-Pod-B"], 3),
];

/// Directed link in a fabric [`Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    /// Source node index.
    pub from: usize,
    /// Target node index.
    pub to: usize,
    /// Link bandwidth capacity in Gbps (`> 0`).
    pub capacity_gbps: f64,
    /// One-way propagation/switching latency in milliseconds (`>= 0`).
    pub latency_ms: f64,
}

impl Edge {
    /// Returns the typed [`EdgeId`] `(from, to)` for this edge.
    #[inline]
    #[must_use]
    pub fn id(&self) -> EdgeId {
        (self.from, self.to)
    }
}

/// Directed fabric topology graph with deterministic node/edge indexing.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    node_names: Vec<String>,
    edges: Vec<Edge>,
    adj: Vec<Vec<usize>>,
    edge_lookup: BTreeMap<EdgeId, usize>,
}

impl Graph {
    /// Creates an empty directed fabric graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a node if not already present and returns its index.
    pub fn add_node(&mut self, name: impl Into<String>) -> usize {
        let name = name.into();
        if let Some(idx) = self.node_names.iter().position(|n| n == &name) {
            return idx;
        }
        let idx = self.node_names.len();
        self.node_names.push(name);
        self.adj.push(Vec::new());
        idx
    }

    /// Looks up a node index by name.
    pub fn node_id(&self, name: &str) -> Result<usize> {
        self.node_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| CoreWeirError::Routing(format!("unknown fabric node '{name}'")))
    }

    /// Returns the node name for `id`.
    pub fn node_name(&self, id: usize) -> Result<&str> {
        self.node_names
            .get(id)
            .map(String::as_str)
            .ok_or_else(|| CoreWeirError::Routing(format!("node index {id} out of bounds")))
    }

    /// Number of nodes in the graph.
    #[inline]
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.node_names.len()
    }

    /// Slice of node names ordered by node index.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[String] {
        &self.node_names
    }

    /// Slice of directed edges in insertion order.
    #[inline]
    #[must_use]
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// Returns the edge metadata for `id`.
    pub fn edge(&self, id: EdgeId) -> Result<&Edge> {
        self.edge_lookup
            .get(&id)
            .map(|&idx| &self.edges[idx])
            .ok_or_else(|| {
                CoreWeirError::Routing(format!("edge ({}, {}) does not exist", id.0, id.1))
            })
    }

    /// Adds a validated directed edge `(from, to)`.
    ///
    /// Rejects out-of-range nodes, self-loops (`from == to`), duplicate directed edges,
    /// non-finite/non-positive `capacity_gbps`, and non-finite/negative `latency_ms`.
    pub fn add_edge(
        &mut self,
        from: usize,
        to: usize,
        capacity_gbps: f64,
        latency_ms: f64,
    ) -> Result<EdgeId> {
        let n = self.node_names.len();
        if from >= n || to >= n {
            return Err(CoreWeirError::Routing(format!(
                "edge endpoints ({from}, {to}) out of range for {n} nodes"
            )));
        }
        if from == to {
            return Err(CoreWeirError::Routing(format!(
                "self-loop edge ({from}, {to}) is not allowed"
            )));
        }
        if !capacity_gbps.is_finite() || capacity_gbps <= 0.0 {
            return Err(CoreWeirError::Routing(format!(
                "edge ({from}, {to}) capacity_gbps must be finite and > 0, got {capacity_gbps}"
            )));
        }
        if !latency_ms.is_finite() || latency_ms < 0.0 {
            return Err(CoreWeirError::Routing(format!(
                "edge ({from}, {to}) latency_ms must be finite and >= 0, got {latency_ms}"
            )));
        }
        let id = (from, to);
        if self.edge_lookup.contains_key(&id) {
            return Err(CoreWeirError::Routing(format!(
                "duplicate directed edge ({from}, {to}) is not allowed"
            )));
        }

        let edge_idx = self.edges.len();
        self.edges.push(Edge {
            from,
            to,
            capacity_gbps,
            latency_ms,
        });
        self.adj[from].push(edge_idx);
        self.edge_lookup.insert(id, edge_idx);
        Ok(id)
    }

    /// Adds nodes if missing and inserts a validated directed edge by node name.
    pub fn add_edge_by_name(
        &mut self,
        from: &str,
        to: &str,
        capacity_gbps: f64,
        latency_ms: f64,
    ) -> Result<EdgeId> {
        let u = self.add_node(from);
        let v = self.add_node(to);
        self.add_edge(u, v, capacity_gbps, latency_ms)
    }

    /// Outgoing edge indices for node `u`.
    #[inline]
    fn outgoing(&self, u: usize) -> &[usize] {
        &self.adj[u]
    }
}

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
    /// Sum of excess flow above capacity across all congested links in Gbps (R3-LP-04).
    pub total_excess_gbps: f64,
    /// Edges whose flow exceeds capacity (`f_e - cap_e > 1e-9`) (R3-LP-04).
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
    /// Local static-weight WCMP split (`2:3:3`).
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

/// Builds the 7-node, 9-edge reference CoreWeir dual-leaf optical/Ethernet fabric.
///
/// In `burst` mode, an optical OSNR drop degrades the primary 800G trunk
/// (`Leaf-01 -> Opt-800G-Pri -> GPU-Pod-B`) from 200 Gbps to 110 Gbps.
#[must_use]
pub fn build_fabric(burst: bool) -> Graph {
    let primary_cap = if burst { 110.0 } else { 200.0 };
    let mut g = Graph::new();
    for (u, v, cap, lat) in FABRIC_EDGES {
        let resolved_cap = cap.unwrap_or(primary_cap);
        g.add_edge_by_name(u, v, resolved_cap, lat)
            .expect("static reference fabric edges are valid");
    }
    g
}

/// Computes collective stall waste fraction from bottleneck peak link load.
///
/// Collectives slow by the bottleneck overload factor `max(0, peak_load - 1.0)` while
/// compute waits idle during the `comm_share` fraction of each training step.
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
        (
            weighted_lat_sum / demand_gbps,
            max_single_excess / demand_gbps,
        )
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

/// Solves two-pass lexicographic minimum-congestion multi-path routing via `microlp`.
///
/// - Pass 1 minimizes peak link utilization `u*` without an artificial `f_e <= cap_e`
///   bound, so overloaded topologies yield `u* > 1.0` instead of failing infeasible.
/// - Pass 2 fixes `f_e <= ((1.0 + 1e-8) * u* + 1e-9) * cap_e` and minimizes total
///   flow-weighted latency `sum(lat_e * f_e)`.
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

    // Pass 1: minimize peak utilization u >= 0 subject to flow conservation and f_e - cap_e * u <= 0.
    let mut pass1 = Problem::new(OptimizationDirection::Minimize);
    let mut f_vars1: Vec<Variable> = Vec::with_capacity(edges.len());
    for _ in edges {
        f_vars1.push(pass1.add_var(0.0, (0.0, f64::INFINITY)));
    }
    let u_var = pass1.add_var(1.0, (0.0, f64::INFINITY));

    let mut row_buf: Vec<(Variable, f64)> = Vec::new();
    for node in 0..n_nodes {
        row_buf.clear();
        for (e_idx, edge) in edges.iter().enumerate() {
            if edge.from == node {
                row_buf.push((f_vars1[e_idx], 1.0));
            } else if edge.to == node {
                row_buf.push((f_vars1[e_idx], -1.0));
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
            if rhs.abs() > 0.0 {
                return Err(CoreWeirError::Routing(format!(
                    "node {node} has no incident edges to satisfy flow conservation rhs={rhs}"
                )));
            }
        } else {
            pass1.add_constraint(&row_buf, ComparisonOp::Eq, rhs);
        }
    }

    for (e_idx, edge) in edges.iter().enumerate() {
        let terms = [(f_vars1[e_idx], 1.0), (u_var, -edge.capacity_gbps)];
        pass1.add_constraint(&terms, ComparisonOp::Le, 0.0);
    }

    let outcome1 = pass1
        .solve()
        .map_err(|e| CoreWeirError::Routing(format!("LP pass 1 failed: {e}")))?;
    let sol1 = outcome1.into_solution().map_err(|_| {
        CoreWeirError::Routing("LP pass 1 interrupted without solution".into())
    })?;
    let u_star = sol1.var_value(u_var).max(0.0);

    // Pass 2: minimize sum(lat_e * f_e) with edge bounds relaxed slightly around u_star
    // to prevent feasibility-tolerance rejections near u_star == 0 or simplex corners.
    let mut pass2 = Problem::new(OptimizationDirection::Minimize);
    let mut f_vars2: Vec<Variable> = Vec::with_capacity(edges.len());
    for edge in edges {
        let upper = ((1.0 + 1e-8) * u_star + 1e-9) * edge.capacity_gbps;
        f_vars2.push(pass2.add_var(edge.latency_ms, (0.0, upper)));
    }

    for node in 0..n_nodes {
        row_buf.clear();
        for (e_idx, edge) in edges.iter().enumerate() {
            if edge.from == node {
                row_buf.push((f_vars2[e_idx], 1.0));
            } else if edge.to == node {
                row_buf.push((f_vars2[e_idx], -1.0));
            }
        }
        let rhs = if node == source {
            demand_gbps
        } else if node == target {
            -demand_gbps
        } else {
            0.0
        };
        if !row_buf.is_empty() {
            pass2.add_constraint(&row_buf, ComparisonOp::Eq, rhs);
        }
    }

    let outcome2 = pass2
        .solve()
        .map_err(|e| CoreWeirError::Routing(format!("LP pass 2 failed: {e}")))?;
    let sol2 = outcome2.into_solution().map_err(|_| {
        CoreWeirError::Routing("LP pass 2 interrupted without solution".into())
    })?;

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

/// Computes single-path shortest-latency OSPF routing via Dijkstra's algorithm.
pub fn ospf_route(
    graph: &Graph,
    source: usize,
    target: usize,
    demand_gbps: f64,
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

    let mut dist = vec![f64::INFINITY; n_nodes];
    let mut prev: Vec<Option<usize>> = vec![None; n_nodes];
    let mut heap = BinaryHeap::new();

    dist[source] = 0.0;
    heap.push(DijkstraState {
        cost: 0.0,
        node: source,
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
        return Err(CoreWeirError::Routing(format!(
            "no directed path from node {source} to node {target}"
        )));
    }

    let mut flows = BTreeMap::new();
    let mut cur = target;
    while cur != source {
        let p = prev[cur]
            .ok_or_else(|| CoreWeirError::Routing("broken shortest-path predecessor".into()))?;
        *flows.entry((p, cur)).or_insert(0.0) += demand_gbps;
        cur = p;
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

/// Evaluates static-weight local WCMP routing (`2:3:3`) over [`WCMP_PATHS`].
pub fn wcmp_route(graph: &Graph, demand_gbps: f64) -> Result<RoutePlan> {
    if !demand_gbps.is_finite() || demand_gbps < 0.0 {
        return Err(CoreWeirError::Routing(format!(
            "demand_gbps must be finite and >= 0, got {demand_gbps}"
        )));
    }
    if demand_gbps == 0.0 {
        return evaluate_flows(
            graph,
            &BTreeMap::new(),
            0.0,
            "wcmp",
            "Local WCMP 2:3:3 (offline)",
            0.0,
        );
    }

    let total_weight: f64 = WCMP_PATHS.iter().map(|(_, w)| f64::from(*w)).sum();
    let mut flows = BTreeMap::new();
    for (path, weight) in WCMP_PATHS {
        let share = demand_gbps * f64::from(weight) / total_weight;
        for win in path.windows(2) {
            let u = graph.node_id(win[0])?;
            let v = graph.node_id(win[1])?;
            let _ = graph.edge((u, v))?;
            *flows.entry((u, v)).or_insert(0.0) += share;
        }
    }

    evaluate_flows(
        graph,
        &flows,
        demand_gbps,
        "wcmp",
        "Local WCMP 2:3:3 (offline)",
        0.0,
    )
}

/// Solves and evaluates `OSPF`, `LP`, and `WCMP` routing plans for normal or burst mode.
pub fn route_plans(burst: bool) -> Result<RoutePlans> {
    let graph = build_fabric(burst);
    let demand = if burst {
        DEMAND_BURST_GBPS
    } else {
        DEMAND_NORMAL_GBPS
    };
    let src = graph.node_id(SRC_NODE)?;
    let dst = graph.node_id(DST_NODE)?;

    let ospf = ospf_route(&graph, src, dst, demand)?;
    let lp = solve_min_congestion_routing(
        &graph,
        src,
        dst,
        demand,
        "lp",
        "LP multi-path split (microlp)",
    )?;
    let wcmp = wcmp_route(&graph, demand)?;

    Ok(RoutePlans { ospf, lp, wcmp })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_normal_and_burst_parity() {
        let normal = route_plans(false).expect("normal route_plans");
        assert!((normal.ospf.peak_load - 0.45).abs() < 1e-6);
        assert!((normal.ospf.mean_latency_ms - 3.40).abs() < 1e-6);
        assert_eq!(normal.ospf.paused_share, 0.0);

        assert!((normal.lp.peak_load - 0.20455).abs() < 1e-4);
        assert!((normal.lp.mean_latency_ms - 4.247722).abs() < 1e-4);
        assert_eq!(normal.lp.paused_share, 0.0);

        assert!((normal.wcmp.peak_load - 0.241071).abs() < 1e-5);
        assert!((normal.wcmp.mean_latency_ms - 4.675).abs() < 1e-6);

        let burst = route_plans(true).expect("burst route_plans");
        assert!((burst.ospf.peak_load - 155.0 / 110.0).abs() < 1e-6);
        assert!((burst.ospf.mean_latency_ms - 3.40).abs() < 1e-6);
        assert!((burst.ospf.paused_share - 45.0 / 155.0).abs() < 1e-6);
        assert_eq!(burst.ospf.congested_edges.len(), 2);
        assert!((burst.ospf.total_excess_gbps - 90.0).abs() < 1e-6);

        assert!(
            (burst.lp.peak_load - 155.0 / 420.0).abs() < 1e-7,
            "burst.lp.peak_load={}",
            burst.lp.peak_load
        );
        assert_eq!((burst.lp.peak_load * 1000.0).round() / 10.0, 36.9);
        assert!(
            (burst.lp.mean_latency_ms - 4.6547619).abs() < 1e-6,
            "burst.lp.mean_latency_ms={}",
            burst.lp.mean_latency_ms
        );
        assert_eq!((burst.lp.mean_latency_ms * 100.0).round() / 100.0, 4.65);
        assert_eq!(burst.lp.paused_share, 0.0);
        assert!(burst.lp.passes_ceiling);

        assert!(burst.wcmp.peak_load <= PFC_CEILING);
        assert!((burst.wcmp.peak_load - 0.415179).abs() < 1e-5);
    }

    #[test]
    fn flow_conservation_and_overloaded_lp() {
        let g = build_fabric(true);
        let src = g.node_id(SRC_NODE).unwrap();
        let dst = g.node_id(DST_NODE).unwrap();
        let plan = solve_min_congestion_routing(&g, src, dst, 155.0, "lp", "LP").unwrap();

        for node in 0..g.num_nodes() {
            let mut net = 0.0;
            for (&(u, v), &f) in &plan.flows_gbps {
                if u == node {
                    net += f;
                }
                if v == node {
                    net -= f;
                }
            }
            let expected = if node == src {
                155.0
            } else if node == dst {
                -155.0
            } else {
                0.0
            };
            assert!((net - expected).abs() < 1e-7, "node {node} residual");
        }

        // Overloaded demand > min-cut should still return valid u* > 1.0 (R3-LP-03).
        let overloaded = solve_min_congestion_routing(&g, src, dst, 600.0, "lp", "LP").unwrap();
        assert!(overloaded.peak_load > 1.0);
        assert!(overloaded.total_excess_gbps > 0.0);
    }

    #[test]
    fn rejects_invalid_graph_and_zero_demand() {
        let mut g = Graph::new();
        let a = g.add_node("A");
        let b = g.add_node("B");
        assert!(g.add_edge(a, a, 100.0, 1.0).is_err());
        assert!(g.add_edge(a, b, 0.0, 1.0).is_err());
        assert!(g.add_edge(a, b, 100.0, -0.1).is_err());
        g.add_edge(a, b, 100.0, 1.0).unwrap();
        assert!(g.add_edge(a, b, 100.0, 1.0).is_err());

        let zero = solve_min_congestion_routing(&g, a, b, 0.0, "lp", "LP").unwrap();
        assert_eq!(zero.peak_load, 0.0);
        assert_eq!(zero.mean_latency_ms, 0.0);

        let same = solve_min_congestion_routing(&g, a, a, 50.0, "lp", "LP").unwrap();
        assert_eq!(same.peak_load, 0.0);
    }
}

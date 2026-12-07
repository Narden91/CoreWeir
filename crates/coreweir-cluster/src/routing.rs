//! Fabric topology and multi-path / shortest-path / WCMP routing for CoreWeir.
//!
//! - Constructs topologies from live OS NICs and measured loopback socket metrics
//!   ([`Graph::from_measured_host_fabric`]) or explicit JSON topologies ([`Graph::from_json`]).
//! - Enforces strict edge and demand validation (no self-loops, duplicate directed edges, or NaNs).
//! - Keeps full `f64` flow precision indexed by typed [`EdgeId`] (`(usize, usize)`).
//! - Solves two-pass lexicographic LP via `microlp` without artificial `f_e <= cap_e` bounds,
//!   minimizing peak congestion `u*` first and total latency second.
//! - Reports additive congestion diagnostics (`total_excess_gbps`, `congested_edges`) alongside
//!   `paused_share`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::time::Instant;

use microlp::{ComparisonOp, OptimizationDirection, Problem, Variable};
use serde::Deserialize;

use coreweir::error::{CoreWeirError, Result};
use coreweir::os_telemetry::{LoopbackProbeMetrics, NicSnapshot};

/// Typed directed edge identifier `(source_node_id, target_node_id)`.
pub type EdgeId = (usize, usize);

/// RoCEv2 lossless fabric PFC pause-storm utilization ceiling (80%).
pub const PFC_CEILING: f64 = 0.80;

/// Share of a training step spent in AllReduce collectives.
pub const COMM_SHARE: f64 = 0.30;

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

#[derive(Debug, Deserialize)]
struct JsonEdge {
    from: String,
    to: String,
    capacity_gbps: f64,
    latency_ms: f64,
}

#[derive(Debug, Deserialize)]
struct JsonTopology {
    #[serde(default)]
    nodes: Vec<String>,
    edges: Vec<JsonEdge>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    target: Option<String>,
}

/// Directed fabric topology graph with deterministic node/edge indexing.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    node_names: Vec<String>,
    edges: Vec<Edge>,
    adj: Vec<Vec<usize>>,
    edge_lookup: BTreeMap<EdgeId, usize>,
    preferred_source: Option<String>,
    preferred_target: Option<String>,
}

impl Graph {
    /// Creates an empty directed fabric graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Constructs a live fabric [`Graph`] from measured OS network adapters and TCP loopback probe
    /// metrics, validating finite `demand_gbps >= 0`.
    pub fn from_measured_host_fabric(
        nics: &[NicSnapshot],
        loopback: &LoopbackProbeMetrics,
        demand_gbps: f64,
    ) -> Result<Self> {
        if !demand_gbps.is_finite() || demand_gbps < 0.0 {
            return Err(CoreWeirError::Routing(format!(
                "demand_gbps must be finite and >= 0, got {demand_gbps}"
            )));
        }
        if !loopback.rtt_p50_ms.is_finite() || loopback.rtt_p50_ms < 0.0 {
            return Err(CoreWeirError::Routing(format!(
                "loopback.rtt_p50_ms must be finite and >= 0, got {}",
                loopback.rtt_p50_ms
            )));
        }
        if !loopback.throughput_gbps.is_finite() || loopback.throughput_gbps < 0.0 {
            return Err(CoreWeirError::Routing(format!(
                "loopback.throughput_gbps must be finite and >= 0, got {}",
                loopback.throughput_gbps
            )));
        }

        let mut g = Self::new();
        let src = g.add_node("Host-Pod");
        let dst = g.add_node("Fabric-Sink");
        g.preferred_source = Some("Host-Pod".to_string());
        g.preferred_target = Some("Fabric-Sink".to_string());

        let base_rtt = loopback.rtt_p50_ms.max(0.02);
        let lo_cap = loopback.throughput_gbps;

        let mut added_lanes = 0usize;
        for (idx, nic) in nics.iter().take(8).enumerate() {
            let link_bps = nic.tx_link_bps.max(nic.rx_link_bps);
            let raw_cap = if link_bps > 0 {
                (link_bps as f64) / 1_000_000_000.0
            } else if lo_cap > 0.0 {
                (lo_cap * 0.5).max(0.1)
            } else {
                continue;
            };

            let errs = nic
                .in_errors
                .saturating_add(nic.out_errors)
                .saturating_add(nic.in_discards)
                .saturating_add(nic.out_discards);
            let cap_gbps = if errs > 0 {
                (raw_cap * 0.90).max(0.05)
            } else {
                raw_cap.max(0.05)
            };

            let lower_alias = nic.alias.to_ascii_lowercase();
            let lower_name = nic.name.to_ascii_lowercase();
            let is_loopback =
                lower_alias.contains("loopback") || lower_name == "lo" || lower_name.contains("loopback");
            let total_lat_ms = if is_loopback {
                base_rtt
            } else {
                let mtu_pen = if nic.mtu > 0 && nic.mtu < 1500 {
                    0.20
                } else {
                    0.0
                };
                base_rtt + 0.50 + mtu_pen
            };

            let label = if nic.alias.trim().is_empty() {
                format!("NIC-{idx}")
            } else {
                format!("NIC-{idx}:{}", nic.alias.trim())
            };
            let mid = g.add_node(label);
            let half_lat = (total_lat_ms * 0.5).max(0.005);
            g.add_edge(src, mid, cap_gbps, half_lat)?;
            g.add_edge(mid, dst, cap_gbps, half_lat)?;
            added_lanes += 1;
        }

        if lo_cap > 0.0 {
            let mid = g.add_node("Loopback-TCP");
            let half_lat = (base_rtt * 0.5).max(0.005);
            g.add_edge(src, mid, lo_cap, half_lat)?;
            g.add_edge(mid, dst, lo_cap, half_lat)?;
            added_lanes += 1;
        }

        if added_lanes == 0 {
            return Err(CoreWeirError::Routing(
                "no active NIC link speed or positive loopback throughput available to build fabric"
                    .to_string(),
            ));
        }

        Ok(g)
    }

    /// Loads a directed fabric topology from a JSON document:
    /// `{ "nodes"?: [...], "edges": [{ "from", "to", "capacity_gbps", "latency_ms" }], "source"?: "...", "target"?: "..." }`.
    pub fn from_json(json_str: &str) -> Result<Self> {
        let parsed: JsonTopology = serde_json::from_str(json_str)
            .map_err(|e| CoreWeirError::Routing(format!("invalid topology JSON: {e}")))?;
        if parsed.edges.is_empty() {
            return Err(CoreWeirError::Routing(
                "topology JSON must contain at least one directed edge".to_string(),
            ));
        }
        let mut g = Self::new();
        for name in parsed.nodes {
            g.add_node(name);
        }
        for edge in parsed.edges {
            g.add_edge_by_name(&edge.from, &edge.to, edge.capacity_gbps, edge.latency_ms)?;
        }
        g.preferred_source = parsed.source;
        g.preferred_target = parsed.target;
        Ok(g)
    }

    /// Resolves canonical `(source, target)` node IDs for this graph.
    pub fn default_endpoints(&self) -> Result<(usize, usize)> {
        if let (Some(src), Some(dst)) = (&self.preferred_source, &self.preferred_target) {
            return Ok((self.node_id(src)?, self.node_id(dst)?));
        }
        if let (Ok(s), Ok(t)) = (self.node_id("Host-Pod"), self.node_id("Fabric-Sink")) {
            return Ok((s, t));
        }
        if let (Ok(s), Ok(t)) = (self.node_id("GPU-Pod-A"), self.node_id("GPU-Pod-B")) {
            return Ok((s, t));
        }
        if self.node_names.len() >= 2 {
            return Ok((0, self.node_names.len() - 1));
        }
        Err(CoreWeirError::Routing(
            "graph needs at least 2 nodes to identify source and target".to_string(),
        ))
    }

    /// Sum of capacities of all outgoing edges from `source` in Gbps.
    #[must_use]
    pub fn total_egress_capacity_gbps(&self, source: usize) -> f64 {
        if source >= self.adj.len() {
            return 0.0;
        }
        self.adj[source]
            .iter()
            .map(|&e_idx| self.edges[e_idx].capacity_gbps)
            .sum()
    }

    /// Maximum single-edge outgoing capacity from `source` in Gbps.
    #[must_use]
    pub fn max_egress_edge_capacity_gbps(&self, source: usize) -> f64 {
        if source >= self.adj.len() {
            return 0.0;
        }
        self.adj[source]
            .iter()
            .map(|&e_idx| self.edges[e_idx].capacity_gbps)
            .fold(0.0_f64, f64::max)
    }

    /// Applies an optical/link degradation multiplier `factor` in `(0, 1]` to the lowest-latency
    /// outgoing path from `source` (modeling a degraded primary trunk in burst stress scenarios).
    pub fn degrade_lowest_latency_lane(&mut self, source: usize, factor: f64) -> Result<()> {
        if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
            return Err(CoreWeirError::Routing(format!(
                "degradation factor must be in (0, 1], got {factor}"
            )));
        }
        if source >= self.adj.len() || self.adj[source].is_empty() {
            return Err(CoreWeirError::Routing(format!(
                "source node {source} has no outgoing edges to degrade"
            )));
        }
        let best_idx = *self.adj[source]
            .iter()
            .min_by(|&&a, &&b| {
                self.edges[a]
                    .latency_ms
                    .total_cmp(&self.edges[b].latency_ms)
            })
            .expect("non-empty outgoing edges");
        self.edges[best_idx].capacity_gbps = (self.edges[best_idx].capacity_gbps * factor).max(0.01);
        let next_node = self.edges[best_idx].to;
        if let Some(&hop2) = self.adj.get(next_node).and_then(|v| v.first()) {
            self.edges[hop2].capacity_gbps = (self.edges[hop2].capacity_gbps * factor).max(0.01);
        }
        Ok(())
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
pub fn wcmp_route(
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

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    use coreweir::os_telemetry::{probe_loopback_fabric, OsTelemetryProvider};

    fn test_dual_leaf_fabric(burst: bool) -> Graph {
        let primary_cap = if burst { 110.0 } else { 200.0 };
        let edges = [
            ("GPU-Pod-A", "Leaf-01", 240.0, 0.4),
            ("GPU-Pod-A", "Leaf-02", 200.0, 0.5),
            ("Leaf-01", "Opt-800G-Pri", primary_cap, 1.8),
            ("Leaf-01", "Spine-SRLinux", 140.0, 2.4),
            ("Leaf-02", "Spine-SRLinux", 160.0, 2.2),
            ("Leaf-02", "Opt-800G-Prot", 160.0, 2.9),
            ("Opt-800G-Pri", "GPU-Pod-B", primary_cap, 1.2),
            ("Spine-SRLinux", "GPU-Pod-B", 150.0, 1.9),
            ("Opt-800G-Prot", "GPU-Pod-B", 160.0, 2.1),
        ];
        let mut g = Graph::new();
        for (u, v, cap, lat) in edges {
            g.add_edge_by_name(u, v, cap, lat).unwrap();
        }
        g
    }

    #[test]
    fn dual_leaf_lp_and_ospf_optimality_and_overloaded_lp() {
        let g = test_dual_leaf_fabric(true);
        let (src, dst) = g.default_endpoints().unwrap();

        let ospf = ospf_route(&g, src, dst, 155.0).unwrap();
        assert!((ospf.peak_load - 155.0 / 110.0).abs() < 1e-6);
        assert!((ospf.mean_latency_ms - 3.40).abs() < 1e-6);
        assert_eq!(ospf.congested_edges.len(), 2);

        let lp = solve_min_congestion_routing(&g, src, dst, 155.0, "lp", "LP").unwrap();
        assert!((lp.peak_load - 155.0 / 420.0).abs() < 1e-7);
        assert!((lp.mean_latency_ms - 1955.0 / 420.0).abs() < 1e-6);
        assert_eq!(lp.paused_share, 0.0);
        assert!(lp.passes_ceiling);

        let wcmp = wcmp_route(&g, src, dst, 155.0).unwrap();
        assert!(wcmp.passes_ceiling);

        let overloaded = solve_min_congestion_routing(&g, src, dst, 600.0, "lp", "LP").unwrap();
        assert!(overloaded.peak_load > 1.0);
        assert!(overloaded.total_excess_gbps > 0.0);
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn from_measured_host_fabric_works_with_real_os_telemetry() {
        let os_prov = OsTelemetryProvider::new().expect("OsTelemetryProvider::new");
        let snap = os_prov.snapshot().expect("os snapshot");
        let lo = probe_loopback_fabric(64 * 1024, 10).expect("loopback probe");

        let g = Graph::from_measured_host_fabric(&snap.nics, &lo, 10.0).expect("measured fabric");
        let (src, dst) = g.default_endpoints().unwrap();
        let plans = route_plans_for_graph(&g, src, dst, 10.0).expect("route plans");
        assert!(plans.lp.peak_load <= plans.ospf.peak_load + 1e-9);
        assert!(plans.wcmp.mean_latency_ms.is_finite());
    }

    #[test]
    fn from_json_topology_solves_lp_cleanly() {
        let json_str = r#"{
            "source": "A",
            "target": "D",
            "edges": [
                { "from": "A", "to": "B", "capacity_gbps": 100.0, "latency_ms": 1.0 },
                { "from": "B", "to": "D", "capacity_gbps": 100.0, "latency_ms": 1.0 },
                { "from": "A", "to": "C", "capacity_gbps": 200.0, "latency_ms": 2.0 },
                { "from": "C", "to": "D", "capacity_gbps": 200.0, "latency_ms": 2.0 }
            ]
        }"#;
        let gj = Graph::from_json(json_str).expect("from_json");
        let (js, jt) = gj.default_endpoints().unwrap();
        let jlp = solve_min_congestion_routing(&gj, js, jt, 150.0, "lp", "LP").unwrap();
        assert!((jlp.peak_load - 0.5).abs() < 1e-7);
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

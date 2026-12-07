//! Directed fabric topology graph, measured host/loopback builder, and JSON loader.

use std::collections::BTreeMap;

use serde::Deserialize;

use coreweir::error::{CoreWeirError, Result};
use coreweir::os_telemetry::{LoopbackProbeMetrics, NicSnapshot};

/// Typed directed edge identifier `(source_node_id, target_node_id)`.
pub type EdgeId = (usize, usize);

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
        let mut has_loopback_nic = false;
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
            let is_loopback = lower_alias.contains("loopback")
                || lower_name == "lo"
                || lower_name.contains("loopback");
            if is_loopback {
                has_loopback_nic = true;
            }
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

        // Avoid double-counting loopback capacity when a loopback NIC lane with positive
        // capacity was already added from `nics`.
        if lo_cap > 0.0 && !has_loopback_nic {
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

    /// Computes calibrated burst demand `(max_edge * 1.10).min(total_cap * 0.72).max(0.2)`
    /// from `source`'s current outgoing edge capacities.
    #[must_use]
    pub fn calibrated_burst_demand(&self, source: usize) -> f64 {
        let total_cap = self.total_egress_capacity_gbps(source).max(0.5);
        let max_edge = self.max_egress_edge_capacity_gbps(source).max(0.2);
        (max_edge * 1.10).min(total_cap * 0.72).max(0.2)
    }

    /// Clones this graph, degrades the lowest-latency outgoing lane from `source` by `0.5`,
    /// and returns `(burst_graph, burst_demand_gbps)`.
    pub fn prepare_burst(&self, source: usize) -> Result<(Self, f64)> {
        let mut burst_graph = self.clone();
        burst_graph.degrade_lowest_latency_lane(source, 0.5)?;
        let demand_gbps = burst_graph.calibrated_burst_demand(source);
        Ok((burst_graph, demand_gbps))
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
    pub(crate) fn outgoing(&self, u: usize) -> &[usize] {
        &self.adj[u]
    }
}

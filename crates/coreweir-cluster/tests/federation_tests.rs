use std::time::Duration;

use coreweir_cluster::federation::{
    normalize_peer_addr, poll_and_build_federated_cluster, poll_peer_node, push_policy_to_peer,
    spawn_node_agent, NodeAgentConfig, NodePolicyDirective,
};
use coreweir_cluster::routing::COMM_SHARE;
use coreweir_cluster::soh::RiskModel;
use coreweir_cluster::twin::{run_controller, run_fabric_only_controller};

#[test]
fn multi_node_tcp_federation_polls_routes_verifies_and_pushes_policy() {
    let agent_a = spawn_node_agent(&NodeAgentConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        node_id: "node-alpha".to_string(),
    })
    .expect("node-alpha agent should bind and start");

    let agent_b = spawn_node_agent(&NodeAgentConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        node_id: "node-beta".to_string(),
    })
    .expect("node-beta agent should bind and start");

    let peers = vec![
        agent_a.local_addr().to_string(),
        agent_b.local_addr().to_string(),
    ];

    // 1. Direct TCP health polling measures positive RTT and real OS/loopback metrics.
    let rep_a = poll_peer_node(&peers[0], Duration::from_secs(5)).expect("poll node-alpha");
    assert_eq!(rep_a.health.node_id, "node-alpha");
    assert!(rep_a.rtt_ms > 0.0 && rep_a.rtt_ms.is_finite());
    assert!(rep_a.health.host.logical_cpus >= 1);
    assert!(rep_a.health.loopback.throughput_gbps > 0.0);

    // 2. Multi-node federated cluster graph + fleet aggregation + Safety-Twin LP routing.
    let model = RiskModel::calibrated_prior();
    let fed = poll_and_build_federated_cluster(&peers, &model, true, Duration::from_secs(5))
        .expect("federated cluster poll should succeed");
    assert_eq!(fed.peers.len(), 2);
    assert!(
        fed.graph.edges().len() >= 6,
        "expected ingress, egress, and east-west edges across 2 peers, got {}",
        fed.graph.edges().len()
    );

    let (src, dst) = fed.graph.default_endpoints().expect("default endpoints");
    let run = if !fed.fleet.is_empty() {
        run_controller(
            &fed.graph,
            src,
            dst,
            fed.demand_gbps,
            &fed.fleet,
            true,
            false,
            fed.fleet.len(),
            0.35,
            15.0,
            COMM_SHARE,
        )
        .expect("federated Safety-Twin run should succeed")
    } else {
        run_fabric_only_controller(
            &fed.graph,
            src,
            dst,
            fed.demand_gbps,
            true,
            false,
            0.35,
            COMM_SHARE,
        )
        .expect("federated fabric-only Safety-Twin run should succeed")
    };
    assert!(
        run.selected.passed(),
        "selected federated plan must pass Safety-Twin invariants: {:?}",
        run.selected.reasons
    );

    // 3. Push verified policy directive over TCP to both peers and confirm persistence in health.
    let directive = NodePolicyDirective {
        plan_id: run.selected.plan_id.clone(),
        power_cap_w: None,
        urgent_sms_hint: Some(16),
        max_fabric_load: run.selected.route.peak_load.max(0.05),
    };
    let ack_a =
        push_policy_to_peer(&peers[0], &directive, Duration::from_secs(5)).expect("push alpha");
    let ack_b =
        push_policy_to_peer(&peers[1], &directive, Duration::from_secs(5)).expect("push beta");
    assert_eq!(ack_a.node_id, "node-alpha");
    assert_eq!(ack_b.node_id, "node-beta");
    assert_eq!(ack_a.plan_id, directive.plan_id);

    let after_a = poll_peer_node(&peers[0], Duration::from_secs(5)).expect("re-poll node-alpha");
    assert_eq!(after_a.health.last_policy, Some(directive));

    // 4. Invalid directive is rejected cleanly with HTTP 400.
    let bad_directive = NodePolicyDirective {
        plan_id: "".to_string(),
        power_cap_w: Some(-5.0),
        urgent_sms_hint: None,
        max_fabric_load: 0.5,
    };
    assert!(push_policy_to_peer(&peers[0], &bad_directive, Duration::from_secs(5)).is_err());

    agent_a.shutdown();
    agent_b.shutdown();
}

#[test]
fn federation_validates_peer_addresses() {
    assert_eq!(
        normalize_peer_addr("http://127.0.0.1:7881/").unwrap(),
        "127.0.0.1:7881"
    );
    assert!(normalize_peer_addr("").is_err());
    assert!(normalize_peer_addr("no-port-host").is_err());
    let model = RiskModel::calibrated_prior();
    assert!(
        poll_and_build_federated_cluster(&[], &model, false, Duration::from_secs(1)).is_err()
    );
}

#[test]
fn node_agent_rejects_oversized_policy_body_with_413() {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let agent = spawn_node_agent(&NodeAgentConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        node_id: "node-413-test".to_string(),
    })
    .expect("spawn_node_agent");

    let mut stream = TcpStream::connect(agent.local_addr()).expect("connect node agent");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set timeout");
    let req = format!(
        "POST /api/node/policy HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        agent.local_addr(),
        256 * 1024 + 1
    );
    stream.write_all(req.as_bytes()).expect("write request");
    stream.flush().expect("flush");
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    assert!(
        resp.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
        "expected 413 response, got: {resp}"
    );
    agent.shutdown();
}

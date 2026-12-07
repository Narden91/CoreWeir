//! CLI for CoreWeir live cluster & fabric control (`plan`, `hierarchy`, `monitor`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};

use coreweir::monitor::{serve_monitor_with_cluster, MonitorConfig};
use coreweir_cluster::federation::{
    push_policy_to_peer, serve_node_agent, NodeAgentConfig, NodePolicyDirective,
};
use coreweir_cluster::hierarchy::{run_live_hierarchy_benchmark, LiveHierarchyConfig};
use coreweir_cluster::monitor_service::{evaluate_live_plan, LiveClusterMonitor};

#[derive(Debug, Parser)]
#[command(
    name = "coreweir-cluster",
    version,
    about = "CoreWeir L1-L3 live hardware/OS cluster, fabric routing, SoH, and Safety-Twin CLI",
    long_about = "Cross-layer L1-L3 fabric routing, State-of-Health (SoH), Safety-Twin verification,\nand live 4-tier closed-loop GPU/OS control (`plan`, `hierarchy`, `monitor`).",
    after_help = "Examples:\n  coreweir-cluster plan --burst\n  coreweir-cluster plan --burst --offline --json\n  coreweir-cluster hierarchy --workers 2 --rounds 2 --window-s 0.8\n  coreweir-cluster monitor"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run L2+L3 fabric routing, SoH placement, Safety-Twin verification, and site impact over live OS/GPU telemetry.
    #[command(
        long_about = "Evaluate OSPF, WCMP, and CoreWeir lexicographic LP routing together with\nmeasured NVML GPU SoH placement (or OS-only fabric routing when no GPU is present),\nSafety-Twin checks, and annualized site impact.",
        after_help = "Examples:\n  coreweir-cluster plan --burst\n  coreweir-cluster plan --burst --offline --json"
    )]
    Plan {
        /// Evaluate burst fabric demand and 50% degraded primary fabric lane.
        #[arg(long)]
        burst: bool,
        /// Test loss of centralized controller link (triggers local WCMP offline fallback).
        #[arg(long)]
        offline: bool,
        /// Number of GPUs requested for the training job (defaults to local GPU count).
        #[arg(long, value_name = "K")]
        job_gpus: Option<usize>,
        /// Optional JSON fabric topology file overriding live OS NIC/loopback discovery.
        #[arg(long, value_name = "PATH")]
        topology: Option<PathBuf>,
        /// Optional JSON-lines file of labeled GPU records to fit RiskModel (uses calibrated_prior if omitted).
        #[arg(long, value_name = "PATH")]
        labeled_soh: Option<PathBuf>,
        /// Optional comma-separated peer node agent addresses (e.g. `127.0.0.1:7881,127.0.0.1:7882`) for live multi-node TCP federation.
        #[arg(long, value_delimiter = ',', value_name = "HOST:PORT")]
        peers: Vec<String>,
        /// Push the verified Safety-Twin policy directive back to every polled peer agent via `POST /api/node/policy`.
        #[arg(long)]
        push_policy: bool,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run a live multi-node HTTP/TCP telemetry & policy node agent (`GET /api/node/health`, `POST /api/node/policy`).
    #[command(
        long_about = "Start a zero-dependency HTTP/TCP node agent serving live NVML/OS/loopback telemetry\nand accepting verified Safety-Twin policy directives from `coreweir-cluster plan --peers`.",
        after_help = "Examples:\n  coreweir-cluster agent --bind 127.0.0.1:7881 --node-id node-a\n  coreweir-cluster plan --burst --peers 127.0.0.1:7881,127.0.0.1:7882 --push-policy"
    )]
    Agent {
        /// TCP address to bind the node agent listener (default: 127.0.0.1:7881).
        #[arg(long, default_value = "127.0.0.1:7881")]
        bind: String,
        /// Logical node identifier advertised in `/api/node/health` (default: node-0).
        #[arg(long, default_value = "node-0")]
        node_id: String,
    },
    /// Run the live 4-tier closed-loop hierarchical benchmark on physical GPU(s) and OS telemetry.
    #[command(
        long_about = "Execute the live 4-tier closed-loop benchmark comparing Baseline (OSPF+FF),\nStaticSplit, HealthOnly, and CoreWeir (L0-L3) across real GPU/Green-Context\nworkers, NVML power telemetry, and OS/loopback fabric measurements.",
        after_help = "Examples:\n  coreweir-cluster hierarchy --workers 2 --rounds 2 --window-s 0.8\n  coreweir-cluster hierarchy --workers 2 --rounds 3 --json"
    )]
    Hierarchy {
        /// Number of GPU or Green-Context workers (1..=8).
        #[arg(long, default_value_t = 2, value_name = "W")]
        workers: usize,
        /// Number of paired comparison rounds (1..=20).
        #[arg(long, default_value_t = 2, value_name = "R")]
        rounds: usize,
        /// Kernel window duration per arm per round in seconds (0.1..=30.0).
        #[arg(long, default_value_t = 0.8, value_name = "S")]
        window_s: f64,
        /// Base CUDA device ordinal on single-GPU hosts.
        #[arg(long, default_value_t = 0, value_name = "DEV")]
        device_index: i32,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Start the local live HTTP/SSE monitoring dashboard with cluster & fabric endpoints attached.
    #[command(
        long_about = "Start the local pure-Rust HTTP/SSE monitoring dashboard with live L1-L3\ncluster endpoints (`/api/plan`, `/api/hierarchy`) attached.",
        after_help = "Examples:\n  coreweir-cluster monitor\n  coreweir-cluster monitor --bind 127.0.0.1:7879 --interval-ms 500"
    )]
    Monitor {
        /// Local socket address to bind (default: 127.0.0.1:7878).
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: String,
        /// Telemetry push interval in milliseconds, clamped to 200..=10000 (default: 1000).
        #[arg(long, default_value_t = 1000)]
        interval_ms: u64,
        /// CUDA/telemetry device ordinal to monitor (default: 0).
        #[arg(long, default_value_t = 0)]
        device_index: i32,
        /// Optional path to a saved benchmark JSON file for the Silicon Bench view.
        #[arg(long, default_value = "outputs/rtx5080_silicon_bench.json")]
        bench_json: PathBuf,
    },
}

#[allow(clippy::too_many_arguments)]
fn run_plan(
    burst: bool,
    offline: bool,
    job_gpus: Option<usize>,
    topology: Option<PathBuf>,
    labeled_soh: Option<PathBuf>,
    peers: Vec<String>,
    push_policy: bool,
    json: bool,
) -> ExitCode {
    let topo_str = topology.as_ref().map(|p| p.to_string_lossy().into_owned());
    let eval = match evaluate_live_plan(
        burst,
        offline,
        job_gpus,
        topo_str.as_deref(),
        labeled_soh.as_deref(),
        &peers,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("Plan evaluation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if push_policy && !peers.is_empty() {
        let directive = NodePolicyDirective {
            plan_id: eval.run.selected.plan_id.clone(),
            power_cap_w: None,
            urgent_sms_hint: None,
            max_fabric_load: eval.run.selected.route.peak_load.max(0.01),
        };
        for peer in &peers {
            match push_policy_to_peer(peer, &directive, Duration::from_secs(5)) {
                Ok(ack) if !json => {
                    println!(
                        "Pushed policy '{}' -> {} (node={}, caps_applied={})",
                        ack.plan_id, peer, ack.node_id, ack.power_caps_applied
                    );
                }
                Ok(_) => {}
                Err(err) => {
                    eprintln!("Policy push failed for peer '{peer}': {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let report = eval.into_plan_report(burst, offline);

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(e) => {
                eprintln!("Failed to serialize plan report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "CoreWeir Live L2+L3 Plan (fabric={}, fleet={}, burst={}, offline={}, job_gpus={}/{}, controller={:.2} ms)",
        report.fabric_source,
        report.fleet_source,
        report.burst,
        report.offline,
        report.job_gpus,
        report.fleet_size,
        report.controller_ms
    );
    println!(
        "Host OS: CPU {:.1}% ({} CPUs) | RAM {:.1}% | active NICs: {}",
        report.os_host.cpu_util_pct,
        report.os_host.logical_cpus,
        report.os_host.ram_used_pct,
        report.os_host.nics.len()
    );
    match (report.risk_model_auroc, report.risk_model_ece) {
        (Some(auc), Some(ece)) => {
            println!("SoH Risk Model: holdout AUROC={auc:.3}, 10-bin ECE={ece:.4}")
        }
        _ => println!("SoH Risk Model: calibrated_prior (no holdout labels supplied)"),
    }

    let header = format!(
        "{:<11} {:<6} {:>9} {:>9} {:>8} {:>8} {:>9} {:>9}",
        "Plan", "Twin", "PeakLoad", "Lat(ms)", "MinSoH", "Crash%", "Waste%", "EffLoss%"
    );
    println!("\n{header}");
    println!("{}", "-".repeat(header.len()));
    for c in &report.candidates {
        let marker = if c.plan_id == report.selected_plan_id { "*" } else { " " };
        let status = if c.passed { "PASS" } else { "FAIL" };
        println!(
            "{marker}{:<10} {:<6} {:>8.1}% {:>9.2} {:>7.1}% {:>7.1}% {:>8.2}% {:>8.2}%",
            c.plan_id,
            status,
            c.peak_load * 100.0,
            c.mean_latency_ms,
            c.min_soh,
            c.crash_prob * 100.0,
            c.wasted_share * 100.0,
            c.effective_time_loss * 100.0
        );
        for reason in &c.reasons {
            println!("    violation: {reason}");
        }
    }

    println!(
        "\nSelected verified plan: {} — {}",
        report.selected_plan_id, report.selected_label
    );
    println!(
        "Reference {}-GPU Site Projection (measured_kw_per_gpu={}): {:.0} GPU-h | {:.1} MWh | {:.0} L water (+{:.0} L Nordic shift) | {:.0} EUR",
        report.site_impact.reference_gpus,
        report
            .site_impact
            .measured_kw_per_gpu
            .map_or_else(|| "analytical_default".to_string(), |k| format!("{k:.3} kW")),
        report.site_impact.saved_gpu_h,
        report.site_impact.saved_mwh,
        report.site_impact.saved_water_l,
        report.site_impact.nordic_water_l,
        report.site_impact.saved_eur
    );

    ExitCode::SUCCESS
}

fn run_hierarchy(
    workers: usize,
    rounds: usize,
    window_s: f64,
    device_index: i32,
    json: bool,
) -> ExitCode {
    let cfg = LiveHierarchyConfig {
        workers,
        rounds,
        window_s,
        device_index,
    };
    if let Err(err) = cfg.validate() {
        eprintln!("Argument error: {err}");
        return ExitCode::from(2);
    }

    let report = match run_live_hierarchy_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Live hierarchy benchmark failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(out) => println!("{out}"),
            Err(e) => {
                eprintln!("Failed to serialize hierarchy report: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "CoreWeir Live 4-Tier Hierarchical Benchmark ({} | {} workers [{}], {} rounds x {:.1}s)",
        report.config.device_name,
        report.config.n_workers,
        report.config.hardware_mode,
        report.config.rounds,
        report.config.window_s
    );
    println!(
        "Host OS: CPU {:.1}% ({} CPUs) | RAM {:.1}% | Loopback p50 {:.3} ms ({:.2} Gbps)",
        report.os_host.cpu_util_pct,
        report.os_host.logical_cpus,
        report.os_host.ram_used_pct,
        report.loopback_fabric.rtt_p50_ms,
        report.loopback_fabric.throughput_gbps
    );

    let arms = [
        ("Baseline (OSPF+FF)", &report.baseline),
        ("StaticSplit", &report.ablation_static_split),
        ("HealthOnly (L2+LP)", &report.ablation_health_only),
        ("CoreWeir (4-Tier)", &report.coreweir),
    ];

    let header = format!(
        "{:<20} {:>19} {:>19} {:>17} {:>8} {:>7} {:>6} {:>6} {:>6}",
        "Arm", "eta_CW [95% CI]", "SLA% [95% CI]", "EffLoss% [95% CI]", "BGShort", "TwinRej", "Unsafe", "Failov", "Switch"
    );
    println!("\n{header}");
    println!("{}", "-".repeat(header.len()));
    for (name, m) in &arms {
        println!(
            "{:<20} {:>19} {:>19} {:>17} {:>8.2} {:>7} {:>6} {:>6} {:>6}",
            name,
            format!("{:.2} [{:.2},{:.2}]", m.eta_cw, m.eta_cw_ci95[0], m.eta_cw_ci95[1]),
            format!(
                "{:.1} [{:.1},{:.1}]",
                m.mean_sla_compliance * 100.0,
                m.sla_compliance_ci95[0] * 100.0,
                m.sla_compliance_ci95[1] * 100.0
            ),
            format!(
                "{:.2} [{:.2},{:.2}]",
                m.effective_time_loss * 100.0,
                m.effective_time_loss_ci95[0] * 100.0,
                m.effective_time_loss_ci95[1] * 100.0
            ),
            m.bg_shortfall,
            m.twin_rejections,
            m.unsafe_plans_executed,
            m.thermal_failover_events,
            m.partition_switches
        );
    }

    let c = &report.coreweir;
    println!(
        "\nCoreWeir vs Baseline:    eta_CW {:+.1}% [95% CI: {:+.1}%, {:+.1}%] | SLA {:+.1} pp | EffLoss {:+.2} pp",
        report.eta_cw_gain_pct,
        report.eta_cw_gain_pct_ci95[0],
        report.eta_cw_gain_pct_ci95[1],
        report.sla_gain_pct_pts,
        -report.effective_time_loss_reduction * 100.0
    );
    println!(
        "CoreWeir vs StaticSplit: eta_CW {:+.1}% | OfflineFallback={} steps | DVFS trim={} gpu-steps",
        report.eta_cw_vs_static_split_pct,
        c.offline_fallback_steps,
        c.power_cap_trim_steps
    );
    println!(
        "Final L3 Site Budget: nominal={:.0} W | budget={:.0} W | sla_mult={:.2} | batch_shift={:.1}% | offline={}",
        report.final_site_budget.nominal_site_power_w,
        report.final_site_budget.site_power_budget_w,
        report.final_site_budget.sla_multiplier,
        report.final_site_budget.batch_shift_fraction * 100.0,
        report.final_site_budget.offline_mode
    );

    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Plan {
            burst,
            offline,
            job_gpus,
            topology,
            labeled_soh,
            peers,
            push_policy,
            json,
        } => run_plan(
            burst,
            offline,
            job_gpus,
            topology,
            labeled_soh,
            peers,
            push_policy,
            json,
        ),
        Commands::Agent { bind, node_id } => {
            let cfg = NodeAgentConfig { bind_addr: bind, node_id };
            match serve_node_agent(&cfg) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("Node agent failed: {err}");
                    ExitCode::from(1)
                }
            }
        }
        Commands::Hierarchy {
            workers,
            rounds,
            window_s,
            device_index,
            json,
        } => run_hierarchy(workers, rounds, window_s, device_index, json),
        Commands::Monitor {
            bind,
            interval_ms,
            device_index,
            bench_json,
        } => {
            if device_index < 0 {
                eprintln!("Argument error: --device-index must be >= 0");
                return ExitCode::from(2);
            }
            let cfg = MonitorConfig {
                bind_addr: bind,
                interval_ms,
                device_index,
                bench_json_path: bench_json,
            };
            let cluster = Arc::new(LiveClusterMonitor::new(device_index));
            match serve_monitor_with_cluster(&cfg, Some(cluster)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(coreweir::error::CoreWeirError::Io(msg)) => {
                    eprintln!("Monitor failed: I/O error: {msg}");
                    eprintln!(
                        "Hint: port may already be in use or bind address is invalid; try `--bind 127.0.0.1:7879` or `--bind 127.0.0.1:0`."
                    );
                    ExitCode::from(2)
                }
                Err(err) => {
                    eprintln!("Monitor failed: {err}");
                    ExitCode::from(2)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_preserves_subcommands_and_live_defaults() {
        let cli = Cli::try_parse_from(["coreweir-cluster", "plan", "--burst"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Plan {
                burst: true,
                offline: false,
                job_gpus: None,
                topology: None,
                labeled_soh: None,
                peers,
                push_policy: false,
                json: false,
            } if peers.is_empty()
        ));

        let cli = Cli::try_parse_from(["coreweir-cluster", "hierarchy"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Hierarchy {
                workers: 2,
                rounds: 2,
                window_s: 0.8,
                device_index: 0,
                json: false
            }
        ));

        let cli = Cli::try_parse_from(["coreweir-cluster", "monitor"]).unwrap();
        match cli.command {
            Commands::Monitor {
                bind,
                interval_ms,
                device_index,
                ..
            } => {
                assert_eq!(bind, "127.0.0.1:7878");
                assert_eq!(interval_ms, 1000);
                assert_eq!(device_index, 0);
            }
            _ => panic!("expected monitor"),
        }
    }
}

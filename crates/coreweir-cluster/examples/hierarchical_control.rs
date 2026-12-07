//! Live 4-tier closed-loop hierarchical control example (`L3 -> L2 -> L1 -> L0`).
//!
//! Run on a host with a physical NVIDIA GPU and driver/NVML telemetry:
//! ```text
//! cargo run -p coreweir-cluster --example hierarchical_control
//! ```
//!
//! For custom worker counts, round counts, window durations, or JSON output, use the CLI:
//! ```text
//! cargo run -p coreweir-cluster -- hierarchy --workers 2 --rounds 2 --window-s 0.8 --json
//! ```

use coreweir_cluster::hierarchy::{run_live_hierarchy_benchmark, LiveHierarchyConfig};

fn main() -> coreweir::error::Result<()> {
    let cfg = LiveHierarchyConfig::default();
    let report = run_live_hierarchy_benchmark(&cfg)?;

    println!(
        "CoreWeir Live 4-Tier Closed-Loop Control ({} | {} workers [{}], {} rounds x {:.1}s)",
        report.config.device_name,
        report.config.n_workers,
        report.config.hardware_mode,
        report.config.rounds,
        report.config.window_s
    );
    println!(
        "  Host OS: CPU {:.1}% ({} CPUs) | RAM {:.1}% | Loopback p50 {:.3} ms ({:.2} Gbps)",
        report.os_host.cpu_util_pct,
        report.os_host.logical_cpus,
        report.os_host.ram_used_pct,
        report.loopback_fabric.rtt_p50_ms,
        report.loopback_fabric.throughput_gbps
    );
    println!(
        "  L3 SitePolicy -> L2 ClusterCoordinator (Safety-Twin) -> L1 NodeSupervisor -> L0 RooflineEtaController"
    );

    let arms = [
        ("Baseline (OSPF+FF)", &report.baseline),
        ("StaticSplit       ", &report.ablation_static_split),
        ("HealthOnly (L2+LP)", &report.ablation_health_only),
        ("CoreWeir (4-Tier) ", &report.coreweir),
    ];
    for (name, m) in &arms {
        println!(
            "  {name}: eta_CW = {:5.2} [{:5.2},{:5.2}] U/J | SLA = {:5.1}% | EffLoss = {:5.2}% | BGShort = {:4.2} | TwinRej = {} | Unsafe = {}",
            m.eta_cw,
            m.eta_cw_ci95[0],
            m.eta_cw_ci95[1],
            m.mean_sla_compliance * 100.0,
            m.effective_time_loss * 100.0,
            m.bg_shortfall,
            m.twin_rejections,
            m.unsafe_plans_executed
        );
    }

    let c = &report.coreweir;
    println!(
        "  Gains vs Baseline : eta_CW {:+.1}% [95% CI: {:+.1}%, {:+.1}%] | vs StaticSplit {:+.1}% | SLA {:+.1} pp",
        report.eta_cw_gain_pct,
        report.eta_cw_gain_pct_ci95[0],
        report.eta_cw_gain_pct_ci95[1],
        report.eta_cw_vs_static_split_pct,
        report.sla_gain_pct_pts
    );
    println!(
        "  Control Activity  : Failovers = {} | OfflineFallback = {} steps | Switches = {} | DVFS trims = {}",
        c.thermal_failover_events,
        c.offline_fallback_steps,
        c.partition_switches,
        c.power_cap_trim_steps
    );
    println!(
        "  Site Projection   : {:.1} MWh/yr | {:.0} L water/yr (+{:.0} L Nordic shift) | {:.0} EUR/yr ({}-GPU ref)",
        report.site_impact.saved_mwh,
        report.site_impact.saved_water_l,
        report.site_impact.nordic_water_l,
        report.site_impact.saved_eur,
        report.site_impact.reference_gpus
    );

    assert_eq!(
        c.unsafe_plans_executed, 0,
        "CoreWeir must execute zero Safety-Twin-unverified plans"
    );
    Ok(())
}

//! Zero-CUDA 4-tier closed-loop hierarchical control example (`L3 -> L2 -> L1 -> L0`).
//!
//! Run with:
//! ```text
//! cargo run -p coreweir-cluster --example hierarchical_control
//! ```

use coreweir_cluster::hierarchy::{run_hierarchy_benchmark, HierarchyConfig};

fn main() -> coreweir::error::Result<()> {
    let cfg = HierarchyConfig::default();
    let report = run_hierarchy_benchmark(&cfg)?;

    if report.is_simulated {
        println!("[SIMULATED] Deterministic physics & fleet model — not live GPU hardware.");
    }
    println!(
        "CoreWeir 4-Tier Closed-Loop Control ({} nodes x {} GPUs, {} steps, {} seeds)",
        cfg.n_nodes, cfg.gpus_per_node, cfg.steps, cfg.n_seeds
    );
    println!(
        "  L3 SitePolicy -> L2 ClusterCoordinator (Safety-Twin) -> L1 NodeSupervisor -> L0 RooflineEtaController"
    );

    let arms = [
        ("Baseline (OSPF+FF)", &report.baseline),
        ("StaticSplit (24u) ", &report.ablation_static_split),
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
        "  Site Impact (SIM) : {:.1} MWh/yr | {:.0} L water/yr (+{:.0} L Nordic shift) | {:.0} EUR/yr",
        report.site_impact.saved_mwh,
        report.site_impact.saved_water_l,
        report.site_impact.nordic_water_l,
        report.site_impact.saved_eur
    );

    assert_eq!(
        c.unsafe_plans_executed, 0,
        "CoreWeir must execute zero Safety-Twin-unverified plans"
    );
    Ok(())
}

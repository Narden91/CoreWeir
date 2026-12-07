//! Bet #4 (Phase 2): CUDA Graph-on-Green-Context 1-day empirical spike on RTX 5080.
//!
//! Captures `kernel_probe_smids` into `CUgraphExec` handles on `8`-SM, `16`-SM, and `full`
//! (`60`-SM) streams, then replays each `CUgraphExec` across all three target streams to
//! determine whether a single `CUgraphExec` dynamically inherits the launch stream's SM mask
//! or binds statically to its capture-time Green Context.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use serde::Serialize;

use coreweir::controller::{GreenContextPool, GreenGraphPool};
use coreweir::silicon::{
    query_device_meta, CudaBuffer, CudaGraphExec, CudaStream, SiliconController, StreamRef,
};

#[derive(Debug, Parser)]
#[command(
    name = "graph_spike",
    about = "Bet #4 CUDA Graph-on-Green-Context SM-mask compliance and launch-latency spike"
)]
struct Args {
    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// JSON report output path.
    #[arg(long, default_value = "outputs/cuda_graph_spike.json")]
    json: PathBuf,

    /// Number of timed cuGraphLaunch iterations per (capture_source, target_stream) pair.
    #[arg(long, default_value_t = 50)]
    launches: usize,

    /// Number of single-warp probe blocks per launch.
    #[arg(long, default_value_t = 256)]
    n_blocks: i32,

    /// Busy-wait cycles per probe block.
    #[arg(long, default_value_t = 3_000_000)]
    spin_cycles: u64,
}

#[derive(Debug, Serialize)]
struct BaselineMask {
    stream_label: String,
    expected_sm_cap: i32,
    observed_smids: Vec<i32>,
    observed_smid_count: usize,
}

#[derive(Debug, Serialize)]
struct SpikeTrial {
    capture_source: String,
    target_stream: String,
    driver_error: Option<String>,
    expected_sm_cap: i32,
    observed_smid_count: usize,
    observed_smids: Vec<i32>,
    observed_smids_subset_of_target: bool,
    matches_target_mask_cardinality: bool,
    mask_compliant: bool,
    mean_launch_us: Option<f64>,
    p99_launch_us: Option<f64>,
}

#[derive(Debug, Serialize)]
struct SpikeReport {
    is_simulated: bool,
    device_name: String,
    compute_capability: String,
    total_sms: i32,
    supports_green_ctx: bool,
    supports_balanced_wq: bool,
    n_blocks: i32,
    spin_cycles: u64,
    timed_launches: usize,
    baseline_masks: Vec<BaselineMask>,
    trials: Vec<SpikeTrial>,
    shadow_cloner_needed: bool,
    shadow_cloner_verified: bool,
    shadow_cloner_trials: Vec<SpikeTrial>,
    decision_reason: String,
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (pos - (lo as f64)) * (sorted[hi] - sorted[lo])
    }
}

fn read_probe_smids(buf: &CudaBuffer, n_blocks: i32) -> Result<BTreeSet<i32>, String> {
    let mut host = vec![-1i32; n_blocks as usize];
    buf.copy_to_slice_d2h(&mut host)
        .map_err(|e| e.to_string())?;
    let mut smids = BTreeSet::new();
    for (block_idx, &smid) in host.iter().enumerate() {
        if smid < 0 {
            return Err(format!(
                "SM probe block {block_idx} reported -1 (migration or incomplete execution)"
            ));
        }
        smids.insert(smid);
    }
    Ok(smids)
}

#[allow(clippy::too_many_arguments)]
fn run_trial(
    ctrl: &SiliconController,
    capture_source: &str,
    graph: &CudaGraphExec,
    d_smids: &mut CudaBuffer,
    target_label: &str,
    target_stream: StreamRef<'_>,
    expected_sm_cap: i32,
    target_mask: &BTreeSet<i32>,
    n_blocks: i32,
    timed_launches: usize,
) -> SpikeTrial {
    if let Err(e) = d_smids.memset_i32(-1, n_blocks) {
        return SpikeTrial {
            capture_source: capture_source.to_string(),
            target_stream: target_label.to_string(),
            driver_error: Some(format!("memset_i32 failed: {e}")),
            expected_sm_cap,
            observed_smid_count: 0,
            observed_smids: Vec::new(),
            observed_smids_subset_of_target: false,
            matches_target_mask_cardinality: false,
            mask_compliant: false,
            mean_launch_us: None,
            p99_launch_us: None,
        };
    }

    if let Err(e) = graph.launch(target_stream) {
        return SpikeTrial {
            capture_source: capture_source.to_string(),
            target_stream: target_label.to_string(),
            driver_error: Some(e.to_string()),
            expected_sm_cap,
            observed_smid_count: 0,
            observed_smids: Vec::new(),
            observed_smids_subset_of_target: false,
            matches_target_mask_cardinality: false,
            mask_compliant: false,
            mean_launch_us: None,
            p99_launch_us: None,
        };
    }

    if let Err(e) = ctrl.stream_synchronize(target_stream) {
        return SpikeTrial {
            capture_source: capture_source.to_string(),
            target_stream: target_label.to_string(),
            driver_error: Some(format!("stream_synchronize failed: {e}")),
            expected_sm_cap,
            observed_smid_count: 0,
            observed_smids: Vec::new(),
            observed_smids_subset_of_target: false,
            matches_target_mask_cardinality: false,
            mask_compliant: false,
            mean_launch_us: None,
            p99_launch_us: None,
        };
    }

    let observed = match read_probe_smids(d_smids, n_blocks) {
        Ok(set) => set,
        Err(msg) => {
            return SpikeTrial {
                capture_source: capture_source.to_string(),
                target_stream: target_label.to_string(),
                driver_error: Some(msg),
                expected_sm_cap,
                observed_smid_count: 0,
                observed_smids: Vec::new(),
                observed_smids_subset_of_target: false,
                matches_target_mask_cardinality: false,
                mask_compliant: false,
                mean_launch_us: None,
                p99_launch_us: None,
            };
        }
    };

    let subset = observed.is_subset(target_mask);
    let matches_card = observed.len() == target_mask.len();
    let mask_compliant = subset && matches_card;

    let mut samples_us = Vec::with_capacity(timed_launches);
    for _ in 0..timed_launches {
        let t0 = Instant::now();
        if let Err(e) = graph.launch(target_stream) {
            return SpikeTrial {
                capture_source: capture_source.to_string(),
                target_stream: target_label.to_string(),
                driver_error: Some(format!("timed launch failed: {e}")),
                expected_sm_cap,
                observed_smid_count: observed.len(),
                observed_smids: observed.iter().copied().collect(),
                observed_smids_subset_of_target: subset,
                matches_target_mask_cardinality: matches_card,
                mask_compliant: false,
                mean_launch_us: None,
                p99_launch_us: None,
            };
        }
        samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    if let Err(e) = ctrl.stream_synchronize(target_stream) {
        return SpikeTrial {
            capture_source: capture_source.to_string(),
            target_stream: target_label.to_string(),
            driver_error: Some(format!("post-batch stream_synchronize failed: {e}")),
            expected_sm_cap,
            observed_smid_count: observed.len(),
            observed_smids: observed.iter().copied().collect(),
            observed_smids_subset_of_target: subset,
            matches_target_mask_cardinality: matches_card,
            mask_compliant: false,
            mean_launch_us: None,
            p99_launch_us: None,
        };
    }

    let mean_us = if samples_us.is_empty() {
        0.0
    } else {
        samples_us.iter().sum::<f64>() / (samples_us.len() as f64)
    };
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let p99_us = percentile_sorted(&samples_us, 0.99);

    SpikeTrial {
        capture_source: capture_source.to_string(),
        target_stream: target_label.to_string(),
        driver_error: None,
        expected_sm_cap,
        observed_smid_count: observed.len(),
        observed_smids: observed.iter().copied().collect(),
        observed_smids_subset_of_target: subset,
        matches_target_mask_cardinality: matches_card,
        mask_compliant,
        mean_launch_us: Some(mean_us),
        p99_launch_us: Some(p99_us),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let meta = query_device_meta(args.device)?;
    if !meta.supports_green_ctx {
        return Err("CUDA Green Contexts are not supported on this device/driver".into());
    }

    let ctrl = SiliconController::new(args.device)?;
    let split_8 = ctrl.create_split(8, false, true, None, true)?;
    let split_16 = ctrl.create_split(16, false, true, None, true)?;
    let stream_full = CudaStream::new()?;

    let s_8 = split_8.urgent_stream_ref()?;
    let s_16 = split_16.urgent_stream_ref()?;
    let s_full = stream_full.stream_ref();

    let mask_8 = ctrl.probe_sm_ids(s_8, args.n_blocks, args.spin_cycles)?;
    let mask_16 = ctrl.probe_sm_ids(s_16, args.n_blocks, args.spin_cycles)?;
    let mask_full = ctrl.probe_sm_ids(s_full, args.n_blocks, args.spin_cycles)?;

    let baseline_masks = vec![
        BaselineMask {
            stream_label: "green_8sm".to_string(),
            expected_sm_cap: split_8.urgent_sms(),
            observed_smid_count: mask_8.len(),
            observed_smids: mask_8.iter().copied().collect(),
        },
        BaselineMask {
            stream_label: "green_16sm".to_string(),
            expected_sm_cap: split_16.urgent_sms(),
            observed_smid_count: mask_16.len(),
            observed_smids: mask_16.iter().copied().collect(),
        },
        BaselineMask {
            stream_label: "full_60sm".to_string(),
            expected_sm_cap: meta.sm_info.total_sms,
            observed_smid_count: mask_full.len(),
            observed_smids: mask_full.iter().copied().collect(),
        },
    ];

    let mut buf_8 = CudaBuffer::alloc_i32(args.n_blocks as usize)?;
    let mut buf_full = CudaBuffer::alloc_i32(args.n_blocks as usize)?;
    let mut buf_16 = CudaBuffer::alloc_i32(args.n_blocks as usize)?;

    let graph_8 = CudaGraphExec::capture_probe_smids(s_8, &mut buf_8, args.n_blocks, args.spin_cycles)?;
    let graph_full =
        CudaGraphExec::capture_probe_smids(s_full, &mut buf_full, args.n_blocks, args.spin_cycles)?;
    let graph_16 =
        CudaGraphExec::capture_probe_smids(s_16, &mut buf_16, args.n_blocks, args.spin_cycles)?;

    let targets: [(&str, StreamRef<'_>, i32, &BTreeSet<i32>); 3] = [
        ("green_8sm", s_8, split_8.urgent_sms(), &mask_8),
        ("green_16sm", s_16, split_16.urgent_sms(), &mask_16),
        ("full_60sm", s_full, meta.sm_info.total_sms, &mask_full),
    ];

    let mut trials = Vec::with_capacity(9);
    for (cap_label, graph, buf) in [
        ("green_8sm", &graph_8, &mut buf_8),
        ("full_60sm", &graph_full, &mut buf_full),
        ("green_16sm", &graph_16, &mut buf_16),
    ] {
        for &(tgt_label, tgt_stream, cap, mask) in &targets {
            trials.push(run_trial(
                &ctrl,
                cap_label,
                graph,
                buf,
                tgt_label,
                tgt_stream,
                cap,
                mask,
                args.n_blocks,
                args.launches,
            ));
        }
    }

    let all_ok = trials
        .iter()
        .all(|t| t.driver_error.is_none() && t.mask_compliant);
    let shadow_cloner_needed = !all_ok;
    let decision_reason = if shadow_cloner_needed {
        let failing: Vec<String> = trials
            .iter()
            .filter(|t| t.driver_error.is_some() || !t.mask_compliant)
            .map(|t| {
                format!(
                    "{}->{} (err={:?}, obs={}/{})",
                    t.capture_source,
                    t.target_stream,
                    t.driver_error,
                    t.observed_smid_count,
                    t.expected_sm_cap
                )
            })
            .collect();
        format!(
            "Shadow-cloner required: cross-stream graph replay statically retained capture-time SM masks ({})",
            failing.join("; ")
        )
    } else {
        "Single CUgraphExec succeeded with CW_OK and respected each target stream's SM mask across all 8-SM, 16-SM, and 60-SM launches; shadow-cloner NOT needed.".to_string()
    };

    let mut shadow_cloner_trials = Vec::new();
    let mut shadow_cloner_verified = false;
    if shadow_cloner_needed {
        let mut pool = GreenContextPool::new(&ctrl, &[8, 16])?;
        let mut pool_masks = Vec::with_capacity(pool.len());
        for idx in 0..pool.len() {
            let s = pool.urgent_stream_ref(idx)?;
            pool_masks.push(ctrl.probe_sm_ids(s, args.n_blocks, args.spin_cycles)?);
        }

        let mut sc_buf = CudaBuffer::alloc_i32(args.n_blocks as usize)?;
        let mut gpool = GreenGraphPool::new();
        gpool.capture_for_pool(&pool, "probe_smids", |_idx, stream| {
            CudaGraphExec::capture_probe_smids(stream, &mut sc_buf, args.n_blocks, args.spin_cycles)
        })?;

        for idx in 0..pool.len() {
            let label = pool.pair(idx).label.clone();
            let cap = pool.pair(idx).urgent_sms;
            let target_mask = &pool_masks[idx];

            sc_buf.memset_i32(-1, args.n_blocks)?;
            gpool.launch_urgent(&pool, "probe_smids", idx)?;
            ctrl.stream_synchronize(pool.urgent_stream_ref(idx)?)?;
            let observed = read_probe_smids(&sc_buf, args.n_blocks)?;
            let subset = observed.is_subset(target_mask);
            let matches_card = observed.len() == target_mask.len();
            let mask_compliant = subset && matches_card;

            let mut samples_us = Vec::with_capacity(args.launches);
            for _ in 0..args.launches {
                let t0 = Instant::now();
                gpool.launch_urgent(&pool, "probe_smids", idx)?;
                samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            }
            ctrl.stream_synchronize(pool.urgent_stream_ref(idx)?)?;
            let mean_us = samples_us.iter().sum::<f64>() / (samples_us.len().max(1) as f64);
            samples_us.sort_by(|a, b| a.total_cmp(b));
            let p99_us = percentile_sorted(&samples_us, 0.99);

            shadow_cloner_trials.push(SpikeTrial {
                capture_source: format!("pool[{idx}]:{label}"),
                target_stream: label,
                driver_error: None,
                expected_sm_cap: cap,
                observed_smid_count: observed.len(),
                observed_smids: observed.iter().copied().collect(),
                observed_smids_subset_of_target: subset,
                matches_target_mask_cardinality: matches_card,
                mask_compliant,
                mean_launch_us: Some(mean_us),
                p99_launch_us: Some(p99_us),
            });
        }
        shadow_cloner_verified = shadow_cloner_trials
            .iter()
            .all(|t| t.driver_error.is_none() && t.mask_compliant);

        gpool.close()?;
        pool.close()?;
    }

    let report = SpikeReport {
        is_simulated: false,
        device_name: meta.sm_info.device_name,
        compute_capability: meta.sm_info.compute_capability,
        total_sms: meta.sm_info.total_sms,
        supports_green_ctx: meta.supports_green_ctx,
        supports_balanced_wq: meta.supports_balanced_wq,
        n_blocks: args.n_blocks,
        spin_cycles: args.spin_cycles,
        timed_launches: args.launches,
        baseline_masks,
        trials,
        shadow_cloner_needed,
        shadow_cloner_verified,
        shadow_cloner_trials,
        decision_reason,
    };

    println!(
        "Device: {} (cc={}, total_sms={})",
        report.device_name, report.compute_capability, report.total_sms
    );
    for b in &report.baseline_masks {
        println!(
            "Baseline {:<10} cap={:>2} observed={:>2} smids={:?}",
            b.stream_label, b.expected_sm_cap, b.observed_smid_count, b.observed_smids
        );
    }
    println!(
        "\n{:<11} {:<11} {:>4} {:>4} {:<6} {:<9} {:>9} {:>9} {}",
        "capture", "target", "cap", "obs", "subset", "compliant", "mean_us", "p99_us", "error"
    );
    for t in &report.trials {
        let mean_s = t
            .mean_launch_us
            .map_or_else(|| "N/A".to_string(), |v| format!("{v:.2}"));
        let p99_s = t
            .p99_launch_us
            .map_or_else(|| "N/A".to_string(), |v| format!("{v:.2}"));
        let err_s = t.driver_error.as_deref().unwrap_or("-");
        println!(
            "{:<11} {:<11} {:>4} {:>4} {:<6} {:<9} {:>9} {:>9} {}",
            t.capture_source,
            t.target_stream,
            t.expected_sm_cap,
            t.observed_smid_count,
            t.observed_smids_subset_of_target,
            t.mask_compliant,
            mean_s,
            p99_s,
            err_s
        );
    }
    println!(
        "\nshadow_cloner_needed = {}, shadow_cloner_verified = {}\n{}",
        report.shadow_cloner_needed, report.shadow_cloner_verified, report.decision_reason
    );
    if !report.shadow_cloner_trials.is_empty() {
        println!(
            "\nGreenGraphPool verification:\n{:<22} {:<15} {:>4} {:>4} {:<6} {:<9} {:>9} {:>9}",
            "clone", "target", "cap", "obs", "subset", "compliant", "mean_us", "p99_us"
        );
        for t in &report.shadow_cloner_trials {
            let mean_s = t
                .mean_launch_us
                .map_or_else(|| "N/A".to_string(), |v| format!("{v:.2}"));
            let p99_s = t
                .p99_launch_us
                .map_or_else(|| "N/A".to_string(), |v| format!("{v:.2}"));
            println!(
                "{:<22} {:<15} {:>4} {:>4} {:<6} {:<9} {:>9} {:>9}",
                t.capture_source,
                t.target_stream,
                t.expected_sm_cap,
                t.observed_smid_count,
                t.observed_smids_subset_of_target,
                t.mask_compliant,
                mean_s,
                p99_s
            );
        }
    }

    if let Some(parent) = args.json.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&args.json, serde_json::to_string_pretty(&report)?)?;
    println!("Saved JSON report to: {}", args.json.display());

    Ok(())
}

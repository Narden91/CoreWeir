//! Real two-process GPU contention and cross-process Green Context isolation benchmark.
//!
//! Spawns separate OS processes (`--role urgent` and `--role background`) synchronized over a
//! local TCP barrier to measure:
//! 1. `solo_process`: single urgent OS process baseline.
//! 2. `two_proc_unisolated`: urgent + heavy FMA background running in separate OS processes
//!    with standard unpartitioned CUDA contexts.
//! 3. `two_proc_green_sliced`: urgent OS process restricted to `urgent_sms` via Green Contexts
//!    while background OS process runs in a separate Green Context (`total_sms - urgent_sms`).
//!
//! Reports real GPU `CudaEvent` execution times, host-observed p50/p99 latency, background
//! throughput, NVML hardware energy (`PowerSampler`), and cross-process `%smid` overlap so
//! OS-process boundary behavior is measured empirically rather than assumed.

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};

use coreweir::_internal::stats::quantiles_p50_p95_p99;
use coreweir::nvml::{NvmlMonitor, PowerSampler};
use coreweir::silicon::{
    query_device_meta, CudaBuffer, CudaEvent, CudaStream, GreenContextSplit, SiliconController,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BenchRole {
    Coordinator,
    Urgent,
    Background,
}

#[derive(Debug, Parser)]
#[command(
    name = "cross_proc_bench",
    version,
    about = "Real 2-process OS-isolated GPU contention and Green Context benchmark",
    long_about = "Spawns separate OS processes (urgent + background) over a TCP barrier on a real\nNVIDIA GPU, measuring cross-process %smid overlap, p50/p99 latency, background\nthroughput, and live NVML energy.",
    after_help = "Examples:\n  cargo run --release --bin cross_proc_bench\n  cargo run --release --bin cross_proc_bench -- --window-s 1.2 --urgent-sms 16 --json outputs/cross_proc_bench.json"
)]
struct Args {
    /// Execution role (default: coordinator spawns child urgent/background OS processes).
    #[arg(long, value_enum, default_value_t = BenchRole::Coordinator)]
    role: BenchRole,

    /// CUDA device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Timed window duration per arm in seconds (> 0, default: 1.2).
    #[arg(long, default_value_t = 1.2)]
    window_s: f64,

    /// Target urgent SM count for Green Context arm (default: 16).
    #[arg(long, default_value_t = 16)]
    urgent_sms: i32,

    /// Optional JSON output path (coordinator only).
    #[arg(long)]
    json: Option<PathBuf>,

    /// Internal: coordinator TCP barrier address for child worker roles.
    #[arg(long, hide = true)]
    barrier_addr: Option<String>,

    /// Internal: whether child worker creates a Green Context slice.
    #[arg(long, hide = true)]
    use_green_slice: bool,

    /// Internal: explicit SM count requested by child worker.
    #[arg(long, hide = true)]
    worker_sms: Option<i32>,

    /// Internal: use remainder partition of GreenContextSplit instead of primary.
    #[arg(long, hide = true)]
    use_remainder: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UrgentWorkerResult {
    pid: u32,
    samples_ms: Vec<f64>,
    observed_smids: Vec<i32>,
    actual_sms: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BgWorkerResult {
    pid: u32,
    completed_ops: usize,
    observed_smids: Vec<i32>,
    actual_sms: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CrossProcArmReport {
    arm: String,
    urgent_pid: u32,
    bg_pid: Option<u32>,
    urgent_samples: usize,
    urgent_p50_ms: f64,
    urgent_p95_ms: f64,
    urgent_p99_ms: f64,
    sla_ms: f64,
    sla_compliance_pct: f64,
    bg_ops_s: f64,
    bg_retention_pct: Option<f64>,
    mean_power_w: f64,
    energy_j: f64,
    energy_source: String,
    eta_cw: f64,
    urgent_smids: Vec<i32>,
    bg_smids: Vec<i32>,
    overlap_smids: Vec<i32>,
    disjoint_across_processes: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CrossProcBenchReport {
    device_name: String,
    compute_capability: String,
    total_sms: i32,
    window_s: f64,
    urgent_sms_target: i32,
    arms: Vec<CrossProcArmReport>,
}

fn validate_args(args: &Args) -> Result<(), String> {
    if args.device < 0 {
        return Err(format!("--device must be >= 0, got {}", args.device));
    }
    if !args.window_s.is_finite() || args.window_s <= 0.0 || args.window_s > 60.0 {
        return Err(format!(
            "--window-s must be finite in (0, 60], got {}",
            args.window_s
        ));
    }
    if args.urgent_sms < 1 {
        return Err(format!(
            "--urgent-sms must be >= 1, got {}",
            args.urgent_sms
        ));
    }
    Ok(())
}

fn wait_for_barrier_go(addr: &str, role_tag: &str) -> Result<(), String> {
    let mut stream = TcpStream::connect(addr)
        .map_err(|e| format!("{role_tag}: failed to connect to barrier {addr}: {e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    stream
        .write_all(format!("READY {role_tag}\n").as_bytes())
        .map_err(|e| format!("{role_tag}: barrier write failed: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("{role_tag}: barrier flush failed: {e}"))?;
    let mut line = String::new();
    let mut reader = BufReader::new(stream);
    reader
        .read_line(&mut line)
        .map_err(|e| format!("{role_tag}: barrier read failed: {e}"))?;
    if !line.trim().eq_ignore_ascii_case("GO") {
        return Err(format!("{role_tag}: unexpected barrier reply '{line}'"));
    }
    Ok(())
}

fn run_urgent_worker(args: &Args) -> Result<(), String> {
    let barrier_addr = args
        .barrier_addr
        .as_deref()
        .ok_or_else(|| "urgent worker requires --barrier-addr".to_string())?;
    let ctrl = SiliconController::new(args.device).map_err(|e| e.to_string())?;
    let total_sms = ctrl.sm_info().total_sms;

    let mut _split: Option<GreenContextSplit> = None;
    let mut _plain_stream: Option<CudaStream> = None;
    let (stream_ref, actual_sms) = if args.use_green_slice {
        let req_sms = args.worker_sms.unwrap_or(args.urgent_sms);
        let sp = ctrl
            .create_split(req_sms, false, true, None, false)
            .map_err(|e| e.to_string())?;
        let sms = sp.urgent_sms();
        _split = Some(sp);
        (
            _split
                .as_ref()
                .unwrap()
                .urgent_stream_ref()
                .map_err(|e| e.to_string())?,
            sms,
        )
    } else {
        let st = CudaStream::new().map_err(|e| e.to_string())?;
        _plain_stream = Some(st);
        (_plain_stream.as_ref().unwrap().stream_ref(), total_sms)
    };

    // Probe physical %smid mask assigned to this process's CUDA stream/Green Context before
    // entering the TCP barrier so probe kernels never perturb the timed workload window.
    // Note: in `two_proc_green_sliced`, each process queries its own disjoint Green Context
    // SM mask; concurrent cross-process GPU execution occurs immediately after `GO`.
    let observed_smids: Vec<i32> = ctrl
        .probe_sm_ids(stream_ref, 256, 1_500_000)
        .map_err(|e| e.to_string())?
        .into_iter()
        .collect();

    // Allocate urgent reduce workload buffers and warm up before barrier.
    let n: usize = 16_384;
    let mut u_in = CudaBuffer::alloc_f32(n).map_err(|e| e.to_string())?;
    u_in.copy_from_slice_h2d(&vec![1.0f32; n])
        .map_err(|e| e.to_string())?;
    let mut u_out = CudaBuffer::alloc_f32(64).map_err(|e| e.to_string())?;
    let ev_start = CudaEvent::new(true).map_err(|e| e.to_string())?;
    let ev_end = CudaEvent::new(true).map_err(|e| e.to_string())?;

    for _ in 0..8 {
        ctrl.launch_urgent_reduce(stream_ref, &u_in, &mut u_out, n as i32, 48, 32)
            .map_err(|e| e.to_string())?;
    }
    ctrl.stream_synchronize(stream_ref)
        .map_err(|e| e.to_string())?;

    wait_for_barrier_go(barrier_addr, "urgent")?;

    let mut samples_ms = Vec::with_capacity(2048);
    let t_start = Instant::now();
    let t_end = t_start + Duration::from_secs_f64(args.window_s);
    let target_period = Duration::from_micros(600);
    let mut next_due = t_start;

    while Instant::now() < t_end {
        let now = Instant::now();
        if now < next_due {
            std::hint::spin_loop();
            continue;
        }
        let q_delay_ms = now.saturating_duration_since(next_due).as_secs_f64() * 1000.0;
        ev_start.record(stream_ref).map_err(|e| e.to_string())?;
        ctrl.launch_urgent_reduce(stream_ref, &u_in, &mut u_out, n as i32, 48, 32)
            .map_err(|e| e.to_string())?;
        ev_end.record(stream_ref).map_err(|e| e.to_string())?;
        while !ev_end.query().map_err(|e| e.to_string())? {
            std::hint::spin_loop();
        }
        let gpu_ms = f64::from(ev_start.elapsed_ms(&ev_end).map_err(|e| e.to_string())?);
        samples_ms.push(q_delay_ms + gpu_ms);
        // Clamp `next_due` on overload so an overloaded stream never drifts unboundedly behind wall clock.
        next_due = (next_due + target_period).max(Instant::now());
    }
    ctrl.stream_synchronize(stream_ref)
        .map_err(|e| e.to_string())?;

    let out = UrgentWorkerResult {
        pid: std::process::id(),
        samples_ms,
        observed_smids,
        actual_sms,
    };
    println!(
        "{}",
        serde_json::to_string(&out).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn run_bg_worker(args: &Args) -> Result<(), String> {
    let barrier_addr = args
        .barrier_addr
        .as_deref()
        .ok_or_else(|| "background worker requires --barrier-addr".to_string())?;
    let ctrl = SiliconController::new(args.device).map_err(|e| e.to_string())?;
    let total_sms = ctrl.sm_info().total_sms;

    let mut _split: Option<GreenContextSplit> = None;
    let mut _plain_stream: Option<CudaStream> = None;
    let (stream_ref, actual_sms) = if args.use_green_slice {
        let req_sms = args.worker_sms.unwrap_or(args.urgent_sms);
        let sp = ctrl
            .create_split(req_sms, false, true, None, false)
            .map_err(|e| e.to_string())?;
        let sms = if args.use_remainder {
            sp.background_sms()
        } else {
            sp.urgent_sms()
        };
        _split = Some(sp);
        let sref = if args.use_remainder {
            _split
                .as_ref()
                .unwrap()
                .background_stream_ref()
                .map_err(|e| e.to_string())?
        } else {
            _split
                .as_ref()
                .unwrap()
                .urgent_stream_ref()
                .map_err(|e| e.to_string())?
        };
        (sref, sms)
    } else {
        let st = CudaStream::new().map_err(|e| e.to_string())?;
        _plain_stream = Some(st);
        (_plain_stream.as_ref().unwrap().stream_ref(), total_sms)
    };

    // Probe physical %smid mask assigned to this process before entering the TCP barrier.
    let observed_smids: Vec<i32> = ctrl
        .probe_sm_ids(stream_ref, 256, 1_500_000)
        .map_err(|e| e.to_string())?
        .into_iter()
        .collect();

    let n: usize = 512 * 1024;
    let mut out_buf = CudaBuffer::alloc_f32(n).map_err(|e| e.to_string())?;
    out_buf
        .copy_from_slice_h2d(&vec![1.001f32; n])
        .map_err(|e| e.to_string())?;

    let evs = [
        CudaEvent::new(false).map_err(|e| e.to_string())?,
        CudaEvent::new(false).map_err(|e| e.to_string())?,
    ];
    for _ in 0..4 {
        ctrl.launch_fma_compute(stream_ref, &mut out_buf, n as i32, 128, 120)
            .map_err(|e| e.to_string())?;
    }
    ctrl.stream_synchronize(stream_ref)
        .map_err(|e| e.to_string())?;

    wait_for_barrier_go(barrier_addr, "background")?;

    for ev in &evs {
        ctrl.launch_fma_compute(stream_ref, &mut out_buf, n as i32, 128, 120)
            .map_err(|e| e.to_string())?;
        ev.record(stream_ref).map_err(|e| e.to_string())?;
    }

    let mut completed_ops = 0usize;
    let t_end = Instant::now() + Duration::from_secs_f64(args.window_s);
    while Instant::now() < t_end {
        for ev in &evs {
            if ev.query().map_err(|e| e.to_string())? {
                completed_ops += 1;
                ctrl.launch_fma_compute(stream_ref, &mut out_buf, n as i32, 128, 120)
                    .map_err(|e| e.to_string())?;
                ev.record(stream_ref).map_err(|e| e.to_string())?;
            }
        }
        std::hint::spin_loop();
    }
    ctrl.stream_synchronize(stream_ref)
        .map_err(|e| e.to_string())?;

    let out = BgWorkerResult {
        pid: std::process::id(),
        completed_ops,
        observed_smids,
        actual_sms,
    };
    println!(
        "{}",
        serde_json::to_string(&out).map_err(|e| e.to_string())?
    );
    Ok(())
}

struct ArmSpec<'a> {
    arm_name: &'a str,
    spawn_bg: bool,
    use_green: bool,
    sla_override: Option<f64>,
    base_bg_ops_s: Option<f64>,
}

fn spawn_worker(
    exe: &std::path::Path,
    args: &Args,
    role: &str,
    barrier_addr: &str,
    use_green: bool,
    use_remainder: bool,
) -> Result<std::process::Child, String> {
    let mut cmd = Command::new(exe);
    cmd.args([
        "--role",
        role,
        "--device",
        &args.device.to_string(),
        "--window-s",
        &args.window_s.to_string(),
        "--urgent-sms",
        &args.urgent_sms.to_string(),
        "--barrier-addr",
        barrier_addr,
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    if use_green {
        cmd.arg("--use-green-slice");
        if use_remainder {
            cmd.arg("--use-remainder");
        }
    }
    cmd.spawn()
        .map_err(|e| format!("failed to spawn {role} process: {e}"))
}

fn run_arm(
    exe: &std::path::Path,
    args: &Args,
    mon: &Arc<NvmlMonitor>,
    spec: &ArmSpec<'_>,
) -> Result<CrossProcArmReport, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let barrier_addr = listener.local_addr().map_err(|e| e.to_string())?.to_string();
    let expected = if spec.spawn_bg { 2 } else { 1 };

    let u_child = spawn_worker(exe, args, "urgent", &barrier_addr, spec.use_green, false)?;
    let b_child = if spec.spawn_bg {
        Some(spawn_worker(
            exe,
            args,
            "background",
            &barrier_addr,
            spec.use_green,
            true,
        )?)
    } else {
        None
    };

    // Wait for all spawned processes to warm up and connect to TCP barrier.
    let mut conns = Vec::with_capacity(expected);
    for _ in 0..expected {
        let (stream, _) = listener.accept().map_err(|e| e.to_string())?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let mut line = String::new();
        {
            let mut reader = BufReader::new(&stream);
            reader
                .read_line(&mut line)
                .map_err(|e| format!("barrier accept read failed: {e}"))?;
        }
        conns.push(stream);
    }

    let sampler = PowerSampler::start(Arc::clone(mon), (args.window_s * 1000.0) as u64 + 500, 20)
        .map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    for mut s in conns {
        s.write_all(b"GO\n").map_err(|e| e.to_string())?;
        s.flush().map_err(|e| e.to_string())?;
    }

    let u_out = u_child
        .wait_with_output()
        .map_err(|e| format!("urgent wait failed: {e}"))?;
    let b_out = match b_child {
        Some(c) => Some(
            c.wait_with_output()
                .map_err(|e| format!("background wait failed: {e}"))?,
        ),
        None => None,
    };
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let ew = sampler.stop().map_err(|e| e.to_string())?;

    if !u_out.status.success() {
        return Err(format!(
            "urgent process failed ({}): {}",
            u_out.status,
            String::from_utf8_lossy(&u_out.stderr)
        ));
    }
    let u_res: UrgentWorkerResult = serde_json::from_slice(&u_out.stdout).map_err(|e| {
        format!(
            "invalid urgent JSON ({e}): {}",
            String::from_utf8_lossy(&u_out.stdout)
        )
    })?;

    let b_res = match b_out {
        Some(out) => {
            if !out.status.success() {
                return Err(format!(
                    "background process failed ({}): {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let r: BgWorkerResult = serde_json::from_slice(&out.stdout).map_err(|e| {
                format!(
                    "invalid background JSON ({e}): {}",
                    String::from_utf8_lossy(&out.stdout)
                )
            })?;
            Some(r)
        }
        None => None,
    };

    let (p50, p95, p99) = quantiles_p50_p95_p99(&u_res.samples_ms);
    let sla_ms = spec
        .sla_override
        .unwrap_or_else(|| (p95 * 1.5).max(p50 * 3.0).max(0.10));
    let sla_hits = u_res.samples_ms.iter().filter(|&&v| v <= sla_ms).count();
    let sla_pct = if u_res.samples_ms.is_empty() {
        0.0
    } else {
        100.0 * (sla_hits as f64) / (u_res.samples_ms.len() as f64)
    };

    let bg_ops_s = b_res
        .as_ref()
        .map_or(0.0, |b| (b.completed_ops as f64) / elapsed_s);
    let bg_retention_pct = match (b_res.as_ref(), spec.base_bg_ops_s) {
        (Some(_), Some(base)) if base > 0.0 => Some(100.0 * bg_ops_s / base),
        (Some(_), None) => Some(100.0),
        _ => None,
    };

    let u_set: BTreeSet<i32> = u_res.observed_smids.iter().copied().collect();
    let b_set: BTreeSet<i32> = b_res
        .as_ref()
        .map(|b| b.observed_smids.iter().copied().collect())
        .unwrap_or_default();
    let overlap_smids: Vec<i32> = u_set.intersection(&b_set).copied().collect();
    let disjoint = !b_set.is_empty() && overlap_smids.is_empty();
    let eta_cw = (sla_hits as f64) / ew.energy_j.max(1e-6);

    Ok(CrossProcArmReport {
        arm: spec.arm_name.to_string(),
        urgent_pid: u_res.pid,
        bg_pid: b_res.as_ref().map(|b| b.pid),
        urgent_samples: u_res.samples_ms.len(),
        urgent_p50_ms: p50,
        urgent_p95_ms: p95,
        urgent_p99_ms: p99,
        sla_ms,
        sla_compliance_pct: sla_pct,
        bg_ops_s,
        bg_retention_pct,
        mean_power_w: ew.mean_power_w,
        energy_j: ew.energy_j,
        energy_source: ew.energy_source,
        eta_cw,
        urgent_smids: u_res.observed_smids,
        bg_smids: b_res.map_or_else(Vec::new, |b| b.observed_smids),
        overlap_smids,
        disjoint_across_processes: disjoint,
    })
}

fn run_coordinator(args: &Args) -> Result<(), String> {
    let meta = query_device_meta(args.device).map_err(|e| e.to_string())?;
    let mon = NvmlMonitor::open_matching_pci(&meta.pci_bus_id, args.device)
        .map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;

    let solo = run_arm(
        &exe,
        args,
        &mon,
        &ArmSpec {
            arm_name: "solo_process",
            spawn_bg: false,
            use_green: false,
            sla_override: None,
            base_bg_ops_s: None,
        },
    )?;
    let uniso = run_arm(
        &exe,
        args,
        &mon,
        &ArmSpec {
            arm_name: "two_proc_unisolated",
            spawn_bg: true,
            use_green: false,
            sla_override: Some(solo.sla_ms),
            base_bg_ops_s: None,
        },
    )?;
    let sliced = run_arm(
        &exe,
        args,
        &mon,
        &ArmSpec {
            arm_name: "two_proc_green_sliced",
            spawn_bg: true,
            use_green: true,
            sla_override: Some(solo.sla_ms),
            base_bg_ops_s: Some(uniso.bg_ops_s),
        },
    )?;

    println!(
        "CoreWeir Cross-Process GPU Benchmark ({}, sm_{}, {} SMs, window={:.1}s, target={} SMs)",
        meta.sm_info.device_name,
        meta.sm_info.compute_capability.replace('.', ""),
        meta.sm_info.total_sms,
        args.window_s,
        args.urgent_sms
    );
    println!(
        "{:<22} {:>7} {:>8} {:>8} {:>7} {:>8} {:>7} {:>7} {:>8} {:>9}",
        "Arm", "U-PID", "p50(ms)", "p99(ms)", "SLA%", "BG op/s", "BG%", "P(W)", "Eta(U/J)", "SM Ovrlp"
    );
    println!("{}", "-".repeat(102));
    for arm in [&solo, &uniso, &sliced] {
        let bg_pct = arm
            .bg_retention_pct
            .map_or_else(|| "    -".to_string(), |v| format!("{v:5.1}%"));
        let ovlp = if arm.bg_pid.is_none() {
            "n/a".to_string()
        } else {
            format!(
                "{} ({})",
                arm.overlap_smids.len(),
                if arm.disjoint_across_processes {
                    "disjoint"
                } else {
                    "shared"
                }
            )
        };
        println!(
            "{:<22} {:>7} {:>8.3} {:>8.3} {:>6.1}% {:>8.1} {:>7} {:>7.1} {:>8.2} {:>9}",
            arm.arm,
            arm.urgent_pid,
            arm.urgent_p50_ms,
            arm.urgent_p99_ms,
            arm.sla_compliance_pct,
            arm.bg_ops_s,
            bg_pct,
            arm.mean_power_w,
            arm.eta_cw,
            ovlp
        );
    }

    let report = CrossProcBenchReport {
        device_name: meta.sm_info.device_name,
        compute_capability: meta.sm_info.compute_capability,
        total_sms: meta.sm_info.total_sms,
        window_s: args.window_s,
        urgent_sms_target: args.urgent_sms,
        arms: vec![solo, uniso, sliced],
    };
    if let Some(path) = &args.json {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(path, body).map_err(|e| e.to_string())?;
        println!("Saved cross-process JSON report to: {}", path.display());
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    if let Err(msg) = validate_args(&args) {
        eprintln!("Argument error: {msg}");
        return ExitCode::from(2);
    }
    let res = match args.role {
        BenchRole::Coordinator => run_coordinator(&args),
        BenchRole::Urgent => run_urgent_worker(&args),
        BenchRole::Background => run_bg_worker(&args),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("cross_proc_bench failed: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_validate_defaults() {
        let args = Args::try_parse_from(["cross_proc_bench"]).unwrap();
        assert!(validate_args(&args).is_ok());
        let bad = Args::try_parse_from(["cross_proc_bench", "--window-s", "0"]).unwrap();
        assert!(validate_args(&bad).is_err());
    }
}

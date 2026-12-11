//! Child-process end-to-end tests for `coreweir_desktop` CLI, PNG export, continuity benchmark,
//! and native `winit` + `softbuffer` desktop window smoke loop.

#![cfg(feature = "cli")]
#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_coreweir_desktop")
}

fn temp_png_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "coreweir_desktop_e2e_{tag}_{}_{nanos}.png",
        std::process::id()
    ))
}

#[test]
fn cli_headless_check_bounded_rss_and_diagnostics() {
    let output = Command::new(bin_path())
        .args(["--headless-check", "--ticks", "300", "--json"])
        .output()
        .expect("spawn coreweir_desktop --headless-check");

    assert!(
        output.status.success(),
        "headless-check failed with status {:?}: stderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );

    let json: Value = serde_json::from_slice(&output.stdout).expect("valid JSON from headless-check");
    assert_eq!(json["ticks"].as_u64(), Some(300));

    let history_len = json["history_len"].as_u64().expect("history_len");
    let decisions_len = json["decisions_len"].as_u64().expect("decisions_len");
    assert!(history_len <= 240, "history_len={history_len} > 240");
    assert!(decisions_len <= 128, "decisions_len={decisions_len} > 128");

    let gpu_available = json["gpu_available"].as_bool().unwrap_or(false);
    // `--features full` (`cuda`) links cudart/cublas/cublasLt DLLs (~145-220 MiB working set at OS load);
    // zero-nvcc production builds (`driver,nvml`) load only nvcuda/nvml and stay under 45/64 MiB.
    let rss_limit_mib = if cfg!(feature = "cuda") {
        256.0
    } else if !gpu_available {
        45.0
    } else {
        64.0
    };
    let rss_probe_required = cfg!(any(target_os = "windows", target_os = "linux"));

    let steady_opt = json["rss_steady_mib"].as_f64();
    let delta_opt = json["rss_delta_mib"].as_f64();
    if rss_probe_required {
        assert!(
            steady_opt.is_some(),
            "rss_steady_mib must be Some on Windows/Linux"
        );
        assert!(
            delta_opt.is_some(),
            "rss_delta_mib must be Some on Windows/Linux"
        );
    }
    if let Some(steady_mib) = steady_opt {
        assert!(
            steady_mib < rss_limit_mib,
            "headless steady RSS too high: {steady_mib:.2} MiB (limit {rss_limit_mib:.1} MiB, gpu_available={gpu_available})"
        );
    }
    if let Some(delta_mib) = delta_opt {
        assert!(
            delta_mib < 2.0,
            "headless RSS delta grew too much: {delta_mib:.3} MiB"
        );
    }

    let summary = json["diagnostics"]["summary"]
        .as_str()
        .expect("diagnostics.summary");
    assert!(!summary.is_empty());
    assert!(
        json["savings"].is_object(),
        "headless-check JSON must include savings object"
    );
    if gpu_available {
        assert_eq!(
            json["savings"]["app_gpu_vram_bytes"].as_u64(),
            Some(0),
            "idle NVML-only desktop app should allocate 0 bytes of GPU VRAM"
        );
    }
}

#[test]
fn cli_render_png_produces_valid_png() {
    const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

    for view in ["live", "unsupported"] {
        let out_path = temp_png_path(view);
        let output = Command::new(bin_path())
            .args([
                "--render-png",
                out_path.to_str().expect("utf-8 temp path"),
                "--view",
                view,
                "--width",
                "1280",
                "--height",
                "800",
                "--json",
            ])
            .output()
            .expect("spawn coreweir_desktop --render-png");

        assert!(
            output.status.success(),
            "render-png ({view}) failed: stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );

        let bytes = fs::read(&out_path).expect("read rendered PNG");
        let _ = fs::remove_file(&out_path);

        assert!(
            bytes.len() > 1024,
            "rendered PNG ({view}) unexpectedly small: {} bytes",
            bytes.len()
        );
        assert_eq!(
            &bytes[..8],
            PNG_MAGIC,
            "invalid PNG header for view={view}"
        );
    }
}

#[test]
fn cli_bench_continuity_if_gpu_available() {
    let output = Command::new(bin_path())
        .args(["--bench-continuity", "--duration-ms", "800", "--json"])
        .output()
        .expect("spawn coreweir_desktop --bench-continuity");

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let json: Value = serde_json::from_str(&stdout_str).unwrap_or_else(|e| {
        panic!(
            "expected valid JSON from --bench-continuity (status={:?}, stderr={}): {e}\nstdout={stdout_str}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        )
    });

    if output.status.success() {
        assert_eq!(json["gpu_available"].as_bool(), Some(true));
        assert_eq!(json["stalled"].as_bool(), Some(false));
        assert_eq!(json["output_crc_verified"].as_bool(), Some(true));
        let supports_green = json["supports_green_ctx"].as_bool().unwrap_or(false);
        let switches = json["switch_count"].as_u64().unwrap_or(0);
        if supports_green {
            assert!(
                switches >= 1,
                "expected switch_count >= 1 when Green Context is supported, got {switches}"
            );
            let ab = json
                .get("savings")
                .and_then(|v| v.as_object())
                .expect("expected paired A/B savings object when Green Context is supported");
            assert!(
                ab.get("baseline_urgent_p99_ms")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|v| v > 0.0),
                "expected positive baseline_urgent_p99_ms: {ab:?}"
            );
            assert!(
                ab.get("optimized_urgent_p99_ms")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|v| v > 0.0),
                "expected positive optimized_urgent_p99_ms: {ab:?}"
            );
            assert_eq!(
                ab.get("smid_disjoint_verified").and_then(|v| v.as_bool()),
                Some(true),
                "expected verified %smid disjointness: {ab:?}"
            );
        }
    } else {
        assert_eq!(
            output.status.code(),
            Some(2),
            "unexpected failure code on non-GPU host: stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let err_msg = json["error"].as_str().unwrap_or("");
        assert!(!err_msg.is_empty(), "missing explicit error diagnostic");
        let diag_summary = json["diagnostics"]["summary"].as_str().unwrap_or("");
        assert!(!diag_summary.is_empty(), "missing diagnostics summary");
    }
}

#[cfg(feature = "gui")]
#[test]
fn gui_smoke_window_launches_renders_and_bounds_rss() {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let has_x11 = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty());
        let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_x11 && !has_wayland {
            eprintln!("Skipping gui_smoke_window_launches_renders_and_bounds_rss: headless Unix (no DISPLAY/WAYLAND_DISPLAY)");
            return;
        }
    }

    let output = Command::new(bin_path())
        .args([
            "--smoke-window-ms",
            "800",
            "--with-active-workload",
            "--json",
        ])
        .output()
        .expect("spawn coreweir_desktop --smoke-window-ms");

    if output.status.code() == Some(3) {
        eprintln!(
            "Skipping gui_smoke_window_launches_renders_and_bounds_rss: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }

    assert!(
        output.status.success(),
        "smoke window failed (code={:?}): stderr={}\nstdout={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );

    let json: Value =
        serde_json::from_slice(&output.stdout).expect("valid JSON from smoke window");
    assert_eq!(json["window_created"].as_bool(), Some(true));
    assert_eq!(
        json["resize_tested"].as_bool(),
        Some(true),
        "smoke window must exercise and verify live window resize"
    );

    let frames = json["frames_rendered"].as_u64().expect("frames_rendered");
    assert!(frames >= 2, "expected frames_rendered >= 2, got {frames}");

    let render_p50_ms = json["render_p50_ms"].as_f64().expect("render_p50_ms");
    let render_max_ms = json["render_max_ms"].as_f64().expect("render_max_ms");
    let (p50_limit_ms, max_limit_ms) = if cfg!(debug_assertions) {
        (500.0, 500.0)
    } else {
        (16.0, 33.3)
    };
    assert!(
        render_p50_ms < p50_limit_ms,
        "CPU render_p50_ms={render_p50_ms:.2} ms exceeded limit {p50_limit_ms:.1} ms (max={render_max_ms:.2} ms)"
    );
    assert!(
        render_max_ms < max_limit_ms,
        "CPU render_max_ms={render_max_ms:.2} ms exceeded limit {max_limit_ms:.1} ms (p50={render_p50_ms:.2} ms)"
    );

    let gpu_available = json["gpu_available"].as_bool().unwrap_or(false);
    // `--features full` (`cuda`) links cudart/cublas/cublasLt DLLs into the working set at OS load.
    let rss_limit_mib = if cfg!(feature = "cuda") {
        384.0
    } else if !gpu_available {
        45.0
    } else {
        96.0
    };
    let rss_probe_required = cfg!(any(target_os = "windows", target_os = "linux"));

    let steady_opt = json["rss_steady_mib"].as_f64();
    let delta_opt = json["rss_delta_mib"].as_f64();
    if rss_probe_required {
        assert!(
            steady_opt.is_some(),
            "windowed rss_steady_mib must be Some on Windows/Linux"
        );
        assert!(
            delta_opt.is_some(),
            "windowed rss_delta_mib must be Some on Windows/Linux"
        );
    }
    if let Some(steady_mib) = steady_opt {
        assert!(
            steady_mib < rss_limit_mib,
            "windowed steady RSS too high: {steady_mib:.2} MiB (limit {rss_limit_mib:.1} MiB, gpu_available={gpu_available})"
        );
    }
    if let Some(delta_mib) = delta_opt {
        assert!(
            delta_mib < 2.0,
            "windowed RSS delta too high: {delta_mib:.3} MiB"
        );
    }

    if gpu_available {
        assert!(
            json["continuity_error"].is_null(),
            "smoke window active workload reported continuity_error: {:?}",
            json["continuity_error"]
        );
        let rep = json
            .get("continuity_report")
            .and_then(|v| v.as_object())
            .expect("smoke window with gpu_available=true must include continuity_report");
        assert_eq!(rep.get("stalled").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(
            rep.get("output_crc_verified").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(
            rep.get("probe_paused_during_busy").and_then(|v| v.as_bool()),
            Some(true),
            "ProbeGuard must pause spin probing during busy active workload"
        );
        if rep.get("partition_mechanism").and_then(|v| v.as_str()) == Some("HardwareGreenContext")
        {
            let switches = rep.get("switch_count").and_then(|v| v.as_u64()).unwrap_or(0);
            assert!(
                switches >= 1,
                "expected switch_count >= 1 when HardwareGreenContext is active, got {switches}"
            );
        }
    }
}

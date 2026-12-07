//! Pre-allocated Green Context pool for O(1) stream-pair switching and adaptive SM controller
//! with a reusable p95 quantile scratch buffer.
//!
//! Pure-Rust configuration and decision records ([`StreamPair`], [`ControlDecision`],
//! [`AdaptiveConfig`]) are always compiled. Live CUDA pool management ([`GreenContextPool`])
//! and closed-loop CUDA controller execution ([`AdaptiveSiliconController`]) are enabled under
//! `--features driver` (default, zero-`nvcc`) or `--features cuda`.

#[cfg(any(feature = "cuda", feature = "driver"))]
mod adaptive;
#[cfg(any(feature = "cuda", feature = "driver"))]
mod pools;

use serde::{Deserialize, Serialize};

#[cfg(any(feature = "cuda", feature = "driver"))]
pub use adaptive::AdaptiveSiliconController;
#[cfg(any(feature = "cuda", feature = "driver"))]
pub use pools::{CanaryPool, GreenContextPool, GreenGraphPool};

/// Pair of CUDA streams corresponding to one SM partition configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamPair {
    /// Human-readable partition label (e.g. `"unpartitioned"`, `"green_8u_52b"`).
    pub label: String,
    /// Number of SMs available to urgent work.
    pub urgent_sms: i32,
    /// Number of SMs available to background work.
    pub background_sms: i32,
    /// Raw urgent CUDA stream handle (`uint64_t`).
    pub urgent_stream: u64,
    /// Raw background CUDA stream handle (`uint64_t`).
    pub background_stream: u64,
    /// `true` for hardware Green Context splits; `false` for unpartitioned baseline streams.
    pub is_partitioned: bool,
}

/// Hardware SM partition metadata for a 2-way or 3-way profile inside [`CanaryPool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanaryProfile {
    /// Human-readable partition label (e.g. `"canary_8c_8u_44b"`, `"green_24u_36b"`).
    pub label: String,
    /// SMs assigned to the isolated canary probe slice (`0` for 2-way splits).
    pub canary_sms: i32,
    /// SMs assigned to the urgent latency-critical slice.
    pub urgent_sms: i32,
    /// SMs assigned to the background throughput slice.
    pub background_sms: i32,
    /// Raw canary CUDA stream handle (`0` for 2-way splits).
    pub canary_stream: u64,
    /// Raw urgent CUDA stream handle (`uint64_t`).
    pub urgent_stream: u64,
    /// Raw background CUDA stream handle (`uint64_t`).
    pub background_stream: u64,
    /// `true` for 3-way profiles carrying an isolated canary stream.
    pub has_canary: bool,
}

/// Recorded state transition or hold decision emitted by `AdaptiveSiliconController`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlDecision {
    /// Monotonic control-step index (1-based).
    pub step: usize,
    /// Active partition label prior to this decision.
    pub previous_label: String,
    /// Active partition label after this decision.
    pub next_label: String,
    /// Decision action (`"hold"`, `"step_up"`, `"step_down"`, `"rollback_mem_bound"`, `"thermal_fallback"`).
    pub action: String,
    /// Diagnostic explanation for the transition or hold.
    pub reason: String,
    /// Observed urgent p95 latency (ms) in this window.
    pub observed_p95_ms: f64,
    /// Target urgent SLA (ms).
    pub sla_ms: f64,
    /// Observed memory controller utilization percentage (`None` if unsupported).
    pub mem_util_pct: Option<u32>,
    /// Observed thermal headroom in degrees Celsius (`None` if unsupported).
    pub thermal_headroom_c: Option<f64>,
    /// Host-side O(1) stream-swap cost in milliseconds.
    pub switch_cost_ms: f64,
}

/// Configuration for `AdaptiveSiliconController`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveConfig {
    /// Multiplier above `sla_ms` triggering a breach streak (default `1.0`).
    pub up_margin: f64,
    /// Multiplier below `sla_ms` triggering a slack streak (default `0.55`).
    pub down_margin: f64,
    /// Consecutive steps required to confirm mild step-up or step-down (default `2`).
    pub confirm_steps: usize,
    /// Cooldown windows after a partition switch (default `1`).
    pub cooldown_steps: usize,
    /// Minimum required thermal headroom in degrees Celsius (default `8.0`).
    pub min_thermal_headroom_c: f64,
    /// Memory utilization threshold (%) indicating bandwidth-sensitive contention (default `50`).
    pub mem_bw_threshold_pct: u32,
    /// Bounded ring capacity for `history` (default `4096`).
    pub history_cap: usize,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            up_margin: 1.0,
            down_margin: 0.55,
            confirm_steps: 2,
            cooldown_steps: 1,
            min_thermal_headroom_c: 8.0,
            mem_bw_threshold_pct: 50,
            history_cap: 4096,
        }
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "driver")))]
mod tests {
    use super::*;
    use crate::silicon::{device_count, CudaBuffer, CudaGraphExec, SiliconController};

    fn ensure_live_cuda_device() -> bool {
        match device_count() {
            Ok(c) if c >= 1 => true,
            Ok(_) | Err(_) if !cfg!(feature = "live-gpu-tests") => false,
            Ok(_) => panic!("live-gpu-tests enabled, expected at least one CUDA GPU"),
            Err(e) => panic!("live-gpu-tests enabled, CUDA device_count failed: {e}"),
        }
    }

    #[test]
    fn pool_close_clears_pairs_and_rejects_post_close_stream_borrows() {
        if !ensure_live_cuda_device() {
            return;
        }
        let ctrl = SiliconController::new(0).expect("SiliconController");
        let mut pool = GreenContextPool::new(&ctrl, &[8, 16]).expect("GreenContextPool");
        assert!(!pool.is_closed());
        assert!(pool.urgent_stream_ref(0).is_ok());
        assert!(pool.background_stream_ref(0).is_ok());

        pool.close().expect("pool close");
        assert!(pool.is_closed());
        assert!(pool.is_empty());
        assert!(pool.pairs().is_empty());
        assert!(pool.labels().is_empty());
        assert!(pool.urgent_stream_ref(0).is_err());
        assert!(pool.background_stream_ref(0).is_err());
        assert!(AdaptiveSiliconController::new(&pool, 2.0, AdaptiveConfig::default()).is_err());
    }

    #[test]
    fn green_graph_pool_shadow_clones_respect_each_profile_sm_mask() {
        if !ensure_live_cuda_device() {
            return;
        }
        let ctrl = SiliconController::new(0).expect("SiliconController");
        if ctrl.sm_info().min_partition_size <= 0 || ctrl.sm_info().total_sms < 24 {
            return;
        }
        let mut pool = GreenContextPool::new(&ctrl, &[8, 16]).expect("GreenContextPool");
        let n_blocks = 256i32;
        let spin_cycles = 3_000_000u64;
        let mut smid_buf = CudaBuffer::alloc_i32(n_blocks as usize).expect("alloc_i32");

        let mut gpool = GreenGraphPool::new();
        gpool
            .capture_for_pool(&pool, "probe_smids", |_idx, stream| {
                CudaGraphExec::capture_probe_smids(stream, &mut smid_buf, n_blocks, spin_cycles)
            })
            .expect("capture_for_pool");
        assert_eq!(gpool.len(), pool.len());

        let mut host = vec![-1i32; n_blocks as usize];
        for idx in 0..pool.len() {
            assert!(gpool.contains("probe_smids", idx));
            smid_buf.memset_i32(-1, n_blocks).expect("memset");
            gpool
                .launch_urgent(&pool, "probe_smids", idx)
                .expect("launch_urgent");
            ctrl.stream_synchronize(pool.urgent_stream_ref(idx).expect("stream_ref"))
                .expect("sync");
            smid_buf.copy_to_slice_d2h(&mut host).expect("d2h");
            let observed: std::collections::BTreeSet<i32> = host.iter().copied().collect();
            assert!(!observed.contains(&-1));
            let cap = pool.pair(idx).urgent_sms as usize;
            assert!(
                observed.len() <= cap,
                "profile {idx} exceeded SM cap: {} > {cap}",
                observed.len()
            );
            if idx > 0 {
                assert_eq!(observed.len(), cap);
            } else {
                // Parallel lib tests may briefly occupy a slice of SMs on the same GPU;
                // unpartitioned must still spread well beyond the partitioned 16-SM cap.
                assert!(
                    observed.len() > 16,
                    "unpartitioned profile should exceed 16 SMs, got {}",
                    observed.len()
                );
            }
        }

        gpool.close().expect("close gpool");
        assert!(gpool.is_empty());
        pool.close().expect("close pool");
    }
}

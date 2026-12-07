//! Pre-allocated Green Context, shadow-cloned CUDA Graph, and 3-way canary pools.

#![cfg(any(feature = "cuda", feature = "driver"))]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::error::{CoreWeirError, Result};
use crate::silicon::{
    evaluate_nway_split_safety, evaluate_split_safety_default, CudaGraphExec, CudaStream,
    DeviceSmInfo, GreenContextNwaySplit, GreenContextSplit, SiliconController, StreamRef,
};

use super::{CanaryProfile, StreamPair};

/// Pre-allocates hardware-aligned Green Context splits once so runtime switching is an O(1) swap.
///
/// `GreenContextPool` is `Send + !Sync` (via its owned [`CudaStream`] and [`GreenContextSplit`] handles).
pub struct GreenContextPool {
    sm_info: DeviceSmInfo,
    unpart_urgent: Option<CudaStream>,
    unpart_bg: Option<CudaStream>,
    splits: Vec<GreenContextSplit>,
    pairs: Vec<StreamPair>,
    labels: Vec<String>,
    warnings: Vec<String>,
    init_ms: f64,
    closed: bool,
}

impl GreenContextPool {
    /// Pre-allocates the unpartitioned baseline plus aligned splits for `urgent_targets`
    /// with balanced workqueues enabled.
    pub fn new(controller: &SiliconController, urgent_targets: &[i32]) -> Result<Self> {
        Self::new_with_options(controller, urgent_targets, true)
    }

    /// Pre-allocates splits with explicit control over `enable_balanced_wq`.
    pub fn new_with_options(
        controller: &SiliconController,
        urgent_targets: &[i32],
        enable_balanced_wq: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        controller.bind_device()?;
        let sm_info = controller.sm_info().clone();

        let unpart_urgent = CudaStream::new()?;
        let unpart_bg = CudaStream::new()?;

        let mut pairs = Vec::with_capacity(1 + urgent_targets.len());
        let mut labels = Vec::with_capacity(1 + urgent_targets.len());
        pairs.push(StreamPair {
            label: "unpartitioned".to_string(),
            urgent_sms: sm_info.total_sms,
            background_sms: sm_info.total_sms,
            urgent_stream: unpart_urgent.raw(),
            background_stream: unpart_bg.raw(),
            is_partitioned: false,
        });
        labels.push("unpartitioned".to_string());

        let align = sm_info
            .min_partition_size
            .max(sm_info.coscheduled_alignment)
            .max(1);
        let mut sorted_targets: Vec<i32> = urgent_targets.to_vec();
        sorted_targets.sort_unstable();

        let mut seen_snapped = BTreeSet::new();
        let mut seen_actual = BTreeSet::new();
        let mut splits = Vec::new();
        let mut warnings = Vec::new();

        for target in sorted_targets {
            let aligned = (target / align) * align;
            let snapped = sm_info.min_partition_size.max(aligned);
            if !seen_snapped.insert(snapped) {
                warnings.push(format!(
                    "Target urgent_sms={target} snapped to {snapped} SMs (align={align}) and collapsed onto an existing split"
                ));
                continue;
            }
            let verdict = evaluate_split_safety_default(&sm_info, snapped, None);
            if !verdict.passed {
                warnings.push(format!(
                    "Skipped target urgent_sms={target} (snapped={snapped}): {}",
                    verdict.reasons.join("; ")
                ));
                continue;
            }
            let sp = controller.create_split(snapped, false, enable_balanced_wq, None, true)?;
            if !seen_actual.insert(sp.urgent_sms()) {
                let actual = sp.urgent_sms();
                let mut dup = sp;
                dup.close()?;
                warnings.push(format!(
                    "Hardware rounded snapped target {snapped} to {actual} SMs, collapsing onto existing split"
                ));
                continue;
            }

            let label = format!("green_{}u_{}b", sp.urgent_sms(), sp.background_sms());
            pairs.push(StreamPair {
                label: label.clone(),
                urgent_sms: sp.urgent_sms(),
                background_sms: sp.background_sms(),
                urgent_stream: sp.urgent_stream(),
                background_stream: sp.background_stream(),
                is_partitioned: true,
            });
            labels.push(label);
            splits.push(sp);
        }

        let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            sm_info,
            unpart_urgent: Some(unpart_urgent),
            unpart_bg: Some(unpart_bg),
            splits,
            pairs,
            labels,
            warnings,
            init_ms,
            closed: false,
        })
    }

    /// Returns `true` if [`Self::close`] has already been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Cached device SM capabilities.
    pub fn sm_info(&self) -> &DeviceSmInfo {
        &self.sm_info
    }

    /// Partition labels in ascending urgent-SM order (`labels[0] == "unpartitioned"`).
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// All pre-allocated [`StreamPair`] profiles (`empty` after [`Self::close`]).
    pub fn pairs(&self) -> &[StreamPair] {
        &self.pairs
    }

    /// Number of states in the pool (including `"unpartitioned"` at index `0`, or `0` if closed).
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Returns `true` if the pool has no entries (or has been closed).
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Direct O(1) lookup by index.
    pub fn pair(&self, idx: usize) -> &StreamPair {
        &self.pairs[idx]
    }

    /// Lifetime-bound borrow of profile `idx`'s urgent stream (`Err` if closed or out of bounds).
    pub fn urgent_stream_ref(&self, idx: usize) -> Result<StreamRef<'_>> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "GreenContextPool is closed".to_string(),
            });
        }
        if idx == 0 {
            return self
                .unpart_urgent
                .as_ref()
                .map(CudaStream::stream_ref)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "Unpartitioned urgent stream unavailable".to_string(),
                });
        }
        self.splits
            .get(idx - 1)
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "GreenContextPool index {idx} out of bounds (0..{})",
                    self.pairs.len()
                ),
            })?
            .urgent_stream_ref()
    }

    /// Lifetime-bound borrow of profile `idx`'s background stream (`Err` if closed or out of bounds).
    pub fn background_stream_ref(&self, idx: usize) -> Result<StreamRef<'_>> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "GreenContextPool is closed".to_string(),
            });
        }
        if idx == 0 {
            return self
                .unpart_bg
                .as_ref()
                .map(CudaStream::stream_ref)
                .ok_or_else(|| CoreWeirError::Cuda {
                    code: -1,
                    message: "Unpartitioned background stream unavailable".to_string(),
                });
        }
        self.splits
            .get(idx - 1)
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "GreenContextPool index {idx} out of bounds (0..{})",
                    self.pairs.len()
                ),
            })?
            .background_stream_ref()
    }

    /// Lifetime-bound `(urgent_stream, background_stream)` borrow for profile `idx`.
    pub fn stream_refs(&self, idx: usize) -> Result<(StreamRef<'_>, StreamRef<'_>)> {
        Ok((self.urgent_stream_ref(idx)?, self.background_stream_ref(idx)?))
    }

    /// Looks up a [`StreamPair`] by label.
    pub fn get(&self, label: &str) -> Option<&StreamPair> {
        self.pairs.iter().find(|p| p.label == label)
    }

    /// Returns the pool index for `label`, if present.
    pub fn index_of(&self, label: &str) -> Option<usize> {
        self.labels.iter().position(|l| l == label)
    }

    /// Deduplication or safety-skip warnings collected during pool construction.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Pool pre-allocation latency in milliseconds.
    pub fn init_ms(&self) -> f64 {
        self.init_ms
    }

    /// Synchronizes and destroys all owned streams and Green Context splits, clearing all raw handles.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        for p in &mut self.pairs {
            p.urgent_stream = 0;
            p.background_stream = 0;
        }
        self.pairs.clear();
        self.labels.clear();

        let mut first_err: Option<CoreWeirError> = None;
        for sp in &mut self.splits {
            if let Err(e) = sp.close() {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        self.splits.clear();
        drop(self.unpart_urgent.take());
        drop(self.unpart_bg.take());

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

/// Shadow-cloner pool mapping `(graph_key, pool_profile_idx) -> CudaGraphExec`.
///
/// Required because on NVIDIA Green Contexts (verified on RTX 5080 / CUDA 13.1), a
/// `CUgraphExec` statically retains its capture-time SM partition mask even when
/// launched onto a different Green Context stream.
#[derive(Default)]
pub struct GreenGraphPool {
    graphs: BTreeMap<String, BTreeMap<usize, CudaGraphExec>>,
}

impl GreenGraphPool {
    /// Creates an empty shadow-cloner graph pool.
    pub fn new() -> Self {
        Self {
            graphs: BTreeMap::new(),
        }
    }

    /// Captures one `CudaGraphExec` per profile in `pool` under `graph_key`.
    ///
    /// Commits atomically: if capturing any profile fails, previously captured graphs
    /// for that call are dropped and `self` is left unchanged.
    pub fn capture_for_pool<F>(
        &mut self,
        pool: &GreenContextPool,
        graph_key: impl Into<String>,
        mut capture_fn: F,
    ) -> Result<()>
    where
        F: FnMut(usize, StreamRef<'_>) -> Result<CudaGraphExec>,
    {
        if pool.is_closed() || pool.is_empty() {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "GreenContextPool must be open and non-empty to capture graphs"
                    .to_string(),
            });
        }
        let key = graph_key.into();
        let mut per_profile = BTreeMap::new();
        for profile_idx in 0..pool.len() {
            let stream = pool.urgent_stream_ref(profile_idx)?;
            let exec = capture_fn(profile_idx, stream)?;
            per_profile.insert(profile_idx, exec);
        }
        if let Some(mut old) = self.graphs.insert(key, per_profile) {
            for (_, exec) in old.iter_mut() {
                let _ = exec.close();
            }
            old.clear();
        }
        Ok(())
    }

    /// Launches the shadow-cloned graph for `(graph_key, profile_idx)` on `pool`'s urgent stream.
    pub fn launch_urgent(
        &self,
        pool: &GreenContextPool,
        graph_key: &str,
        profile_idx: usize,
    ) -> Result<()> {
        let stream = pool.urgent_stream_ref(profile_idx)?;
        let exec = self
            .graphs
            .get(graph_key)
            .and_then(|by_prof| by_prof.get(&profile_idx))
            .ok_or_else(|| CoreWeirError::Cuda {
                code: -1,
                message: format!(
                    "No shadow-cloned graph for key='{graph_key}' profile_idx={profile_idx}"
                ),
            })?;
        exec.launch(stream)
    }

    /// Total number of instantiated `CudaGraphExec` clones stored across all keys/profiles.
    pub fn len(&self) -> usize {
        self.graphs.values().map(BTreeMap::len).sum()
    }

    /// Returns `true` when no shadow-cloned graphs are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if `(graph_key, profile_idx)` has a captured clone.
    pub fn contains(&self, graph_key: &str, profile_idx: usize) -> bool {
        self.graphs
            .get(graph_key)
            .is_some_and(|by_prof| by_prof.contains_key(&profile_idx))
    }

    /// Destroys all owned `CudaGraphExec` handles and clears the pool.
    pub fn close(&mut self) -> Result<()> {
        let mut first_err: Option<CoreWeirError> = None;
        let mut graphs = std::mem::take(&mut self.graphs);
        for (_, by_prof) in graphs.iter_mut() {
            for (_, exec) in by_prof.iter_mut() {
                if let Err(e) = exec.close() {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        graphs.clear();
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for GreenGraphPool {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

enum CanarySlot {
    ThreeWay(GreenContextNwaySplit),
    TwoWay(GreenContextSplit),
}

/// Pre-allocated 3-way canary + 2-way fallback Green Context pool for two-timescale CBF control.
///
/// Allocates up to four hardware-isolated profiles (when device SM budget permits):
/// - `canary_8c_8u_44b` (`[8_canary, 8_urgent, 44_bg]` via `cw_create_green_n_split`)
/// - `canary_8c_16u_36b` (`[8_canary, 16_urgent, 36_bg]` via `cw_create_green_n_split`)
/// - `green_16u_44b` (`[16, 44]` 2-way split)
/// - `green_24u_36b` (`[24, 36]` 2-way split for `< 1 us` CBF safety fallback)
///
/// `CanaryPool` is `Send + !Sync`.
pub struct CanaryPool {
    sm_info: DeviceSmInfo,
    slots: Vec<CanarySlot>,
    profiles: Vec<CanaryProfile>,
    labels: Vec<String>,
    warnings: Vec<String>,
    init_ms: f64,
    closed: bool,
}

impl CanaryPool {
    /// Pre-allocates the 3-way canary + 2-way fallback profiles with balanced workqueues enabled.
    pub fn new(controller: &SiliconController) -> Result<Self> {
        Self::new_with_options(controller, true)
    }

    /// Pre-allocates the canary/fallback profiles with explicit control over `enable_balanced_wq`.
    pub fn new_with_options(
        controller: &SiliconController,
        enable_balanced_wq: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        controller.bind_device()?;
        let sm_info = controller.sm_info().clone();

        if sm_info.min_partition_size <= 0 {
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: format!(
                    "Device {} does not support hardware Green Context SM partitioning",
                    sm_info.device_name
                ),
            });
        }

        let align = sm_info
            .min_partition_size
            .max(sm_info.coscheduled_alignment)
            .max(1);
        let canary_target = align.max(8);
        let u8_target = align.max(8);
        let u16_target = ((16 / align).max(1) * align).max(align * 2);
        let u24_target = ((24 / align).max(1) * align).max(u16_target + align);

        let mut slots = Vec::with_capacity(4);
        let mut profiles = Vec::with_capacity(4);
        let mut labels = Vec::with_capacity(4);
        let mut warnings = Vec::new();

        // 1. 3-way canary splits: [8_canary, 8_urgent, 44_bg] and [8_canary, 16_urgent, 36_bg].
        for urgent_target in [u8_target, u16_target] {
            let bg_rem = sm_info.total_sms - canary_target - urgent_target;
            let spec = [canary_target, urgent_target, bg_rem];
            let verdict = evaluate_nway_split_safety(&sm_info, &spec, None, false, 8.0, true);
            if !verdict.passed {
                warnings.push(format!(
                    "Skipped 3-way canary split {spec:?}: {}",
                    verdict.reasons.join("; ")
                ));
                continue;
            }
            let nsplit = controller.create_nway_split(
                &spec,
                false,
                enable_balanced_wq,
                None,
                true,
            )?;
            let counts = nsplit.sm_counts();
            let c_sms = counts[0];
            let u_sms = counts[1];
            let b_sms = counts[2];
            let c_stream = nsplit.stream(0).unwrap_or(0);
            let u_stream = nsplit.stream(1).unwrap_or(0);
            let b_stream = nsplit.stream(2).unwrap_or(0);
            let label = format!("canary_{c_sms}c_{u_sms}u_{b_sms}b");
            profiles.push(CanaryProfile {
                label: label.clone(),
                canary_sms: c_sms,
                urgent_sms: u_sms,
                background_sms: b_sms,
                canary_stream: c_stream,
                urgent_stream: u_stream,
                background_stream: b_stream,
                has_canary: true,
            });
            labels.push(label);
            slots.push(CanarySlot::ThreeWay(nsplit));
        }

        // 2. 2-way splits: [16, 44] and [24, 36] (CBF safety fallback).
        let mut seen_twoway_u = BTreeSet::new();
        for urgent_target in [u16_target, u24_target] {
            if !seen_twoway_u.insert(urgent_target) {
                continue;
            }
            let verdict = evaluate_split_safety_default(&sm_info, urgent_target, None);
            if !verdict.passed {
                warnings.push(format!(
                    "Skipped 2-way split urgent_sms={urgent_target}: {}",
                    verdict.reasons.join("; ")
                ));
                continue;
            }
            let sp =
                controller.create_split(urgent_target, false, enable_balanced_wq, None, true)?;
            let u_sms = sp.urgent_sms();
            let b_sms = sp.background_sms();
            let label = format!("green_{u_sms}u_{b_sms}b");
            profiles.push(CanaryProfile {
                label: label.clone(),
                canary_sms: 0,
                urgent_sms: u_sms,
                background_sms: b_sms,
                canary_stream: 0,
                urgent_stream: sp.urgent_stream(),
                background_stream: sp.background_stream(),
                has_canary: false,
            });
            labels.push(label);
            slots.push(CanarySlot::TwoWay(sp));
        }

        if slots.is_empty() {
            return Err(CoreWeirError::Cuda {
                code: -3,
                message: format!(
                    "CanaryPool could not allocate any Green Context splits on {} ({} SMs): {}",
                    sm_info.device_name,
                    sm_info.total_sms,
                    warnings.join("; ")
                ),
            });
        }

        let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            sm_info,
            slots,
            profiles,
            labels,
            warnings,
            init_ms,
            closed: false,
        })
    }

    /// Returns `true` if [`Self::close`] has already been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Cached device SM capabilities.
    pub fn sm_info(&self) -> &DeviceSmInfo {
        &self.sm_info
    }

    /// Pre-allocation latency in milliseconds.
    pub fn init_ms(&self) -> f64 {
        self.init_ms
    }

    /// Safety-skip warnings collected during construction on smaller-SM GPUs.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Profile labels in pool index order.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// All pre-allocated [`CanaryProfile`] descriptors (`empty` after [`Self::close`]).
    pub fn profiles(&self) -> &[CanaryProfile] {
        &self.profiles
    }

    /// Number of profiles in the pool (`0` after [`Self::close`]).
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    /// Returns `true` when the pool contains no profiles (or has been closed).
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    /// Direct O(1) lookup of profile metadata by index.
    pub fn profile(&self, idx: usize) -> &CanaryProfile {
        &self.profiles[idx]
    }

    /// Returns the pool index for `label`, if present.
    pub fn index_of(&self, label: &str) -> Option<usize> {
        self.labels.iter().position(|l| l == label)
    }

    /// O(1) lookup of `(canary_sms, urgent_sms, background_sms)` for profile `idx`.
    pub fn profile_sm_counts(&self, idx: usize) -> Result<(i32, i32, i32)> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "CanaryPool is closed".to_string(),
            });
        }
        let p = self.profiles.get(idx).ok_or_else(|| CoreWeirError::Cuda {
            code: -1,
            message: format!(
                "CanaryPool index {idx} out of bounds (0..{})",
                self.profiles.len()
            ),
        })?;
        Ok((p.canary_sms, p.urgent_sms, p.background_sms))
    }

    /// O(1) lifetime-bound borrow of profile `idx`'s canary stream (`Ok(None)` for 2-way splits).
    pub fn canary_stream(&self, idx: usize) -> Result<Option<StreamRef<'_>>> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "CanaryPool is closed".to_string(),
            });
        }
        let slot = self.slots.get(idx).ok_or_else(|| CoreWeirError::Cuda {
            code: -1,
            message: format!(
                "CanaryPool index {idx} out of bounds (0..{})",
                self.profiles.len()
            ),
        })?;
        match slot {
            CanarySlot::ThreeWay(ns) => Ok(Some(ns.stream_ref(0)?)),
            CanarySlot::TwoWay(_) => Ok(None),
        }
    }

    /// O(1) lifetime-bound borrow of profile `idx`'s urgent stream.
    pub fn urgent_stream(&self, idx: usize) -> Result<StreamRef<'_>> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "CanaryPool is closed".to_string(),
            });
        }
        let slot = self.slots.get(idx).ok_or_else(|| CoreWeirError::Cuda {
            code: -1,
            message: format!(
                "CanaryPool index {idx} out of bounds (0..{})",
                self.profiles.len()
            ),
        })?;
        match slot {
            CanarySlot::ThreeWay(ns) => ns.stream_ref(1),
            CanarySlot::TwoWay(sp) => sp.urgent_stream_ref(),
        }
    }

    /// O(1) lifetime-bound borrow of profile `idx`'s background stream.
    pub fn bg_stream(&self, idx: usize) -> Result<StreamRef<'_>> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "CanaryPool is closed".to_string(),
            });
        }
        let slot = self.slots.get(idx).ok_or_else(|| CoreWeirError::Cuda {
            code: -1,
            message: format!(
                "CanaryPool index {idx} out of bounds (0..{})",
                self.profiles.len()
            ),
        })?;
        match slot {
            CanarySlot::ThreeWay(ns) => ns.stream_ref(2),
            CanarySlot::TwoWay(sp) => sp.background_stream_ref(),
        }
    }

    /// Probes `%smid` residency across every profile in the pool and verifies pairwise SM
    /// disjointness with zero intra-kernel SM migration.
    ///
    /// Returns one vector of `BTreeSet<i32>` per profile (`[canary, urgent, bg]` for 3-way
    /// splits; `[urgent, bg]` for 2-way splits).
    pub fn probe_all_disjoint(
        &self,
        controller: &SiliconController,
    ) -> Result<Vec<Vec<BTreeSet<i32>>>> {
        if self.closed {
            return Err(CoreWeirError::Cuda {
                code: -1,
                message: "CanaryPool is closed".to_string(),
            });
        }
        let mut results = Vec::with_capacity(self.slots.len());
        for (idx, slot) in self.slots.iter().enumerate() {
            match slot {
                CanarySlot::ThreeWay(ns) => {
                    let sets = controller.probe_nway_sm_ids(ns, 256, 3_000_000)?;
                    results.push(sets);
                }
                CanarySlot::TwoWay(sp) => {
                    let u_set =
                        controller.probe_sm_ids(sp.urgent_stream_ref()?, 256, 3_000_000)?;
                    let b_set =
                        controller.probe_sm_ids(sp.background_stream_ref()?, 256, 3_000_000)?;
                    if u_set.len() > sp.urgent_sms() as usize {
                        return Err(CoreWeirError::Cuda {
                            code: -3,
                            message: format!(
                                "Profile {} urgent observed {} SMs > allocated {}",
                                self.labels[idx],
                                u_set.len(),
                                sp.urgent_sms()
                            ),
                        });
                    }
                    if b_set.len() > sp.background_sms() as usize {
                        return Err(CoreWeirError::Cuda {
                            code: -3,
                            message: format!(
                                "Profile {} bg observed {} SMs > allocated {}",
                                self.labels[idx],
                                b_set.len(),
                                sp.background_sms()
                            ),
                        });
                    }
                    if !u_set.is_disjoint(&b_set) {
                        return Err(CoreWeirError::Cuda {
                            code: -3,
                            message: format!(
                                "Profile {} urgent SMs {u_set:?} overlapped bg SMs {b_set:?}",
                                self.labels[idx]
                            ),
                        });
                    }
                    results.push(vec![u_set, b_set]);
                }
            }
        }
        Ok(results)
    }

    /// Synchronizes and destroys all owned splits and zeroes cached raw stream handles.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        for p in &mut self.profiles {
            p.canary_stream = 0;
            p.urgent_stream = 0;
            p.background_stream = 0;
        }
        self.profiles.clear();
        self.labels.clear();

        let mut first_err: Option<CoreWeirError> = None;
        for slot in &mut self.slots {
            let res = match slot {
                CanarySlot::ThreeWay(ns) => ns.close(),
                CanarySlot::TwoWay(sp) => sp.close(),
            };
            if let Err(e) = res {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        self.slots.clear();
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for CanaryPool {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

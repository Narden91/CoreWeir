# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-13

### Added

- Zero-`nvcc` default build (`cli,driver,nvml`) dynamically loading `nvcuda.dll` / `libcuda.so.1`, sibling `cuBLAS` / `cuBLASLt`, and embedded precompiled multi-arch kernels (`cuda/prebuilt/`).
- Non-destructive ~20 s Silicon X-Ray CLI (`coreweir xray`) with anonymized JSON output and dark-palette SVG card rendering.
- Workspace crates `crates/coreweir-cluster` (`L1`–`L3` live OS/fabric routing, `SoH`, `SafetyTwin`, multi-node federation, cluster monitor, 4-tier hierarchy) and `crates/coreweir-desktop` (`#![forbid(unsafe_code)]`, CPU-rendered native GPU & SM optimizer, duration-matched bookend SM auto-tuner, loopback `--control-port` bridge).
- Leaf `src/types.rs` decoupling L0 value types and canonical profile builders so `coreweir` is strictly lower-triangular (`cuda_driver`, `silicon`, `telemetry`, `backend` acyclic).
- Single-process PyTorch `ExternalStream` bindings (`python/coreweir.py`) and dual-workload demo (`python/dual_workload_demo.py`) with `--scheduler {blocking,defer,gap-predict}`, `--arrival-trace {closed-loop,periodic,bursty}`, and `--desktop-control-url`.
- `CanaryPool`, `GreenGraphPool` shadow-cloner, `CbfAdmissionGate` bounce damping, `exp_dram_l2`, and `cross_proc_bench`.

### Changed

- Removed all simulated backends and telemetry providers; missing hardware/OS sensors return `Err(CoreWeirError::...)`.
- Fixed CUDA Driver L2 `CuStreamAttrValue` zero-initialization, `DriverContext::stream_synchronize` context binding, `ScopedContextGuard` context restore on `Drop`, `cw_set_device` fresh-thread primary context init, `release_thread_driver_contexts()` reclaiming full idle GPU VRAM in `coreweir-desktop`, CUDA 12.x N-way split validation, `kernel_stream_triad_throttled_vec4` modulo removal + lane-0 `__ldcg` broadcast + `atomicExch` flag store, and cluster single-GPU SM overlap / pre-sampler init.
- Fixed NVML instantaneous power (`NVML_FI_DEV_POWER_INSTANT`), process-utilization buffer probing up to `4096` samples, bounded HTTP parsing + strict loopback same-origin `POST` checks, Win32 `GetIfTable2` raw-pointer reads, and desktop `PowerTailorAdvisor` laptop/writable anchoring.
- Split `crates/coreweir-desktop` god-files into `engine/{mod,savings,worker,continuity}.rs` and `renderer/{mod,live_view,secondary_views,primitives}.rs`.

## [0.3.0] - 2026-12-06

### Added

- Zero-CUDA default build (`default = ["cli"]`) on Linux, Windows, and macOS, with optional `nvml`, `cuda`, and `full` Cargo features.
- Cross-platform multi-arch CUDA compilation in `build.rs` (`sm_80..sm_120` + `compute_120` PTX, `COREWEIR_CUDA_ARCH` override) and a single public C ABI header at `include/coreweir.h`.
- `GpuPartitionBackend` trait (`src/backend.rs`) with N-way hardware Green Contexts (`2..=8` partitions), CUDA Stream Priority fallback (`CudaStreamPriorityBackend`), and a load-conserving `SimulatedGpuBackend` (static + cubic power model).
- `TelemetryProvider` trait (`src/telemetry.rs`) with cross-platform NVML (`nvml.dll` System32-first / `libnvidia-ml.so.1`, PCI-bus-matched to CUDA, auto-restoring power limits on `Drop`), Linux AMDGPU sysfs reader, simulated provider, and `GenericPowerSampler`.
- Regime-epoch `RegimeClassifier` and primal-dual `RooflineEtaController` (`src/roofline.rs`) with `probe_unpart` MemBW rollback and power-cap guidance.
- Closed-loop 4-tier hierarchy (`src/hierarchy.rs`: `SitePolicy`, `ClusterCoordinator`, `NodeSupervisor`, `RooflineEtaController`) with multi-seed 4-arm ablation benchmarking and `examples/hierarchical_control.rs`.
- Unified `coreweir` CLI (`doctor`, `inspect`, `plan`, `hierarchy`, `bench`, `monitor`) and local HTTP/SSE interactive monitoring dashboard (`src/monitor.rs`, `assets/dashboard.html`) with zero external web dependencies.
- Open-loop sub-capacity ABBA benchmarking in `src/bench.rs` with uncensored tails, per-sub-regime SLAs, round+block bootstrap CIs, Student-$t$ paired intervals, and `phase_shift_mixed` (`adaptive_roofline` paired against pre-registered `*green_24u_36b`).
- Dual `MIT OR Apache-2.0` licensing and multi-OS GitHub Actions CI (`.github/workflows/ci.yml`).

### Changed

- Hardened CUDA FFI safety with borrowed `StreamRef<'a>`, handle zeroing on `close()`, `!Sync` wrappers, sealed `CudaPod`, `int64` kernel indexing, and cuBLAS workspace re-binding after `cublasSetStream`.
- Deduplicated benchmark table formatting between `coreweir bench` and `bench_rtx5080`, folded `ARCHITECTURE.md` into `README.md`, and turned `cuda/coreweir_cuda.h` into a one-line forwarder to `include/coreweir.h`.

## [0.2.0] - 2026-12-06

### Added

- Pure Rust and native CUDA (`sm_120`) rewrite of CoreWeir with zero Python dependencies.
- Lexicographic LP, OSPF, and WCMP routing (`src/routing.rs`); Newton-IRLS `SoH` risk model and exact $O(N^2)$ `place_min_waste` (`src/soh.rs`, `src/placement.rs`); deterministic `SafetyTwin` (`src/twin.rs`); site impact and Nokia EDA payload (`src/impact.rs`).
- Native `CUgreenCtx` C ABI (`cuda/coreweir_cuda.cu`), RAII Rust wrappers (`src/silicon.rs`), NVML monitor (`src/nvml.rs`), `GreenContextPool` and `AdaptiveSiliconController` (`src/controller.rs`), and RTX 5080 benchmark (`src/bench.rs`, `src/bin/bench_rtx5080.rs`).

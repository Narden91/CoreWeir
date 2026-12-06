# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

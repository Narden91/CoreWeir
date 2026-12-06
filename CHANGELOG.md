# Changelog

All notable changes to CoreWeir are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-06

### Added

- **Zero-CUDA default portability:** Default builds (`cargo build`, `cargo test`) compile and run on Linux, Windows, and macOS without a CUDA toolkit. Optional Cargo features (`cli`, `nvml`, `cuda`, `full`) enable hardware telemetry and GPU execution.
- **Cross-platform multi-architecture CUDA builds:** Updated `build.rs` for Linux and Windows with configurable `COREWEIR_CUDA_ARCH` targeting and multi-arch SASS/PTX defaults, plus a public C ABI header at `include/coreweir.h`.
- **Multi-backend GPU partitioning (`src/backend.rs`):** Added the `GpuPartitionBackend` trait, N-way hardware CUDA Green Context partitioning (`2..=8` disjoint SM partitions via `GreenContextNwaySplit`), CUDA Stream-Priority fallback (`CudaStreamPriorityBackend`) for older NVIDIA GPUs, and a deterministic `SimulatedGpuBackend` grounded in RTX 5080 measurements.
- **Cross-platform GPU telemetry (`src/telemetry.rs`):** Added the `TelemetryProvider` trait with live NVIDIA NVML (`nvml.dll` on Windows, `libnvidia-ml.so.1` on Linux), Linux AMDGPU sysfs (`/sys/class/drm/card*/device`), deterministic simulated telemetry, and `GenericPowerSampler`.
- **Online roofline primal-dual controller (`src/roofline.rs`):** Added `WorkloadRegime` classification using clock-normalized `kCycles`, memory utilization, and SM elasticity, paired with `RooflineEtaController` maximizing $\eta_{\mathrm{CW}}$ with SLA shadow-price tracking, thermal safety barrier, memory-bandwidth rollback, severe-breach cooldown bypass, and power-cap tuning.
- **4-tier closed-loop hierarchical control (`src/hierarchy.rs`):** Coupled L3 `SitePolicy`, L2 `ClusterCoordinator` (Safety-Twin checked), L1 `NodeSupervisor` (thermal and SoH load shedding/failover), and L0 `RooflineEtaController`, plus multi-seed 4-arm ablation benchmarking (`run_hierarchy_benchmark`) and `examples/hierarchical_control.rs`.
- **Unified `coreweir` CLI (`src/bin/coreweir.rs`):** Added `doctor`, `inspect`, `plan`, `hierarchy`, and `bench` subcommands behind the `cli` feature.
- **Open-source packaging and CI:** Added dual `MIT OR Apache-2.0` licenses (`LICENSE-MIT`, `LICENSE-APACHE`) and a cross-platform GitHub Actions workflow (`.github/workflows/ci.yml`) testing Ubuntu, Windows, and macOS.

### Changed

- Gated `NvmlMonitor` and `PowerSampler` behind `feature = "nvml"`, CUDA FFI and runtime handles behind `feature = "cuda"`, and `bench_rtx5080` behind `cli + cuda + nvml`, keeping pure-Rust models and safety checks always compiled.
- Extended `NvmlMonitor` with cross-platform dynamic library loading, multi-GPU enumeration, device metadata queries, and bounded power-limit controls.

## [0.2.0] - 2026-12-06

### Added

- Pure Rust and native CUDA (`sm_120`) implementation of CoreWeir with zero Python dependencies.
- Two-pass lexicographic minimum-congestion multi-path LP (`microlp`), shortest-latency OSPF, and static-weight WCMP fabric routing (`src/routing.rs`).
- Deterministic `ChaCha8Rng` GPU State-of-Health (`SoH`) fault simulator, `StandardScaler`, Newton-IRLS L2 `LogisticRegression`, group-disjoint 75/25 and 5-fold cross-validation with 10-bin ECE, and exact $O(N^2)$ joint waste-minimizing placement (`src/soh.rs`, `src/placement.rs`).
- Deterministic Safety Twin plan verifier (`src/twin.rs`), annualized site energy/water/cost savings model, and Nokia EDA dry-run transaction payload (`src/impact.rs`).
- Native `sm_120` CUDA Green Context partitioning library (`cuda/coreweir_cuda.cu`, `cuda/coreweir_cuda.h`), safe RAII wrappers (`src/silicon.rs`), thread-safe `libloading` NVML monitor and `PowerSampler` (`src/nvml.rs`), pre-allocated `GreenContextPool` and `O(1)`-switching `AdaptiveSiliconController` (`src/controller.rs`), and steady-state ABBA-interleaved RTX 5080 benchmark (`src/bench.rs`, `src/bin/bench_rtx5080.rs`).

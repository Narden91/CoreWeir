# Repository Guide: CoreWeir (`v0.4.0`)

## Commands (PowerShell)

```powershell
# Zero-nvcc workspace build & tests (Linux, Windows, macOS; default = cli,driver,nvml)
$env:RUSTFLAGS = "-D warnings"
cargo check --no-default-features --all-targets
cargo test --no-default-features --lib
cargo test --all-targets

# Zero-nvcc coreweir CLI, Silicon X-Ray, live benchmarks, and local monitoring dashboard
cargo run -- doctor
cargo run -- inspect
cargo run -- xray --svg card.svg --json gpu.json
cargo run -- bench --rounds 2 --window-s 0.8
cargo run -- monitor

# Live OS/hardware companion cluster, routing, SoH, Safety-Twin, and 4-tier hierarchy crate
cargo run -p coreweir-cluster -- plan --burst
cargo run -p coreweir-cluster -- hierarchy --workers 2 --rounds 2 --window-s 0.8
cargo run -p coreweir-cluster --example hierarchical_control
cargo run -p coreweir-cluster -- monitor

# Full native CUDA + NVML build, live RTX 5080 tests, and hardware experiment binaries
cargo test --features full --all-targets
cargo run --release --features full --bin coreweir -- bench --rounds 4 --window-s 1.6
cargo run --release --features full --bin graph_spike
cargo run --release --features full --bin exp_dram_l2

# Single-process PyTorch ExternalStream dual-workload demo
python python/dual_workload_demo.py --steps 10000 --untrained-weights
```

## Module Map

### `coreweir` (root crate — L0 hardware SM-slicing runtime & adaptive roofline controller)

- `build.rs`: No-op unless `CARGO_FEATURE_CUDA` is set. Dispatches on `CARGO_CFG_TARGET_OS` (Windows MSVC or Linux `nvcc` + `ar`), compiles `cuda/coreweir_cuda.cu` for `sm_80..sm_120` + `compute_120` PTX (or `COREWEIR_CUDA_ARCH`), and emits both static `coreweir_cuda` and shared `coreweir_cuda.dll` / `libcoreweir_cuda.so` (`COREWEIR_SHARED_LIB`).
- `include/coreweir.h`, `cuda/coreweir_cuda.h`, `cuda/coreweir_cuda.cu`, `cuda/coreweir_kernels.cuh`, `cuda/coreweir_kernels.cu`, `cuda/prebuilt/coreweir_kernels.fatbin`, `cuda/prebuilt/coreweir_kernels.ptx`: Single public C ABI (`cuda/coreweir_cuda.h` forwards to `include/coreweir.h`), shared device kernels (`%smid` probes, `int64` grid-stride FMA/Triad/reduce, throttled Triad), and prebuilt `.fatbin`/`.ptx` bytecode embedded for zero-`nvcc` execution.
- `src/cuda_driver.rs`: Zero-`nvcc` dynamic CUDA Driver (`nvcuda.dll` / `libcuda.so.1`) and runtime cuBLAS loader driving embedded `.fatbin`/`.ptx` via `cuModuleLoadData`, 2-way and N-way (`2..8`) Green Context splits, CUDA Graphs, L2 policy windows, and balanced workqueues (`CUDA >= 13.1`).
- `src/xray.rs`: Non-destructive ~20s zero-`nvcc` Silicon X-Ray runner (`coreweir xray`), anonymized report schemas, and standalone SVG card renderer.
- `src/error.rs`, `src/backend.rs`: `CoreWeirError` enum, `Result` alias, `GpuPartitionBackend` trait, and `#[cfg(any(feature = "cuda", feature = "driver"))]` `CudaGreenContextBackend` + `CudaStreamPriorityBackend`.
- `src/telemetry.rs`, `src/nvml.rs`, `src/os_telemetry.rs`: `TelemetryProvider` trait, cross-platform `NvmlMonitor` (System32-first on Windows, PCI-bus-matched to CUDA, auto-restoring power limits on `Drop`), Linux `AmdSysfsTelemetryProvider`, `GenericPowerSampler`, and zero-dep `OsTelemetryProvider` + `probe_loopback_fabric` (CPU, RAM, process RSS/CPU, active NICs, TCP loopback RTT/throughput).
- `src/silicon.rs`, `src/controller.rs`: Sound RAII CUDA wrappers (`StreamRef<'a>`, sealed `CudaPod`, `!Sync`) unified over both `cuda` and `driver` features, `GreenContextPool`, 3-way `CanaryPool`, `GreenGraphPool` shadow-cloner, and `AdaptiveSiliconController`.
- `src/roofline.rs`: Regime-epoch `RegimeClassifier`, primal-dual `RooflineEtaController` with `probe_unpart` MemBW rollback, dynamic power-cap advisor, and per-launch `CbfAdmissionGate`.
- `src/monitor.rs`, `assets/dashboard.html`: Pure-Rust HTTP/SSE server (`std::net::TcpListener`, zero external web crates) serving `/api/snapshot`, `/api/stream`, `/api/smid`, `POST /api/slice`, `/api/bench`, and the embedded dashboard with live `SLICE ON/OFF` SM die map.
- `src/bench.rs`, `src/bin/coreweir.rs`, `src/bin/bench_rtx5080.rs`, `src/bin/graph_spike.rs`, `src/bin/exp_dram_l2.rs`: Open-loop ABBA RTX 5080 benchmark, unified CLI, Bet #4 CUDA Graph spike binary, and Bet #5 DRAM/L2 A/B binary (all running on zero-`nvcc` `driver,nvml` as well as `full`).
- `python/coreweir.py`, `python/dual_workload_demo.py`: Zero-dependency `ctypes` bindings for `include/coreweir.h` and single-process PyTorch `ExternalStream` GPT-2 decode + FP16 training demo with NVML telemetry.
- `tests/`: Pure-math/telemetry tests (`tests/roofline_tests.rs`) and live RTX 5080 CUDA/NVML tests (`tests/cuda_silicon_tests.rs`).

### `crates/coreweir-cluster` (L1–L3 live hardware/OS cluster control & pure math solvers)

- `crates/coreweir-cluster/src/routing.rs`, `soh.rs`, `placement.rs`, `twin.rs`, `impact.rs`: Lexicographic LP/OSPF/WCMP routing (`microlp`) over `Graph::from_measured_host_fabric` / `Graph::from_json`, `Newton-IRLS` `SoH` risk model (`calibrated_prior`, `fit_from_records`, `GpuRecord::from_measured_telemetry`), exact $O(N^2)$ `place_min_waste`, deterministic `SafetyTwin`, NVML-grounded `SiteAssumptions::from_measured_node`, and Nokia EDA payload.
- `crates/coreweir-cluster/src/hierarchy.rs`: Closed-loop 4-tier `SitePolicy` (L3), `ClusterCoordinator` (L2), `NodeSupervisor` (L1), and live 4-arm paired hardware benchmark `run_live_hierarchy_benchmark` over CUDA/Driver + Green Context partitions + NVML + OS/NIC/loopback probes.
- `crates/coreweir-cluster/src/bin/coreweir_cluster.rs`, `examples/hierarchical_control.rs`, `tests/`: Live CLI (`plan`, `hierarchy`, `monitor`), live 4-tier control example, and routing/placement/hierarchy test suites.

## Rules

- Keep zero simulated backends or telemetry providers in the codebase; fail explicitly with `Err(CoreWeirError::...)` when required hardware/OS telemetry is unavailable.
- Keep the workspace default build (`$env:RUSTFLAGS = "-D warnings"; cargo test --all-targets`) and `--no-default-features` pure-Rust checks passing with zero warnings on Linux, Windows, and macOS with zero `nvcc` or Python dependencies.
- Keep live CUDA/NVML tests (`cargo test --features full --all-targets`) verified on the RTX 5080 Laptop GPU (`sm_120`, 60 SMs, CUDA 13.1, driver `610.47`, `rustc 1.94.1`, MSVC 14.50).
- Measure GPU kernels with `CudaEvent::elapsed_ms`, drain streams before stopping `GenericPowerSampler`, and report honest tradeoffs in `README.md` and `AUDIT.md`.

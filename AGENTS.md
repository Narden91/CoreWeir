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

# Low-RSS CPU-rendered native desktop GPU & SM optimizer (zero idle GPU VRAM)
cargo run -p coreweir-desktop -- --headless-check --ticks 5 --json
cargo run -p coreweir-desktop -- --bench-continuity --duration-ms 1200 --json
cargo run -p coreweir-desktop -- --control-port 7879

# Full native CUDA + NVML build, live RTX 5080 tests, and hardware experiment binaries
cargo test --features full --all-targets
cargo run --release --features full --bin coreweir -- bench --rounds 4 --window-s 1.6
cargo run --release --features full --bin graph_spike
cargo run --release --features full --bin exp_dram_l2
cargo run --release --features full --bin cross_proc_bench

# Single-process PyTorch ExternalStream dual-workload demo
python python/dual_workload_demo.py --steps 10000 --untrained-weights
python python/dual_workload_demo.py --steps 200 --scheduler gap-predict --arrival-trace periodic --arrival-period-ms 25 --untrained-weights
```

## Module Map

### `coreweir` (root crate — L0 hardware SM-slicing runtime & adaptive roofline controller)

- `build.rs`: No-op unless `CARGO_FEATURE_CUDA` is set. Dispatches on `CARGO_CFG_TARGET_OS` (Windows MSVC or Linux `nvcc` + `ar`), compiles `cuda/coreweir_cuda.cu` for `sm_80..sm_120` + `compute_120` PTX (or `COREWEIR_CUDA_ARCH`), and emits both static `coreweir_cuda` and shared `coreweir_cuda.dll` / `libcoreweir_cuda.so` (`COREWEIR_SHARED_LIB`).
- `include/coreweir.h`, `cuda/coreweir_cuda.h`, `cuda/coreweir_cuda.cu`, `cuda/coreweir_kernels.cuh`, `cuda/coreweir_kernels.cu`, `cuda/prebuilt/coreweir_kernels.fatbin`, `cuda/prebuilt/coreweir_kernels.ptx`: Single public C ABI (`cuda/coreweir_cuda.h` forwards to `include/coreweir.h`), shared device kernels (`%smid` probes, `int64` grid-stride FMA/Triad/reduce, throttled Triad), and prebuilt `.fatbin`/`.ptx` bytecode embedded for zero-`nvcc` execution.
- `src/types.rs`, `src/error.rs`, `src/backend.rs`, `src/_internal/` (`http_util.rs`, `lib_loader.rs`, `pci.rs`, `stats.rs`): Leaf zero-dependency GPU/profile schemas & shared profile builders (`types.rs`, keeping `cuda_driver`, `silicon`, `telemetry`, and `backend` acyclic), `CoreWeirError` enum, `Result` alias, `GpuPartitionBackend` trait, `#[cfg(any(feature = "cuda", feature = "driver"))]` `CudaGreenContextBackend` + `CudaStreamPriorityBackend`, bounded HTTP parsing + strict loopback same-origin `POST` validation, dynamic library loaders, PCI matching, and quantile/CI math.
- `src/cuda_driver/` (`mod.rs`, `abi.rs`, `loader.rs`, `context.rs`, `wrappers.rs`, `cublas.rs`): Zero-`nvcc` dynamic CUDA Driver (`nvcuda.dll` / `libcuda.so.1`) and version-matched runtime cuBLAS loader driving embedded `.fatbin`/`.ptx` via `cuModuleLoadData`, `ScopedContextGuard` context restore on `Drop`, 2-way and N-way (`2..8`) Green Context splits, CUDA Graphs with buffer-lifetime retention, zero-initialized L2 policy windows, and balanced workqueues (`CUDA >= 13.1`).
- `src/xray/` (`mod.rs`, `live.rs`, `render.rs`): Non-destructive ~20s zero-`nvcc` Silicon X-Ray runner (`coreweir xray`), anonymized report schemas, and standalone SVG card renderer.
- `src/telemetry.rs`, `src/nvml/` (`mod.rs`, `live.rs`, `sampler.rs`, `snapshot.rs`), `src/os_telemetry.rs`: `TelemetryProvider` trait, cross-platform `NvmlMonitor` (System32-first on Windows, instantaneous power via `NVML_FI_DEV_POWER_INSTANT`, PCI-bus-matched to CUDA, auto-restoring power limits on `Drop`), Linux `AmdSysfsTelemetryProvider`, `GenericPowerSampler`, and zero-dep `OsTelemetryProvider` (`snapshot()` / `snapshot_basic()`) + `probe_loopback_fabric`.
- `src/silicon/` (`mod.rs`, `cuda_ffi.rs`, `driver_backend.rs`, `safety.rs`), `src/controller/` (`mod.rs`, `pools.rs`, `adaptive.rs`): Sound RAII CUDA wrappers (`StreamRef<'a>`, sealed `CudaPod`, `!Sync`, graph buffer retention, `release_thread_driver_contexts()`) unified over both `cuda` and `driver` features, `GreenContextPool`, 3-way `CanaryPool`, `GreenGraphPool` shadow-cloner, and `AdaptiveSiliconController`.
- `src/roofline/` (`mod.rs`, `classifier.rs`, `controller.rs`, `cbf.rs`): Regime-epoch `RegimeClassifier`, primal-dual `RooflineEtaController` with `probe_unpart` MemBW rollback, dynamic power-cap advisor, and per-launch `CbfAdmissionGate`.
- `src/monitor.rs`, `assets/dashboard.html`: Pure-Rust HTTP/SSE server (`std::net::TcpListener`, bounded client concurrency, same-origin POST checks) serving `/api/snapshot`, `/api/stream`, `/api/smid`, `POST /api/slice`, `POST /api/power-cap`, `/api/bench`, and the embedded dashboard with live `SLICE ON/OFF` SM die map.
- `src/bench/` (`mod.rs`, `types.rs`, `stats.rs`, `workloads.rs`, `trials.rs`, `report.rs`), `src/bin/{coreweir,bench_rtx5080,graph_spike,exp_dram_l2,cross_proc_bench}.rs`: Open-loop ABBA RTX 5080 benchmark, unified CLI, Bet #4 CUDA Graph spike binary, Bet #5 DRAM/L2 A/B binary, and cross-process MPS/Green Context benchmark.
- `python/coreweir.py`, `python/dual_workload_demo.py`: Zero-dependency `ctypes` bindings for `include/coreweir.h` and single-process PyTorch `ExternalStream` GPT-2 decode + FP16 training demo with `blocking`/`defer`/`gap-predict` schedulers, NVML telemetry, and optional `--desktop-control-url` reporting.
- `tests/`: Pure-math/telemetry tests (`tests/roofline_tests.rs`) and live RTX 5080 CUDA/NVML tests (`tests/cuda_silicon_tests.rs`).

### `crates/coreweir-cluster` (L1–L3 live hardware/OS cluster control & pure math solvers)

- `crates/coreweir-cluster/src/routing/` (`mod.rs`, `graph.rs`, `solvers.rs`), `soh/` (`mod.rs`, `features.rs`, `logreg.rs`, `metrics.rs`), `placement.rs`, `twin.rs`, `impact.rs`, `federation.rs`, `monitor_service.rs`: Lexicographic LP/OSPF/WCMP routing (`microlp`) over `Graph::from_measured_host_fabric` / `Graph::from_json`, `Newton-IRLS` `SoH` risk model (`calibrated_prior`, `fit_from_records`, `GpuRecord::from_measured_telemetry`), exact $O(N^2)$ `place_min_waste`, deterministic `SafetyTwin`, NVML-grounded `SiteAssumptions::from_measured_node`, multi-node federation, and cluster HTTP monitor routes with topology path containment.
- `crates/coreweir-cluster/src/hierarchy/` (`mod.rs`, `tiers.rs`, `live.rs`): Closed-loop 4-tier `SitePolicy` (L3), `ClusterCoordinator` (L2), `NodeSupervisor` (L1), and live 4-arm paired hardware benchmark `run_live_hierarchy_benchmark` over CUDA/Driver + Green Context partitions + NVML + OS/NIC/loopback probes.
- `crates/coreweir-cluster/src/bin/coreweir_cluster.rs`, `examples/hierarchical_control.rs`, `tests/`: Live CLI (`plan`, `hierarchy`, `monitor`), live 4-tier control example, and routing/placement/hierarchy test suites.

### `crates/coreweir-desktop` (Native CPU-rendered desktop GPU & SM optimizer)

- `crates/coreweir-desktop/src/engine/` (`mod.rs`, `savings.rs`, `worker.rs`, `continuity.rs`), `misuse.rs`, `diagnostics.rs`, `ring.rs`: `#![forbid(unsafe_code)]` single-owner background actor, paired A/B savings math, fixed-capacity telemetry ring buffers, rate-limited NVML process cache, 5-signal misuse detector, laptop-safe non-ratcheting `PowerTailorAdvisor`, and duration-matched bookend multi-profile SM continuity/auto-tune sweep (releasing primary CUDA context VRAM cleanly to `0 B` when idle).
- `crates/coreweir-desktop/src/control_bridge.rs`: Opt-in loopback-only (`127.0.0.1`) HTTP/JSON bridge (`GET /api/policy`, `POST /api/observe`, `POST /api/admit`) backed by non-pinning `control_bridge_handle()`, with same-origin `POST` validation and workload TTL tracking.
- `crates/coreweir-desktop/src/app.rs`, `renderer/` (`mod.rs`, `live_view.rs`, `secondary_views.rs`, `primitives.rs`), `ui_kit.rs`, `font.rs`, `theme.rs`, `src/bin/coreweir_desktop.rs`, `tests/`: `winit`/`softbuffer`/`tiny-skia` CPU renderer (`0 B` idle GPU VRAM), interactive hit-testing/focus ring, CLI (`--headless-check`, `--bench-continuity`, `--render-png`, `--smoke-window-ms`, `--control-port`), and engine/UI/challenger/E2E test suites.

## Rules

- Keep zero simulated backends or telemetry providers in the codebase; fail explicitly with `Err(CoreWeirError::...)` when required hardware/OS telemetry is unavailable.
- Keep the workspace default build (`$env:RUSTFLAGS = "-D warnings"; cargo test --all-targets`) and `--no-default-features` pure-Rust checks passing with zero warnings on Linux, Windows, and macOS with zero `nvcc` or Python dependencies.
- Keep live CUDA/NVML tests (`cargo test --features full --all-targets`) verified on the RTX 5080 Laptop GPU (`sm_120`, 60 SMs, CUDA 13.1, driver `610.47`, `rustc 1.94.1`, MSVC 14.50).
- Measure GPU kernels with `CudaEvent::elapsed_ms`, drain streams before stopping `GenericPowerSampler`, and report honest tradeoffs in `README.md`.

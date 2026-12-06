# CoreWeir

CoreWeir is a Rust crate, CLI, and C ABI for controlling GPU SM partitioning, node dispatch, cluster placement, and fabric routing under one shared objective: SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$).

$$\eta_{\mathrm{CW}} = \frac{\text{SLA-compliant urgent completions (fixed offered arrival rate)}}{\text{Total board energy consumed (Joules)}}$$

Raw chip utilization is easy to push to 100% if you don't care about tail latency or wasted reruns. CoreWeir pairs on-chip SM isolation with cluster health placement and congestion-minimizing routing, then checks every cluster plan through a deterministic Safety Twin before applying it.

A plain `cargo build` compiles on Linux, Windows, and macOS with zero CUDA dependencies. You turn on hardware pieces only where the machine actually has them:

- `default = ["cli"]` builds the pure-Rust L0 through L3 control plane, `RooflineEtaController`, 4-tier `hierarchy`, LP routing, `SoH` placement, Linux AMDGPU sysfs reader, `SimulatedGpuBackend`, `coreweir` CLI, and local HTTP/SSE monitor.
- `--features nvml` loads `nvml.dll` (System32 first on Windows) or `libnvidia-ml.so.1` (Linux) dynamically for live NVIDIA power, thermal, clock, and energy readings. No CUDA toolkit needed.
- `--features cuda` compiles [coreweir_cuda.cu](cuda/coreweir_cuda.cu) for `sm_80, sm_86, sm_89, sm_90, sm_120` plus `compute_120` PTX (override with `COREWEIR_CUDA_ARCH`), enabling 2-way and N-way (`2..8`) `CUgreenCtx` partitioning and a CUDA Stream Priority fallback (`CudaStreamPriorityBackend`).
- `--features full` turns on `cli`, `cuda`, and `nvml` together.

## How the four layers connect

CoreWeir separates control by timescale so fast silicon switches don't wait on network solvers:

```mermaid
flowchart LR
    L3["L3 Site Policy (impact.rs, hierarchy.rs)"] --> L2["L2 Cluster Coordinator (routing.rs, soh.rs, placement.rs, twin.rs)"]
    L2 --> L1["L1 Node Supervisor (hierarchy.rs)"]
    L1 --> L0["L0 Silicon & Roofline (backend.rs, telemetry.rs, roofline.rs, silicon.rs)"]
```

At L0, `RooflineEtaController` tracks clock-normalized latency, memory controller load, and SM elasticity per regime epoch, switching pre-allocated Green Contexts in $O(1)$ host time when compute contention spikes and probing `unpartitioned` (`probe_unpart`) when memory-bandwidth contention dominates. L1 (`NodeSupervisor`) watches all GPUs on a host, moves background load off thermally throttled or degraded cards while conserving total offered load, and rolls summaries up to L2. At L2, `ClusterCoordinator` solves a two-pass lexicographic minimum-congestion LP (`microlp`) and exact $O(N^2)$ `place_min_waste`, rejecting any plan that fails the Safety Twin checks and falling back to static `WCMP` if the controller link drops. L3 (`SitePolicy`) sets fleet power envelopes and batch shift targets from site energy and water assumptions.

For C or C++ callers, [include/coreweir.h](include/coreweir.h) is the single public ABI header (`cuda/coreweir_cuda.h` forwards to it). On the Rust side, [src/silicon.rs](src/silicon.rs) wraps raw handles behind borrowed `StreamRef<'a>`, `!Sync` markers, and a sealed `CudaPod` trait so safe Rust can't use a closed stream or race a shared cuBLAS handle.

## Live RTX 5080 results (`sm_120`)

The numbers below come from [outputs/rtx5080_silicon_bench.json](outputs/rtx5080_silicon_bench.json) on an NVIDIA GeForce RTX 5080 Laptop GPU (60 SMs, 48 MB L2, 16,303 MiB VRAM, CUDA 13.1, MSVC 14.50). Every run used pre-registered open-loop arrival timestamps across 4 mirrored ABBA rounds (`1.6 s` windows, `bg_ring_depth = 2`, 68 trials, `0.38 ms` pool init, and `nvml_hardware_counter` on every trial). A live 3-way Green Context probe `[8, 8, 44]` returned `observed_smids = [8, 8, 44]` with full pairwise disjointness in `4.97 ms`.

Because board power stays flat around `44.6–46.9 W` across all cells, a higher $\eta_{\mathrm{CW}}$ here means more SLA-compliant urgent work per Joule at the same offered arrival rate, not lower board wattage. Uncompleted arrivals enter `p50` and `p99` with lower bound `window_ms - arrival_ms` and count as SLA misses. GPU kernel time is clock-normalized to the loaded solo clock; queuing delay stays in raw wall-clock milliseconds.

| Regime | Condition | SMs (U/B) | `p50` (ms) | `p99` [95% CI] (ms) | `Comp%` | `SLA%` | `BG Rate` (`BG%`) | `P` (W) | $\eta_{\mathrm{CW}}$ [95% CI] (U/J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`compute_bound_fma`**<br>*(period `0.250 ms`, SLA `0.108 ms` / `127 kCyc`)* | `unpartitioned` | 60 / 60 | 0.221 | 24.875 [14.324, 25.549] | 99.8% | 15.6% | 16.73 TFLOP/s (100.0%) | 45.4 | 13.61 [10.86, 16.50] |
| | `green_8u_52b` | 8 / 52 | 0.025 | 0.143 [0.131, 0.159] | 100.0% | 96.9% | 14.95 TFLOP/s (89.3%) | 45.3 | 85.91 [84.69, 87.66] |
| | `green_16u_44b` | 16 / 44 | 0.020 | 0.175 [0.138, 0.300] | 100.0% | 96.3% | 13.32 TFLOP/s (79.6%) | 44.6 | **86.47 [85.38, 87.37]** |
| | `green_24u_36b` | 24 / 36 | 0.020 | 0.169 [0.144, 0.238] | 100.0% | 96.2% | 12.11 TFLOP/s (72.3%) | 45.1 | 85.17 [84.66, 85.85] |
| **`fp16_gemm`** (cuBLAS)<br>*(period `3.554 ms`, SLA `0.741 ms` / `933 kCyc`)* | `unpartitioned` | 60 / 60 | 308.256 | 661.613 [625.556, 672.277] | 58.8% | 0.1% | 22.58 TFLOP/s (100.0%) | 45.7 | 0.01 [0.00, 0.00] |
| | `green_8u_52b` | 8 / 52 | 3.212 | 32.655 [19.160, 33.643] | 99.8% | 0.0% | 17.81 TFLOP/s (78.9%) | 46.2 | 0.00 [0.00, 0.00] |
| | `green_16u_44b` | 16 / 44 | 1.346 | 1.820 [1.670, 1.866] | 99.8% | 25.7% | 18.86 TFLOP/s (83.5%) | 45.8 | 1.58 [0.20, 2.72] |
| | `green_24u_36b` | 24 / 36 | 0.790 | 1.113 [1.025, 1.241] | 99.8% | 96.0% | 18.91 TFLOP/s (83.8%) | 45.0 | **5.98 [5.67, 6.20]** |
| **`memory_bound_triad`**<br>*(384 MB >> 48 MB L2, period `2.500 ms`, SLA `0.117 ms`)* | `unpartitioned` | 60 / 60 | 1.320 | 1.854 [1.839, 1.874] | 100.0% | 0.0% | 369.13 GB/s (100.0%) | 46.9 | 0.00 [0.00, 0.00] |
| | `green_8u_52b` | 8 / 52 | 0.854 | 0.997 [0.953, 1.241] | 100.0% | 0.0% | 321.47 GB/s (87.1%) | 46.3 | 0.00 [0.00, 0.00] |
| | `green_16u_44b` | 16 / 44 | 0.543 | 0.721 [0.674, 0.771] | 100.0% | 0.0% | 295.37 GB/s (80.0%) | 45.2 | 0.00 [0.00, 0.00] |
| | `green_24u_36b` | 24 / 36 | 0.277 | 0.504 [0.441, 0.843] | 100.0% | 0.0% | 298.99 GB/s (81.0%) | 46.2 | 0.00 [0.00, 0.00] |
| **`phase_shift_mixed`**<br>*(35% FMA / 30% Triad / 35% FMA; per-sub-regime SLAs)* | `unpartitioned` | 60 / 60 | 0.181 | 56.634 [32.312, 59.306] | 100.0% | 37.9% | 3,050.47 ops/s (100.0%) | 45.2 | 17.73 [15.79, 20.00] |
| | `green_8u_52b` | 8 / 52 | 0.027 | 0.876 [0.854, 0.897] | 100.0% | 92.5% | 2,784.83 ops/s (91.3%) | 45.5 | 43.15 [41.08, 44.81] |
| | `green_16u_44b` | 16 / 44 | 0.021 | 0.600 [0.553, 0.619] | 100.0% | 92.5% | 2,513.56 ops/s (82.4%) | 45.3 | **43.20 [41.03, 44.86]** |
| | `green_24u_36b` *(pre-registered)* | 24 / 36 | 0.020 | 0.349 [0.312, 0.372] | 100.0% | 92.1% | 2,329.35 ops/s (76.4%) | 45.3 | 43.16 [41.13, 44.69] |
| | `adaptive_roofline` *(7.0 sw/rd)* | 24 / 47 | 0.029 | 32.969 [10.766, 35.023] | 100.0% | 72.1% | 2,687.19 ops/s (88.1%) | 44.8 | 34.20 [30.50, 38.45] |

Compute-bound FMA and FP16 Tensor Core GEMM respond strongly to SM slicing. On `compute_bound_fma`, `green_8u_52b` drops `p99` from `24.875 ms` to `0.143 ms` (paired median `-17.825 [-27.706, -9.568] ms`), pushes SLA compliance from `15.6%` to `96.9%`, and keeps `89.3%` of background throughput (`14.95 TFLOP/s`). On `fp16_gemm`, `unpartitioned` falls behind and finishes only `58.8%` of offered work (`p99 = 661.613 ms`, `SLA = 0.1%`), whereas `green_24u_36b` completes `99.8%` at `p99 = 1.113 ms`, `96.0%` SLA, and `83.8%` background retention (`18.91 TFLOP/s`).

`memory_bound_triad` is the negative control. Even at sub-capacity load (`400 op/s`, `100.0%` completion across every condition), streaming `384 MB` saturates shared GDDR7 channels and keeps every split at `0.0%` against the `0.117 ms` solo SLA.

The dynamic `phase_shift_mixed` run shows an honest tradeoff. Against `unpartitioned`, `adaptive_roofline` adds `+34.2 [+26.8, +41.6] pp` SLA compliance and `+17.26 [+12.00, +21.11] U/J`. Against the pre-registered static split `green_24u_36b`, `adaptive_roofline` keeps `+12.1 [+7.8, +15.1] pp` more background throughput (`88.1%` vs `76.4%`) by releasing SMs during probe and non-urgent intervals, but loses on urgent $\eta_{\mathrm{CW}}$ (`-9.06 [-14.45, -3.31] U/J`) and `p99` (`+27.383 [+7.443, +42.546] ms`) because starting unpartitioned inside a short `1.6 s` window spends 1–2 sub-windows probing each phase transition.

## Simulated 4-tier hierarchy ablation

This table comes from `coreweir hierarchy --steps 40 --seeds 10` using `SimulatedGpuBackend` (a load-conserving static + cubic power model over 10 stochastic fleet seeds). It tests control-loop behavior and invariants; it is not physical multi-node hardware.

| Arm | $\eta_{\mathrm{CW}}$ [95% CI] | `SLA%` [95% CI] | `EffLoss%` [95% CI] | `BGShort` | `TwinRej` | `Unsafe` | `Failovers` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline (OSPF+FF)` | 0.31 [0.30, 0.33] | 18.4 [17.6, 19.3] | 12.74 [7.30, 18.18] | 2,813.46 | 0 | 296 | 0 |
| `StaticSplit (24u)` | 1.40 [1.40, 1.41] | 82.8 [82.7, 82.8] | 12.74 [7.30, 18.18] | 8,172.07 | 0 | 296 | 0 |
| `HealthOnly (L2+LP)` | 0.31 [0.30, 0.33] | 18.4 [17.6, 19.3] | 0.02 [0.02, 0.02] | 2,813.46 | 0 | 0 | 0 |
| `CoreWeir (4-Tier)` | 1.29 [1.28, 1.31] | 77.7 [77.0, 78.5] | 0.53 [0.15, 0.91] | 4,274.99 | 0 | 0 | 397 |

Blind `StaticSplit (24u)` edges out `CoreWeir (4-Tier)` by `7.9%` on urgent-only $\eta_{\mathrm{CW}}$, but does it by starving background jobs (`8,172.07` vs `4,274.99` shortfall), suffering `12.74%` cluster time loss, and running `296` unsafe plans. `CoreWeir (4-Tier)` runs `0` unsafe plans, cuts effective time loss to `0.53%`, and handles `397` thermal failovers plus `60` offline fallback steps on its own.

## Quick start

```powershell
# Zero-CUDA tests (37 tests; Linux, Windows, macOS)
$env:RUSTFLAGS = "-D warnings"
cargo test --all-targets

# CLI commands (no GPU required)
cargo run -- doctor
cargo run -- inspect --simulate 4
cargo run -- plan --burst
cargo run -- hierarchy --steps 40 --seeds 10
cargo run --example hierarchical_control

# Local interactive monitoring dashboard (127.0.0.1:7878, zero external deps)
cargo run -- monitor --simulate 4
```

With an NVIDIA driver or full CUDA toolkit:

```powershell
# Live NVML telemetry and dashboard (no CUDA toolkit required)
cargo test --features nvml --all-targets
cargo run --features nvml -- monitor

# Full CUDA + NVML build (55 tests including 11 live RTX 5080 tests)
$env:RUSTFLAGS = "-D warnings"
cargo test --features full --all-targets
cargo run --release --features full -- bench --rounds 4 --window-s 1.6
cargo run --release --features full -- monitor
```

The monitor binds to `127.0.0.1:7878` by default, streams live GPU telemetry over Server-Sent Events (`/api/stream`), reads saved benchmark JSON (`/api/bench`), and runs on-demand L2/L3 Safety Twin checks (`/api/plan`) and simulated 4-tier ablations (`/api/hierarchy`).

## Known hardware and modeling limits

`cuGreenCtxCreate` isolates SMs (`min = 8`, `8`-SM alignment on RTX 5080's `60` SMs) and balanced workqueues on CUDA `13.1+` (`#if CUDA_VERSION >= 13010`; CUDA `12.4–13.0` builds fall back to iterative SM-only splits). It does not isolate the shared `48 MB` L2 cache, GDDR7 memory channels, or PCIe bus.

`NvmlMonitor::set_power_limit_w` reads the original management power limit before the first write and restores it on `Drop`. If the driver blocks either call, CoreWeir returns `Ok(false)` and leaves hardware limits alone.

`live_snapshot_to_gpu_record` maps live thermal and throttle counters through an EWMA heuristic proxy; production clusters should retrain `soh::RiskModel` on real DCGM or NVML failure histories. Speed-of-light fiber latency (`~5 ms / 1,000 km`) keeps synchronous training inside a single data center or metro ring (`< 100 km`), so geographic shifting applies only to asynchronous training, inference, and batch jobs.

## Further reading and license

See [AUDIT.md](AUDIT.md) for the full numerical, CUDA, and statistical defect log, [CHANGELOG.md](CHANGELOG.md) for release history, and [include/coreweir.h](include/coreweir.h) for the C ABI. Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).

References: Meta AI *Llama 3* (`arXiv:2407.21783`); Gangidi et al. *RDMA over Ethernet* (SIGCOMM '24); Jiang et al. *MegaScale* (NSDI '24); Li et al. *Making AI Less "Thirsty"* (`arXiv:2304.03271`); Rajasekaran et al. *CASSINI* (NSDI '24); Cao et al. *Crux* (SIGCOMM '24); NVIDIA *CUDA Green Contexts* and *NVML* guides.

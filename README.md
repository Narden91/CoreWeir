# CoreWeir: Universal GPU and Hierarchical AI Infrastructure Optimizer

![Rust 2021](https://img.shields.io/badge/Rust-2021%20%28v0.3.0%29-orange)
![License MIT/Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue)
![CUDA Multi-Arch](https://img.shields.io/badge/CUDA-sm__80..sm__120-76B900)
![Tests 35 Zero-CUDA / 53 Full](https://img.shields.io/badge/Tests-35%20Zero--CUDA%20%7C%2053%20RTX%205080-brightgreen)

**CoreWeir** is a pure Rust and optional CUDA (`sm_80`–`sm_120`) crate, CLI, and C ABI for cross-layer GPU and cluster optimization. Instead of chasing raw chip utilization, CoreWeir tracks **SLA-compliant urgent completions per Joule** ($\eta_{\mathrm{CW}}$) alongside background throughput retention and board power:

$$\eta_{\mathrm{CW}} = \frac{\text{SLA-compliant urgent completions (fixed offered arrival rate)}}{\text{Total board energy consumed (Joules)}}$$

By default (`cargo build`), CoreWeir compiles on **Linux, Windows, and macOS with zero CUDA dependencies**. Enable `--features nvml` for cross-platform live NVIDIA telemetry (`nvml.dll` / `libnvidia-ml.so.1`), `--features cuda` for multi-architecture CUDA Green Contexts (`2..8` partitions) and Stream Priority fallback, or `--features full` for the complete runtime and RTX 5080 benchmark suite.

---

## System Overview

CoreWeir couples four control tiers with strict timescale separation and Safety-Twin checks:

```mermaid
flowchart LR
    L3["L3 Site Policy (src/impact.rs, src/hierarchy.rs)"] --> L2["L2 Cluster Coordinator: LP Routing + SoH + O(N^2) Placement + Safety Twin"]
    L2 --> L1["L1 Multi-GPU Node Supervisor: Live Telemetry + Load Migration"]
    L1 --> L0["L0 Silicon Controller: Roofline Primal-Dual + GreenCtx / Stream Priority / Simulator"]
```

### Cargo Features & Hardware Tiers

| Feature Set | Requirements | Capabilities |
| :--- | :--- | :--- |
| `default = ["cli"]` | Rust toolchain only (Linux / Windows / macOS) | Pure-Rust L0–L3 control plane, `RooflineEtaController`, 4-tier `hierarchy`, LP routing, `SoH`, `place_min_waste`, `SafetyTwin`, Linux AMDGPU sysfs telemetry, deterministic `SimulatedGpuBackend`, and `coreweir` CLI. |
| `--features nvml` | NVIDIA driver (`nvml.dll` or `libnvidia-ml.so.1`) | Cross-platform live NVML telemetry, PCI bus ID discovery, dual hardware-counter / trapezoidal energy sampling, and auto-restoring power-limit control. No CUDA toolkit required. |
| `--features cuda` | CUDA Toolkit (`nvcc`) + C++ compiler | Multi-arch SASS+PTX (`sm_80, sm_86, sm_89, sm_90, sm_120` + `compute_120` PTX, or `COREWEIR_CUDA_ARCH`). Tier-1 hardware `CUgreenCtx` (2-way and N-way up to 8 partitions) and Tier-2 `CudaStreamPriorityBackend` fallback. |
| `--features full` | `cli` + `cuda` + `nvml` | Complete native runtime, live RTX 5080 tests, `coreweir bench`, and `bench_rtx5080`. |

### Module Map

| Layer | Files | Responsibility |
| :--- | :--- | :--- |
| **Build & C ABI** | [build.rs](build.rs), [cuda/coreweir_cuda.h](cuda/coreweir_cuda.h), [include/coreweir.h](include/coreweir.h), [cuda/coreweir_cuda.cu](cuda/coreweir_cuda.cu) | Feature-gated Windows/Linux multi-arch `nvcc` build; C ABI with non-overlapping error domains, 2-way and N-way (`2..8`) `CUgreenCtx` splits, balanced workqueues (`CUDA >= 13.1`), stream priorities, `%smid` probes, `int64` grid-stride kernels, and per-handle workspace-bound cuBLAS FP16 GEMM. |
| **Portable Backends & Telemetry** | [src/backend.rs](src/backend.rs), [src/telemetry.rs](src/telemetry.rs), [src/nvml.rs](src/nvml.rs) | Capability-aware `GpuPartitionBackend` and `TelemetryProvider` traits; `CudaGreenContextBackend`, `CudaStreamPriorityBackend`, `SimulatedGpuBackend` (load-conserving static + cubic power model); `NvmlTelemetryProvider` (PCI-bus-matched to CUDA), Linux `AmdSysfsTelemetryProvider`, and `GenericPowerSampler`. |
| **L0 Silicon & Roofline Control** | [src/silicon.rs](src/silicon.rs), [src/controller.rs](src/controller.rs), [src/roofline.rs](src/roofline.rs) | Sound RAII CUDA wrappers (`StreamRef<'a>`, sealed `CudaPod`, `!Sync` handles), `GreenContextPool`, `AdaptiveSiliconController`, regime-epoch `RegimeClassifier`, and primal-dual `RooflineEtaController` with `probe_unpart` memory-BW rollback and power-cap guidance. |
| **L1–L3 Hierarchy & Control Plane** | [src/hierarchy.rs](src/hierarchy.rs), [src/routing.rs](src/routing.rs), [src/soh.rs](src/soh.rs), [src/placement.rs](src/placement.rs), [src/twin.rs](src/twin.rs), [src/impact.rs](src/impact.rs) | Closed-loop `SitePolicy` (L3), `ClusterCoordinator` (L2: lexicographic LP routing, `Newton-IRLS` `SoH` model, exact $O(N^2)$ `place_min_waste`, deterministic `SafetyTwin`), and multi-GPU `NodeSupervisor` (L1) with 4-arm multi-seed ablation benchmarking. |
| **CLI, Benchmarks & Tests** | [src/bin/coreweir.rs](src/bin/coreweir.rs), [src/bin/bench_rtx5080.rs](src/bin/bench_rtx5080.rs), [src/bench.rs](src/bench.rs), [tests/](tests/), [examples/hierarchical_control.rs](examples/hierarchical_control.rs) | Unified `coreweir` CLI (`doctor`, `inspect`, `plan`, `hierarchy`, `bench`), open-loop sub-capacity ABBA RTX 5080 benchmark, and zero-CUDA + live-GPU test suites. |

---

## Empirical Results (NVIDIA RTX 5080, `sm_120`)

Results below come from [outputs/rtx5080_silicon_bench.json](outputs/rtx5080_silicon_bench.json), collected on an **NVIDIA GeForce RTX 5080 Laptop GPU** (`sm_120`, 60 SMs, 48 MB L2, 16,303 MiB VRAM) using open-loop fixed-rate arrivals (`4` mirrored ABBA rounds, `1.6 s` window, `bg_ring_depth = 2`, `68` trials, `0.38 ms` pool init, and `nvml_hardware_counter` active on 100% of trials).

- **3-way hardware Green Context probe (`[8, 8, 44]`):** `actual = [8, 8, 44]`, `observed_smids = [8, 8, 44]`, `disjoint = true`, `exact = true` (`4.97 ms`).
- **Uncensored open-loop latency:** Every condition faces the same pre-registered arrival timestamps. Uncompleted arrivals enter `p50`/`p99` with lower bound `window_ms - arrival_ms` and count as SLA misses. GPU execution time is clock-normalized to the loaded solo clock; queue delay stays in wall-clock milliseconds.
- **How to read $\eta_{\mathrm{CW}}$:** Board power stays near `44.6–46.9 W` across all cells. Differences in $\eta_{\mathrm{CW}}$ reflect higher SLA-compliant goodput per Joule at fixed offered load, not lower board wattage. Always read $\eta_{\mathrm{CW}}$ alongside background throughput (`BG Rate`, `BG%`) and `Comp%`.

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

**Honest Experimental Takeaways (Paired ABBA, $n = 4$ rounds, Student-$t$ 95% CIs):**
- **Compute-bound FMA:** `green_8u_52b` cuts `p99` from `24.875 ms` to `0.143 ms` (`-17.825 [-27.706, -9.568] ms`), lifts SLA from `15.6%` to `96.9%` (`+81.2 [+77.1, +85.6] pp`), and raises $\eta_{\mathrm{CW}}$ by `+71.17 [+66.12, +78.43] U/J` while retaining `89.3%` background throughput (`14.95 TFLOP/s`).
- **FP16 Tensor Core GEMM:** `unpartitioned` falls behind and completes only `58.8%` of offered arrivals (`p99 = 661.613 ms`, `SLA = 0.1%`). `green_24u_36b` restores `99.8%` completion, cuts `p99` to `1.113 ms` (`-658.934 [-686.836, -617.657] ms`), lifts SLA to `96.0%` (`+96.9 [+89.5, +102.3] pp`), and retains `83.8%` background throughput (`18.91 TFLOP/s`).
- **Memory-bandwidth-bound Triad (negative control):** At sub-capacity load (`400 op/s`), all four policies complete `100.0%` of arrivals, but shared GDDR7 channel contention keeps every condition at `0.0%` against the `0.117 ms` solo SLA.
- **Dynamic `phase_shift_mixed` (honest tradeoff vs pre-registered `*green_24u_36b`):** Compared against `unpartitioned`, `adaptive_roofline` raises SLA by `+34.2 [+26.8, +41.6] pp` and $\eta_{\mathrm{CW}}$ by `+17.26 [+12.00, +21.11] U/J`. Compared against the pre-registered static split `*green_24u_36b`, `adaptive_roofline` retains **`+12.1 [+7.8, +15.1] pp` more background throughput** (`88.1%` vs `76.4%`) because it returns SMs during probes and non-urgent phases, **but is significantly worse on urgent $\eta_{\mathrm{CW}}$ (`-9.06 [-14.45, -3.31] U/J`) and `p99` (`+27.383 [+7.443, +42.546] ms`)** inside a short `1.6 s` window because it starts unpartitioned and pays 1–2 sub-windows of exploration latency on each phase change.

---

## Simulated 4-Tier Hierarchical Ablation (`coreweir hierarchy`)

> **Simulation note:** The table below comes from `coreweir hierarchy --steps 40 --seeds 10` using `SimulatedGpuBackend` (load-conserving static + cubic power model, stochastic fleet wear over 10 seeds). It verifies control-loop invariants and Pareto tradeoffs; it is **not** live cluster hardware.

| Arm | $\eta_{\mathrm{CW}}$ [95% CI] | `SLA%` [95% CI] | `EffLoss%` [95% CI] | `BGShort` | `TwinRej` | `Unsafe` | `Failovers` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline (OSPF+FF)` | 0.31 [0.30, 0.33] | 18.4 [17.6, 19.3] | 12.74 [7.30, 18.18] | 2,813.46 | 0 | 296 | 0 |
| `StaticSplit (24u)` | 1.40 [1.40, 1.41] | 82.8 [82.7, 82.8] | 12.74 [7.30, 18.18] | 8,172.07 | 0 | 296 | 0 |
| `HealthOnly (L2+LP)` | 0.31 [0.30, 0.33] | 18.4 [17.6, 19.3] | 0.02 [0.02, 0.02] | 2,813.46 | 0 | 0 | 0 |
| `CoreWeir (4-Tier)` | 1.29 [1.28, 1.31] | 77.7 [77.0, 78.5] | 0.53 [0.15, 0.91] | 4,274.99 | 0 | 0 | 397 |

`CoreWeir (4-Tier)` trades `7.9%` urgent-only $\eta_{\mathrm{CW}}$ relative to blind `StaticSplit (24u)` to cut background shortfall nearly in half (`4,274.99` vs `8,172.07`), reduce cluster effective time loss by `12.21 pp` (`0.53%` vs `12.74%`), execute `0` unsafe plans (vs `296`), and handle `397` thermal failovers plus `60` offline fallback steps autonomously.

---

## Quick Start

### Zero-CUDA Build & CLI (Linux, Windows, macOS)

```powershell
# Compile and run all 35 zero-CUDA tests with warnings denied
$env:RUSTFLAGS = "-D warnings"
cargo test --all-targets

# Inspect environment, plan L2/L3 fabric+SoH placement, or run the 4-tier simulator
cargo run -- doctor
cargo run -- inspect --simulate 4
cargo run -- plan --burst
cargo run -- hierarchy --steps 40 --seeds 10
cargo run --example hierarchical_control
```

### Live NVIDIA Telemetry (`nvml`) & Full Native CUDA (`full`)

```powershell
# Live NVML telemetry only (no CUDA toolkit required)
cargo test --features nvml --all-targets
cargo run --features nvml -- inspect

# Full native CUDA + NVML build and all 53 tests (including 11 live RTX 5080 tests)
$env:RUSTFLAGS = "-D warnings"
cargo test --features full --all-targets

# Steady-state open-loop ABBA RTX 5080 benchmark (4 regimes, 4 rounds)
cargo run --release --features full --bin coreweir -- bench --rounds 4 --window-s 1.6
```

Optional environment overrides for `--features cuda`:
- `CUDA_PATH`: path to CUDA toolkit root.
- `COREWEIR_CUDA_ARCH`: custom target list (e.g. `sm_120`, `80;86;89;90;120`, or `native`).

---

## Verified Hardware and Modeling Limits

1. **SM and workqueue isolation only:** `cuGreenCtxCreate` partitions SMs (`min = 8`, `8`-SM alignment on RTX 5080's `60` SMs) and balanced workqueues (`CUDA >= 13.1`, SM-only fallback on `12.4–13.0`). It does **not** partition the `48 MB` L2 cache, GDDR7 memory controllers, or PCIe bus.
2. **CUDA version boundary:** Atomic N-way `cuDevSmResourceSplit` and `CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED` require CUDA `13.1+` (`#if CUDA_VERSION >= 13010`); older CUDA `12.4+` toolkits compile with the iterative SM-only fallback path.
3. **Power-cap restoration:** `NvmlMonitor::set_power_limit_w` captures the original management limit before the first write and restores it on `Drop`. If the driver denies management-limit reads or writes, CoreWeir returns `Ok(false)` and disables power-cap actuation.
4. **Live `SoH` proxy vs fleet model:** `live_snapshot_to_gpu_record` maps live NVML/sysfs thermal and throttle signals through an EWMA heuristic proxy; production clusters must retrain `soh::RiskModel` on live DCGM/NVML failure histories.

---

## Documentation & License

- [ARCHITECTURE.md](ARCHITECTURE.md) — 4-tier hierarchy, portable backend traits, C ABI layout, and references.
- [AUDIT.md](AUDIT.md) — Complete engineering and statistical defect log (`R3-*` and `v0.3.0` Opus audit fixes).
- [CHANGELOG.md](CHANGELOG.md) — Release notes for `v0.2.0` and `v0.3.0`.
- [include/coreweir.h](include/coreweir.h) — Public C ABI header (byte-identical to [cuda/coreweir_cuda.h](cuda/coreweir_cuda.h)).

Dual-licensed under [LICENSE-MIT](LICENSE-MIT) or [LICENSE-APACHE](LICENSE-APACHE), at your option.

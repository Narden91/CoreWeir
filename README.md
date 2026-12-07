# CoreWeir

CoreWeir is a Rust runtime, CLI, C ABI, and Python `ctypes` binding for hardware GPU SM slicing and adaptive roofline control under one shared objective: SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$).

$$\eta_{\mathrm{CW}} = \frac{\text{SLA-compliant urgent completions (fixed offered arrival rate)}}{\text{Total board energy consumed (Joules)}}$$

Raw chip utilization is easy to push to 100% if you ignore tail latency or wasted reruns. CoreWeir isolates urgent inference or latency-critical kernels on dedicated streaming multiprocessors (`CUgreenCtx`) alongside background training or batch work, then pairs that L0 silicon runtime with a separate `[SIMULATED]` companion crate ([coreweir-cluster](crates/coreweir-cluster/Cargo.toml)) for L1–L3 cluster health placement, congestion-minimizing routing, and Safety-Twin checks.

A plain `cargo build` compiles on Linux, Windows, and macOS with zero `nvcc` and zero CUDA toolkit installed:

- `default = ["cli", "driver", "nvml"]` builds the zero-`nvcc` L0 hardware runtime: dynamic `nvcuda.dll` / `libcuda.so.1` driver loader (`src/cuda_driver.rs`), embedded prebuilt `.fatbin` / `.ptx` kernels (`cuda/prebuilt/`), dynamic NVML (`nvml.dll` System32-first / `libnvidia-ml.so.1`) and Linux AMDGPU sysfs telemetry, `RooflineEtaController`, `CanaryPool`, `CbfAdmissionGate`, `GreenGraphPool`, `coreweir` CLI (`doctor`, `inspect`, `xray`, `monitor`), and the local HTTP/SSE dashboard.
- `--features cuda` compiles [coreweir_cuda.cu](cuda/coreweir_cuda.cu) for `sm_80, sm_86, sm_89, sm_90, sm_120` plus `compute_120` PTX (override with `COREWEIR_CUDA_ARCH`), producing static `coreweir_cuda` and shared `coreweir_cuda.dll` / `libcoreweir_cuda.so` for C/Python callers (`include/coreweir.h`, `python/coreweir.py`) and cuBLAS FP16 GEMM paths.
- `--features full` turns on `cli`, `cuda`, `nvml`, and `live-gpu-tests` for the full benchmark and hardware test suites.
- `coreweir-cluster` (`crates/coreweir-cluster`) holds the `[SIMULATED]` L1–L3 cluster, fabric routing (`microlp`), `SoH` risk model, exact $O(N^2)$ `place_min_waste`, `SafetyTwin`, site impact, and 4-tier `hierarchy` ablation models.

## Workspace layout and control layers

CoreWeir separates the hardware runtime from simulated cluster models and splits control by timescale:

```mermaid
flowchart LR
    L3["[SIMULATED] L3 Site Policy (coreweir-cluster/impact.rs, hierarchy.rs)"] --> L2["[SIMULATED] L2 Cluster Coordinator (routing.rs, soh.rs, placement.rs, twin.rs)"]
    L2 --> L1["[SIMULATED] L1 Node Supervisor (hierarchy.rs)"]
    L1 --> L0["L0 Silicon & Roofline (coreweir: cuda_driver.rs, silicon.rs, controller.rs, roofline.rs, xray.rs)"]
```

At L0 (`coreweir`), `CanaryPool` carves 3-way hardware Green Context splits so `RooflineEtaController` tracks clock-normalized latency and SM elasticity per regime epoch without dropping to `unpartitioned`. Before each urgent launch, `CbfAdmissionGate` checks queue slack $h(q_t) = \mathrm{SLA} - (q_t + 1)\hat{\tau}(U) \ge 0$ in $O(1)$ host time and shifts urgent work to a larger SM partition when contention rises, while `GreenGraphPool` keeps per-profile `CUgraphExec` clones so graph replay respects SM masks.

For C, C++, or Python callers, [include/coreweir.h](include/coreweir.h) is the single public ABI header (`cuda/coreweir_cuda.h` forwards to it) and [python/coreweir.py](python/coreweir.py) wraps it with zero-dependency `ctypes`. On the Rust side, [src/silicon.rs](src/silicon.rs) wraps raw handles behind borrowed `StreamRef<'a>`, `!Sync` markers, and a sealed `CudaPod` trait so safe Rust cannot use a closed stream or race a shared cuBLAS handle.

## Zero-`nvcc` Silicon X-Ray and live SM die map

Run a ~20-second non-destructive hardware check on any NVIDIA GPU with driver `>= 12.4` and no CUDA toolkit on `PATH`:

```powershell
cargo run -- xray --svg card.svg --json gpu.json
```

`coreweir xray` queries driver capabilities (`cw_query_capabilities`), checks 2-way and 3-way `%smid` disjointness across concurrent kernels, measures FMA and cuBLAS FP16 GEMM speedups, and reports the shared-DRAM Triad cliff. It writes a standalone dark-palette SVG card and an anonymized JSON report (omitting hostnames, usernames, UUIDs, serial numbers, and PCI bus IDs).

Start the local monitoring server (`127.0.0.1:7878`, pure `std::net::TcpListener` with zero external web dependencies):

```powershell
cargo run -- monitor
```

The dashboard (`assets/dashboard.html`) receives live GPU telemetry over `GET /api/stream`, reads saved benchmark JSON over `GET /api/bench`, streams live `%smid` residency frames over `GET /api/smid`, and sends `POST /api/slice` from a `SLICE ON/OFF` toggle so physical SM tiles switch between colliding and disjoint in real time. Use `cargo run -p coreweir-cluster -- monitor` to attach the `[SIMULATED]` cluster routes `POST /api/plan` and `POST /api/hierarchy`.

## In-process PyTorch `ExternalStream` (`python/coreweir.py`)

[python/coreweir.py](python/coreweir.py) binds [include/coreweir.h](include/coreweir.h) via Python `ctypes` and exports `GreenContextSplit.to_pytorch_streams(torch)` so an urgent inference stream and a background training stream run on disjoint SMs inside one Python process on both Windows and Linux. Keeping each tenant bound to its own fixed `torch.cuda.ExternalStream` avoids stranding blocks in PyTorch's stream-keyed `CUDACachingAllocator`.

Running [python/dual_workload_demo.py](python/dual_workload_demo.py) (`python python/dual_workload_demo.py --steps 10000`) on an RTX 5080 Laptop GPU (co-running a 12-layer/12-head/768-dim FP16 GPT-2 KV-cached decode loop alongside a compute-bound FP16 `4096x4096` MLP trainer with `24u/36b` SM slicing):

- Urgent GPT-2 decode `p99`: `20.766 ms` (`SLICE OFF`) -> `10.739 ms` (`SLICE ON`)
- Background FP16 training throughput retained: `97.9%`
- Co-running cuBLAS and cuDNN `%smid` probe: pairwise disjoint under `SLICE ON`
- PyTorch `CUDACachingAllocator` reserved memory delta (step `1,000` to step `10,000`): `0 B`

## Live RTX 5080 hardware results (`sm_120`)

All hardware numbers below were recorded on an NVIDIA GeForce RTX 5080 Laptop GPU (`60` SMs, `48.0 MiB` L2, `16,303 MiB` VRAM, CUDA `13.1`, driver `610.47`, MSVC `14.50`).

### Single-regime baselines (`outputs/rtx5080_silicon_bench.json`)

Each run used pre-registered open-loop arrival timestamps across 4 mirrored ABBA rounds (`1.6 s` windows, `bg_ring_depth = 2`, 68 trials, `0.38 ms` pool init, and `nvml_hardware_counter` on every trial). Uncompleted arrivals enter `p50` and `p99` with lower bound `window_ms - arrival_ms` and count as SLA misses. GPU kernel time is clock-normalized to the loaded solo clock; queuing delay stays in raw wall-clock milliseconds.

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
| **`memory_bound_triad`**<br>*(384 MiB >> 48 MiB L2, period `2.500 ms`, SLA `0.117 ms`)* | `unpartitioned` | 60 / 60 | 1.320 | 1.854 [1.839, 1.874] | 100.0% | 0.0% | 369.13 GB/s (100.0%) | 46.9 | 0.00 [0.00, 0.00] |
| | `green_8u_52b` | 8 / 52 | 0.854 | 0.997 [0.953, 1.241] | 100.0% | 0.0% | 321.47 GB/s (87.1%) | 46.3 | 0.00 [0.00, 0.00] |
| | `green_16u_44b` | 16 / 44 | 0.543 | 0.721 [0.674, 0.771] | 100.0% | 0.0% | 295.37 GB/s (80.0%) | 45.2 | 0.00 [0.00, 0.00] |
| | `green_24u_36b` | 24 / 36 | 0.277 | 0.504 [0.441, 0.843] | 100.0% | 0.0% | 298.99 GB/s (81.0%) | 46.2 | 0.00 [0.00, 0.00] |

Compute-bound FMA and FP16 Tensor Core GEMM respond strongly to SM slicing. On `compute_bound_fma`, `green_8u_52b` cuts `p99` from `24.875 ms` to `0.143 ms`, raises SLA compliance from `15.6%` to `96.9%`, and keeps `89.3%` of background throughput (`14.95 TFLOP/s`). On `fp16_gemm`, `unpartitioned` completes only `58.8%` of offered work (`p99 = 661.613 ms`, `SLA = 0.1%`), whereas `green_24u_36b` completes `99.8%` at `p99 = 1.113 ms`, `96.0%` SLA, and `83.8%` background retention (`18.91 TFLOP/s`). `memory_bound_triad` is the negative control: streaming `384 MiB` saturates shared GDDR7 channels and leaves every split at `0.0%` SLA.

### Dynamic `phase_shift_mixed`: 3-way `CanaryPool` + `CbfAdmissionGate` (`outputs/rtx5080_phase3_gate.json`)

In `v0.3.0`, `adaptive_roofline` hit `32.969 ms` `p99` (`72.1%` SLA, `88.1%` BG retention) on `phase_shift_mixed` because starting `unpartitioned` and running `probe_unpart` let arrivals queue behind `60`-SM waves. In `v0.4.0`, `CanaryPool` plus per-launch `CbfAdmissionGate` fixes that queue buildup across 4 ABBA rounds (`1.6 s` window, `13,568` offered arrivals: `12,800` `compute_bound_fma` + `768` `memory_bound_triad`; solo FMA SLA `0.115 ms`, solo Triad SLA `0.137 ms`):

| Condition | Urgent `p50` (ms) | Urgent `p99` [95% CI] (ms) | `SLA%` | `BG Rate` (`ops/s`) | `BG%` | $\eta_{\mathrm{CW}}$ (SLA hits/J) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unpartitioned` (`60u/60b`) | 0.200 | 89.026 [25.916, 89.584] | 16.55% | 2,999.42 | 100.00% | 2.64 |
| `green_8u_52b` | 0.025 | 0.856 [0.822, 1.026] | 89.81% | 2,777.67 | 92.61% | 14.34 |
| `green_16u_44b` | 0.019 | 0.584 [0.518, 1.758] | 91.85% | 2,471.11 | 82.39% | 15.03 |
| `green_24u_36b` | 0.018 | 0.320 [0.278, 0.422] | 91.80% | 2,278.63 | 75.97% | 14.70 |
| `adaptive_roofline` (`CanaryPool` + `CbfAdmissionGate`) | 0.023 | **0.326** [0.294, 0.353] | 90.25% | 2,407.73 | **80.27%** | 14.08 |

`adaptive_roofline` drops `p99` from `32.97 ms` in `v0.3.0` (`89.026 ms` unpartitioned) to `0.326 ms` with `99.99%` completion, median `96.0` switches/window, and `80.27%` background retention. Paired against static `green_24u_36b`, `adaptive_roofline` retains `+4.83%` (`95%` CI `[+1.33%, +8.33%]`) more background throughput with `p99_delta = -0.007 ms` (`95%` CI `[-0.120, +0.106] ms`). By sub-regime, `adaptive_roofline` reaches `95.65%` SLA (`p99 = 0.201 ms`) on `compute_bound_fma`, while `memory_bound_triad` stays at `0.26%` SLA (`p50 = 0.267 ms`, `p99 = 0.687 ms`; `0.52%` SLA on `green_24u_36b`).

### CUDA Graph-on-Green-Context (`GreenGraphPool`, `outputs/cuda_graph_spike.json`)

Cross-stream replay of a captured `CUgraphExec` (`kernel_probe_smids`, `256` blocks, `3,000,000` spin cycles, `50` timed launches per pair) returned `CW_OK` (`driver_error = null`) across `green_8sm`, `green_16sm`, and `full_60sm`, **but every `CUgraphExec` statically kept its capture-time SM mask**: launching a `green_8sm` graph onto `full_60sm` ran on `8` SMs, and launching a `full_60sm` graph onto `green_8sm` ran on `60` SMs (`shadow_cloner_needed = true`).

Because cross-stream replay leaks capture-time SM masks, `GreenGraphPool` captures one clone per pool profile and reached `100%` mask compliance (`shadow_cloner_verified = true`) across `unpartitioned` (`60/60`, mean `6.86 us`, `p99 = 17.86 us`), `green_8u_52b` (`8/8`, mean `11.99 us`, `p99 = 26.18 us`), and `green_16u_44b` (`16/16`, mean `6.96 us`, `p99 = 25.12 us`).

### DRAM throttling and L2 policy window (`outputs/exp_dram_l2.json`, [AUDIT.md](AUDIT.md) Section 5)

To test whether background DRAM throttling or L2 pinning can fix the `memory_bound_triad` cliff on `green_16u_44b` (`4` ABBA rounds, `1.6 s` window, `640` urgent arrivals/round, `384 MiB` Triad background vs `16 MiB` `u_mem_in` urgent reduce; solo urgent `p50 = 0.0563 ms`, `p95 = 0.0604 ms`, SLA `0.1407 ms`):

- **Experiment A (cooperative `__nanosleep` + `__ldcg` urgent flag, `check_stride = 16`) — negative result:** Adding `500 ns`, `1,000 ns`, or `2,000 ns` sleeps did not recover SLA (`0.00%` SLA, `eta_cw = 0.000` on every arm). Paired against `arm_a_standard_triad` (`p50 = 0.5187 ms`, `p99 = 1.9827 ms`, `293.94 GB/s`), `arm_b_throttle_2000ns` (`p50 = 0.5337 ms`, `p99 = 1.9275 ms`, `290.50 GB/s`) measured `p50_delta = +0.0134 ms` (`95%` CI `[-0.0054, +0.0323] ms`), `p99_delta = -0.0859 ms` (`95%` CI `[-0.3720, +0.2001] ms`), and `bg_retention_delta = +0.86%` (`95%` CI `[-8.10%, +9.81%]`). With `8,388,608` `float4` elements across `480 x 256` threads, each thread runs only `69` loop iterations (`4–5` polls), so `2 us` sleeps add at most `~10 us` per thread while sibling warps keep GDDR7 queues full.
- **Experiment B (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`) — mixed result:** Hardware reported `30.00 MiB` max persisting L2 (`31,457,280` bytes) and `128.00 MiB` max window (`134,217,728` bytes). Reserving `16.00 MiB` `PERSISTING` for `u_mem_in` (`hitRatio = 1.0`) vs `128.00 MiB` `STREAMING` for Triad lowered urgent `p50` by `16.4%` (`0.5185 ms -> 0.4335 ms`; paired `-0.0839 ms`, `95%` CI `[-0.0893, -0.0785] ms`) with zero background loss (`291.70 -> 294.63 GB/s`, `bg_retention_delta = +0.97%`, `95%` CI `[-1.00%, +2.94%]`). Even so, `p50` stayed `3.1x` above the `0.1407 ms` solo SLA (`0.00%` SLA, `eta_cw = 0.000`, `p99` `1.9490 -> 1.9699 ms`, paired `-0.0055 ms`) because concurrent `384 MiB` Triad writes still saturate shared L2 writeback and GDDR7 controller queues.

## `[SIMULATED]` 4-tier hierarchy ablation (`coreweir-cluster`)

This table comes from `cargo run -p coreweir-cluster -- hierarchy --steps 40 --seeds 10` using `SimulatedGpuBackend` (a load-conserving static + cubic power model over 10 stochastic fleet seeds). It tests control-loop behavior and invariants; it is not physical multi-node hardware.

| Arm | $\eta_{\mathrm{CW}}$ [95% CI] | `SLA%` [95% CI] | `EffLoss%` [95% CI] | `BGShort` | `TwinRej` | `Unsafe` | `Failovers` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline (OSPF+FF)` | 0.31 [0.30, 0.33] | 18.4 [17.6, 19.3] | 12.74 [7.30, 18.18] | 2,813.46 | 0 | 296 | 0 |
| `StaticSplit (24u)` | 1.40 [1.40, 1.41] | 82.8 [82.7, 82.8] | 12.74 [7.30, 18.18] | 8,172.07 | 0 | 296 | 0 |
| `HealthOnly (L2+LP)` | 0.31 [0.30, 0.33] | 18.4 [17.6, 19.3] | 0.02 [0.02, 0.02] | 2,813.46 | 0 | 0 | 0 |
| `CoreWeir (4-Tier)` | 1.29 [1.28, 1.31] | 77.7 [77.0, 78.5] | 0.53 [0.15, 0.91] | 4,274.99 | 0 | 0 | 397 |

Blind `StaticSplit (24u)` edges out `CoreWeir (4-Tier)` by `7.9%` on urgent-only $\eta_{\mathrm{CW}}$, but does it by starving background jobs (`8,172.07` vs `4,274.99` shortfall), suffering `12.74%` cluster time loss, and running `296` unsafe plans. `CoreWeir (4-Tier)` runs `0` unsafe plans, cuts effective time loss to `0.53%`, and handles `397` thermal failovers plus `60` offline fallback steps on its own.

## Quick start

```powershell
# Zero-nvcc workspace tests (46 tests across coreweir + coreweir-cluster; Linux, Windows, macOS)
$env:RUSTFLAGS = "-D warnings"
cargo test --all-targets

# Zero-nvcc coreweir CLI & Silicon X-Ray
cargo run -- doctor
cargo run -- inspect --simulate 4
cargo run -- xray --svg card.svg --json gpu.json
cargo run -- monitor --simulate 4

# [SIMULATED] Companion cluster crate CLI & 4-tier example
cargo run -p coreweir-cluster -- plan --burst
cargo run -p coreweir-cluster -- hierarchy --steps 40 --seeds 10
cargo run -p coreweir-cluster --example hierarchical_control
cargo run -p coreweir-cluster -- monitor --simulate 4
```

With a CUDA toolkit (`nvcc`) and live NVIDIA GPU:

```powershell
# Full CUDA + NVML build, live RTX 5080 tests, and experiment binaries
$env:RUSTFLAGS = "-D warnings"
cargo test --features full --all-targets
cargo run --release --features full --bin coreweir -- bench --rounds 4 --window-s 1.6
cargo run --release --features full --bin graph_spike
cargo run --release --features full --bin exp_dram_l2

# Single-process PyTorch ExternalStream demo (uses coreweir_cuda.dll / libcoreweir_cuda.so)
python python/dual_workload_demo.py --steps 10000
```

## Known hardware and modeling limits

`cuGreenCtxCreate` isolates SMs (`min = 8`, `8`-SM alignment on RTX 5080's `60` SMs) and balanced workqueues on CUDA `13.1+` (`#if CUDA_VERSION >= 13010`; CUDA `12.4–13.0` falls back to iterative SM-only splits). It does not isolate the shared `48 MiB` L2 cache, GDDR7 memory channels, or PCIe bus, and `CUgraphExec` binds statically to its capture-time SM mask so graph workloads require per-profile clones (`GreenGraphPool`).

`NvmlMonitor::set_power_limit_w` reads the original management power limit before the first write and restores it on `Drop`. If the driver blocks either call, CoreWeir returns `Ok(false)` and leaves hardware limits alone.

In `coreweir-cluster`, `live_snapshot_to_gpu_record` maps live thermal and throttle counters through an EWMA heuristic proxy; production clusters should retrain `soh::RiskModel` on real DCGM or NVML failure histories. Speed-of-light fiber latency (`~5 ms / 1,000 km`) keeps synchronous training inside a single data center or metro ring (`< 100 km`), so geographic shifting applies only to asynchronous training, inference, and batch jobs.

## Further reading and license

See [AUDIT.md](AUDIT.md) for the full numerical, CUDA, statistical defect log, and Section 5 `v0.4+` RTX 5080 experiment tables, [CHANGELOG.md](CHANGELOG.md) for release history, and [include/coreweir.h](include/coreweir.h) for the C ABI. Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).

References: Meta AI *Llama 3* (`arXiv:2407.21783`); Gangidi et al. *RDMA over Ethernet* (SIGCOMM '24); Jiang et al. *MegaScale* (NSDI '24); Li et al. *Making AI Less "Thirsty"* (`arXiv:2304.03271`); Rajasekaran et al. *CASSINI* (NSDI '24); Cao et al. *Crux* (SIGCOMM '24); NVIDIA *CUDA Green Contexts* and *NVML* guides.

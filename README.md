# CoreWeir

CoreWeir is a Rust runtime, CLI, C ABI, and Python `ctypes` binding for hardware GPU SM slicing, live OS/NVML telemetry, and adaptive roofline control. The objective is SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$).

$$\eta_{\mathrm{CW}} = \frac{\text{SLA-compliant urgent completions (fixed offered arrival rate)}}{\text{Total board energy consumed (Joules)}}$$

Chip utilization can reach 100% with high tail latency or wasted reruns. CoreWeir runs urgent inference or latency-critical kernels and background training or batch work on disjoint streaming multiprocessors (`CUgreenCtx`), in one process. The `L0` silicon runtime is `coreweir`. [coreweir-cluster](crates/coreweir-cluster/Cargo.toml) is `L1`–`L3`: live OS NIC/loopback fabric routing (`microlp`), measured NVML/OS State-of-Health (`SoH`) placement, deterministic `SafetyTwin` verification, and 4-tier hierarchical GPU control.

## Glossary

- **$\eta_{\mathrm{CW}}$ (`eta_CW`):** SLA-compliant urgent completions per Joule of total board energy.
- **Green Contexts (`CUgreenCtx`):** Hardware CUDA partitions that reserve disjoint sets of streaming multiprocessors (SMs) for urgent vs. background streams without separate processes.
- **`SoH` (State-of-Health):** A `0–100` GPU health score derived from live NVML thermal margin, throttle/violation counters, PCIe replay / ECC counters (optional on GeForce), SM clock ratio, and OS host load, paired with a logistic risk prior (`RiskModel::calibrated_prior`) or labeled historical fit (`RiskModel::fit_from_records`).
- **Safety-Twin:** A deterministic pre-execution check in `coreweir-cluster` (`verify_plan`) that rejects any cluster placement or routing plan violating thermal, link-capacity, or SLA invariants before execution.
- **Zero-`nvcc` default:** Default builds (`cli,driver,nvml`) dynamically load `nvcuda.dll` / `libcuda.so.1` and `nvml.dll` / `libnvidia-ml.so.1` plus embedded `.fatbin`/`.ptx` kernels (`cuda/prebuilt/`) so all hardware tools and benchmarks execute without a CUDA toolkit (`nvcc`) on `PATH`.

## Prerequisites and quick start

**Prerequisites:**
- **Required:** Rust toolchain (`1.80+`, tested on `1.94.1`). No `nvcc` and no Python are needed for default builds or zero-`nvcc` NVIDIA GPU execution.
- **Optional (NVIDIA GPU runtime):** NVIDIA driver `>= 12.4` (`13.1+` recommended for balanced workqueues and structured N-way splits).
- **Optional (`--features cuda` / `--features full`):** CUDA Toolkit (`nvcc` `12.4+`, `13.1+` recommended) plus MSVC on Windows or GCC/Clang on Linux.
- **Optional (PyTorch demo):** Python `3.10+` with CUDA-enabled PyTorch (`torch`) and the shared library built via `cargo build --release --features cuda`.

### Setups

| Setup | Hardware and toolchain | Commands |
| :--- | :--- | :--- |
| **1. Pure-Rust math and OS fabric planning** | Rust only (Linux, Windows, macOS) | `cargo test --no-default-features --lib` and `cargo run -p coreweir-cluster -- plan --burst` |
| **2. NVIDIA GPU (zero-`nvcc` runtime, X-Ray, bench, and dashboard)** | Rust + NVIDIA driver `>= 12.4` | `cargo run -- doctor`, `cargo run -- xray --svg card.svg --json gpu.json`, `cargo run -p coreweir-cluster -- monitor` |
| **3. Full CUDA toolkit (`nvcc` native tests and PyTorch)** | Rust + CUDA Toolkit (`nvcc`) + optional PyTorch | `cargo test --features full --all-targets` and `python python/dual_workload_demo.py --steps 10000 --untrained-weights` |

### Quick start

```powershell
# Workspace pure-Rust & zero-nvcc test suites (Linux, Windows, macOS)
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

# Live OS/hardware cluster routing, SoH, Safety-Twin, and 4-tier hierarchy crate
cargo run -p coreweir-cluster -- plan --burst
cargo run -p coreweir-cluster -- hierarchy --workers 2 --rounds 2 --window-s 0.8
cargo run -p coreweir-cluster --example hierarchical_control
cargo run -p coreweir-cluster -- monitor

# Low-RSS CPU-rendered native desktop GPU & SM optimizer (zero idle GPU VRAM)
cargo run -p coreweir-desktop -- --headless-check --ticks 5 --json
cargo run -p coreweir-desktop -- --bench-continuity --duration-ms 1200 --json
cargo run -p coreweir-desktop -- --control-port 7879
```

With a CUDA toolkit (`nvcc`) and live NVIDIA GPU:

```powershell
# Full CUDA + NVML build, live RTX 5080 tests, and experiment binaries
$env:RUSTFLAGS = "-D warnings"
cargo test --features full --all-targets
cargo run --release --features full --bin coreweir -- bench --rounds 4 --window-s 1.6
cargo run --release --features full --bin graph_spike
cargo run --release --features full --bin exp_dram_l2

# Build shared library and run single-process PyTorch ExternalStream demo
cargo build --release --features cuda
python python/dual_workload_demo.py --steps 10000 --untrained-weights
```

### Cargo feature flags (`coreweir` and `coreweir-cluster`)

| Feature | Default | Requires `nvcc` | Purpose |
| :--- | :---: | :---: | :--- |
| `default` | Yes | No | Enables `cli`, `driver`, and `nvml` for zero-`nvcc` execution across Linux, Windows, and macOS |
| `cli` | Yes | No | Builds the `coreweir` / `coreweir-cluster` CLI binaries |
| `driver` | Yes | No | Dynamic `nvcuda.dll` / `libcuda.so.1` loader driving embedded `.fatbin` / `.ptx` kernels (`cuda/prebuilt/`) |
| `nvml` | Yes | No | Dynamic NVML (`nvml.dll` / `libnvidia-ml.so.1`) and Linux AMDGPU sysfs telemetry |
| `cuda` | No | Yes | Compiles [coreweir_cuda.cu](cuda/coreweir_cuda.cu) (`sm_80..sm_120`, override via `COREWEIR_CUDA_ARCH`) into static + shared `coreweir_cuda` |
| `live-gpu-tests` | No | No | Enforces live GPU/NVML presence (panics on GPU-less hosts) |
| `full` | No | Yes | Enables `cli`, `cuda`, `nvml`, and `live-gpu-tests` for full hardware verification |

With `--no-default-features`, only the pure-Rust solvers compile: `RooflineEtaController`, `RegimeClassifier`, `CbfAdmissionGate`, `compute_energy_window`, `os_telemetry` host/NIC/loopback probes, LP routing, `place_min_waste`, Newton-IRLS `LogisticRegression`, and `SafetyTwin`. `discover_telemetry()` and `run_live_hierarchy_benchmark()` return `Err(CoreWeirError::...)` when the required hardware or OS telemetry is missing. There is no simulated-data fallback.

## Workspace layout and control layers

CoreWeir separates pure mathematical solvers from live hardware/OS data acquisition across four control timescales:

```mermaid
flowchart LR
    L3["L3 Site Policy (impact.rs, hierarchy/, federation.rs — NVML-grounded site budget)"] --> L2["L2 Cluster Coordinator (routing/, soh/, placement.rs, twin.rs — OS NIC/loopback + NVML SoH + Safety-Twin)"]
    L2 --> L1["L1 Node Supervisor (hierarchy/, monitor_service.rs — live NVML/OS + load shedding)"]
    L1 --> L0["L0 Silicon & Roofline (coreweir: cuda_driver/, silicon/, controller/, roofline/, xray/)"]
    L0 --> UI["Native Desktop App (coreweir-desktop: CPU-rendered UI, multi-profile auto-tuner, loopback control bridge)"]
```

At L0 (`coreweir`), `CanaryPool` creates a 3-way hardware Green Context split. `RooflineEtaController` tracks clock-normalized latency and SM elasticity per regime epoch on the partitioned profiles. Before each urgent launch, `CbfAdmissionGate` checks queue slack $h(q_t) = \mathrm{SLA} - (q_t + 1)\hat{\tau}(U) \ge 0$ in $O(1)$ host time. When contention rises, it moves urgent work to a larger SM partition. `GreenGraphPool` keeps one `CUgraphExec` clone per profile. Replay uses that profile's SM mask.

[include/coreweir.h](include/coreweir.h) is the single public ABI header for C, C++, and Python (`cuda/coreweir_cuda.h` forwards to it). [python/coreweir.py](python/coreweir.py) wraps it with zero-dependency `ctypes`. [src/silicon/mod.rs](src/silicon/mod.rs) wraps raw handles in a borrowed `StreamRef<'a>`, a `!Sync` marker, and a sealed `CudaPod` trait. Safe Rust cannot use a closed stream or race a shared cuBLAS handle. Cross-process MPS and Green Context experiments live in [src/bin/cross_proc_bench.rs](src/bin/cross_proc_bench.rs).

## Zero-`nvcc` Silicon X-Ray and live SM die map

Run a ~20-second non-destructive hardware check on any NVIDIA GPU with driver `>= 12.4` and no CUDA toolkit on `PATH`:

```powershell
cargo run -- xray --svg card.svg --json gpu.json
```

`coreweir xray` queries driver capabilities (`cw_query_capabilities`), checks 2-way and 3-way `%smid` disjointness across concurrent kernels, measures FMA and cuBLAS FP16 GEMM speedups, and reports the shared-DRAM Triad cliff. It writes a standalone dark-palette SVG card and an anonymized JSON report. The JSON omits hostnames, usernames, UUIDs, serial numbers, and PCI bus IDs.

Start the local monitoring server (`127.0.0.1:7878`, pure `std::net::TcpListener` with zero external web dependencies):

```powershell
cargo run -- monitor
```

`cargo run -p coreweir-cluster -- monitor` serves the same page and also enables Tab 3 (`POST /api/plan`, `POST /api/hierarchy`). The dashboard (`assets/dashboard.html`) receives live GPU telemetry on `GET /api/stream`, reads saved benchmark JSON on `GET /api/bench`, and streams live `%smid` residency frames on `GET /api/smid`. **Enable SM Slicing** sends `POST /api/slice`.

### Test the SM split in the dashboard

The dashboard does not run the PyTorch GPT-2 demo. It shows two things: whether the urgent and background probes land on different SMs, and the saved `coreweir bench` table. The GPT-2 `p99` numbers later in this file come from `python python/dual_workload_demo.py --steps 10000 --untrained-weights`.

Needs an NVIDIA driver `>= 12.4`. No `nvcc` on `PATH`.

**1. Watch the die map.** Leave this terminal running:

```powershell
cargo run -- monitor
```

Open `http://127.0.0.1:7878`. Stay on **GPU Live**, card **Live SM isolation (`%smid`)**.

- Slicing off: the status pill reads `COLLIDING`, the subtitle reads `unpartitioned shared streams`, and overlapping tiles are red. Hover a red tile: both probes executed on that SM.
- Click **24**, then **Apply Split** (or **Enable SM Slicing**). The toast should say `SM slicing enabled (24 urgent / … bg SMs · DISJOINT)`. The pill reads `DISJOINT`, the subtitle reads `Green Context active`, urgent tiles are green, and background tiles are blue. Hover a tile to read `Urgent slice` or `Background remainder`.
- **8** and **16** are the other presets. The slider step is the device alignment (8 SMs on the RTX 5080).

**2. Read the latency table.** The monitor does not start the benchmark. In a second terminal:

```powershell
cargo run --release -- bench --rounds 4 --window-s 1.6
```

That writes `outputs/rtx5080_silicon_bench.json` (the path `coreweir monitor` loads by default). On **Benchmarks**, click **Reload**.

Compare `Unpartitioned (60/60)` with `24 / 36 SMs` on **Compute FMA** and **FP16 Tensor GEMM**. Lower `p99` and higher `SLA%` on the split row is the improvement. **Memory Triad (Control)** stays at `0.0%` SLA: slicing does not split the memory bus. On the recorded RTX 5080 run in the table below, Compute FMA `p99` went from `24.875 ms` to `0.169 ms`, and FP16 GEMM SLA went from `0.1%` to `96.0%`. A new run will not match those numbers exactly.

## Native desktop GPU optimizer (`coreweir-desktop`)

[crates/coreweir-desktop](crates/coreweir-desktop/Cargo.toml) is a `#![forbid(unsafe_code)]`, CPU-rendered (`tiny-skia` + `softbuffer` + `winit`) desktop optimizer that keeps `0 B` of idle GPU VRAM and `< 64 MiB` steady-state RSS. It polls live NVML and basic OS telemetry in fixed-capacity ring buffers, classifies GPU contention with a 5-signal detector (`misuse.rs`), runs laptop-safe `PowerTailorAdvisor` power-cap guidance anchored to the active enforced limit, and sweeps all Green Context SM partitions in a duration-matched bookend check (`--bench-continuity`) to select the highest-$\eta_{\mathrm{CW}}$ slice.

Pass `--control-port <PORT>` (for example `cargo run -p coreweir-desktop -- --control-port 7879`) to start an opt-in loopback-only (`127.0.0.1`) HTTP/JSON bridge (`GET /api/policy`, `POST /api/observe`, `POST /api/admit`) that lets external cooperative workloads report window latency and energy metrics into the live optimizer.

## In-process PyTorch `ExternalStream` (`python/coreweir.py`)

[python/coreweir.py](python/coreweir.py) binds [include/coreweir.h](include/coreweir.h) with Python `ctypes` and exports `GreenContextSplit.to_pytorch_streams(torch)`. The urgent inference stream and the background training stream run on disjoint SMs in one Python process, on Windows and Linux. Each tenant uses a fixed `torch.cuda.ExternalStream`. PyTorch's stream-keyed `CUDACachingAllocator` then keeps that tenant's blocks on that stream.

[python/dual_workload_demo.py](python/dual_workload_demo.py) supports `--scheduler {blocking,defer,gap-predict}` (rolling-quantile idle-gap predictor with separate host and CUDA-event clocks), `--arrival-trace {closed-loop,periodic,bursty}`, and `--desktop-control-url http://127.0.0.1:7879` to report arm metrics to `coreweir-desktop`. Running `python python/dual_workload_demo.py --steps 10000 --untrained-weights` on an RTX 5080 Laptop GPU (co-running a 12-layer/12-head/768-dim FP16 GPT-2 KV-cached decode loop alongside a compute-bound FP16 `4096x4096` MLP trainer with `24u/36b` SM slicing):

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

On `compute_bound_fma`, `green_8u_52b` cuts `p99` from `24.875 ms` to `0.143 ms`, raises SLA compliance from `15.6%` to `96.9%`, and keeps `89.3%` of background throughput (`14.95 TFLOP/s`). On `fp16_gemm`, `unpartitioned` completes only `58.8%` of offered work (`p99 = 661.613 ms`, `SLA = 0.1%`), whereas `green_24u_36b` completes `99.8%` at `p99 = 1.113 ms`, `96.0%` SLA, and `83.8%` background retention (`18.91 TFLOP/s`). `memory_bound_triad` is the negative control: streaming `384 MiB` saturates shared GDDR7 channels and leaves every split at `0.0%` SLA.

### Dynamic `phase_shift_mixed`: 3-way `CanaryPool` + `CbfAdmissionGate` (`outputs/rtx5080_phase3_gate.json`)

In `v0.3.0`, `adaptive_roofline` hit `32.969 ms` `p99` (`72.1%` SLA, `88.1%` BG retention) on `phase_shift_mixed` because starting `unpartitioned` and running `probe_unpart` let arrivals queue behind `60`-SM waves. In `v0.4.0`, `CanaryPool` plus per-launch `CbfAdmissionGate` cuts that queue across 4 ABBA rounds (`1.6 s` window, `13,568` offered arrivals: `12,800` `compute_bound_fma` + `768` `memory_bound_triad`; solo FMA SLA `0.115 ms`, solo Triad SLA `0.137 ms`):

| Condition | Urgent `p50` (ms) | Urgent `p99` [95% CI] (ms) | `SLA%` | `BG Rate` (`ops/s`) | `BG%` | $\eta_{\mathrm{CW}}$ (SLA hits/J) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unpartitioned` (`60u/60b`) | 0.200 | 89.026 [25.916, 89.584] | 16.55% | 2,999.42 | 100.00% | 2.64 |
| `green_8u_52b` | 0.025 | 0.856 [0.822, 1.026] | 89.81% | 2,777.67 | 92.61% | 14.34 |
| `green_16u_44b` | 0.019 | 0.584 [0.518, 1.758] | 91.85% | 2,471.11 | 82.39% | 15.03 |
| `green_24u_36b` | 0.018 | 0.320 [0.278, 0.422] | 91.80% | 2,278.63 | 75.97% | 14.70 |
| `adaptive_roofline` (`CanaryPool` + `CbfAdmissionGate`) | 0.023 | **0.326** [0.294, 0.353] | 90.25% | 2,407.73 | **80.27%** | 14.08 |

`adaptive_roofline` drops `p99` from `32.97 ms` in `v0.3.0` (`89.026 ms` unpartitioned) to `0.326 ms` with `99.99%` completion, median `96.0` switches/window, and `80.27%` background retention. Paired against static `green_24u_36b`, `adaptive_roofline` retains `+4.83%` (`95%` CI `[+1.33%, +8.33%]`) more background throughput with `p99_delta = -0.007 ms` (`95%` CI `[-0.120, +0.106] ms`). By sub-regime, `adaptive_roofline` reaches `95.65%` SLA (`p99 = 0.201 ms`) on `compute_bound_fma`, while `memory_bound_triad` stays at `0.26%` SLA (`p50 = 0.267 ms`, `p99 = 0.687 ms`; `0.52%` SLA on `green_24u_36b`).

### CUDA Graph-on-Green-Context (`GreenGraphPool`, `outputs/cuda_graph_spike.json`)

Cross-stream replay of a captured `CUgraphExec` (`kernel_probe_smids`, `256` blocks, `3,000,000` spin cycles, `50` timed launches per pair) returned `CW_OK` (`driver_error = null`) across `green_8sm`, `green_16sm`, and `full_60sm`, but every `CUgraphExec` statically kept its capture-time SM mask: launching a `green_8sm` graph onto `full_60sm` ran on `8` SMs, and launching a `full_60sm` graph onto `green_8sm` ran on `60` SMs (`shadow_cloner_needed = true`).

Because cross-stream replay leaks capture-time SM masks, `GreenGraphPool` captures one clone per pool profile and reached `100%` mask compliance (`shadow_cloner_verified = true`) across `unpartitioned` (`60/60`, mean `6.86 us`, `p99 = 17.86 us`), `green_8u_52b` (`8/8`, mean `11.99 us`, `p99 = 26.18 us`), and `green_16u_44b` (`16/16`, mean `6.96 us`, `p99 = 25.12 us`).

### DRAM throttling and L2 policy window (`outputs/exp_dram_l2.json`, [AUDIT.md](AUDIT.md) Section 5)

To test whether background DRAM throttling or L2 pinning can fix the `memory_bound_triad` cliff on `green_16u_44b` (`4` ABBA rounds, `1.6 s` window, `640` urgent arrivals/round, `384 MiB` Triad background vs `16 MiB` `u_mem_in` urgent reduce; solo urgent `p50 = 0.0563 ms`, `p95 = 0.0604 ms`, SLA `0.1407 ms`):

- **Experiment A (cooperative `__nanosleep` + `__ldcg` urgent flag, `check_stride = 16`) — negative result:** Adding `500 ns`, `1,000 ns`, or `2,000 ns` sleeps did not recover SLA (`0.00%` SLA, `eta_cw = 0.000` on every arm). Paired against `arm_a_standard_triad` (`p50 = 0.5187 ms`, `p99 = 1.9827 ms`, `293.94 GB/s`), `arm_b_throttle_2000ns` (`p50 = 0.5337 ms`, `p99 = 1.9275 ms`, `290.50 GB/s`) measured `p50_delta = +0.0134 ms` (`95%` CI `[-0.0054, +0.0323] ms`), `p99_delta = -0.0859 ms` (`95%` CI `[-0.3720, +0.2001] ms`), and `bg_retention_delta = +0.86%` (`95%` CI `[-8.10%, +9.81%]`). With `8,388,608` `float4` elements across `480 x 256` threads, each thread runs only `69` loop iterations (`4–5` polls), so `2 us` sleeps add at most `~10 us` per thread while sibling warps keep GDDR7 request queues full.
- **Experiment B (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`) — mixed result:** Hardware reported `30.00 MiB` max persisting L2 (`31,457,280` bytes) and `128.00 MiB` max window (`134,217,728` bytes). Reserving `16.00 MiB` `PERSISTING` for `u_mem_in` (`hitRatio = 1.0`) vs `128.00 MiB` `STREAMING` for Triad lowered urgent `p50` by `16.4%` (`0.5185 ms -> 0.4335 ms`; paired `-0.0839 ms`, `95%` CI `[-0.0893, -0.0785] ms`) with zero background loss (`291.70 -> 294.63 GB/s`, `bg_retention_delta = +0.97%`, `95%` CI `[-1.00%, +2.94%]`). Even so, `p50` stayed `3.1x` above the `0.1407 ms` solo SLA (`0.00%` SLA, `eta_cw = 0.000`, `p99` `1.9490 -> 1.9699 ms`, paired `-0.0055 ms`) because concurrent `384 MiB` Triad writes still saturate shared L2 writeback and GDDR7 memory controller queues.

### Live 4-tier hierarchy ablation (`coreweir-cluster` on RTX 5080 + OS/loopback fabric)

Running `cargo run -p coreweir-cluster -- hierarchy --workers 2 --rounds 2 --window-s 0.8` executes real paired CUDA kernel windows across `single_gpu_2way_green_context` (verified disjoint via `probe_nway_sm_ids`) metered with NVML `GenericPowerSampler` and live Windows OS/NIC/loopback probes (`CPU 12.6%`, `RAM 62.5%`, loopback `p50 = 0.148 ms`, `2.45 Gbps`):

| Arm | $\eta_{\mathrm{CW}}$ [95% CI] | `SLA%` [95% CI] | `EffLoss%` [95% CI] | `BGShort` | `Unsafe` | `Switches` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline (OSPF+FF)` | 1.42 [0.00, 4.13] | 3.7 [3.6, 3.8] | 13.00 [0.00, 100.00] | 0.00 | 2 | 0 |
| `StaticSplit` | 26.15 [18.07, 34.24] | 97.2 [62.5, 100.0] | 13.00 [0.00, 100.00] | 0.00 | 2 | 0 |
| `HealthOnly (L2+LP)` | 1.51 [0.00, 6.29] | 3.1 [0.0, 13.3] | 0.00 [0.00, 0.00] | 200.00 | 0 | 0 |
| `CoreWeir (4-Tier)` | 25.85 [0.00, 81.04] | 76.9 [0.0, 100.0] | 0.00 [0.00, 0.00] | 0.00 | 0 | 1 |

`CoreWeir (4-Tier)` raises $\eta_{\mathrm{CW}}$ by `+1709.8%` (`95%` CI `[+1278.0%, +2141.7%]`) and SLA compliance by `+73.1 pp` over `Baseline`, cuts `EffLoss` from `13.00%` to `0.00%`, and executes `0` unsafe plans (`StaticSplit` and `Baseline` execute `2` unverified OSPF plans over the 80% PFC limit during degraded burst links). Because `CoreWeir` starts unpartitioned (`profile 0`) and confirms breaches via `confirm_steps = 2` before switching, very short `2`-round runs include initial warmup/confirmation overhead before reaching `StaticSplit`'s steady-state SLA.

## Known hardware and modeling limits

- `cuGreenCtxCreate` isolates SMs (`min = 8`, `8`-SM alignment on RTX 5080's `60` SMs) and balanced workqueues on CUDA `13.1+` (`#if CUDA_VERSION >= 13010`; CUDA `12.4–13.0` falls back to iterative SM-only splits). It does not isolate the shared `48 MiB` L2 cache, GDDR7 memory channels, or PCIe bus, and `CUgraphExec` binds statically to its capture-time SM mask so graph workloads require per-profile clones (`GreenGraphPool`).
- `NvmlMonitor::set_power_limit_w` reads the original management power limit before the first write and restores it on `Drop`. On laptop VBIOSes where `nvmlDeviceGetPowerManagementLimit` is `[N/A]` (e.g., RTX 5080 Laptop GPU: enforced `55 W`, default `80 W`, bounds `[5, 130] W`), CoreWeir uses `enforced_power_limit_w` for read telemetry and disables dynamic writes when `set_power_limit_w` returns `Ok(false)`.
- `RiskModel::calibrated_prior()` supplies explicit logistic prior weights (`auroc_holdout = None`, `ece_holdout = None`) until trained on real labeled failure logs via `RiskModel::fit_from_records` / `RiskModel::fit_from_jsonl`.
- `SiteImpact` marks site-wide extrapolations (`reference_gpus = 1024`) with `is_reference_projection = true` and records `measured_kw_per_gpu` from NVML when present. Speed-of-light fiber latency (`~5 ms / 1,000 km`) keeps synchronous training inside a single data center or metro ring (`< 100 km`), so geographic shifting applies only to asynchronous training, inference, and batch jobs.

## Contributing and verification

Before opening a pull request, run the CI-parity checks locally (with `-D warnings`):

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo fmt --check
cargo check --no-default-features --all-targets
cargo test --no-default-features --lib
cargo test --all-targets
cargo test --features nvml --all-targets -- --skip nvml_live_device_metadata_pci_match_and_bounds_check --skip nvml_telemetry_provider_and_discovery_live
cargo clippy --all-targets -- -D warnings
cargo clippy --features nvml --all-targets -- -D warnings
cargo doc --no-deps --workspace
```

On a host with `nvcc` and a live NVIDIA GPU, also verify:

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo test --features full --all-targets
cargo run -p coreweir-cluster -- plan --burst
cargo run -p coreweir-cluster -- hierarchy --workers 2 --rounds 2 --window-s 0.8
cargo run -p coreweir-cluster --example hierarchical_control
python -m py_compile python/coreweir.py python/dual_workload_demo.py
python python/dual_workload_demo.py --help
```

## Further reading and license

See [AUDIT.md](AUDIT.md) for the full numerical, CUDA, statistical, and real-hardware execution defect log plus Section 5 `v0.4+` RTX 5080 experiment tables, [CHANGELOG.md](CHANGELOG.md) for release history, and [include/coreweir.h](include/coreweir.h) for the C ABI. Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).

References: Meta AI *Llama 3* (`arXiv:2407.21783`); Gangidi et al. *RDMA over Ethernet* (SIGCOMM '24); Jiang et al. *MegaScale* (NSDI '24); Li et al. *Making AI Less "Thirsty"* (`arXiv:2304.03271`); Rajasekaran et al. *CASSINI* (NSDI '24); Cao et al. *Crux* (SIGCOMM '24); NVIDIA *CUDA Green Contexts* and *NVML* guides.

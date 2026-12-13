# CoreWeir

CoreWeir is a Rust runtime, CLI, C ABI, native desktop optimizer, and Python `ctypes` binding for hardware GPU SM slicing, live OS/NVML telemetry, and adaptive roofline control. The objective is SLA-compliant urgent completions per Joule ($\eta_{\mathrm{CW}}$):

$$\eta_{\mathrm{CW}} = \frac{\text{SLA-compliant urgent completions (fixed offered arrival rate)}}{\text{Total board energy consumed (Joules)}}$$

CoreWeir runs urgent inference or latency-critical kernels alongside background training on disjoint streaming multiprocessors (`CUgreenCtx`) in one process. The workspace has three crates:

- **`coreweir` (`L0`):** Hardware SM slicing (`driver` zero-`nvcc` or `cuda` native), live NVML/AMDGPU/OS telemetry, `RooflineEtaController`, `CbfAdmissionGate`, Silicon X-Ray (`coreweir xray`), ABBA benchmarks (`coreweir bench`), and local HTTP/SSE dashboard (`coreweir monitor`).
- **[coreweir-cluster](crates/coreweir-cluster/Cargo.toml) (`L1`–`L3`):** Live OS NIC/loopback fabric routing (`microlp`), measured NVML/OS State-of-Health (`SoH`) placement, deterministic `SafetyTwin` verification, multi-node federation, and 4-tier hierarchical GPU control.
- **[coreweir-desktop](crates/coreweir-desktop/Cargo.toml):** `#![forbid(unsafe_code)]`, CPU-rendered (`tiny-skia` + `softbuffer` + `winit`) desktop GPU & SM optimizer with `0 B` idle GPU VRAM, `< 64 MiB` steady RSS, duration-matched bookend SM auto-tuning, laptop-safe `PowerTailorAdvisor`, and an opt-in loopback control bridge (`--control-port`).

## Architecture (strictly lower-triangular)

```mermaid
flowchart LR
    T["types.rs (leaf schemas & profile builders)"] --> DRV["cuda_driver/ & nvml/"]
    DRV --> SIL["silicon/ (RAII, !Sync, SplitSafety)"]
    SIL --> CTL["controller/ (GreenContextPool, CanaryPool, GreenGraphPool)"]
    CTL --> BKD["backend.rs & telemetry.rs"]
    BKD --> RFL["roofline/ (RegimeClassifier, RooflineEtaController, CbfAdmissionGate)"]
    RFL --> TOOLS["xray/, bench/, monitor.rs"]
    TOOLS --> CLU["coreweir-cluster (L1-L3 routing, SoH, SafetyTwin, hierarchy)"]
    TOOLS --> DSK["coreweir-desktop (CPU UI, auto-tuner, loopback bridge)"]
    SIL --> PY["python/ (ctypes ExternalStream + gap-predict)"]
```

[include/coreweir.h](include/coreweir.h) is the single public C ABI header (`cuda/coreweir_cuda.h` forwards to it). [src/silicon/mod.rs](src/silicon/mod.rs) wraps raw handles in borrowed `StreamRef<'a>`, `!Sync`, buffer-retaining `CudaGraphExec`, and sealed `CudaPod`. There are zero simulated backends or telemetry providers: missing hardware/OS sensors return `Err(CoreWeirError::...)`.

## Prerequisites and quick start

**Prerequisites:** Rust `1.80+` (tested on `1.94.1`). Default builds (`cli,driver,nvml`) need no `nvcc` and no Python; NVIDIA GPU runtime uses driver `>= 12.4` (`13.1+` recommended). Optional native CUDA builds (`--features cuda` / `full`) need `nvcc 12.4+`, and [python/dual_workload_demo.py](python/dual_workload_demo.py) needs Python `3.10+` + CUDA PyTorch.

```powershell
# 1. Pure-Rust & zero-nvcc test suites (Linux, Windows, macOS)
$env:RUSTFLAGS = "-D warnings"
cargo check --no-default-features --all-targets
cargo test --no-default-features --lib
cargo test --all-targets

# 2. Zero-nvcc CLI, Silicon X-Ray (~20 s), live bench, and web dashboard (http://127.0.0.1:7878)
cargo run -- doctor
cargo run -- xray --svg card.svg --json gpu.json
cargo run -- bench --rounds 2 --window-s 0.8
cargo run -- monitor

# 3. Cluster routing, SoH, Safety-Twin, and 4-tier hierarchy
cargo run -p coreweir-cluster -- plan --burst
cargo run -p coreweir-cluster -- hierarchy --workers 2 --rounds 2 --window-s 0.8
cargo run -p coreweir-cluster -- monitor

# 4. Native CPU-rendered desktop GPU optimizer (zero idle GPU VRAM)
cargo run -p coreweir-desktop -- --headless-check --ticks 5 --json
cargo run -p coreweir-desktop -- --bench-continuity --duration-ms 1200 --json
cargo run -p coreweir-desktop -- --control-port 7879

# 5. Optional native CUDA (nvcc) + single-process PyTorch ExternalStream demo
cargo test --features full --all-targets
cargo build --release --features cuda
python python/dual_workload_demo.py --steps 10000 --untrained-weights
python python/dual_workload_demo.py --steps 200 --scheduler gap-predict --arrival-trace periodic --arrival-period-ms 25 --desktop-control-url http://127.0.0.1:7879 --untrained-weights
```

### Cargo feature flags

| Feature | Default | Requires `nvcc` | Purpose |
| :--- | :---: | :---: | :--- |
| `default` | Yes | No | `cli`, `driver`, `nvml` zero-`nvcc` runtime across Linux, Windows, macOS |
| `cli` | Yes | No | Builds `coreweir`, `coreweir-cluster`, and `coreweir_desktop` binaries |
| `driver` | Yes | No | Dynamic `nvcuda.dll` / `libcuda.so.1` loader driving embedded `cuda/prebuilt/` kernels |
| `nvml` | Yes | No | Dynamic NVML (`nvml.dll` / `libnvidia-ml.so.1`) and Linux AMDGPU sysfs telemetry |
| `cuda` | No | Yes | Compiles [coreweir_cuda.cu](cuda/coreweir_cuda.cu) (`sm_80..sm_120`, override `COREWEIR_CUDA_ARCH`) into static + shared `coreweir_cuda` |
| `live-gpu-tests` | No | No | Requires live GPU/NVML in tests (fails on GPU-less hosts) |
| `full` | No | Yes | `cli`, `cuda`, `nvml`, `live-gpu-tests` for full hardware verification |

## Native desktop GPU optimizer and local monitor

- **Desktop app ([crates/coreweir-desktop](crates/coreweir-desktop/Cargo.toml)):** Polls live NVML (`NVML_FI_DEV_POWER_INSTANT`) and lightweight OS telemetry into fixed-capacity ring buffers, runs a 5-signal misuse detector (ignoring idle desktop browsers below `15%` GPU load), anchors read-only laptop `PowerTailorAdvisor` targets to the active enforced limit without ratcheting writable desktop caps, and sweeps all Green Context slices in a duration-matched bookend check (`--bench-continuity`) while releasing the primary CUDA context back to `0 B` idle VRAM afterward. Pass `--control-port <PORT>` for an opt-in loopback (`127.0.0.1`) HTTP/JSON bridge (`GET /api/policy`, `POST /api/observe`, `POST /api/admit`).
- **Web dashboard (`coreweir monitor` / `coreweir-cluster monitor`):** Serves `http://127.0.0.1:7878` with live SSE telemetry (`/api/stream`), live `%smid` die map (`/api/smid`), same-origin checked `POST /api/slice` & `POST /api/power-cap`, and saved benchmark JSON (`/api/bench`). Cluster mode adds `POST /api/plan` and `POST /api/hierarchy`.
- **Silicon X-Ray (`coreweir xray`):** Runs a ~20 s non-destructive driver check across 2-way/3-way `%smid` splits, FMA, FP16 GEMM, and shared-DRAM Triad, writing a dark SVG card and anonymized JSON (no hostnames, usernames, UUIDs, serials, or PCI IDs).

## In-process PyTorch `ExternalStream` (`python/`)

[python/coreweir.py](python/coreweir.py) wraps [include/coreweir.h](include/coreweir.h) via stdlib `ctypes` and exports `GreenContextSplit.to_pytorch_streams(torch)` so urgent inference and background training run on disjoint SMs in one process with flat `CUDACachingAllocator` reserved memory.

[python/dual_workload_demo.py](python/dual_workload_demo.py) co-runs FP16 GPT-2 KV-cached decode alongside FP16 `4096x4096` MLP training with bit-identical initial weights across arms, separated background-sync wait vs. decode wall time, `--scheduler {blocking,defer,gap-predict}`, `--arrival-trace {closed-loop,periodic,bursty}`, and optional `--desktop-control-url`. On RTX 5080 (`--steps 10000 --untrained-weights`, `24u/36b`):

- Urgent GPT-2 decode `p99`: `20.766 ms` (`SLICE OFF`) -> `10.739 ms` (`SLICE ON`)
- Background FP16 training throughput retained: `97.9%`
- Co-running cuBLAS/cuDNN `%smid` probe: pairwise disjoint; reserved memory delta (step `1,000` -> `10,000`): `0 B`

## Live RTX 5080 hardware results (`sm_120`)

Measured on an NVIDIA GeForce RTX 5080 Laptop GPU (`60` SMs, `48.0 MiB` L2, `16,303 MiB` VRAM, CUDA `13.1`, driver `610.47`, MSVC `14.50`).

### Single-regime baselines (recorded `v0.4.0` snapshot)

4 mirrored ABBA rounds (`1.6 s` windows, `bg_ring_depth = 2`, open-loop arrivals, `nvml_hardware_counter`; local runs in gitignored `outputs/` vary with GPU clocks and thermal state). Uncompleted arrivals enter `p50`/`p99` with lower bound `window_ms - arrival_ms` and count as SLA misses.

| Regime | Condition | SMs (U/B) | `p50` (ms) | `p99` [95% CI] (ms) | `SLA%` | `BG Rate` (`BG%`) | `P` (W) | $\eta_{\mathrm{CW}}$ [95% CI] (U/J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`compute_bound_fma`**<br>*(period `0.250 ms`, SLA `0.108 ms`)* | `unpartitioned` | 60 / 60 | 0.221 | 24.875 [14.324, 25.549] | 15.6% | 16.73 TFLOP/s (100.0%) | 45.4 | 13.61 [10.86, 16.50] |
| | `green_8u_52b` | 8 / 52 | 0.025 | 0.143 [0.131, 0.159] | 96.9% | 14.95 TFLOP/s (89.3%) | 45.3 | 85.91 [84.69, 87.66] |
| | `green_16u_44b` | 16 / 44 | 0.020 | 0.175 [0.138, 0.300] | 96.3% | 13.32 TFLOP/s (79.6%) | 44.6 | **86.47 [85.38, 87.37]** |
| | `green_24u_36b` | 24 / 36 | 0.020 | 0.169 [0.144, 0.238] | 96.2% | 12.11 TFLOP/s (72.3%) | 45.1 | 85.17 [84.66, 85.85] |
| **`fp16_gemm`** (cuBLAS)<br>*(period `3.554 ms`, SLA `0.741 ms`)* | `unpartitioned` | 60 / 60 | 308.256 | 661.613 [625.556, 672.277] | 0.1% | 22.58 TFLOP/s (100.0%) | 45.7 | 0.01 [0.00, 0.00] |
| | `green_16u_44b` | 16 / 44 | 1.346 | 1.820 [1.670, 1.866] | 25.7% | 18.86 TFLOP/s (83.5%) | 45.8 | 1.58 [0.20, 2.72] |
| | `green_24u_36b` | 24 / 36 | 0.790 | 1.113 [1.025, 1.241] | 96.0% | 18.91 TFLOP/s (83.8%) | 45.0 | **5.98 [5.67, 6.20]** |
| **`memory_bound_triad`**<br>*(384 MiB >> 48 MiB L2, negative control)* | `unpartitioned` | 60 / 60 | 1.320 | 1.854 [1.839, 1.874] | 0.0% | 369.13 GB/s (100.0%) | 46.9 | 0.00 [0.00, 0.00] |
| | `green_24u_36b` | 24 / 36 | 0.277 | 0.504 [0.441, 0.843] | 0.0% | 298.99 GB/s (81.0%) | 46.2 | 0.00 [0.00, 0.00] |

### Dynamic `phase_shift_mixed`, CUDA Graphs, DRAM/L2 controls, and 4-tier hierarchy

- **`phase_shift_mixed` (`CanaryPool` + `CbfAdmissionGate`, recorded `v0.4.0` run):** `adaptive_roofline` cuts `p99` from `89.026 ms` (`unpartitioned`, `16.55%` SLA) to **`0.326 ms`** (`95%` CI `[0.294, 0.353]`, `90.25%` SLA, `80.27%` BG retention, `+4.83%` more BG throughput than static `green_24u_36b` at matched `p99`).
- **CUDA Graph shadow-cloner (`GreenGraphPool`, `src/bin/graph_spike.rs`):** Captured `CUgraphExec` keeps its capture-time SM mask across streams; per-profile clones reach `100%` mask compliance (`unpartitioned` `60/60`, `green_8u_52b` `8/8`, `green_16u_44b` `16/16`).
- **DRAM throttling & L2 access policy (`src/bin/exp_dram_l2.rs`):** Cooperative `__nanosleep` throttling did not recover shared-GDDR7 `memory_bound_triad` SLA (`0.00%`); `16 MiB` `PERSISTING` L2 window cut Triad urgent `p50` by `~16%` (`0.5185 -> 0.4335 ms` in the baseline `v0.4.0` capture) with near-unchanged background rate, while `p50` stayed `~3x` above solo SLA.
- **4-tier live hierarchy (`coreweir-cluster hierarchy --workers 2 --rounds 2 --window-s 0.8`):** `CoreWeir (4-Tier)` raised $\eta_{\mathrm{CW}}$ from `1.42` (`Baseline`) to `25.85` (`+1709.8%`), raised SLA from `3.7%` to `76.9%`, cut `EffLoss` from `13.00%` to `0.00%`, and executed `0` unsafe plans (`Baseline` and `StaticSplit` executed `2`).
- **Cross-process experiments:** See [src/bin/cross_proc_bench.rs](src/bin/cross_proc_bench.rs) and [docs/gpu-optimization-research.md](docs/gpu-optimization-research.md).

## Known hardware and modeling limits

- `cuGreenCtxCreate` isolates SMs (`min = 8`, `8`-SM alignment on RTX 5080) and balanced workqueues on CUDA `13.1+` (CUDA `12.4–13.0` uses iterative SM-only splits). It does not isolate shared L2 cache, GDDR7 channels, or PCIe bandwidth.
- `NvmlMonitor::set_power_limit_w` restores the baseline management limit on `Drop`. On laptop VBIOSes where `nvmlDeviceGetPowerManagementLimit` is `[N/A]` (e.g., RTX 5080 Laptop: `55 W` enforced, `80 W` default), CoreWeir reads `enforced_power_limit_w` and runs `PowerTailorAdvisor` in read-only advisory mode.
- `RiskModel::calibrated_prior()` uses explicit logistic prior weights (`auroc_holdout = None`) until trained on labeled failure logs via `RiskModel::fit_from_records`.
- `SiteImpact` marks site-wide extrapolations (`reference_gpus = 1024`) with `is_reference_projection = true`. Fiber latency (`~5 ms / 1,000 km`) limits synchronous training to a single site or metro ring.

## Verification and license

```powershell
$env:RUSTFLAGS = "-D warnings"; $env:RUSTDOCFLAGS = "-D warnings"
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo check --no-default-features --all-targets
cargo test --no-default-features --lib
cargo test --all-targets
cargo doc --no-deps --workspace
```

See [CHANGELOG.md](CHANGELOG.md) for release history and [include/coreweir.h](include/coreweir.h) for the C ABI. Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).

References: Meta AI *Llama 3* (`arXiv:2407.21783`); Gangidi et al. *RDMA over Ethernet* (SIGCOMM '24); Jiang et al. *MegaScale* (NSDI '24); Li et al. *Making AI Less "Thirsty"* (`arXiv:2304.03271`); Rajasekaran et al. *CASSINI* (NSDI '24); Cao et al. *Crux* (SIGCOMM '24); NVIDIA *CUDA Green Contexts* and *NVML* guides.

# CoreWeir Technical Architecture (`v0.3.0`)

**CoreWeir** is a pure Rust and optional CUDA (`sm_80`–`sm_120`) crate for cross-layer GPU and AI cluster optimization. It maximizes **SLA-compliant urgent completions per Joule** ($\eta_{\mathrm{CW}}$) while tracking background throughput retention, effective time loss, and Safety-Twin invariants:

$$\eta_{\mathrm{CW}} = \frac{\text{SLA-compliant urgent completions (fixed offered arrival rate)}}{\text{Total board energy consumed (Joules)}}$$

---

## 1. Four Closed-Loop Control Tiers

CoreWeir separates control by timescale, sending telemetry rollups upward and verified budgets downward:

1. **L3 — Site & Fleet Policy (`src/impact.rs`, `src/hierarchy.rs`):** Computes `SiteBudget` (`nominal_site_power_w`, `site_power_budget_w`, `sla_multiplier`, `batch_shift_fraction`) from site energy/water assumptions and upward `ClusterTelemetrySummary`.
2. **L2 — Cluster Coordinator & Safety Twin (`src/routing.rs`, `src/soh.rs`, `src/placement.rs`, `src/twin.rs`, `src/hierarchy.rs`):** Maps live or simulated GPU snapshots into `GpuRecord` via an EWMA-smoothed heuristic `SoH` proxy, solves two-pass lexicographic minimum-congestion multi-path LP routing (`microlp`) and exact $O(N^2)$ joint crash+straggler `place_min_waste`, and checks every candidate plan with `twin::verify_plan` before emitting `ClusterDirective`. When `offline = true`, L2 falls back cleanly to static `WCMP` plus autonomous local L1/L0 control.
3. **L1 — Multi-GPU Node Supervisor (`src/hierarchy.rs`):** Manages $M \ge 1$ GPUs on a node, computes health-and-headroom dispatch weights, sheds or migrates background load off thermally throttled or degraded GPUs onto healthy siblings while conserving offered load, tracks `bg_shortfall`, and forwards per-GPU SLA and power budgets to L0.
4. **L0 — Silicon & Roofline Control (`src/backend.rs`, `src/telemetry.rs`, `src/roofline.rs`, `src/silicon.rs`, `src/controller.rs`, `src/nvml.rs`):**
   - **Portable Hardware Tiers:**
     - Tier 1 (`CudaGreenContextBackend`, `feature = "cuda"`): Hardware `CUgreenCtx` SM splits (`2..8` partitions) + balanced workqueues (`CUDA >= 13.1`).
     - Tier 2 (`CudaStreamPriorityBackend`, `feature = "cuda"`): Priority CUDA streams (`cw_stream_create_with_priority`) for NVIDIA GPUs/drivers without Green Contexts.
     - Tier 3 (`TelemetryProvider` + `SimulatedGpuBackend`): Cross-platform NVML (`nvml.dll` System32-first on Windows, `libnvidia-ml.so.1` on Linux, PCI-bus-matched to CUDA ordinals), Linux AMDGPU sysfs (`temp2_input`/`temp2_crit` junction + `power1_average`/`power1_input`), and an explicit load-conserving `SimulatedGpuBackend` (`is_simulated = true`).
   - **Online Roofline Primal-Dual Controller (`src/roofline.rs`):** Classifies `WorkloadRegime` (`ComputeBound`, `TensorBound`, `MemoryBandwidthBound`, `Mixed`, `Idle`) with per-epoch normalization units, tracks empirical SM elasticity, probes `unpartitioned` (`probe_unpart`) when entering `MemoryBandwidthBound` from a partitioned state, optimizes primal-dual utility $J_i = \widehat{\eta}_{\mathrm{CW}}(i) - \lambda_t \max(0, \widehat{p95}_i/\mathrm{SLA} - 1)$ with hysteresis and thermal override, and advises power-cap trims when sustained latency slack exists.

---

## 2. Crate, Feature, and C ABI Layout

- **Zero-CUDA default build (`default = ["cli"]`):** `build.rs` returns immediately when `CARGO_FEATURE_CUDA` is unset. `DeviceSmInfo`, `CudaDeviceMeta`, `SafetyVerdict`, `GpuSnapshot`, `EnergyWindow`, `backend`, `telemetry`, `roofline`, `hierarchy`, `routing`, `soh`, `placement`, `twin`, `impact`, and `coreweir` CLI compile on Linux, Windows, and macOS with zero CUDA or NVML dependencies.
- **Native CUDA build (`--features cuda`):** `build.rs` dispatches on `CARGO_CFG_TARGET_OS` (Windows MSVC `cl.exe`/`lib.exe` or Linux `nvcc -Xcompiler -fPIC` + `ar rcs`), compiles `cuda/coreweir_cuda.cu` for `sm_80, sm_86, sm_89, sm_90, sm_120` + `compute_120` PTX (or `COREWEIR_CUDA_ARCH`), and links `coreweir_cuda`, `cuda`, `cudart_static`, and `cublas`.
- **Sound Rust FFI (`src/silicon.rs`):**
  - Borrowed `StreamRef<'a>` binds every safe launch/record/fill/gemm/sync call to a live stream owner, preventing use-after-free across `close()` (which zeroes handles and clears `GreenContextPool` pairs).
  - `Send + !Sync` (`PhantomData<Cell<()>>`) on CUDA/cuBLAS RAII handles and `CublasGemm::gemm_f16(&mut self, ..., c: &mut CudaBuffer)` prevent concurrent handle races and aliasing.
  - Sealed `unsafe trait CudaPod` prevents writing device bytes into non-POD Rust types.
  - All CUDA kernels use `int64_t` grid-stride indexing with host-side `num_blocks` clamping, and `CwCublasContext` re-binds `cublasSetWorkspace` after every `cublasSetStream`.
- **Public C Header:** `include/coreweir.h` is byte-identical to `cuda/coreweir_cuda.h` with static-friendly default `CW_EXPORT` and non-overlapping status domains (`CW_OK`, `-1..-5` CoreWeir, `10000+` Driver, `20000+` Runtime, `30000+` cuBLAS).

---

## 3. Verified Hardware Boundaries (`sm_120`, RTX 5080 Laptop GPU)

- **SM and workqueue isolation only:** `cuGreenCtxCreate` partitions SMs (`min = 8`, `8`-SM alignment on `60` SMs; verified 2-way, 3-way `[8,8,44]`, 4-way `[8,8,16,28]`, 7-way, and 8-way `%smid` disjointness) and balanced workqueues (`CUDA >= 13.1`), **not** the `48 MB` L2 cache, GDDR7 memory controllers, or PCIe bus `[11]`.
- **Sub-capacity open-loop benchmark behavior:** Under pre-registered open-loop arrival rates, Green Contexts raise `compute_bound_fma` SLA from `15.6%` to `96.9%` (`green_8u_52b`, `89.3%` BG retention) and `fp16_gemm` SLA from `0.1%` to `96.0%` (`green_24u_36b`, `83.8%` BG retention), while `memory_bound_triad` stays at `0.0%` SLA across all conditions. On `1.6 s` `phase_shift_mixed` windows, `adaptive_roofline` keeps `+12.1 pp` more background throughput than pre-registered `green_24u_36b` (`88.1%` vs `76.4%`) at the cost of lower urgent $\eta_{\mathrm{CW}}$ (`-9.06 U/J`) from per-phase probe windows.
- **State-of-Health & Fiber Boundaries:** `SoH` models gradual thermal headroom loss, throttling, and `ECC` creep `[1][11]`, not sudden PSU failures. Fiber propagation (`~5 ms / 1,000 km`) confines synchronous training to intra-DC and metro rings (`< 100 km`).

---

## 4. References

1. Grattafiori, A. et al. (Meta AI, 2024). *The Llama 3 Herd of Models.* `arXiv:2407.21783`.
2. Gangidi, A. et al. (Meta, 2024). *RDMA over Ethernet for Distributed Training at Meta Scale.* ACM SIGCOMM '24.
3. Jiang, Z. et al. (ByteDance, 2024). *MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs.* USENIX NSDI '24.
4. Li, P., Yang, J., Islam, M. A., & Ren, S. (2023). *Making AI Less "Thirsty": Uncovering and Addressing the Secret Water Footprint of AI Models.* `arXiv:2304.03271`.
5. Shehabi, A. et al. (LBNL / U.S. DOE, 2024). *2024 United States Data Center Energy Usage Report.*
6. Nokia Corporation (2025). *SR Linux, Infinera 800G optical fabrics, and Event-Driven Automation (EDA).*
7. Dell'Oro Group (2025–2026). *Data Center Switch — AI Back-End Networks Market Forecast.*
8. CSC — IT Center for Science (Finland). *LUMI Supercomputer Sustainability (Kajaani hydro free-cooling hub).*
9. Rajasekaran, S., Ghobadi, M., & Akella, A. (2024). *CASSINI: Network-Aware Job Scheduling in Machine Learning Clusters.* USENIX NSDI '24.
10. Cao, J. et al. (Alibaba Cloud, 2024). *Crux: GPU-Efficient Communication Scheduling for Deep Learning Training.* ACM SIGCOMM '24.
11. NVIDIA Corporation (2024–2026). *CUDA Green Contexts Programming Guide* and *NVIDIA DCGM / NVML Documentation.*

# CoreWeir Technical Architecture

**CoreWeir** is a cross-layer control plane in Rust and CUDA (`sm_120`) that coordinates network routing, GPU cluster placement, and on-chip Streaming Multiprocessor (`SM`) allocation. Rather than maximizing raw chip utilization, CoreWeir maximizes **SLA-compliant useful computation per Joule**:

$$\eta_{\mathrm{CW}} = \frac{\text{Useful completed computation (meeting latency and reliability bounds)}}{\text{Total energy consumed (Joules)}}$$

---

## 1. Four Control Scales

1. **Geography and Energy (`src/impact.rs`):** Shifts flexible batch and asynchronous jobs toward cooler, low-water data centers (such as hydro-powered Nordic sites) `[4][8]`.
2. **Network Fabric and Optical Links (`src/routing.rs`):** Prevents `RoCEv2` `PFC` pause storms and optical link stalls via two-pass lexicographic minimum-congestion multi-path LP (`microlp`) with `OSPF` and switch `WCMP` baselines `[2][3][6]`.
3. **GPU Cluster Scheduler (`src/soh.rs`, `src/placement.rs`, `src/twin.rs`):** Places coupled training jobs on healthy, cool GPUs using State-of-Health (`SoH`) fault risk (`Newton-IRLS` L2 logistic regression with group-disjoint splits) and exact $O(N^2)$ joint waste minimization `[1][11]`.
4. **Silicon SM Control (`cuda/`, `src/silicon.rs`, `src/nvml.rs`, `src/controller.rs`):** Partitions SMs and balanced workqueues inside each GPU via `CUDA Green Contexts` (`cuGreenCtxCreate`), pre-allocated `GreenContextPool`, live `nvml.dll` energy/thermal telemetry, and zero-allocation `AdaptiveSiliconController` `[11]`.

---

## 2. Crate and C ABI Layout

- `build.rs`: Locates CUDA `13.1` and MSVC (`cl.exe` / `lib.exe` via `cc::windows_registry` with `vswhere.exe` fallback), compiles `cuda/coreweir_cuda.cu` for `sm_120`, and links `coreweir_cuda.lib`, `cuda`, `cudart_static`, and `cublas`.
- `cuda/coreweir_cuda.h` and `cuda/coreweir_cuda.cu`: C ABI exposing non-overlapping error domains (`CW_OK`, `< 0` CoreWeir validation, `10000+` CUDA Driver, `20000+` CUDA Runtime, `30000+` cuBLAS), Green Context split lifecycle, `%smid` probe, FMA compute, `float4` streaming triad, warp-shuffle reduction, and dedicated per-stream cuBLAS FP16 Tensor Core GEMM (`cublasGemmEx`).
- `src/`: Pure-Rust control plane, safe RAII wrappers, `PowerSampler`, adaptive controller, and steady-state ABBA benchmark engine (`src/bench.rs`, `src/bin/bench_rtx5080.rs`).

---

## 3. Verified Hardware Boundaries (`sm_120`, RTX 5080 Laptop GPU)

- **SM and workqueue isolation only:** `cuGreenCtxCreate` partitions SMs (minimum `8` SMs, `8`-SM alignment on `60` total SMs) and balanced workqueues where supported, **not** the `48 MB` L2 cache, GDDR7 memory controllers, or PCIe bus `[11]`. Compute-bound FMA and FP16 Tensor Core GEMM workloads benefit directly from SM isolation, while memory-bandwidth-bound streaming (`384 MB >> 48 MB L2` triad) contends on shared GDDR7 channels and degrades at `8/52` SMs. `AdaptiveSiliconController` detects high memory utilization (`>= 50%`) plus `p95` regression to widen or revert to unpartitioned execution.
- **State-of-Health boundary:** `SoH` models gradual thermal headroom loss, throttling, and `ECC` creep `[1][11]`, not sudden power-supply faults.
- **Fiber propagation boundary:** Speed-of-light latency (`~5 ms` per `1,000 km`) confines synchronous training to intra-DC and metro optical rings (`< 100 km`); geographic shifting targets asynchronous training, inference, and batch workloads.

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

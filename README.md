# CoreWeir — From Fiber to Silicon

Pure Rust and CUDA (`sm_120`) cross-layer AI infrastructure controller that maximizes **useful completed work per Joule** ($\eta_{\mathrm{CW}}$) across optical/Ethernet routing, GPU State-of-Health (`SoH`) placement, and Streaming Multiprocessor (`SM`) partitioning on NVIDIA RTX 5080.

## Quick Start (PowerShell)

```powershell
# Run all Rust unit tests and live RTX 5080 GPU integration tests
$env:RUSTFLAGS = "-D warnings"
cargo test --all-targets

# Run the steady-state ABBA-interleaved RTX 5080 benchmark (4 rounds, 1.6 s window)
cargo run --release --bin bench_rtx5080 -- --rounds 4 --window-s 1.6
```

If Cargo runs behind a custom TLS inspection proxy, set:

```powershell
$env:CARGO_HTTP_CAINFO = $env:SSL_CERT_FILE
$env:CARGO_HTTP_CHECK_REVOKE = "false"
```

## Architecture

| Layer | Module | Capability |
| :--- | :--- | :--- |
| **Fabric Routing** | [src/routing.rs](src/routing.rs) | Two-pass lexicographic `microlp` multi-path LP + `OSPF` + static-weight `WCMP` |
| **GPU SoH & Placement** | [src/soh.rs](src/soh.rs), [src/placement.rs](src/placement.rs), [src/twin.rs](src/twin.rs), [src/impact.rs](src/impact.rs) | `ChaCha8Rng` fault simulator, Newton-IRLS L2 logistic model, 5-fold `GroupKFold`, exact $O(N^2)$ `place_min_waste`, safety twin, site savings + EDA payload |
| **Silicon SM Control** | [cuda/coreweir_cuda.cu](cuda/coreweir_cuda.cu), [src/silicon.rs](src/silicon.rs), [src/nvml.rs](src/nvml.rs), [src/controller.rs](src/controller.rs) | `sm_120` CUDA Green Contexts (`cuGreenCtxCreate`), `%smid` verification, native cuBLAS FP16 Tensor Core GEMM, `libloading` NVML telemetry with `Condvar` energy window, `GreenContextPool`, and closed-loop `AdaptiveSiliconController` |
| **RTX 5080 Benchmark** | [src/bench.rs](src/bench.rs), [src/bin/bench_rtx5080.rs](src/bin/bench_rtx5080.rs) | Steady-state ABBA-interleaved benchmark (`compute_bound_fma`, `memory_bound_triad`, `fp16_gemm`) reporting paired deltas, clock-normalized cycles, NVML energy, and $\eta_{\mathrm{CW}}$ |

See [ARCHITECTURE.md](ARCHITECTURE.md) for the control-scale model and hardware boundaries, and [AUDIT.md](AUDIT.md) for all scientific, ML, numerical, and CUDA findings resolved in the Rust + CUDA rewrite.

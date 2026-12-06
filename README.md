# CoreWeir — From Fiber to Silicon

Cross-layer AI infrastructure controller that maximizes **useful completed work per Joule** ($\eta_{\mathrm{CW}}$) across optical/Ethernet routing, GPU State-of-Health (`SoH`) placement, and silicon-level Streaming Multiprocessor (`SM`) partitioning.

## Quick Start (PowerShell)

```powershell
# 1. Run full test suite (routing, SoH placement, UI, and RTX 5080 CUDA silicon tests)
python -m pytest

# 2. Run the steady-state RTX 5080 CUDA Green Context & NVML benchmark
python scripts/bench_rtx5080.py

# 3. Start the interactive fabric + SoH dashboard
python -m streamlit run src/coreweir_app.py
```

## Architecture

| Layer | Module | Capability |
| :--- | :--- | :--- |
| **Fabric Routing** | [src/routing.py](src/routing.py), [src/coreweir.py](src/coreweir.py) | HiGHS multi-path LP + `80%` `RoCEv2` PFC ceiling + offline `WCMP` fallback |
| **GPU SoH Placement** | [src/coreweir.py](src/coreweir.py) | Group-disjoint 7-day fault model + optimal `SoH`-aware job placement |
| **Silicon SM Control** | [src/cuda/silicon.py](src/cuda/silicon.py), [src/cuda/controller.py](src/cuda/controller.py), [src/cuda/nvml_telemetry.py](src/cuda/nvml_telemetry.py), [src/cuda/kernels/coreweir_cuda.cu](src/cuda/kernels/coreweir_cuda.cu) | RTX 5080 (`sm_120`) CUDA Green Contexts (`cuGreenCtxCreate`), pre-allocated `GreenContextPool`, live NVML hardware energy/thermal telemetry, and closed-loop `AdaptiveSiliconController` |
| **Interactive UI** | [src/coreweir_app.py](src/coreweir_app.py), [web/index.html](web/index.html) | Local Streamlit app and browser-side `stlite` deployment |

See [ARCHITECTURE.md](ARCHITECTURE.md) for the technical specification, $\eta_{\mathrm{CW}}$ definition, verified hardware boundaries, and literature references.

# Repository Guide — CoreWeir

## 1. Quick Commands (PowerShell)

```powershell
# Run all CoreWeir routing, placement, UI, and CUDA silicon tests
python -m pytest

# Lint Python source, tests, and benchmark scripts
python -m ruff check src tests scripts

# Run the interactive CoreWeir fabric + SoH dashboard
python -m streamlit run src/coreweir_app.py

# Build the sm_120 CUDA library and run the steady-state RTX 5080 benchmark
python scripts/bench_rtx5080.py
```

## 2. Module Responsibilities

- `src/routing.py` — Minimum-congestion multi-path LP solver (`scipy.optimize.linprog` with HiGHS). Kept free of ML/CUDA imports so the browser build (`web/index.html`) loads it directly.
- `src/coreweir.py` — Fabric routing (`OSPF` vs. `LP` vs. local `WCMP`), GPU State-of-Health (`SoH`) fault model with group-disjoint splits, placement optimization, and deterministic safety twin.
- `src/coreweir_app.py` — Streamlit interactive dashboard for the fabric + `SoH` controller.
- `src/cuda/nvml_telemetry.py` — Live `nvml.dll` telemetry reader (power, hardware energy counter + trapezoidal fallback, temperature, SM/memory clocks, GPU/memory utilization, clock throttle bitmask, thermal headroom).
- `src/cuda/kernels/coreweir_cuda.cu` — Native `sm_120` CUDA C++ library (`nvcc`, CUDA 13.1) wrapping `CUgreenCtx` SM partitioning, `%smid` hardware verification, compute-bound FMA kernels, and memory-bandwidth-bound streaming kernels.
- `src/cuda/silicon.py` — Python controller and safety check over `coreweir_cuda.dll`, `torch.cuda.ExternalStream`, and live NVML telemetry.
- `src/cuda/controller.py` — Pre-allocated `GreenContextPool` and closed-loop `AdaptiveSiliconController` with hysteresis, memory-bandwidth guard, and thermal fallback.
- `scripts/bench_rtx5080.py` — Steady-state ABBA-interleaved experiment measuring tail latency (`p50`/`p95`/`p99`), clock-normalized cycles, throughput, hardware NVML Joules, and SLA-compliant goodput per Joule ($\eta_{\mathrm{CW}}$) on RTX 5080.

## 3. Engineering Rules

- **Hardware target:** NVIDIA GeForce RTX 5080 Laptop GPU (`sm_120`, 60 SMs, 48 MB L2, 16 GB VRAM), CUDA 13.1, PyTorch `2.11+cu128`, Python `3.14`.
- **Scientific integrity:** Fix random seeds (`np.random.default_rng`), use group-disjoint splits for fleet models, time GPU work with `cudaEventElapsedTime` (never unsynchronized host timers), warm up inside each Green Context and use fixed steady-state windows with ABBA interleaving to control laptop Dynamic Boost drift, and report honest hardware limits (Green Contexts partition SMs and work queues, not L2 cache or GDDR7 memory controllers).
- **Browser compatibility:** Never import `torch` or `src.cuda` from `src/routing.py`, `src/coreweir.py`, or `src/coreweir_app.py` so `web/index.html` (`stlite` / Pyodide) keeps working.

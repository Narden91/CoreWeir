"""Live NVIDIA NVML telemetry via ctypes (zero external Python dependencies).

Reads real power (W), hardware energy counter (mJ) with high-rate power integration
fallback, GPU temperature (C), SM/memory clocks (MHz), utilization (%), and clock
throttle event reasons directly from nvml.dll.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import threading
import time

NVML_SUCCESS = 0
NVML_TEMPERATURE_GPU = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2

# Bitmasks from CUDA 13.1 nvml.h (nvmlClocksEventReason* / nvmlClocksThrottleReason*)
THROTTLE_REASONS: tuple[tuple[int, str], ...] = (
    (0x0000000000000001, "gpu_idle"),
    (0x0000000000000002, "app_clocks"),
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000010, "sync_boost"),
    (0x0000000000000020, "sw_thermal_slowdown"),
    (0x0000000000000040, "hw_thermal_slowdown"),
    (0x0000000000000080, "hw_power_brake"),
    (0x0000000000000100, "display_clock"),
)

THERMAL_THROTTLE_MASK = 0x20 | 0x40  # sw_thermal_slowdown | hw_thermal_slowdown
POWER_THROTTLE_MASK = 0x04 | 0x80    # sw_power_cap | hw_power_brake
HW_SLOWDOWN_MASK = 0x08


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


@dataclass(frozen=True)
class GpuSnapshot:
    timestamp_s: float
    power_w: float
    power_limit_w: float
    temp_c: int
    temp_slowdown_c: int
    sm_clock_mhz: int
    mem_clock_mhz: int
    gpu_util_pct: int
    mem_util_pct: int
    throttle_mask: int
    throttle_labels: tuple[str, ...]
    energy_mj: int | None

    @property
    def thermal_headroom_c(self) -> float:
        return float(max(0, self.temp_slowdown_c - self.temp_c))

    @property
    def is_thermal_throttled(self) -> bool:
        return bool(self.throttle_mask & THERMAL_THROTTLE_MASK)

    @property
    def is_power_throttled(self) -> bool:
        return bool(self.throttle_mask & POWER_THROTTLE_MASK)

    @property
    def soh_score(self) -> float:
        """Instantaneous thermal/clock health score in [0, 100] from live NVML readings."""
        # Full headroom (>= 15 C below slowdown) scores 100; penalties apply for tight headroom or throttling.
        headroom_frac = min(1.0, self.thermal_headroom_c / 15.0)
        score = 60.0 + 40.0 * headroom_frac
        if self.is_thermal_throttled:
            score -= 20.0
        if self.throttle_mask & HW_SLOWDOWN_MASK:
            score -= 15.0
        return max(0.0, min(100.0, score))


@dataclass(frozen=True)
class EnergyWindow:
    duration_s: float
    energy_j: float
    hw_energy_j: float | None
    trap_energy_j: float
    mean_power_w: float
    peak_power_w: float
    mean_temp_c: float
    max_temp_c: int
    mean_sm_clock_mhz: float
    mean_gpu_util_pct: float
    mean_mem_util_pct: float
    thermal_throttle_frac: float
    power_throttle_frac: float
    samples: int
    energy_source: str  # "nvml_hardware_counter" or "nvml_power_trapezoid"


def _load_nvml_dll() -> ctypes.CDLL:
    for path in (
        "nvml.dll",
        r"C:\Windows\System32\nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
    ):
        try:
            return ctypes.WinDLL(path)
        except OSError:
            continue
    raise RuntimeError("nvml.dll not found; NVIDIA driver required for live GPU telemetry.")


def decode_throttle_reasons(mask: int) -> tuple[str, ...]:
    return tuple(name for bit, name in THROTTLE_REASONS if mask & bit)


class NvmlMonitor:
    """Thin RAII reader for a single NVIDIA GPU via nvml.dll."""

    def __init__(self, device_index: int = 0) -> None:
        self._dll = _load_nvml_dll()
        self._device_index = device_index
        self._handle = ctypes.c_void_p()
        self._initialized = False
        self._temp_slowdown_c = 87  # conservative fallback if threshold query is unsupported

        rc = self._dll.nvmlInit_v2()
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit_v2 failed with error code {rc}")
        self._initialized = True

        rc = self._dll.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(self._handle))
        if rc != NVML_SUCCESS:
            self.close()
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({device_index}) failed with code {rc}")

        # Query slowdown temperature threshold (NVML_TEMPERATURE_THRESHOLD_SLOWDOWN = 1)
        thresh = ctypes.c_uint()
        if hasattr(self._dll, "nvmlDeviceGetTemperatureThreshold"):
            if self._dll.nvmlDeviceGetTemperatureThreshold(self._handle, ctypes.c_uint(1), ctypes.byref(thresh)) == 0:
                if 50 <= thresh.value <= 115:
                    self._temp_slowdown_c = int(thresh.value)

    def __enter__(self) -> NvmlMonitor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._initialized:
            self._dll.nvmlShutdown()
            self._initialized = False

    def read_energy_mj(self) -> int | None:
        if not hasattr(self._dll, "nvmlDeviceGetTotalEnergyConsumption"):
            return None
        energy = ctypes.c_ulonglong()
        rc = self._dll.nvmlDeviceGetTotalEnergyConsumption(self._handle, ctypes.byref(energy))
        return int(energy.value) if rc == NVML_SUCCESS else None

    def snapshot(self) -> GpuSnapshot:
        pwr_mw = ctypes.c_uint(0)
        limit_mw = ctypes.c_uint(0)
        temp_c = ctypes.c_uint(0)
        sm_clk = ctypes.c_uint(0)
        mem_clk = ctypes.c_uint(0)
        util = _NvmlUtilization()
        reasons = ctypes.c_ulonglong(0)

        self._dll.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr_mw))
        if hasattr(self._dll, "nvmlDeviceGetEnforcedPowerLimit"):
            self._dll.nvmlDeviceGetEnforcedPowerLimit(self._handle, ctypes.byref(limit_mw))
        elif hasattr(self._dll, "nvmlDeviceGetPowerManagementLimit"):
            self._dll.nvmlDeviceGetPowerManagementLimit(self._handle, ctypes.byref(limit_mw))
        self._dll.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(NVML_TEMPERATURE_GPU), ctypes.byref(temp_c))
        self._dll.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(NVML_CLOCK_SM), ctypes.byref(sm_clk))
        self._dll.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(NVML_CLOCK_MEM), ctypes.byref(mem_clk))
        self._dll.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util))

        if hasattr(self._dll, "nvmlDeviceGetCurrentClocksEventReasons"):
            self._dll.nvmlDeviceGetCurrentClocksEventReasons(self._handle, ctypes.byref(reasons))
        elif hasattr(self._dll, "nvmlDeviceGetCurrentClocksThrottleReasons"):
            self._dll.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle, ctypes.byref(reasons))

        mask = int(reasons.value)
        return GpuSnapshot(
            timestamp_s=time.perf_counter(),
            power_w=pwr_mw.value / 1000.0,
            power_limit_w=limit_mw.value / 1000.0,
            temp_c=int(temp_c.value),
            temp_slowdown_c=self._temp_slowdown_c,
            sm_clock_mhz=int(sm_clk.value),
            mem_clock_mhz=int(mem_clk.value),
            gpu_util_pct=int(util.gpu),
            mem_util_pct=int(util.memory),
            throttle_mask=mask,
            throttle_labels=decode_throttle_reasons(mask),
            energy_mj=self.read_energy_mj(),
        )


class PowerSampler:
    """Background telemetry sampler measuring energy (J) and thermal/clock drift over a timed block."""

    def __init__(self, monitor: NvmlMonitor, interval_s: float = 0.01) -> None:
        self._monitor = monitor
        self._interval_s = interval_s
        self._samples: list[GpuSnapshot] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._e0_mj: int | None = None
        self.result: EnergyWindow | None = None

    def __enter__(self) -> PowerSampler:
        self._samples.clear()
        self._stop.clear()
        s0 = self._monitor.snapshot()
        self._t0 = s0.timestamp_s
        self._e0_mj = s0.energy_mj
        self._samples.append(s0)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._samples.append(self._monitor.snapshot())

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        s_end = self._monitor.snapshot()
        self._samples.append(s_end)

        duration_s = max(1e-6, s_end.timestamp_s - self._t0)
        trap_j = 0.0
        for a, b in zip(self._samples, self._samples[1:]):
            trap_j += 0.5 * (a.power_w + b.power_w) * max(0.0, b.timestamp_s - a.timestamp_s)

        e_end_mj = s_end.energy_mj
        hw_j: float | None = None
        if self._e0_mj is not None and e_end_mj is not None and e_end_mj > self._e0_mj:
            hw_j = (e_end_mj - self._e0_mj) / 1000.0

        # Use the hardware energy counter whenever the window is long enough to avoid coarse tick quantization.
        if hw_j is not None and duration_s >= 1.0:
            energy_j = hw_j
            source = "nvml_hardware_counter"
        else:
            energy_j = trap_j
            source = "nvml_power_trapezoid"

        n = len(self._samples)
        powers = [s.power_w for s in self._samples]
        temps = [s.temp_c for s in self._samples]
        clocks = [s.sm_clock_mhz for s in self._samples]
        gpu_utils = [s.gpu_util_pct for s in self._samples]
        mem_utils = [s.mem_util_pct for s in self._samples]
        self.result = EnergyWindow(
            duration_s=duration_s,
            energy_j=energy_j,
            hw_energy_j=hw_j,
            trap_energy_j=trap_j,
            mean_power_w=energy_j / duration_s,
            peak_power_w=max(powers),
            mean_temp_c=sum(temps) / n,
            max_temp_c=max(temps),
            mean_sm_clock_mhz=sum(clocks) / n,
            mean_gpu_util_pct=sum(gpu_utils) / n,
            mean_mem_util_pct=sum(mem_utils) / n,
            thermal_throttle_frac=sum(1 for s in self._samples if s.is_thermal_throttled) / n,
            power_throttle_frac=sum(1 for s in self._samples if s.is_power_throttled) / n,
            samples=n,
            energy_source=source,
        )

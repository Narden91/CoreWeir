"""Single-process PyTorch dual-workload demo using CoreWeir Green Context ExternalStreams.

Runs an urgent pure-PyTorch GPT-2 KV-cached decode loop alongside a compute-bound
FP16 background training loop over N steps (default 10,000) for SLICE OFF vs SLICE ON,
verifying co-running cuBLAS/cuDNN %smid mask compliance, urgent tail-latency reduction,
background throughput retention, flat CUDACachingAllocator reserved memory, and live
NVML power/energy/clock/temperature window telemetry.
"""

from __future__ import annotations

import argparse
from collections import deque
import ctypes
from dataclasses import dataclass
import glob
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, Optional
import warnings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "CoreWeir PyTorch ExternalStream dual-workload demo "
            "(urgent GPT-2 decode + FP16 background training)"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example: build the shared library (`cargo build --release --features cuda`), "
            "then run `python python/dual_workload_demo.py --steps 10000 --urgent-sms 24 --untrained-weights`."
        ),
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device ordinal to run on",
    )
    parser.add_argument(
        "--urgent-sms",
        type=int,
        default=24,
        help="Target hardware SM count for the urgent Green Context slice (>= 1)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10_000,
        help="Measured dual-workload steps per arm (SLICE OFF and SLICE ON, >= 1)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=32,
        help="Warmup iterations on each stream before timed measurement (>= 0)",
    )
    parser.add_argument(
        "--adaptive-scheduling",
        action="store_true",
        help="Defer training when the queue is full and finish deferred steps after decode",
    )
    parser.add_argument(
        "--max-ctx",
        type=int,
        default=256,
        help="Maximum KV-cache sequence length for urgent GPT-2 decode (>= 1)",
    )
    parser.add_argument(
        "--bg-batch",
        type=int,
        default=1536,
        help="Batch size for the compute-bound FP16 background MLP trainer (>= 1)",
    )
    parser.add_argument(
        "--untrained-weights",
        action="store_true",
        help=(
            "Explicitly initialize seeded untrained GPT-2 FP16 weights instead of loading "
            "pretrained HuggingFace safetensors"
        ),
    )
    return parser


def _validate_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    if args.device < 0:
        parser.error("--device must be >= 0")
    if args.urgent_sms < 1:
        parser.error("--urgent-sms must be >= 1")
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.max_ctx < 1:
        parser.error("--max-ctx must be >= 1")
    if args.bg_batch < 1:
        parser.error("--bg-batch must be >= 1")
    return args


# Handle --help and argument validation before importing PyTorch (~13s cold start).
if __name__ == "__main__":
    _preflight_parser = _build_parser()
    _validate_args(_preflight_parser, _preflight_parser.parse_args())

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    _torch_msg = (
        "PyTorch ('torch') is required for python/dual_workload_demo.py. "
        "Install a CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/ "
        "(for example: `pip install torch`) and verify `torch.cuda.is_available()`."
    )
    if __name__ == "__main__":
        print(f"Error: {_torch_msg}", file=sys.stderr)
        raise SystemExit(1)
    raise ModuleNotFoundError(_torch_msg) from exc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coreweir  # noqa: E402


_SAFETENSORS_DTYPES = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
}

# NVML constants matching src/nvml.rs
_NVML_SUCCESS = 0
_NVML_ERROR_NOT_SUPPORTED = 3
_NVML_ERROR_NO_PERMISSION = 4
_NVML_ERROR_FUNCTION_NOT_FOUND = 13

_NVML_TEMPERATURE_GPU = 0
_NVML_TEMPERATURE_THRESHOLD_SLOWDOWN = 1
_NVML_CLOCK_SM = 1
_NVML_CLOCK_MEM = 2
_NVML_THERMAL_THROTTLE_MASK = 0x20 | 0x40
_NVML_POWER_THROTTLE_MASK = 0x04 | 0x80


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint32),
        ("bus", ctypes.c_uint32),
        ("device", ctypes.c_uint32),
        ("pciDeviceId", ctypes.c_uint32),
        ("pciSubSystemId", ctypes.c_uint32),
        ("busId", ctypes.c_char * 32),
    ]


def _normalize_pci_bus_id(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""
    parts = cleaned.split(":")
    if len(parts) == 3:
        try:
            domain = int(parts[0], 16)
            bus = int(parts[1], 16)
            dev_fn = parts[2].split(".")
            dev = int(dev_fn[0], 16)
            fn = int(dev_fn[1], 16) if len(dev_fn) > 1 else 0
            return f"{domain:08x}:{bus:02x}:{dev:02x}.{fn:x}"
        except ValueError:
            pass
    return cleaned


@dataclass
class _NvmlSnapshot:
    timestamp_s: float
    power_w: Optional[float]
    power_limit_w: Optional[float]
    power_limit_source: Optional[str]
    temp_c: Optional[int]
    sm_clock_mhz: Optional[int]
    mem_clock_mhz: Optional[int]
    throttle_mask: Optional[int]
    energy_mj: Optional[int]


def _load_nvml_library() -> ctypes.CDLL:
    if os.name == "nt":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        candidates = (
            str(sys_root / "System32" / "nvml.dll"),
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
            "nvml.dll",
        )
    else:
        candidates = (
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib64/libnvidia-ml.so.1",
        )

    last_err: Optional[Exception] = None
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load NVML shared library ({candidates}): {last_err}")


class NvmlMonitor:
    """Zero-dependency ctypes NVML reader matched by PCI bus ID."""

    def __init__(self, cuda_device_index: int, pci_bus_id: str) -> None:
        self._lib = _load_nvml_library()
        self._initialized = False
        self._device = ctypes.c_void_p()
        self._origin = time.perf_counter()

        self._configure_symbols()
        rc = self._lib.nvmlInit_v2()
        if rc != _NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit_v2 failed ({rc}): {self._err_str(rc)}")
        self._initialized = True

        try:
            count = ctypes.c_uint32(0)
            rc_cnt = self._lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
            if rc_cnt != _NVML_SUCCESS:
                raise RuntimeError(
                    f"nvmlDeviceGetCount_v2 failed ({rc_cnt}): {self._err_str(rc_cnt)}"
                )
            self._nvml_index = self._resolve_nvml_index(
                int(count.value), cuda_device_index, pci_bus_id
            )
            rc_h = self._lib.nvmlDeviceGetHandleByIndex_v2(
                ctypes.c_uint32(self._nvml_index), ctypes.byref(self._device)
            )
            if rc_h != _NVML_SUCCESS or not self._device.value:
                raise RuntimeError(
                    f"nvmlDeviceGetHandleByIndex_v2({self._nvml_index}) failed ({rc_h}): "
                    f"{self._err_str(rc_h)}"
                )
            self.temp_slowdown_c = self._query_temp_slowdown_c()
            self.power_bounds_w = self._query_power_bounds_w()
        except Exception:
            self.close()
            raise

    def _configure_symbols(self) -> None:
        lib = self._lib
        lib.nvmlInit_v2.argtypes = []
        lib.nvmlInit_v2.restype = ctypes.c_uint32

        lib.nvmlShutdown.argtypes = []
        lib.nvmlShutdown.restype = ctypes.c_uint32

        self._fn_err_str = getattr(lib, "nvmlErrorString", None)
        if self._fn_err_str is not None:
            self._fn_err_str.argtypes = [ctypes.c_uint32]
            self._fn_err_str.restype = ctypes.c_char_p

        lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        lib.nvmlDeviceGetCount_v2.restype = ctypes.c_uint32

        lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_uint32

        self._fn_pci_info = getattr(lib, "nvmlDeviceGetPciInfo_v3", None) or getattr(
            lib, "nvmlDeviceGetPciInfo_v2", None
        )
        if self._fn_pci_info is not None:
            self._fn_pci_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)]
            self._fn_pci_info.restype = ctypes.c_uint32

        lib.nvmlDeviceGetPowerUsage.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_uint32

        self._fn_mgmt_limit = getattr(lib, "nvmlDeviceGetPowerManagementLimit", None)
        if self._fn_mgmt_limit is not None:
            self._fn_mgmt_limit.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self._fn_mgmt_limit.restype = ctypes.c_uint32

        self._fn_enforced_limit = getattr(lib, "nvmlDeviceGetEnforcedPowerLimit", None)
        if self._fn_enforced_limit is not None:
            self._fn_enforced_limit.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self._fn_enforced_limit.restype = ctypes.c_uint32

        self._fn_limit_constraints = getattr(
            lib, "nvmlDeviceGetPowerManagementLimitConstraints", None
        )
        if self._fn_limit_constraints is not None:
            self._fn_limit_constraints.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self._fn_limit_constraints.restype = ctypes.c_uint32

        lib.nvmlDeviceGetTemperature.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.nvmlDeviceGetTemperature.restype = ctypes.c_uint32

        self._fn_temp_thresh = getattr(lib, "nvmlDeviceGetTemperatureThreshold", None)
        if self._fn_temp_thresh is not None:
            self._fn_temp_thresh.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self._fn_temp_thresh.restype = ctypes.c_uint32

        lib.nvmlDeviceGetClockInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.nvmlDeviceGetClockInfo.restype = ctypes.c_uint32

        self._fn_throttle = getattr(
            lib, "nvmlDeviceGetCurrentClocksEventReasons", None
        ) or getattr(lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        if self._fn_throttle is not None:
            self._fn_throttle.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self._fn_throttle.restype = ctypes.c_uint32

        self._fn_total_energy = getattr(
            lib, "nvmlDeviceGetTotalEnergyConsumption", None
        )
        if self._fn_total_energy is not None:
            self._fn_total_energy.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self._fn_total_energy.restype = ctypes.c_uint32

    def _err_str(self, rc: int) -> str:
        if self._fn_err_str is not None:
            raw = self._fn_err_str(ctypes.c_uint32(rc))
            if raw:
                return raw.decode("utf-8", errors="replace")
        return f"NVML code {rc}"

    def _resolve_nvml_index(
        self, count: int, cuda_index: int, cuda_pci_bus_id: str
    ) -> int:
        target_pci = _normalize_pci_bus_id(cuda_pci_bus_id)
        if not target_pci:
            if count == 1 and cuda_index == 0:
                return 0
            raise RuntimeError(
                f"CUDA device {cuda_index} has empty PCI bus ID and NVML sees {count} GPUs"
            )

        if self._fn_pci_info is None:
            raise RuntimeError(
                "NVML library lacks nvmlDeviceGetPciInfo_v3/_v2 to match CUDA PCI bus ID"
            )

        observed: list[str] = []
        for idx in range(count):
            dev = ctypes.c_void_p()
            rc_h = self._lib.nvmlDeviceGetHandleByIndex_v2(
                ctypes.c_uint32(idx), ctypes.byref(dev)
            )
            if rc_h != _NVML_SUCCESS or not dev.value:
                continue
            info = _NvmlPciInfo()
            rc_p = self._fn_pci_info(dev, ctypes.byref(info))
            if rc_p != _NVML_SUCCESS:
                continue
            bus_raw = info.busId or info.busIdLegacy
            if bus_raw:
                nvml_pci = _normalize_pci_bus_id(bus_raw.decode("utf-8", errors="replace"))
            else:
                nvml_pci = f"{info.domain:08x}:{info.bus:02x}:{info.device:02x}.0"
            observed.append(f"{idx}:{nvml_pci}")
            if nvml_pci == target_pci:
                return idx

        raise RuntimeError(
            f"No NVML device matched CUDA PCI bus ID '{target_pci}' "
            f"(NVML devices: {observed})"
        )

    def _classify_optional(self, op: str, rc: int, val: Any) -> Any:
        if rc == _NVML_SUCCESS:
            return val
        if rc in (
            _NVML_ERROR_NOT_SUPPORTED,
            _NVML_ERROR_NO_PERMISSION,
            _NVML_ERROR_FUNCTION_NOT_FOUND,
        ):
            return None
        raise RuntimeError(f"{op} failed ({rc}): {self._err_str(rc)}")

    def _query_temp_slowdown_c(self) -> Optional[int]:
        if self._fn_temp_thresh is None:
            return None
        thresh = ctypes.c_uint32(0)
        rc = self._fn_temp_thresh(
            self._device,
            ctypes.c_uint32(_NVML_TEMPERATURE_THRESHOLD_SLOWDOWN),
            ctypes.byref(thresh),
        )
        val = self._classify_optional(
            "nvmlDeviceGetTemperatureThreshold", rc, int(thresh.value)
        )
        if val is not None and 50 <= val <= 115:
            return val
        return None

    def _query_power_bounds_w(self) -> Optional[tuple[float, float]]:
        if self._fn_limit_constraints is None:
            return None
        min_mw = ctypes.c_uint32(0)
        max_mw = ctypes.c_uint32(0)
        rc = self._fn_limit_constraints(
            self._device, ctypes.byref(min_mw), ctypes.byref(max_mw)
        )
        res = self._classify_optional(
            "nvmlDeviceGetPowerManagementLimitConstraints",
            rc,
            (min_mw.value / 1000.0, max_mw.value / 1000.0),
        )
        if res is not None and res[1] >= res[0] and res[1] > 0.0:
            return res
        return None

    def _read_power_limit_w(self) -> tuple[Optional[float], Optional[str]]:
        if self._fn_mgmt_limit is not None:
            limit_mw = ctypes.c_uint32(0)
            rc = self._fn_mgmt_limit(self._device, ctypes.byref(limit_mw))
            val = self._classify_optional(
                "nvmlDeviceGetPowerManagementLimit", rc, limit_mw.value / 1000.0
            )
            if val is not None and val > 0.0:
                return val, "management"

        # Fallback to enforced limit when management limit returns NVML_ERROR_NOT_SUPPORTED
        # (observed on RTX 5080 Laptop GPU).
        if self._fn_enforced_limit is not None:
            limit_mw = ctypes.c_uint32(0)
            rc = self._fn_enforced_limit(self._device, ctypes.byref(limit_mw))
            val = self._classify_optional(
                "nvmlDeviceGetEnforcedPowerLimit", rc, limit_mw.value / 1000.0
            )
            if val is not None and val > 0.0:
                return val, "enforced"

        return None, None

    def _read_clock_mhz(self, clock_id: int, label: str) -> Optional[int]:
        raw = ctypes.c_uint32(0)
        rc = self._lib.nvmlDeviceGetClockInfo(
            self._device, ctypes.c_uint32(clock_id), ctypes.byref(raw)
        )
        return self._classify_optional(label, rc, int(raw.value))

    def snapshot(self) -> _NvmlSnapshot:
        pwr_mw = ctypes.c_uint32(0)
        rc_pwr = self._lib.nvmlDeviceGetPowerUsage(self._device, ctypes.byref(pwr_mw))
        power_w = self._classify_optional(
            "nvmlDeviceGetPowerUsage", rc_pwr, pwr_mw.value / 1000.0
        )

        power_limit_w, power_limit_source = self._read_power_limit_w()

        temp_raw = ctypes.c_uint32(0)
        rc_temp = self._lib.nvmlDeviceGetTemperature(
            self._device, ctypes.c_uint32(_NVML_TEMPERATURE_GPU), ctypes.byref(temp_raw)
        )
        temp_c = self._classify_optional(
            "nvmlDeviceGetTemperature", rc_temp, int(temp_raw.value)
        )

        sm_clock_mhz = self._read_clock_mhz(_NVML_CLOCK_SM, "nvmlDeviceGetClockInfo(SM)")
        mem_clock_mhz = self._read_clock_mhz(_NVML_CLOCK_MEM, "nvmlDeviceGetClockInfo(MEM)")

        throttle_mask: Optional[int] = None
        if self._fn_throttle is not None:
            reasons = ctypes.c_uint64(0)
            rc_th = self._fn_throttle(self._device, ctypes.byref(reasons))
            throttle_mask = self._classify_optional(
                "nvmlDeviceGetCurrentClocksEventReasons", rc_th, int(reasons.value)
            )

        energy_mj: Optional[int] = None
        if self._fn_total_energy is not None:
            energy_raw = ctypes.c_uint64(0)
            rc_en = self._fn_total_energy(self._device, ctypes.byref(energy_raw))
            energy_mj = self._classify_optional(
                "nvmlDeviceGetTotalEnergyConsumption", rc_en, int(energy_raw.value)
            )

        return _NvmlSnapshot(
            timestamp_s=time.perf_counter() - self._origin,
            power_w=power_w,
            power_limit_w=power_limit_w,
            power_limit_source=power_limit_source,
            temp_c=temp_c,
            sm_clock_mhz=sm_clock_mhz,
            mem_clock_mhz=mem_clock_mhz,
            throttle_mask=throttle_mask,
            energy_mj=energy_mj,
        )

    def start_window(self, interval_s: float = 0.025) -> _NvmlWindowSampler:
        return _NvmlWindowSampler(self, interval_s=interval_s)

    def close(self) -> None:
        if self._initialized:
            self._initialized = False
            self._lib.nvmlShutdown()

    def __enter__(self) -> NvmlMonitor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception as exc:
            warn_fn = getattr(warnings, "warn", None) if warnings is not None else None
            if warn_fn is not None:
                warn_fn(
                    f"NvmlMonitor.close() failed during __del__: {exc}",
                    ResourceWarning,
                    stacklevel=2,
                )


class _NvmlWindowSampler:
    """Background NVML sampler with trapezoidal integration and energy-counter wrap check."""

    def __init__(self, monitor: NvmlMonitor, interval_s: float = 0.025) -> None:
        self._monitor = monitor
        self._interval_s = max(0.005, float(interval_s))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._first_error: Optional[Exception] = None

        self._start_wall = time.perf_counter()
        s0 = monitor.snapshot()
        self._start_energy_mj = s0.energy_mj
        self._samples: list[_NvmlSnapshot] = [s0]

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            try:
                snap = self._monitor.snapshot()
            except Exception as exc:
                with self._lock:
                    if self._first_error is None:
                        self._first_error = exc
                break
            with self._lock:
                self._samples.append(snap)

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        self._thread.join()

        s_end = self._monitor.snapshot()
        duration_s = max(1e-6, time.perf_counter() - self._start_wall)

        with self._lock:
            if self._first_error is not None:
                raise self._first_error
            samples = list(self._samples)
        samples.append(s_end)

        trap_j = 0.0
        temp_dt_sum = 0.0
        temp_w_sum = 0.0
        clk_dt_sum = 0.0
        clk_w_sum = 0.0
        mem_clk_dt_sum = 0.0
        mem_clk_w_sum = 0.0

        for a, b in zip(samples, samples[1:]):
            dt = max(0.0, b.timestamp_s - a.timestamp_s)
            if a.power_w is not None and b.power_w is not None:
                trap_j += 0.5 * (a.power_w + b.power_w) * dt
            if a.temp_c is not None and b.temp_c is not None:
                temp_dt_sum += 0.5 * (a.temp_c + b.temp_c) * dt
                temp_w_sum += dt
            if a.sm_clock_mhz is not None and b.sm_clock_mhz is not None:
                clk_dt_sum += 0.5 * (a.sm_clock_mhz + b.sm_clock_mhz) * dt
                clk_w_sum += dt
            if a.mem_clock_mhz is not None and b.mem_clock_mhz is not None:
                mem_clk_dt_sum += 0.5 * (a.mem_clock_mhz + b.mem_clock_mhz) * dt
                mem_clk_w_sum += dt

        power_vals = [s.power_w for s in samples if s.power_w is not None]
        temp_vals = [s.temp_c for s in samples if s.temp_c is not None]
        sm_clk_vals = [s.sm_clock_mhz for s in samples if s.sm_clock_mhz is not None]
        mem_clk_vals = [s.mem_clock_mhz for s in samples if s.mem_clock_mhz is not None]
        limit_vals = [s.power_limit_w for s in samples if s.power_limit_w is not None]
        limit_src = next(
            (s.power_limit_source for s in samples if s.power_limit_source is not None),
            None,
        )

        peak_power_w = max(power_vals, default=0.0)
        max_limit_w = max(limit_vals, default=0.0)
        max_bounds_w = (
            self._monitor.power_bounds_w[1] if self._monitor.power_bounds_w else 0.0
        )
        max_temp_c = max(temp_vals, default=0)

        mean_temp_c = (
            temp_dt_sum / temp_w_sum
            if temp_w_sum > 0.0
            else (sum(temp_vals) / len(temp_vals) if temp_vals else 0.0)
        )
        mean_sm_clock_mhz = (
            clk_dt_sum / clk_w_sum
            if clk_w_sum > 0.0
            else (sum(sm_clk_vals) / len(sm_clk_vals) if sm_clk_vals else 0.0)
        )
        mean_mem_clock_mhz = (
            mem_clk_dt_sum / mem_clk_w_sum
            if mem_clk_w_sum > 0.0
            else (sum(mem_clk_vals) / len(mem_clk_vals) if mem_clk_vals else 0.0)
        )

        n_samples = len(samples)
        thermal_throttle_frac = (
            sum(
                1
                for s in samples
                if s.throttle_mask is not None
                and (s.throttle_mask & _NVML_THERMAL_THROTTLE_MASK) != 0
            )
            / n_samples
        )
        power_throttle_frac = (
            sum(
                1
                for s in samples
                if s.throttle_mask is not None
                and (s.throttle_mask & _NVML_POWER_THROTTLE_MASK) != 0
            )
            / n_samples
        )

        max_plausible_power_w = max(max_bounds_w, max_limit_w, peak_power_w, 1000.0)
        plausibility_cap_j = max_plausible_power_w * duration_s * 2.0

        hw_energy_j: Optional[float] = None
        hw_energy_valid = False
        end_energy_mj = samples[-1].energy_mj
        if self._start_energy_mj is not None and end_energy_mj is not None:
            delta_mj = (end_energy_mj - self._start_energy_mj) & 0xFFFFFFFFFFFFFFFF
            candidate_j = delta_mj / 1000.0
            if delta_mj > 0 and candidate_j <= plausibility_cap_j:
                hw_energy_j = candidate_j
                hw_energy_valid = True

        power_samples = len(power_vals)
        if power_samples == 0 and not hw_energy_valid:
            raise RuntimeError(
                f"No valid NVML power or hardware energy readings collected in window (samples={n_samples})"
            )

        use_counter = hw_energy_valid and (duration_s >= 1.0 or power_samples == 0)
        energy_j = hw_energy_j if (use_counter and hw_energy_j is not None) else trap_j
        energy_source = (
            "nvml_hardware_counter" if use_counter else "nvml_power_trapezoid"
        )

        return {
            "duration_s": duration_s,
            "energy_j": energy_j,
            "hw_energy_j": hw_energy_j,
            "hw_energy_valid": hw_energy_valid,
            "trap_energy_j": trap_j,
            "energy_source": energy_source,
            "mean_power_w": energy_j / duration_s,
            "peak_power_w": peak_power_w,
            "power_limit_w": limit_vals[-1] if limit_vals else None,
            "power_limit_source": limit_src,
            "mean_temp_c": mean_temp_c,
            "max_temp_c": max_temp_c,
            "temp_slowdown_c": self._monitor.temp_slowdown_c,
            "mean_sm_clock_mhz": mean_sm_clock_mhz,
            "mean_mem_clock_mhz": mean_mem_clock_mhz,
            "thermal_throttle_frac": thermal_throttle_frac,
            "power_throttle_frac": power_throttle_frac,
            "samples": n_samples,
            "power_samples": power_samples,
        }


class GPT2Block(nn.Module):
    def __init__(self, n_embd: int = 768, n_head: int = 12, eps: float = 1e-5) -> None:
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.eps = eps

        self.ln_1 = nn.LayerNorm(n_embd, eps=eps)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.ln_2 = nn.LayerNorm(n_embd, eps=eps)
        self.c_fc = nn.Linear(n_embd, 4 * n_embd)
        self.c_proj_mlp = nn.Linear(4 * n_embd, n_embd)

    def forward(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        h = F.layer_norm(x, (self.n_embd,), self.ln_1.weight, self.ln_1.bias, self.eps)
        q, k, v = (
            F.linear(h, self.c_attn.weight, self.c_attn.bias)
            .view(1, 1, 3, self.n_head, self.head_dim)
            .unbind(2)
        )
        q = q.transpose(1, 2)
        k_cache[:, :, pos : pos + 1, :].copy_(k.transpose(1, 2))
        v_cache[:, :, pos : pos + 1, :].copy_(v.transpose(1, 2))
        att = F.scaled_dot_product_attention(
            q,
            k_cache[:, :, : pos + 1, :],
            v_cache[:, :, : pos + 1, :],
            is_causal=False,
        )
        x = x + F.linear(
            att.transpose(1, 2).reshape(1, 1, self.n_embd),
            self.c_proj.weight,
            self.c_proj.bias,
        )
        h2 = F.layer_norm(x, (self.n_embd,), self.ln_2.weight, self.ln_2.bias, self.eps)
        mlp_h = F.gelu(F.linear(h2, self.c_fc.weight, self.c_fc.bias), approximate="tanh")
        return x + F.linear(mlp_h, self.c_proj_mlp.weight, self.c_proj_mlp.bias)


class GPT2Decoder(nn.Module):
    """Pure-PyTorch causal GPT-2 decoder (12 layers, 12 heads, 768 dim, 50257 vocab)."""

    def __init__(
        self,
        vocab_size: int = 50257,
        n_positions: int = 1024,
        n_embd: int = 768,
        n_head: int = 12,
        n_layer: int = 12,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(n_positions, n_embd)
        self.h = nn.ModuleList(
            [GPT2Block(n_embd=n_embd, n_head=n_head, eps=eps) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd, eps=eps)

    @torch.inference_mode()
    def decode_step(
        self,
        token_id: torch.Tensor,
        pos_id: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        x = self.wte(token_id) + self.wpe(pos_id)
        for layer_idx, block in enumerate(self.h):
            x = block(x, k_cache[layer_idx], v_cache[layer_idx], pos)
        x = F.layer_norm(x, (self.n_embd,), self.ln_f.weight, self.ln_f.bias, 1e-5)
        return F.linear(x, self.wte.weight)


def _find_gpt2_safetensors() -> Optional[Path]:
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--gpt2/snapshots/*/model.safetensors"
    )
    matches = sorted(glob.glob(pattern))
    for match in matches:
        p = Path(match)
        if p.is_file():
            return p
    return None


def _load_gpt2_from_safetensors(
    model: GPT2Decoder, path: Path, device: torch.device
) -> int:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len

        def read_tensor(key: str, transpose: bool = False) -> torch.Tensor:
            meta = header[key]
            dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
            start, end = meta["data_offsets"]
            buf = bytearray(end - start)
            f.seek(data_start + start)
            nread = f.readinto(buf)
            if nread != len(buf):
                raise IOError(f"Short read for tensor {key}: {nread} != {len(buf)}")
            t = torch.frombuffer(buf, dtype=dtype).reshape(meta["shape"])
            if transpose:
                t = t.t().contiguous()
            return t.to(device=device, dtype=torch.float16)

        loaded = 0
        with torch.no_grad():
            model.wte.weight.copy_(read_tensor("wte.weight"))
            model.wpe.weight.copy_(read_tensor("wpe.weight"))
            model.ln_f.weight.copy_(read_tensor("ln_f.weight"))
            model.ln_f.bias.copy_(read_tensor("ln_f.bias"))
            loaded += 4

            for i, blk in enumerate(model.h):
                p = f"h.{i}"
                blk.ln_1.weight.copy_(read_tensor(f"{p}.ln_1.weight"))
                blk.ln_1.bias.copy_(read_tensor(f"{p}.ln_1.bias"))
                blk.c_attn.weight.copy_(read_tensor(f"{p}.attn.c_attn.weight", transpose=True))
                blk.c_attn.bias.copy_(read_tensor(f"{p}.attn.c_attn.bias"))
                blk.c_proj.weight.copy_(read_tensor(f"{p}.attn.c_proj.weight", transpose=True))
                blk.c_proj.bias.copy_(read_tensor(f"{p}.attn.c_proj.bias"))
                blk.ln_2.weight.copy_(read_tensor(f"{p}.ln_2.weight"))
                blk.ln_2.bias.copy_(read_tensor(f"{p}.ln_2.bias"))
                blk.c_fc.weight.copy_(read_tensor(f"{p}.mlp.c_fc.weight", transpose=True))
                blk.c_fc.bias.copy_(read_tensor(f"{p}.mlp.c_fc.bias"))
                blk.c_proj_mlp.weight.copy_(
                    read_tensor(f"{p}.mlp.c_proj.weight", transpose=True)
                )
                blk.c_proj_mlp.bias.copy_(read_tensor(f"{p}.mlp.c_proj.bias"))
                loaded += 12

    return loaded


def build_gpt2_model(
    device: torch.device, use_untrained_weights: bool
) -> tuple[GPT2Decoder, str]:
    torch.manual_seed(42)
    model = GPT2Decoder().to(device=device, dtype=torch.float16)
    model.eval()
    if use_untrained_weights:
        return model, "untrained_random_init_fp16 (seeded=42)"

    st_path = _find_gpt2_safetensors()
    if st_path is None:
        raise FileNotFoundError(
            "Local pretrained GPT-2 safetensors were not found under "
            "`~/.cache/huggingface/hub/models--gpt2/snapshots/*/model.safetensors`. "
            "Download GPT-2 safetensors or pass `--untrained-weights` explicitly to run with "
            "seeded random-initialized FP16 weights."
        )
    n_loaded = _load_gpt2_from_safetensors(model, st_path, device)
    return model, f"pretrained_safetensors ({n_loaded} tensors from {st_path.name})"


class BackgroundTrainer(nn.Module):
    """Compute-bound FP16 MLP training workload that saturates GPU SMs."""

    def __init__(self, width: int = 4096) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def _sync_streams(*streams: Any) -> None:
    """Synchronize the given streams via per-stream CUDA events (no global device sync)."""
    end_events: list[torch.cuda.Event] = []
    for stream in streams:
        ev = torch.cuda.Event()
        ev.record(stream)
        end_events.append(ev)
    for ev in end_events:
        ev.synchronize()


def verify_corunning_smid_compliance(
    urgent_stream: Any,
    bg_stream: Any,
    expected_urgent_sms: int,
    expected_bg_sms: int,
    device: torch.device,
    sliced: bool,
) -> tuple[set[int], set[int]]:
    """Launch PyTorch cuBLAS + cuDNN kernels concurrently with %smid probes on both streams."""
    n_blocks = 256
    spin_cycles = 3_000_000

    a_u = torch.randn(256, 1024, device=device, dtype=torch.float16)
    w_u = torch.randn(1024, 1024, device=device, dtype=torch.float16)
    img_u = torch.randn(8, 32, 32, 32, device=device, dtype=torch.float16)
    flt_u = torch.randn(64, 32, 3, 3, device=device, dtype=torch.float16)

    a_b = torch.randn(512, 2048, device=device, dtype=torch.float16)
    w_b = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    img_b = torch.randn(16, 64, 32, 32, device=device, dtype=torch.float16)
    flt_b = torch.randn(128, 64, 3, 3, device=device, dtype=torch.float16)

    # Warm up cuBLAS and cuDNN handles on each fixed stream first.
    with torch.cuda.stream(urgent_stream):
        _ = F.linear(a_u, w_u)
        _ = F.conv2d(img_u, flt_u, padding=1)
    with torch.cuda.stream(bg_stream):
        _ = F.linear(a_b, w_b)
        _ = F.conv2d(img_b, flt_b, padding=1)
    _sync_streams(urgent_stream, bg_stream)

    d_u = coreweir.malloc(n_blocks * 4)
    d_b = coreweir.malloc(n_blocks * 4)
    try:
        coreweir.memset_i32(d_u, -99, n_blocks)
        coreweir.memset_i32(d_b, -99, n_blocks)

        with torch.cuda.stream(urgent_stream):
            _ = F.linear(a_u, w_u)
            _ = F.conv2d(img_u, flt_u, padding=1)
            coreweir.launch_probe_smids(
                urgent_stream.cuda_stream, d_u, n_blocks, n_blocks, spin_cycles
            )
        with torch.cuda.stream(bg_stream):
            _ = F.linear(a_b, w_b)
            _ = F.conv2d(img_b, flt_b, padding=1)
            coreweir.launch_probe_smids(
                bg_stream.cuda_stream, d_b, n_blocks, n_blocks, spin_cycles
            )

        _sync_streams(urgent_stream, bg_stream)

        u_raw = coreweir.memcpy_d2h_i32(d_u, n_blocks)
        b_raw = coreweir.memcpy_d2h_i32(d_b, n_blocks)
    finally:
        coreweir.free(d_u)
        coreweir.free(d_b)

    if any(v < 0 for v in u_raw) or any(v < 0 for v in b_raw):
        raise RuntimeError("SM migration or incomplete probe detected during cuBLAS/cuDNN probe")

    u_smids = set(u_raw)
    b_smids = set(b_raw)

    if sliced:
        assert len(u_smids) <= expected_urgent_sms, (
            f"Urgent SMs {len(u_smids)} exceeded Green Context cap {expected_urgent_sms}"
        )
        assert len(b_smids) <= expected_bg_sms, (
            f"BG SMs {len(b_smids)} exceeded Green Context cap {expected_bg_sms}"
        )
        assert u_smids.isdisjoint(b_smids), (
            f"Urgent and BG SMs collided under SLICE ON: {sorted(u_smids & b_smids)}"
        )

    return u_smids, b_smids


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile over a pre-sorted list (q in [0.0, 1.0]), matching Rust percentile_sorted."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    q_clamped = max(0.0, min(1.0, float(q)))
    pos = q_clamped * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if hi == lo:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def run_arm(
    label: str,
    urgent_model: GPT2Decoder,
    bg_model: BackgroundTrainer,
    bg_opt: torch.optim.Optimizer,
    bx: torch.Tensor,
    by: torch.Tensor,
    urgent_stream: Any,
    bg_stream: Any,
    steps: int,
    warmup_steps: int,
    max_ctx: int,
    device: torch.device,
    nvml_monitor: NvmlMonitor,
    adaptive_scheduling: bool = False,
) -> dict[str, Any]:
    k_cache = torch.zeros(
        urgent_model.n_layer, 1, urgent_model.n_head, max_ctx, 64,
        device=device, dtype=torch.float16,
    )
    v_cache = torch.zeros_like(k_cache)
    token_id = torch.tensor([[50256]], device=device, dtype=torch.long)
    pos_tensors = [torch.tensor([[p]], device=device, dtype=torch.long) for p in range(max_ctx)]

    def bg_step() -> None:
        bg_opt.zero_grad(set_to_none=True)
        out = bg_model(bx)
        loss = F.mse_loss(out, by)
        loss.backward()
        bg_opt.step()

    # Warm up both fixed streams so cuBLAS workspaces and allocator pools stabilize.
    for i in range(warmup_steps):
        pos = i % max_ctx
        with torch.cuda.stream(bg_stream):
            bg_step()
        with torch.cuda.stream(urgent_stream):
            _ = urgent_model.decode_step(token_id, pos_tensors[pos], k_cache, v_cache, pos)
    _sync_streams(urgent_stream, bg_stream)

    u_starts = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    u_ends = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    bg_ring: deque[torch.cuda.Event] = deque()
    bg_ring_depth = 3
    bg_steps = 0
    deferred_steps = 0
    request_latencies_ms = []

    def enqueue_background() -> None:
        nonlocal bg_steps
        with torch.cuda.stream(bg_stream):
            bg_step()
            ev = torch.cuda.Event()
            ev.record(bg_stream)
            bg_ring.append(ev)
        bg_steps += 1

    sampler = nvml_monitor.start_window(interval_s=0.025)
    t0 = time.perf_counter()

    # Give both schedulers the same initial training backlog.
    for _ in range(bg_ring_depth):
        enqueue_background()

    early_check_step = 1000 if steps >= 1000 else max(1, steps // 2)
    mem_reserved_early = 0
    mem_reserved_final = 0

    for step in range(1, steps + 1):
        request_start = time.perf_counter()
        if len(bg_ring) >= bg_ring_depth:
            if adaptive_scheduling:
                if bg_ring[0].query():
                    bg_ring.popleft()
            else:
                bg_ring.popleft().synchronize()
        if len(bg_ring) < bg_ring_depth:
            enqueue_background()
        else:
            deferred_steps += 1

        pos = (step - 1) % max_ctx
        with torch.cuda.stream(urgent_stream):
            u_starts[step - 1].record(urgent_stream)
            _ = urgent_model.decode_step(token_id, pos_tensors[pos], k_cache, v_cache, pos)
            u_ends[step - 1].record(urgent_stream)
        u_ends[step - 1].synchronize()
        request_latencies_ms.append((time.perf_counter() - request_start) * 1000)

        if step == early_check_step:
            mem_reserved_early = int(torch.cuda.memory_reserved(device))

    # Match the baseline work count and include deferred work in the energy window.
    for _ in range(deferred_steps):
        if len(bg_ring) >= bg_ring_depth:
            bg_ring.popleft().synchronize()
        enqueue_background()
    # Drain both streams via per-stream events before stopping NVML sampler so tail GPU energy is captured.
    _sync_streams(urgent_stream, bg_stream)
    wall_s = time.perf_counter() - t0
    nvml_window = sampler.stop()
    mem_reserved_final = int(torch.cuda.memory_reserved(device))

    latencies_ms = sorted(s.elapsed_time(e) for s, e in zip(u_starts, u_ends))
    mem_delta_bytes = mem_reserved_final - mem_reserved_early
    assert abs(mem_delta_bytes) <= 2 * 1024 * 1024, (
        f"{label}: reserved memory drifted by {mem_delta_bytes} bytes "
        f"(step {early_check_step}: {mem_reserved_early}, step {steps}: {mem_reserved_final})"
    )

    return {
        "label": label,
        "steps": steps,
        "wall_s": wall_s,
        "bg_steps": bg_steps,
        "deferred_steps": deferred_steps,
        "bg_steps_per_s": bg_steps / wall_s,
        "request_p99_ms": _percentile(sorted(request_latencies_ms), 0.99),
        "u_p50_ms": _percentile(latencies_ms, 0.50),
        "u_p95_ms": _percentile(latencies_ms, 0.95),
        "u_p99_ms": _percentile(latencies_ms, 0.99),
        "early_check_step": early_check_step,
        "mem_reserved_early": mem_reserved_early,
        "mem_reserved_final": mem_reserved_final,
        "mem_delta_bytes": mem_delta_bytes,
        "nvml": nvml_window,
    }


def _format_arm_line(tag: str, res: dict[str, Any], steps: int) -> str:
    return (
        f"[{tag}] wall={res['wall_s']:.2f}s | bg={res['bg_steps']} completed, "
        f"{res['deferred_steps']} deferred ({res['bg_steps_per_s']:.2f} steps/s) | "
        f"{res['nvml']['energy_j'] / steps:.3f} J/decode at matched training work | "
        f"request p99={res['request_p99_ms']:.3f} ms | "
        f"GPU decode p50={res['u_p50_ms']:.3f} ms p95={res['u_p95_ms']:.3f} ms "
        f"p99={res['u_p99_ms']:.3f} ms | "
        f"reserved@{res['early_check_step']}={res['mem_reserved_early'] / (1024**2):.2f} MiB -> "
        f"reserved@{steps}={res['mem_reserved_final'] / (1024**2):.2f} MiB "
        f"(delta={res['mem_delta_bytes']} B)"
    )


def _format_nvml_line(tag: str, nvml_win: dict[str, Any]) -> str:
    limit_str = (
        f"{nvml_win['power_limit_w']:.1f}W({nvml_win['power_limit_source']})"
        if nvml_win["power_limit_w"] is not None
        else "N/A"
    )
    return (
        f"[NVML {tag}] power={nvml_win['mean_power_w']:.2f}W "
        f"(peak={nvml_win['peak_power_w']:.2f}W, limit={limit_str}) | "
        f"energy={nvml_win['energy_j']:.2f}J ({nvml_win['energy_source']}) | "
        f"sampled power integral={nvml_win['trap_energy_j']:.2f}J | "
        f"sm_clk={nvml_win['mean_sm_clock_mhz']:.0f} MHz | "
        f"temp={nvml_win['mean_temp_c']:.1f}C (max={nvml_win['max_temp_c']}C, "
        f"slowdown={nvml_win['temp_slowdown_c']}C) | "
        f"samples={nvml_win['samples']}"
    )


def main() -> int:
    """Run SLICE OFF vs SLICE ON dual-workload arms and print latency/throughput/memory/NVML metrics."""
    parser = _build_parser()
    args = _validate_args(parser, parser.parse_args())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for dual_workload_demo.py (torch.cuda.is_available() is False). "
            "Check GPU visibility with `cargo run -- doctor` and install a CUDA-enabled PyTorch build."
        )

    device_count = torch.cuda.device_count()
    if args.device >= device_count:
        raise RuntimeError(
            f"CUDA device ordinal {args.device} out of range (visible CUDA devices: {device_count}). "
            "Pass --device 0 or inspect visible devices with `cargo run -- doctor`."
        )

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    sm_info = coreweir.query_sm_info(args.device)
    caps = coreweir.query_capabilities(args.device)
    if not caps["supports_green_ctx"]:
        raise RuntimeError(
            "GPU/driver does not support CUDA Green Contexts (requires NVIDIA driver >= 12.4 and Ampere+ GPU). "
            "Run `cargo run -- doctor` to inspect device capabilities."
        )

    urgent_model, weight_source = build_gpt2_model(
        device, use_untrained_weights=args.untrained_weights
    )
    torch.manual_seed(7)
    bg_model = BackgroundTrainer(width=4096).to(device=device, dtype=torch.float16)
    bg_opt = torch.optim.SGD(bg_model.parameters(), lr=1e-4)
    bx = torch.randn(args.bg_batch, 4096, device=device, dtype=torch.float16)
    by = torch.randn(args.bg_batch, 4096, device=device, dtype=torch.float16)

    with NvmlMonitor(args.device, caps["pci_bus_id"]) as nvml_monitor:
        print("=== CoreWeir PyTorch Dual-Workload Demo ===")
        print(
            f"GPU[{args.device}]: {sm_info['name']} ({sm_info['total_sms']} SMs, "
            f"CC {sm_info['cc_major']}.{sm_info['cc_minor']}, balanced_wq={caps['supports_balanced_wq']}, "
            f"pci={caps['pci_bus_id']})"
        )
        print(f"Urgent model: GPT-2 12L/12H/768D KV-cache FP16 [{weight_source}]")
        print(f"Background model: FP16 4096x4096 MLP training (batch={args.bg_batch}, SGD)")
        print(f"Steps per arm: {args.steps}, target urgent SMs: {args.urgent_sms}\n")

        # Arm A: SLICE OFF — two standard PyTorch streams created once and never swapped.
        off_urgent = torch.cuda.Stream(device=args.device)
        off_bg = torch.cuda.Stream(device=args.device)
        off_u_sm, off_b_sm = verify_corunning_smid_compliance(
            off_urgent,
            off_bg,
            sm_info["total_sms"],
            sm_info["total_sms"],
            device,
            sliced=False,
        )
        print(
            f"[%smid probe SLICE OFF] urgent_sms={len(off_u_sm)} bg_sms={len(off_b_sm)} "
            f"overlap={len(off_u_sm & off_b_sm)} disjoint={off_u_sm.isdisjoint(off_b_sm)}"
        )
        res_off = run_arm(
            "SLICE OFF",
            urgent_model,
            bg_model,
            bg_opt,
            bx,
            by,
            off_urgent,
            off_bg,
            steps=args.steps,
            warmup_steps=args.warmup,
            max_ctx=args.max_ctx,
            device=device,
            nvml_monitor=nvml_monitor,
            adaptive_scheduling=args.adaptive_scheduling,
        )
        print(_format_arm_line("SLICE OFF", res_off, args.steps))
        print(_format_nvml_line("SLICE OFF", res_off["nvml"]) + "\n")

        # Arm B: SLICE ON — fixed Green Context ExternalStreams created once and never swapped.
        with coreweir.GreenContextSplit(
            device=args.device,
            urgent_sms=args.urgent_sms,
            ignore_coscheduling=False,
            enable_balanced_wq=True,
        ) as split:
            on_urgent, on_bg = split.to_pytorch_streams(torch)
            on_u_sm, on_b_sm = verify_corunning_smid_compliance(
                on_urgent,
                on_bg,
                split.urgent_sms,
                split.bg_sms,
                device,
                sliced=True,
            )
            print(
                f"[%smid probe SLICE ON ] split=({split.urgent_sms}u, {split.bg_sms}b) "
                f"observed_u={len(on_u_sm)} observed_b={len(on_b_sm)} "
                f"overlap={len(on_u_sm & on_b_sm)} disjoint={on_u_sm.isdisjoint(on_b_sm)} [COMPLIANT]"
            )
            res_on = run_arm(
                "SLICE ON",
                urgent_model,
                bg_model,
                bg_opt,
                bx,
                by,
                on_urgent,
                on_bg,
                steps=args.steps,
                warmup_steps=args.warmup,
                max_ctx=args.max_ctx,
                device=device,
                nvml_monitor=nvml_monitor,
                adaptive_scheduling=args.adaptive_scheduling,
            )

        bg_retention_pct = 100.0 * res_on["bg_steps_per_s"] / res_off["bg_steps_per_s"]
        p99_speedup = res_off["u_p99_ms"] / res_on["u_p99_ms"]
        print(_format_arm_line("SLICE ON ", res_on, args.steps))
        print(_format_nvml_line("SLICE ON ", res_on["nvml"]) + "\n")
        print("=== Summary ===")
        print(
            f"Urgent p50: {res_off['u_p50_ms']:.3f} ms (OFF) -> {res_on['u_p50_ms']:.3f} ms (ON) | "
            f"p95: {res_off['u_p95_ms']:.3f} ms -> {res_on['u_p95_ms']:.3f} ms | "
            f"p99: {res_off['u_p99_ms']:.3f} ms -> {res_on['u_p99_ms']:.3f} ms ({p99_speedup:.2f}x speedup)"
        )
        print(
            f"Background throughput: {res_off['bg_steps_per_s']:.2f} -> "
            f"{res_on['bg_steps_per_s']:.2f} steps/s ({bg_retention_pct:.1f}% retained)"
        )
        print(
            f"Power / Energy: {res_off['nvml']['mean_power_w']:.2f}W / {res_off['nvml']['energy_j']:.2f}J (OFF) -> "
            f"{res_on['nvml']['mean_power_w']:.2f}W / {res_on['nvml']['energy_j']:.2f}J (ON)"
        )
        print(
            f"Memory reserved flat: OFF delta={res_off['mem_delta_bytes']} B, "
            f"ON delta={res_on['mem_delta_bytes']} B"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, coreweir.CoreWeirError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)

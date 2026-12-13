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
import random
import struct
import sys
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request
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
        "--scheduler",
        choices=("blocking", "defer", "gap-predict"),
        default=None,
        help=(
            "Background training admission policy: "
            "'blocking' (fixed ring backpressure), "
            "'defer' (non-blocking poll, drain tail), or "
            "'gap-predict' (rolling-quantile idle-gap predictor)"
        ),
    )
    parser.add_argument(
        "--adaptive-scheduling",
        action="store_true",
        help="Deprecated alias for --scheduler defer",
    )
    parser.add_argument(
        "--arrival-trace",
        choices=("closed-loop", "periodic", "bursty"),
        default="closed-loop",
        help="Urgent decode arrival schedule (use periodic or bursty to evaluate gap-predict)",
    )
    parser.add_argument(
        "--arrival-period-ms",
        type=float,
        default=15.0,
        help="Mean inter-arrival period in milliseconds for periodic/bursty arrival traces (> 0)",
    )
    parser.add_argument(
        "--desktop-control-url",
        type=str,
        default=None,
        help="Optional loopback URL of coreweir-desktop --control-port bridge (e.g. http://127.0.0.1:7879)",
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
    if not math.isfinite(args.arrival_period_ms) or args.arrival_period_ms <= 0.0:
        parser.error("--arrival-period-ms must be finite and > 0")
    if args.adaptive_scheduling and args.scheduler not in (None, "defer"):
        parser.error("--adaptive-scheduling conflicts with --scheduler " + str(args.scheduler))
    if args.scheduler is None:
        args.scheduler = "defer" if args.adaptive_scheduling else "blocking"
    if args.desktop_control_url is not None:
        parsed = urllib.parse.urlparse(args.desktop_control_url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            parser.error(
                "--desktop-control-url must be a loopback http:// URL "
                "(127.0.0.1, localhost, or ::1)"
            )
    return args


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


def _build_arrival_gaps_ms(
    steps: int, trace: str, period_ms: float, seed: int = 7
) -> Optional[list[float]]:
    """Returns deterministic per-step inter-arrival gaps (ms), or None for closed-loop."""
    if trace == "closed-loop":
        return None
    if trace == "periodic":
        return [float(period_ms)] * steps
    if trace == "bursty":
        rng = random.Random(seed)
        # Alternating 4-step tight bursts and 1 quiet gap whose mean equals `period_ms`.
        burst_gap = period_ms * 0.35
        quiet_gap = period_ms * 3.60
        gaps: list[float] = []
        for idx in range(steps):
            base = quiet_gap if (idx % 5 == 4) else burst_gap
            jitter = rng.uniform(0.90, 1.10)
            gaps.append(max(0.1, base * jitter))
        return gaps
    raise ValueError(f"Unsupported arrival trace: {trace}")


class GapPredictor:
    """Rolling-quantile Usable GPU Gap Predictor with strict host vs. CUDA-event clock separation.

    Host-clock idle gaps (`observe_idle_gap_ms`) are compared only against CUDA-event
    background step durations (`observe_bg_duration_ms`) plus an adaptive safety margin.
    Timestamps from different clock domains are never subtracted from each other.
    """

    def __init__(
        self,
        window: int = 48,
        min_samples: int = 4,
        gap_quantile: float = 0.10,
        bg_quantile: float = 0.90,
        base_margin_ms: float = 0.5,
    ) -> None:
        self._gaps_ms: deque[float] = deque(maxlen=max(8, int(window)))
        self._bg_ms: deque[float] = deque(maxlen=max(8, int(window)))
        self._recent_outcomes: deque[bool] = deque(maxlen=32)
        self._min_samples = max(1, int(min_samples))
        self._gap_q = float(gap_quantile)
        self._bg_q = float(bg_quantile)
        self._base_margin_ms = max(0.0, float(base_margin_ms))
        self.admits: int = 0
        self.defers: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self._miss_streak: int = 0

    def observe_idle_gap_ms(self, gap_ms: float) -> None:
        if math.isfinite(gap_ms) and gap_ms >= 0.0:
            self._gaps_ms.append(float(gap_ms))

    def observe_bg_duration_ms(self, dur_ms: float) -> None:
        if math.isfinite(dur_ms) and dur_ms > 0.0:
            self._bg_ms.append(float(dur_ms))

    def record_outcome(self, finished_before_next_urgent: bool) -> None:
        self._recent_outcomes.append(bool(finished_before_next_urgent))
        if finished_before_next_urgent:
            self.hits += 1
            self._miss_streak = 0
        else:
            self.misses += 1
            self._miss_streak = min(self._miss_streak + 1, 6)

    def predicted_gap_ms(self) -> Optional[float]:
        if len(self._gaps_ms) < self._min_samples:
            return None
        return _percentile(sorted(self._gaps_ms), self._gap_q)

    def predicted_bg_ms(self) -> Optional[float]:
        if len(self._bg_ms) < self._min_samples:
            return None
        return _percentile(sorted(self._bg_ms), self._bg_q)

    def _safety_multiplier(self) -> float:
        miss_rate = (
            sum(1 for ok in self._recent_outcomes if not ok) / len(self._recent_outcomes)
            if self._recent_outcomes
            else 0.0
        )
        mult = 1.0
        if miss_rate > 0.15:
            mult += min(2.0, (miss_rate - 0.15) * 4.0)
        if self._miss_streak > 0:
            mult += 0.25 * min(self._miss_streak, 4)
        return mult

    def should_admit(self, in_flight: int, max_depth: int) -> bool:
        if in_flight >= max_depth:
            self.defers += 1
            return False

        pred_gap = self.predicted_gap_ms()
        pred_bg = self.predicted_bg_ms()
        if pred_gap is None or pred_bg is None:
            # Conservative calibration warmup: allow at most 1 background step in flight.
            if in_flight == 0:
                self.admits += 1
                return True
            self.defers += 1
            return False

        mult = self._safety_multiplier()
        estimated_need_ms = (in_flight + 1) * pred_bg * mult + self._base_margin_ms
        if estimated_need_ms <= pred_gap:
            self.admits += 1
            return True
        self.defers += 1
        return False


class _DesktopBridgeClient:
    """Zero-dependency loopback HTTP client for `coreweir-desktop --control-port`."""

    def __init__(self, base_url: str, workload_id: str, timeout_s: float = 0.5) -> None:
        self._base = base_url.rstrip("/")
        self._workload_id = workload_id
        self._timeout_s = max(0.05, float(timeout_s))
        # Bypass OS/env HTTP proxies for loopback bridge traffic.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._warned = False

    def _warn_once(self, op: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            print(
                f"[desktop-bridge] {op} failed ({exc}); continuing offline",
                file=sys.stderr,
            )

    def fetch_policy(self) -> Optional[dict[str, Any]]:
        req = urllib.request.Request(f"{self._base}/api/policy", method="GET")
        try:
            with self._opener.open(req, timeout=self._timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            self._warn_once("GET /api/policy", exc)
            return None

    def report_observation(
        self,
        latencies_ms: list[float],
        urgent_ops_completed: int,
        bg_progress: float,
        energy_j: float,
        duration_s: float,
    ) -> Optional[dict[str, Any]]:
        max_samples = 512
        if len(latencies_ms) > max_samples:
            step = len(latencies_ms) / max_samples
            sampled = [float(latencies_ms[int(i * step)]) for i in range(max_samples)]
        else:
            sampled = [float(x) for x in latencies_ms]
        payload = json.dumps(
            {
                "workload_id": self._workload_id,
                "latencies_ms": sampled,
                "urgent_ops_completed": int(urgent_ops_completed),
                "bg_progress": float(bg_progress),
                "energy_j": max(0.0, float(energy_j)),
                "duration_s": max(1e-6, float(duration_s)),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base}/api/observe",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self._timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            self._warn_once("POST /api/observe", exc)
            return None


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

# NVML constants matching src/nvml/live.rs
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
_NVML_FI_DEV_POWER_INSTANT = 186
_NVML_VALUE_TYPE_DOUBLE = 0
_NVML_VALUE_TYPE_UNSIGNED_INT = 1
_NVML_VALUE_TYPE_UNSIGNED_LONG = 2
_NVML_VALUE_TYPE_UNSIGNED_LONG_LONG = 3


class _NvmlValue(ctypes.Union):
    _fields_ = [
        ("dVal", ctypes.c_double),
        ("uiVal", ctypes.c_uint32),
        ("ulVal", ctypes.c_ulong),
        ("ullVal", ctypes.c_uint64),
        ("sllVal", ctypes.c_int64),
        ("siVal", ctypes.c_int32),
    ]


class _NvmlFieldValue(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint32),
        ("scopeId", ctypes.c_uint32),
        ("timestamp", ctypes.c_int64),
        ("latencyUsec", ctypes.c_int64),
        ("valueType", ctypes.c_uint32),
        ("nvmlReturn", ctypes.c_uint32),
        ("value", _NvmlValue),
    ]


assert ctypes.sizeof(_NvmlFieldValue) == 40, (
    f"_NvmlFieldValue ABI size mismatch: expected 40, got {ctypes.sizeof(_NvmlFieldValue)}"
)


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

        self._fn_field_values = getattr(lib, "nvmlDeviceGetFieldValues", None)
        if self._fn_field_values is not None:
            self._fn_field_values.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(_NvmlFieldValue),
            ]
            self._fn_field_values.restype = ctypes.c_uint32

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

    def _read_instant_power_w(self) -> Optional[float]:
        if self._fn_field_values is None:
            return None
        fv = _NvmlFieldValue()
        fv.fieldId = _NVML_FI_DEV_POWER_INSTANT
        fv.scopeId = 0
        rc = self._fn_field_values(self._device, 1, ctypes.byref(fv))
        if rc != _NVML_SUCCESS or fv.nvmlReturn != _NVML_SUCCESS:
            return None
        if fv.valueType == _NVML_VALUE_TYPE_UNSIGNED_INT:
            mw = float(fv.value.uiVal)
        elif fv.valueType == _NVML_VALUE_TYPE_UNSIGNED_LONG:
            mw = float(fv.value.ulVal)
        elif fv.valueType == _NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
            mw = float(fv.value.ullVal)
        elif fv.valueType == _NVML_VALUE_TYPE_DOUBLE:
            mw = float(fv.value.dVal)
        else:
            return None
        return (mw / 1000.0) if (math.isfinite(mw) and mw > 0.0) else None

    def snapshot(self) -> _NvmlSnapshot:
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

        # Read instantaneous power, hardware energy counter, and timestamp together
        # so trapezoidal and counter windows stay aligned.
        power_w = self._read_instant_power_w()
        if power_w is None:
            pwr_mw = ctypes.c_uint32(0)
            rc_pwr = self._lib.nvmlDeviceGetPowerUsage(self._device, ctypes.byref(pwr_mw))
            power_w = self._classify_optional(
                "nvmlDeviceGetPowerUsage", rc_pwr, pwr_mw.value / 1000.0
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

        with self._lock:
            if self._first_error is not None:
                raise self._first_error
            samples = list(self._samples)
        samples.append(s_end)
        # Align duration_s strictly to the first and final snapshot timestamps so
        # hw_energy_j / duration_s and trap_energy_j span the exact same interval.
        duration_s = max(1e-6, samples[-1].timestamp_s - samples[0].timestamp_s)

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

        max_plausible_power_w = max(max_bounds_w, max_limit_w, peak_power_w, 250.0)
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

        energy_discrepancy_pct: Optional[float] = None
        if hw_energy_valid and hw_energy_j is not None and trap_j > 1e-6:
            energy_discrepancy_pct = (
                abs(hw_energy_j - trap_j) / max(hw_energy_j, trap_j)
            ) * 100.0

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
            "energy_discrepancy_pct": energy_discrepancy_pct,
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
    scheduler: Optional[str] = None,
    arrival_trace: str = "closed-loop",
    arrival_period_ms: float = 15.0,
) -> dict[str, Any]:
    active_scheduler = scheduler or ("defer" if adaptive_scheduling else "blocking")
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
    # Store paired (start_ev, end_ev) when gap-predict needs CUDA-event background durations.
    track_bg_timing = active_scheduler == "gap-predict"
    bg_ring: deque[tuple[Optional[torch.cuda.Event], torch.cuda.Event]] = deque()
    bg_ring_depth = 3
    bg_steps = 0
    in_window_bg_steps = 0
    deferred_steps = 0
    request_latencies_ms: list[float] = []
    bg_sync_wait_ms: list[float] = []
    predictor = GapPredictor() if track_bg_timing else None
    arrival_gaps_ms = _build_arrival_gaps_ms(steps, arrival_trace, arrival_period_ms)

    def enqueue_background(in_window: bool) -> None:
        nonlocal bg_steps, in_window_bg_steps
        with torch.cuda.stream(bg_stream):
            s_ev = torch.cuda.Event(enable_timing=True) if track_bg_timing else None
            e_ev = torch.cuda.Event(enable_timing=track_bg_timing)
            if s_ev is not None:
                s_ev.record(bg_stream)
            bg_step()
            e_ev.record(bg_stream)
            bg_ring.append((s_ev, e_ev))
        bg_steps += 1
        if in_window:
            in_window_bg_steps += 1

    def reap_completed_bg() -> int:
        reaped = 0
        while bg_ring and bg_ring[0][1].query():
            s_ev, e_ev = bg_ring.popleft()
            reaped += 1
            if predictor is not None and s_ev is not None:
                predictor.observe_bg_duration_ms(float(s_ev.elapsed_time(e_ev)))
        return reaped

    sampler = nvml_monitor.start_window(interval_s=0.025)
    t0 = time.perf_counter()

    # Give blocking/defer the initial ring backlog; gap-predict starts clean before step 1
    # and accounts for the same total target training work (`steps + bg_ring_depth`).
    initial_backlog = 0 if active_scheduler == "gap-predict" else bg_ring_depth
    deferred_steps = bg_ring_depth - initial_backlog
    for _ in range(initial_backlog):
        enqueue_background(in_window=True)

    early_check_step = 1000 if steps >= 1000 else max(1, steps // 2)
    mem_reserved_early = 0
    mem_reserved_final = 0
    prev_decode_end_t = time.perf_counter()
    next_arrival_t = prev_decode_end_t
    last_step_admitted_bg = False

    for step in range(1, steps + 1):
        if arrival_gaps_ms is not None:
            next_arrival_t += arrival_gaps_ms[step - 1] / 1000.0
            sleep_s = next_arrival_t - time.perf_counter()
            if sleep_s > 0.0005:
                time.sleep(sleep_s)
            arrival_t = time.perf_counter()
        else:
            arrival_t = time.perf_counter()

        idle_gap_ms = max(0.0, (arrival_t - prev_decode_end_t) * 1000.0)

        # Keep background queue sync wait strictly separate from urgent decode wall time.
        sync_t0 = time.perf_counter()
        if active_scheduler == "blocking":
            if len(bg_ring) >= bg_ring_depth:
                _, oldest_end = bg_ring.popleft()
                oldest_end.synchronize()
            enqueue_background(in_window=True)
        elif active_scheduler == "defer":
            if len(bg_ring) >= bg_ring_depth and bg_ring[0][1].query():
                bg_ring.popleft()
            if len(bg_ring) < bg_ring_depth:
                enqueue_background(in_window=True)
            else:
                deferred_steps += 1
        else:
            assert predictor is not None
            reap_completed_bg()
            if last_step_admitted_bg:
                predictor.record_outcome(len(bg_ring) == 0)
            if step > 1:
                predictor.observe_idle_gap_ms(idle_gap_ms)
        bg_sync_wait_ms.append((time.perf_counter() - sync_t0) * 1000.0)

        decode_wall_start = time.perf_counter()
        pos = (step - 1) % max_ctx
        with torch.cuda.stream(urgent_stream):
            u_starts[step - 1].record(urgent_stream)
            _ = urgent_model.decode_step(token_id, pos_tensors[pos], k_cache, v_cache, pos)
            u_ends[step - 1].record(urgent_stream)
        u_ends[step - 1].synchronize()
        prev_decode_end_t = time.perf_counter()
        request_latencies_ms.append((prev_decode_end_t - decode_wall_start) * 1000.0)

        # In gap-predict mode, admit background work right AFTER decode finishes so it
        # executes inside the predicted idle gap before the next urgent request arrives.
        if active_scheduler == "gap-predict":
            assert predictor is not None
            reap_completed_bg()
            if predictor.should_admit(len(bg_ring), bg_ring_depth):
                enqueue_background(in_window=True)
                last_step_admitted_bg = True
            else:
                deferred_steps += 1
                last_step_admitted_bg = False

        if step == early_check_step:
            mem_reserved_early = int(torch.cuda.memory_reserved(device))

    # Match the baseline work count and include deferred work in the energy window.
    tail_t0 = time.perf_counter()
    for _ in range(deferred_steps):
        if len(bg_ring) >= bg_ring_depth:
            _, oldest_end = bg_ring.popleft()
            oldest_end.synchronize()
        enqueue_background(in_window=False)
    # Drain both streams via per-stream events before stopping NVML sampler so tail GPU energy is captured.
    _sync_streams(urgent_stream, bg_stream)
    tail_drain_s = time.perf_counter() - tail_t0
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
        "scheduler": active_scheduler,
        "arrival_trace": arrival_trace,
        "steps": steps,
        "wall_s": wall_s,
        "tail_drain_s": tail_drain_s,
        "bg_steps": bg_steps,
        "in_window_bg_steps": in_window_bg_steps,
        "deferred_steps": deferred_steps,
        "bg_steps_per_s": bg_steps / max(1e-6, wall_s),
        "request_p99_ms": _percentile(sorted(request_latencies_ms), 0.99),
        "bg_sync_wait_p99_ms": _percentile(sorted(bg_sync_wait_ms), 0.99),
        "gap_admits": predictor.admits if predictor is not None else 0,
        "gap_hits": predictor.hits if predictor is not None else 0,
        "gap_misses": predictor.misses if predictor is not None else 0,
        "u_latencies_ms": latencies_ms,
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
    gap_suffix = (
        f" | gap admits={res['gap_admits']} hits={res['gap_hits']} misses={res['gap_misses']}"
        if res["scheduler"] == "gap-predict"
        else ""
    )
    return (
        f"[{tag}] wall={res['wall_s']:.2f}s (tail={res['tail_drain_s']:.2f}s) | "
        f"bg={res['bg_steps']} total ({res['in_window_bg_steps']} in-window, "
        f"{res['deferred_steps']} deferred, {res['bg_steps_per_s']:.2f} steps/s){gap_suffix} | "
        f"{res['nvml']['energy_j'] / steps:.3f} J/decode | "
        f"decode wall p99={res['request_p99_ms']:.3f} ms (bg sync wait p99={res['bg_sync_wait_p99_ms']:.3f} ms) | "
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
    disc = nvml_win.get("energy_discrepancy_pct")
    disc_str = f" (diff={disc:.1f}%)" if disc is not None else ""
    return (
        f"[NVML {tag}] power={nvml_win['mean_power_w']:.2f}W "
        f"(peak={nvml_win['peak_power_w']:.2f}W, limit={limit_str}) | "
        f"energy={nvml_win['energy_j']:.2f}J ({nvml_win['energy_source']}) | "
        f"sampled power integral={nvml_win['trap_energy_j']:.2f}J{disc_str} | "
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
    # Snapshot initial weights so SLICE OFF and SLICE ON start from bit-identical state.
    bg_init_state = {k: v.detach().clone() for k, v in bg_model.state_dict().items()}
    bg_opt = torch.optim.SGD(bg_model.parameters(), lr=1e-4)
    bx = torch.randn(args.bg_batch, 4096, device=device, dtype=torch.float16)
    by = torch.randn(args.bg_batch, 4096, device=device, dtype=torch.float16)
    bridge = (
        _DesktopBridgeClient(
            args.desktop_control_url,
            workload_id=f"pytorch-dual-pid-{os.getpid()}",
        )
        if args.desktop_control_url
        else None
    )

    with NvmlMonitor(args.device, caps["pci_bus_id"]) as nvml_monitor:
        print("=== CoreWeir PyTorch Dual-Workload Demo ===")
        print(
            f"GPU[{args.device}]: {sm_info['name']} ({sm_info['total_sms']} SMs, "
            f"CC {sm_info['cc_major']}.{sm_info['cc_minor']}, balanced_wq={caps['supports_balanced_wq']}, "
            f"pci={caps['pci_bus_id']})"
        )
        print(f"Urgent model: GPT-2 12L/12H/768D KV-cache FP16 [{weight_source}]")
        print(f"Background model: FP16 4096x4096 MLP training (batch={args.bg_batch}, SGD)")
        print(
            f"Steps per arm: {args.steps}, target urgent SMs: {args.urgent_sms}, "
            f"scheduler: {args.scheduler}, arrival_trace: {args.arrival_trace}\n"
        )
        if bridge is not None:
            init_pol = bridge.fetch_policy()
            if init_pol is not None:
                ap = init_pol.get("active_profile") or {}
                print(
                    f"[desktop-bridge] Connected -> mode={init_pol.get('mode')}, "
                    f"active_profile={ap.get('label', 'none')}, "
                    f"workloads={init_pol.get('connected_workloads', 0)}\n"
                )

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
            scheduler=args.scheduler,
            arrival_trace=args.arrival_trace,
            arrival_period_ms=args.arrival_period_ms,
        )
        print(_format_arm_line("SLICE OFF", res_off, args.steps))
        print(_format_nvml_line("SLICE OFF", res_off["nvml"]) + "\n")
        if bridge is not None:
            pol = bridge.report_observation(
                res_off["u_latencies_ms"],
                args.steps,
                float(res_off["bg_steps"]),
                float(res_off["nvml"]["energy_j"]),
                float(res_off["wall_s"]),
            )
            if pol is not None:
                ap = pol.get("active_profile") or {}
                print(
                    f"[desktop-bridge] SLICE OFF reported -> mode={pol.get('mode')}, "
                    f"active_profile={ap.get('label', 'none')}, regime={pol.get('regime')}\n"
                )

        # Restore identical initial background weights and optimizer before Arm B.
        bg_model.load_state_dict(bg_init_state)
        bg_opt = torch.optim.SGD(bg_model.parameters(), lr=1e-4)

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
                scheduler=args.scheduler,
                arrival_trace=args.arrival_trace,
                arrival_period_ms=args.arrival_period_ms,
            )

        if bridge is not None:
            pol = bridge.report_observation(
                res_on["u_latencies_ms"],
                args.steps,
                float(res_on["bg_steps"]),
                float(res_on["nvml"]["energy_j"]),
                float(res_on["wall_s"]),
            )
            if pol is not None:
                ap = pol.get("active_profile") or {}
                print(
                    f"[desktop-bridge] SLICE ON reported -> mode={pol.get('mode')}, "
                    f"active_profile={ap.get('label', 'none')}, regime={pol.get('regime')}"
                )

        bg_retention_pct = (
            100.0 * res_on["bg_steps_per_s"] / res_off["bg_steps_per_s"]
            if res_off["bg_steps_per_s"] > 1e-9
            else 0.0
        )
        p99_speedup = (
            res_off["u_p99_ms"] / res_on["u_p99_ms"]
            if res_on["u_p99_ms"] > 1e-9
            else float("nan")
        )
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

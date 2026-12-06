"""CoreWeir silicon controller: CUDA Green Contexts, sm_120 kernels, and safety checks."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess

import torch

from src.cuda.nvml_telemetry import GpuSnapshot

_CUDA_DIR = Path(__file__).resolve().parent
_KERNEL_SRC = _CUDA_DIR / "kernels" / "coreweir_cuda.cu"
_BUILD_DIR = _CUDA_DIR / "build"
_DLL_PATH = _BUILD_DIR / "coreweir_cuda.dll"

_DLL_DIR_HANDLES: list[object] = []


@dataclass(frozen=True)
class DeviceSmInfo:
    device_index: int
    device_name: str
    compute_capability: str
    total_sms: int
    min_partition_size: int
    coscheduled_alignment: int
    l2_cache_mb: float
    total_memory_mb: float


@dataclass(frozen=True)
class SafetyVerdict:
    passed: bool
    reasons: tuple[str, ...]
    urgent_sms: int
    background_sms: int


def _find_cuda_root() -> Path:
    env_path = os.environ.get("CUDA_PATH")
    if env_path and (Path(env_path) / "bin" / "nvcc.exe").exists():
        return Path(env_path)
    base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if base.exists():
        versions = sorted(base.iterdir(), reverse=True)
        for v in versions:
            if (v / "bin" / "nvcc.exe").exists():
                return v
    raise FileNotFoundError("CUDA Toolkit (nvcc.exe) not found. Set CUDA_PATH or install CUDA Toolkit.")


def _find_vcvars64() -> Path:
    vs_root = Path(r"C:\Program Files\Microsoft Visual Studio")
    if vs_root.exists():
        matches = sorted(vs_root.glob("**/Auxiliary/Build/vcvars64.bat"), reverse=True)
        if matches:
            return matches[0]
    raise FileNotFoundError("Visual Studio vcvars64.bat not found (required by nvcc on Windows).")


def _register_cuda_dll_dirs(cuda_root: Path) -> None:
    if not hasattr(os, "add_dll_directory"):
        return
    for candidate in (cuda_root / "bin", cuda_root / "bin" / "x64"):
        if candidate.exists():
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(candidate)))


def build_cuda_library(force: bool = False, arch: str | None = None) -> Path:
    """Compile src/cuda/kernels/coreweir_cuda.cu into src/cuda/build/coreweir_cuda.dll."""
    cuda_root = _find_cuda_root()
    _register_cuda_dll_dirs(cuda_root)

    if not force and _DLL_PATH.exists() and _DLL_PATH.stat().st_mtime >= _KERNEL_SRC.stat().st_mtime:
        return _DLL_PATH

    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if arch is None:
        props = torch.cuda.get_device_properties(0)
        arch = f"sm_{props.major}{props.minor}"

    nvcc = cuda_root / "bin" / "nvcc.exe"
    vcvars = _find_vcvars64()
    bat_path = _BUILD_DIR / "build_cuda.bat"
    bat_path.write_text(
        "@echo off\r\n"
        f'call "{vcvars}" >nul || exit /b 1\r\n'
        f'"{nvcc}" -O3 -arch={arch} --shared --allow-unsupported-compiler '
        f'-o "{_DLL_PATH}" "{_KERNEL_SRC}" -lcuda\r\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["cmd.exe", "/d", "/c", str(bat_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not _DLL_PATH.exists():
        raise RuntimeError(
            f"nvcc build failed (exit {proc.returncode}).\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return _DLL_PATH


def evaluate_split_safety(
    sm_info: DeviceSmInfo,
    urgent_sms: int,
    snapshot: GpuSnapshot | None = None,
    *,
    ignore_coscheduling: bool = False,
    min_thermal_headroom_c: float = 8.0,
    block_on_thermal_throttle: bool = True,
) -> SafetyVerdict:
    """Deterministic silicon safety check executed before touching hardware Green Contexts."""
    reasons: list[str] = []
    min_part = sm_info.min_partition_size
    align = 2 if ignore_coscheduling else sm_info.coscheduled_alignment

    if urgent_sms < min_part:
        reasons.append(f"Requested urgent SMs ({urgent_sms}) < hardware minimum ({min_part})")
    if urgent_sms >= sm_info.total_sms:
        reasons.append(f"Requested urgent SMs ({urgent_sms}) leaves 0 SMs for background work")

    bg_sms = sm_info.total_sms - urgent_sms
    if 0 < bg_sms < min_part:
        reasons.append(f"Background remainder ({bg_sms} SMs) < hardware minimum ({min_part})")
    if align > 0 and (urgent_sms % align != 0):
        reasons.append(f"Urgent SMs ({urgent_sms}) is not a multiple of alignment ({align} SMs)")

    if snapshot is not None:
        if snapshot.thermal_headroom_c < min_thermal_headroom_c:
            reasons.append(
                f"Thermal headroom {snapshot.thermal_headroom_c:.1f} C < {min_thermal_headroom_c:.1f} C floor"
            )
        if block_on_thermal_throttle and snapshot.is_thermal_throttled:
            reasons.append(f"GPU actively thermal-throttled ({', '.join(snapshot.throttle_labels)})")

    return SafetyVerdict(
        passed=not reasons,
        reasons=tuple(reasons),
        urgent_sms=urgent_sms,
        background_sms=max(0, bg_sms),
    )


class GreenContextSplit:
    """RAII handle for two hardware-isolated CUDA Green Context SM partitions."""

    def __init__(
        self,
        dll: ctypes.CDLL,
        urgent_sms: int,
        background_sms: int,
        gctx_urgent: int,
        stream_urgent: int,
        gctx_bg: int,
        stream_bg: int,
    ) -> None:
        self._dll = dll
        self.urgent_sms = urgent_sms
        self.background_sms = background_sms
        self._gctx_urgent = gctx_urgent
        self.urgent_stream_ptr = stream_urgent
        self._gctx_bg = gctx_bg
        self.background_stream_ptr = stream_bg
        self.urgent_torch_stream = torch.cuda.ExternalStream(stream_urgent)
        self.background_torch_stream = torch.cuda.ExternalStream(stream_bg)
        self._closed = False

    def __enter__(self) -> GreenContextSplit:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        torch.cuda.synchronize()
        rc = self._dll.cw_destroy_green_split(
            ctypes.c_uint64(self._gctx_urgent),
            ctypes.c_uint64(self.urgent_stream_ptr),
            ctypes.c_uint64(self._gctx_bg),
            ctypes.c_uint64(self.background_stream_ptr),
        )
        self._closed = True
        if rc != 0:
            raise RuntimeError(f"cw_destroy_green_split failed with CUDA error {rc}")


class SiliconController:
    """Loads coreweir_cuda.dll and controls RTX 5080 Green Context SM splits and kernels."""

    def __init__(self, device_index: int = 0, force_rebuild: bool = False) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available in PyTorch.")
        self.device_index = device_index
        # Initialize PyTorch CUDA runtime context on the target device first.
        torch.cuda.set_device(device_index)
        torch.empty(1, device=f"cuda:{device_index}")

        dll_path = build_cuda_library(force=force_rebuild)
        self._dll = ctypes.WinDLL(str(dll_path))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)

        self._dll.cw_query_sm_info.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_int_p]
        self._dll.cw_query_sm_info.restype = ctypes.c_int

        self._dll.cw_create_green_split.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_int_p, c_int_p, c_u64_p, c_u64_p, c_u64_p, c_u64_p,
        ]
        self._dll.cw_create_green_split.restype = ctypes.c_int

        self._dll.cw_destroy_green_split.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64
        ]
        self._dll.cw_destroy_green_split.restype = ctypes.c_int

        self._dll.cw_launch_probe_smids.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_ulonglong
        ]
        self._dll.cw_launch_probe_smids.restype = ctypes.c_int

        self._dll.cw_launch_fma_compute.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        self._dll.cw_launch_fma_compute.restype = ctypes.c_int

        self._dll.cw_launch_stream_triad.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ]
        self._dll.cw_launch_stream_triad.restype = ctypes.c_int

        self._dll.cw_launch_urgent_reduce.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        self._dll.cw_launch_urgent_reduce.restype = ctypes.c_int

    def query_sm_info(self) -> DeviceSmInfo:
        total = ctypes.c_int(0)
        min_part = ctypes.c_int(0)
        align = ctypes.c_int(0)
        rc = self._dll.cw_query_sm_info(
            self.device_index, ctypes.byref(total), ctypes.byref(min_part), ctypes.byref(align)
        )
        if rc != 0:
            raise RuntimeError(f"cw_query_sm_info failed with CUDA error {rc}")
        props = torch.cuda.get_device_properties(self.device_index)
        return DeviceSmInfo(
            device_index=self.device_index,
            device_name=props.name,
            compute_capability=f"{props.major}.{props.minor}",
            total_sms=int(total.value),
            min_partition_size=int(min_part.value),
            coscheduled_alignment=int(align.value),
            l2_cache_mb=props.L2_cache_size / (1024 * 1024),
            total_memory_mb=props.total_memory / (1024 * 1024),
        )

    def create_split(
        self,
        urgent_min_sms: int,
        *,
        ignore_coscheduling: bool = False,
        snapshot: GpuSnapshot | None = None,
        enforce_safety: bool = True,
    ) -> GreenContextSplit:
        if enforce_safety:
            verdict = evaluate_split_safety(
                self.query_sm_info(),
                urgent_min_sms,
                snapshot=snapshot,
                ignore_coscheduling=ignore_coscheduling,
            )
            if not verdict.passed:
                raise ValueError("Silicon safety check rejected SM split: " + "; ".join(verdict.reasons))

        u_sms = ctypes.c_int(0)
        b_sms = ctypes.c_int(0)
        g_u = ctypes.c_uint64(0)
        s_u = ctypes.c_uint64(0)
        g_b = ctypes.c_uint64(0)
        s_b = ctypes.c_uint64(0)
        rc = self._dll.cw_create_green_split(
            self.device_index,
            int(urgent_min_sms),
            int(bool(ignore_coscheduling)),
            ctypes.byref(u_sms),
            ctypes.byref(b_sms),
            ctypes.byref(g_u),
            ctypes.byref(s_u),
            ctypes.byref(g_b),
            ctypes.byref(s_b),
        )
        if rc != 0:
            raise RuntimeError(f"cw_create_green_split(urgent_min_sms={urgent_min_sms}) failed with error {rc}")
        return GreenContextSplit(
            dll=self._dll,
            urgent_sms=int(u_sms.value),
            background_sms=int(b_sms.value),
            gctx_urgent=int(g_u.value),
            stream_urgent=int(s_u.value),
            gctx_bg=int(g_b.value),
            stream_bg=int(s_b.value),
        )

    def probe_sm_ids(
        self,
        stream_ptr: int,
        num_blocks: int = 240,
        spin_cycles: int = 2_000_000,
    ) -> set[int]:
        """Launch single-warp blocks on stream_ptr and return the set of hardware SM IDs used."""
        buf = torch.full((num_blocks,), -1, dtype=torch.int32, device=f"cuda:{self.device_index}")
        rc = self._dll.cw_launch_probe_smids(
            ctypes.c_uint64(stream_ptr),
            ctypes.c_uint64(buf.data_ptr()),
            int(num_blocks),
            ctypes.c_ulonglong(spin_cycles),
        )
        if rc != 0:
            raise RuntimeError(f"cw_launch_probe_smids failed with CUDA error {rc}")
        torch.cuda.synchronize(self.device_index)
        return {int(x) for x in buf.cpu().tolist() if x >= 0}

    def launch_fma_compute(
        self, stream_ptr: int, out: torch.Tensor, iters: int, num_blocks: int
    ) -> None:
        rc = self._dll.cw_launch_fma_compute(
            ctypes.c_uint64(stream_ptr),
            ctypes.c_uint64(out.data_ptr()),
            int(out.numel()),
            int(iters),
            int(num_blocks),
        )
        if rc != 0:
            raise RuntimeError(f"cw_launch_fma_compute failed with CUDA error {rc}")

    def launch_stream_triad(
        self,
        stream_ptr: int,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        alpha: float,
        num_blocks: int,
    ) -> None:
        if a.numel() % 4 != 0:
            raise ValueError("Tensor length must be divisible by 4 for float4 coalesced loads.")
        rc = self._dll.cw_launch_stream_triad(
            ctypes.c_uint64(stream_ptr),
            ctypes.c_uint64(a.data_ptr()),
            ctypes.c_uint64(b.data_ptr()),
            ctypes.c_uint64(c.data_ptr()),
            ctypes.c_float(alpha),
            int(a.numel() // 4),
            int(num_blocks),
        )
        if rc != 0:
            raise RuntimeError(f"cw_launch_stream_triad failed with CUDA error {rc}")

    def launch_urgent_reduce(
        self,
        stream_ptr: int,
        inp: torch.Tensor,
        out: torch.Tensor,
        fma_steps: int,
        num_blocks: int,
    ) -> None:
        rc = self._dll.cw_launch_urgent_reduce(
            ctypes.c_uint64(stream_ptr),
            ctypes.c_uint64(inp.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            int(inp.numel()),
            int(fma_steps),
            int(num_blocks),
        )
        if rc != 0:
            raise RuntimeError(f"cw_launch_urgent_reduce failed with CUDA error {rc}")

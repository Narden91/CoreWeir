"""Zero-dependency Python ctypes bindings for the CoreWeir CUDA C ABI (include/coreweir.h).

Build the shared library first on a machine with a CUDA Toolkit (`nvcc`):

    cargo build --release --features cuda

Quick start:

    import coreweir

    print(coreweir.query_sm_info(0))
    with coreweir.GreenContextSplit(device=0, urgent_sms=16) as split:
        print("urgent SMs:", split.urgent_sms, "bg SMs:", split.bg_sms)
        print("observed SM IDs:", split.probe_smids(split.urgent_stream))
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    c_char_p,
    c_float,
    c_int32,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
import os
from pathlib import Path
import sys
from typing import Any, Optional, Sequence, Union
import warnings

__all__ = [
    "CW_OK",
    "CW_ERR_INVALID_ARG",
    "CW_ERR_UNALIGNED_PTR",
    "CW_ERR_INVALID_SPLIT",
    "CW_ERR_BUFFER_TOO_SMALL",
    "CW_ERR_UNSUPPORTED",
    "CW_ERR_DRIVER_BASE",
    "CW_ERR_RUNTIME_BASE",
    "CW_ERR_CUBLAS_BASE",
    "CW_MAX_GREEN_PARTITIONS",
    "CW_L2_ACCESS_NORMAL",
    "CW_L2_ACCESS_STREAMING",
    "CW_L2_ACCESS_PERSISTING",
    "CoreWeirError",
    "load_library",
    "loaded_lib_path",
    "error_string",
    "device_count",
    "can_access_peer",
    "init_device",
    "set_device",
    "current_device",
    "query_sm_info",
    "query_capabilities",
    "create_green_n_split",
    "destroy_green_n_split",
    "stream_priority_range",
    "stream_create_with_priority",
    "stream_create",
    "stream_destroy",
    "stream_synchronize",
    "device_synchronize",
    "event_create",
    "event_destroy",
    "event_record",
    "event_query",
    "event_synchronize",
    "event_elapsed_ms",
    "malloc",
    "free",
    "memcpy_h2d",
    "memcpy_d2h",
    "memcpy_d2h_i32",
    "memset_i32",
    "launch_fill_f32",
    "launch_fill_f16",
    "launch_probe_smids",
    "probe_smids",
    "launch_fma_compute",
    "launch_stream_triad",
    "launch_stream_triad_throttled",
    "launch_set_flag",
    "query_max_persisting_l2_bytes",
    "set_persisting_l2_limit",
    "stream_set_l2_access_policy",
    "launch_urgent_reduce",
    "graph_capture_probe_smids",
    "graph_launch",
    "graph_exec_destroy",
    "cublas_create",
    "cublas_destroy",
    "cublas_gemm_f16",
    "GreenContextSplit",
    "GreenContextNwaySplit",
]

CW_OK = 0
CW_ERR_INVALID_ARG = -1
CW_ERR_UNALIGNED_PTR = -2
CW_ERR_INVALID_SPLIT = -3
CW_ERR_BUFFER_TOO_SMALL = -4
CW_ERR_UNSUPPORTED = -5

CW_ERR_DRIVER_BASE = 10000
CW_ERR_RUNTIME_BASE = 20000
CW_ERR_CUBLAS_BASE = 30000

CW_MAX_GREEN_PARTITIONS = 8

CW_L2_ACCESS_NORMAL = 0
CW_L2_ACCESS_STREAMING = 1
CW_L2_ACCESS_PERSISTING = 2

_DLL_DIR_HANDLES: list[Any] = []
_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_PATH_CACHE: Optional[Path] = None


class CoreWeirError(RuntimeError):
    """Error raised when a CoreWeir C ABI call returns a non-zero status code."""

    def __init__(self, code: int, message: str) -> None:
        self.code = int(code)
        self.message = message
        super().__init__(f"CoreWeir error {self.code}: {message}")


def _shared_lib_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("coreweir_cuda.dll",)
    if sys.platform == "darwin":
        return ("libcoreweir_cuda.dylib", "libcoreweir_cuda.so")
    return ("libcoreweir_cuda.so",)


def _cuda_version_key(path: Path) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in path.name.lstrip("vV").split("."):
        try:
            parts.append(int(tok))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _register_windows_cuda_dll_dirs() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    candidates: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        base = Path(cuda_path)
        candidates.append(base / "bin" / "x64")
        candidates.append(base / "bin")

    cuda_toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_toolkit_root.is_dir():
        version_dirs = sorted(
            (p for p in cuda_toolkit_root.glob("v*") if p.is_dir()),
            key=_cuda_version_key,
            reverse=True,
        )
        for vdir in version_dirs:
            candidates.append(vdir / "bin" / "x64")
            candidates.append(vdir / "bin")

    seen: set[str] = set()
    for directory in candidates:
        resolved = str(directory)
        if resolved in seen or not directory.is_dir():
            continue
        seen.add(resolved)
        _DLL_DIR_HANDLES.append(os.add_dll_directory(resolved))


def _resolve_override_path(raw_path: Union[str, os.PathLike[str]]) -> Path:
    names = _shared_lib_names()
    p = Path(raw_path)
    if p.is_file():
        return p
    if p.is_dir():
        for name in names:
            cand = p / name
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"'{raw_path}' does not point to an existing CoreWeir shared library"
    )


def _find_lib_path(explicit_path: Optional[Union[str, os.PathLike[str]]] = None) -> Path:
    if explicit_path is not None:
        return _resolve_override_path(explicit_path)

    names = _shared_lib_names()
    env_override = os.environ.get("COREWEIR_LIB_PATH", "").strip()
    if env_override:
        try:
            return _resolve_override_path(env_override)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"COREWEIR_LIB_PATH='{env_override}' does not point to an existing CoreWeir shared library"
            ) from exc

    repo_root = Path(__file__).resolve().parent.parent
    search_dirs = (
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
        repo_root / "python",
    )
    tried: list[Path] = []
    existing: list[Path] = []
    for directory in search_dirs:
        for name in names:
            cand = directory / name
            tried.append(cand)
            if cand.is_file():
                existing.append(cand)

    if not existing:
        searched = ", ".join(str(p) for p in tried)
        raise FileNotFoundError(
            "CoreWeir shared library not found. Build with `cargo build --release --features cuda` "
            "(or `--features full`) or set COREWEIR_LIB_PATH. "
            f"Searched: {searched}"
        )

    selected = existing[0]
    selected_mtime_ns = selected.stat().st_mtime_ns
    for alt in existing[1:]:
        alt_mtime_ns = alt.stat().st_mtime_ns
        if alt_mtime_ns > selected_mtime_ns + 1_000_000:
            age_s = (alt_mtime_ns - selected_mtime_ns) / 1e9
            warnings.warn(
                f"Selected older CoreWeir shared library '{selected}' while newer build '{alt}' "
                f"exists ({age_s:.1f}s newer). Rebuild with `cargo build --release --features cuda` "
                "or set COREWEIR_LIB_PATH to load the newer build explicitly.",
                RuntimeWarning,
                stacklevel=3,
            )
            break

    return selected


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.cw_error_string.argtypes = [c_int32, c_char_p, c_int32]
    lib.cw_error_string.restype = c_int32

    lib.cw_device_count.argtypes = [POINTER(c_int32)]
    lib.cw_device_count.restype = c_int32

    lib.cw_can_access_peer.argtypes = [c_int32, c_int32, POINTER(c_int32)]
    lib.cw_can_access_peer.restype = c_int32

    lib.cw_init_device.argtypes = [c_int32]
    lib.cw_init_device.restype = c_int32

    lib.cw_set_device.argtypes = [c_int32]
    lib.cw_set_device.restype = c_int32

    lib.cw_current_device.argtypes = [POINTER(c_int32)]
    lib.cw_current_device.restype = c_int32

    lib.cw_query_sm_info.argtypes = [
        c_int32,
        POINTER(c_int32),
        POINTER(c_int32),
        POINTER(c_int32),
        POINTER(c_int32),
        POINTER(c_uint64),
        POINTER(c_int32),
        POINTER(c_int32),
        c_char_p,
        c_int32,
    ]
    lib.cw_query_sm_info.restype = c_int32

    lib.cw_query_capabilities.argtypes = [
        c_int32,
        POINTER(c_int32),
        POINTER(c_int32),
        POINTER(c_int32),
        POINTER(c_int32),
        c_char_p,
        c_int32,
    ]
    lib.cw_query_capabilities.restype = c_int32

    lib.cw_create_green_split.argtypes = [
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_int32),
        POINTER(c_int32),
        POINTER(c_uint64),
        POINTER(c_uint64),
        POINTER(c_uint64),
        POINTER(c_uint64),
    ]
    lib.cw_create_green_split.restype = c_int32

    lib.cw_destroy_green_split.argtypes = [c_uint64, c_uint64, c_uint64, c_uint64]
    lib.cw_destroy_green_split.restype = c_int32

    lib.cw_create_green_n_split.argtypes = [
        c_int32,
        POINTER(c_int32),
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_int32),
        POINTER(c_uint64),
        POINTER(c_uint64),
    ]
    lib.cw_create_green_n_split.restype = c_int32

    lib.cw_destroy_green_n_split.argtypes = [
        c_int32,
        POINTER(c_uint64),
        POINTER(c_uint64),
    ]
    lib.cw_destroy_green_n_split.restype = c_int32

    lib.cw_stream_priority_range.argtypes = [
        c_int32,
        POINTER(c_int32),
        POINTER(c_int32),
    ]
    lib.cw_stream_priority_range.restype = c_int32

    lib.cw_stream_create_with_priority.argtypes = [
        c_int32,
        c_int32,
        POINTER(c_uint64),
    ]
    lib.cw_stream_create_with_priority.restype = c_int32

    lib.cw_stream_create.argtypes = [POINTER(c_uint64)]
    lib.cw_stream_create.restype = c_int32

    lib.cw_stream_destroy.argtypes = [c_uint64]
    lib.cw_stream_destroy.restype = c_int32

    lib.cw_stream_synchronize.argtypes = [c_uint64]
    lib.cw_stream_synchronize.restype = c_int32

    lib.cw_device_synchronize.argtypes = []
    lib.cw_device_synchronize.restype = c_int32

    lib.cw_event_create.argtypes = [c_int32, POINTER(c_uint64)]
    lib.cw_event_create.restype = c_int32

    lib.cw_event_destroy.argtypes = [c_uint64]
    lib.cw_event_destroy.restype = c_int32

    lib.cw_event_record.argtypes = [c_uint64, c_uint64]
    lib.cw_event_record.restype = c_int32

    lib.cw_event_query.argtypes = [c_uint64, POINTER(c_int32)]
    lib.cw_event_query.restype = c_int32

    lib.cw_event_synchronize.argtypes = [c_uint64]
    lib.cw_event_synchronize.restype = c_int32

    lib.cw_event_elapsed_ms.argtypes = [c_uint64, c_uint64, POINTER(c_float)]
    lib.cw_event_elapsed_ms.restype = c_int32

    lib.cw_malloc.argtypes = [c_uint64, POINTER(c_uint64)]
    lib.cw_malloc.restype = c_int32

    lib.cw_free.argtypes = [c_uint64]
    lib.cw_free.restype = c_int32

    lib.cw_memcpy_h2d.argtypes = [c_uint64, c_void_p, c_uint64]
    lib.cw_memcpy_h2d.restype = c_int32

    lib.cw_memcpy_d2h.argtypes = [c_void_p, c_uint64, c_uint64]
    lib.cw_memcpy_d2h.restype = c_int32

    lib.cw_memset_i32.argtypes = [c_uint64, c_int32, c_int32]
    lib.cw_memset_i32.restype = c_int32

    lib.cw_launch_fill_f32.argtypes = [c_uint64, c_uint64, c_int32, c_uint64]
    lib.cw_launch_fill_f32.restype = c_int32

    lib.cw_launch_fill_f16.argtypes = [c_uint64, c_uint64, c_int32, c_uint64, c_float]
    lib.cw_launch_fill_f16.restype = c_int32

    lib.cw_launch_probe_smids.argtypes = [
        c_uint64,
        c_uint64,
        c_int32,
        c_int32,
        c_uint64,
    ]
    lib.cw_launch_probe_smids.restype = c_int32

    lib.cw_launch_fma_compute.argtypes = [
        c_uint64,
        c_uint64,
        c_int32,
        c_int32,
        c_int32,
    ]
    lib.cw_launch_fma_compute.restype = c_int32

    lib.cw_launch_stream_triad.argtypes = [
        c_uint64,
        c_uint64,
        c_uint64,
        c_uint64,
        c_float,
        c_int32,
        c_int32,
    ]
    lib.cw_launch_stream_triad.restype = c_int32

    lib.cw_launch_stream_triad_throttled.argtypes = [
        c_uint64,
        c_uint64,
        c_uint64,
        c_uint64,
        c_float,
        c_int32,
        c_int32,
        c_uint64,
        c_uint32,
        c_int32,
    ]
    lib.cw_launch_stream_triad_throttled.restype = c_int32

    lib.cw_launch_set_flag.argtypes = [c_uint64, c_uint64, c_int32]
    lib.cw_launch_set_flag.restype = c_int32

    lib.cw_query_max_persisting_l2_bytes.argtypes = [
        c_int32,
        POINTER(c_int32),
        POINTER(c_int32),
    ]
    lib.cw_query_max_persisting_l2_bytes.restype = c_int32

    lib.cw_set_persisting_l2_limit.argtypes = [c_uint64]
    lib.cw_set_persisting_l2_limit.restype = c_int32

    lib.cw_stream_set_l2_access_policy.argtypes = [
        c_uint64,
        c_uint64,
        c_uint64,
        c_float,
        c_int32,
        c_int32,
    ]
    lib.cw_stream_set_l2_access_policy.restype = c_int32

    lib.cw_launch_urgent_reduce.argtypes = [
        c_uint64,
        c_uint64,
        c_uint64,
        c_int32,
        c_int32,
        c_int32,
    ]
    lib.cw_launch_urgent_reduce.restype = c_int32

    lib.cw_graph_capture_probe_smids.argtypes = [
        c_uint64,
        c_uint64,
        c_int32,
        c_int32,
        c_uint64,
        POINTER(c_uint64),
    ]
    lib.cw_graph_capture_probe_smids.restype = c_int32

    lib.cw_graph_launch.argtypes = [c_uint64, c_uint64]
    lib.cw_graph_launch.restype = c_int32

    lib.cw_graph_exec_destroy.argtypes = [c_uint64]
    lib.cw_graph_exec_destroy.restype = c_int32

    lib.cw_cublas_create.argtypes = [
        c_uint64,
        POINTER(c_uint64),
        POINTER(c_uint64),
    ]
    lib.cw_cublas_create.restype = c_int32

    lib.cw_cublas_destroy.argtypes = [c_uint64, c_uint64]
    lib.cw_cublas_destroy.restype = c_int32

    lib.cw_cublas_gemm_f16.argtypes = [
        c_uint64,
        c_uint64,
        c_int32,
        c_int32,
        c_int32,
        c_uint64,
        c_uint64,
        c_uint64,
    ]
    lib.cw_cublas_gemm_f16.restype = c_int32

    return lib


def load_library(path: Optional[Union[str, os.PathLike[str]]] = None) -> ctypes.CDLL:
    """Load (or reload with an explicit path) the CoreWeir shared library."""
    global _LIB_CACHE, _LIB_PATH_CACHE
    if path is None and _LIB_CACHE is not None:
        return _LIB_CACHE

    _register_windows_cuda_dll_dirs()
    lib_path = _find_lib_path(path)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(lib_path.parent)))
    lib = ctypes.CDLL(str(lib_path))
    _LIB_CACHE = _configure_signatures(lib)
    _LIB_PATH_CACHE = lib_path
    return _LIB_CACHE


def _load_lib() -> ctypes.CDLL:
    return load_library()


def loaded_lib_path() -> Optional[Path]:
    """Return the path of the currently loaded CoreWeir shared library, if loaded."""
    return _LIB_PATH_CACHE


def _format_error(lib: ctypes.CDLL, code: int) -> str:
    buf = ctypes.create_string_buffer(512)
    rc = lib.cw_error_string(c_int32(code), buf, c_int32(len(buf)))
    if rc == CW_OK:
        return buf.value.decode("utf-8", errors="replace")
    return f"status code {code} (cw_error_string failed with {rc})"


def _check(lib: ctypes.CDLL, code: int) -> None:
    if code != CW_OK:
        raise CoreWeirError(code, _format_error(lib, code))


def error_string(code: int) -> str:
    """Format a CoreWeir C ABI status code into a human-readable string."""
    lib = _load_lib()
    return _format_error(lib, int(code))


def device_count() -> int:
    """Query the number of visible CUDA devices."""
    lib = _load_lib()
    count = c_int32(0)
    _check(lib, lib.cw_device_count(ctypes.byref(count)))
    return int(count.value)


def can_access_peer(dev_a: int, dev_b: int) -> bool:
    """Query whether `dev_a` can directly access peer memory on `dev_b`."""
    lib = _load_lib()
    flag = c_int32(0)
    _check(
        lib,
        lib.cw_can_access_peer(c_int32(dev_a), c_int32(dev_b), ctypes.byref(flag)),
    )
    return bool(flag.value)


def init_device(device: int = 0) -> None:
    """Initialize CUDA context and runtime on `device`."""
    lib = _load_lib()
    _check(lib, lib.cw_init_device(c_int32(device)))


def set_device(device: int = 0) -> None:
    """Switch the calling host thread's active CUDA device."""
    lib = _load_lib()
    _check(lib, lib.cw_set_device(c_int32(device)))


def current_device() -> int:
    """Return the calling host thread's active CUDA device ordinal."""
    lib = _load_lib()
    dev = c_int32(0)
    _check(lib, lib.cw_current_device(ctypes.byref(dev)))
    return int(dev.value)


def query_sm_info(device: int = 0) -> dict[str, Any]:
    """Query SM geometry, alignment, L2 size, VRAM, compute capability, and name."""
    lib = _load_lib()
    total_sms = c_int32(0)
    min_partition = c_int32(0)
    cosched_align = c_int32(0)
    l2_bytes = c_int32(0)
    total_mem_bytes = c_uint64(0)
    cc_major = c_int32(0)
    cc_minor = c_int32(0)
    name_buf = ctypes.create_string_buffer(256)

    rc = lib.cw_query_sm_info(
        c_int32(device),
        ctypes.byref(total_sms),
        ctypes.byref(min_partition),
        ctypes.byref(cosched_align),
        ctypes.byref(l2_bytes),
        ctypes.byref(total_mem_bytes),
        ctypes.byref(cc_major),
        ctypes.byref(cc_minor),
        name_buf,
        c_int32(len(name_buf)),
    )
    _check(lib, rc)

    return {
        "device": int(device),
        "total_sms": int(total_sms.value),
        "min_partition_size": int(min_partition.value),
        "coscheduled_alignment": int(cosched_align.value),
        "l2_bytes": int(l2_bytes.value),
        "total_mem_bytes": int(total_mem_bytes.value),
        "cc_major": int(cc_major.value),
        "cc_minor": int(cc_minor.value),
        "name": name_buf.value.decode("utf-8", errors="replace"),
    }


def query_capabilities(device: int = 0) -> dict[str, Any]:
    """Probe Green Context, balanced workqueue, stream priority range, and PCI bus ID."""
    lib = _load_lib()
    supports_green_ctx = c_int32(0)
    supports_balanced_wq = c_int32(0)
    prio_least = c_int32(0)
    prio_greatest = c_int32(0)
    pci_buf = ctypes.create_string_buffer(64)

    rc = lib.cw_query_capabilities(
        c_int32(device),
        ctypes.byref(supports_green_ctx),
        ctypes.byref(supports_balanced_wq),
        ctypes.byref(prio_least),
        ctypes.byref(prio_greatest),
        pci_buf,
        c_int32(len(pci_buf)),
    )
    _check(lib, rc)

    return {
        "device": int(device),
        "supports_green_ctx": bool(supports_green_ctx.value),
        "supports_balanced_wq": bool(supports_balanced_wq.value),
        "prio_least": int(prio_least.value),
        "prio_greatest": int(prio_greatest.value),
        "pci_bus_id": pci_buf.value.decode("utf-8", errors="replace"),
    }


def create_green_n_split(
    device: int = 0,
    min_sms: Sequence[int] = (8, 16, 36),
    ignore_coscheduling: bool = False,
    enable_balanced_wq: bool = True,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Create an N-way Green Context split, returning `(actual_sms, gctxs, streams)`."""
    n = len(min_sms)
    if n < 2 or n > CW_MAX_GREEN_PARTITIONS:
        raise ValueError(
            f"min_sms length must be in 2..={CW_MAX_GREEN_PARTITIONS}, got {n}"
        )
    lib = _load_lib()
    req_arr = (c_int32 * n)(*(int(x) for x in min_sms))
    out_sms_arr = (c_int32 * n)()
    out_gctxs_arr = (c_uint64 * n)()
    out_streams_arr = (c_uint64 * n)()

    rc = lib.cw_create_green_n_split(
        c_int32(device),
        req_arr,
        c_int32(n),
        c_int32(1 if ignore_coscheduling else 0),
        c_int32(1 if enable_balanced_wq else 0),
        out_sms_arr,
        out_gctxs_arr,
        out_streams_arr,
    )
    _check(lib, rc)

    return (
        tuple(int(out_sms_arr[i]) for i in range(n)),
        tuple(int(out_gctxs_arr[i]) for i in range(n)),
        tuple(int(out_streams_arr[i]) for i in range(n)),
    )


def destroy_green_n_split(gctxs: Sequence[int], streams: Sequence[int]) -> None:
    """Synchronize and destroy an N-way Green Context split created by `create_green_n_split`."""
    if len(gctxs) != len(streams):
        raise ValueError("gctxs and streams must have equal length")
    n = len(gctxs)
    if n == 0:
        return
    lib = _load_lib()
    g_arr = (c_uint64 * n)(*(int(g) for g in gctxs))
    s_arr = (c_uint64 * n)(*(int(s) for s in streams))
    _check(lib, lib.cw_destroy_green_n_split(c_int32(n), g_arr, s_arr))


def stream_priority_range(device: int = 0) -> tuple[int, int]:
    """Query `(least_priority, greatest_priority)` stream priority bounds on `device`."""
    lib = _load_lib()
    least = c_int32(0)
    greatest = c_int32(0)
    _check(
        lib,
        lib.cw_stream_priority_range(
            c_int32(device), ctypes.byref(least), ctypes.byref(greatest)
        ),
    )
    return int(least.value), int(greatest.value)


def stream_create_with_priority(device: int = 0, priority: int = 0) -> int:
    """Create a CUDA stream on `device` with explicit `priority`."""
    lib = _load_lib()
    stream = c_uint64(0)
    _check(
        lib,
        lib.cw_stream_create_with_priority(
            c_int32(device), c_int32(priority), ctypes.byref(stream)
        ),
    )
    return int(stream.value)


def stream_create() -> int:
    """Create a standard non-blocking CUDA stream on the active device."""
    lib = _load_lib()
    stream = c_uint64(0)
    _check(lib, lib.cw_stream_create(ctypes.byref(stream)))
    return int(stream.value)


def stream_destroy(stream_ptr: int) -> None:
    """Destroy a CUDA stream handle (no-op for 0)."""
    if stream_ptr == 0:
        return
    lib = _load_lib()
    _check(lib, lib.cw_stream_destroy(c_uint64(stream_ptr)))


def stream_synchronize(stream_ptr: int) -> None:
    """Block the host until all prior work on raw CUstream `stream_ptr` completes."""
    lib = _load_lib()
    _check(lib, lib.cw_stream_synchronize(c_uint64(stream_ptr)))


def device_synchronize() -> None:
    """Block the host until all work on the active CUDA device completes."""
    lib = _load_lib()
    _check(lib, lib.cw_device_synchronize())


def event_create(enable_timing: bool = True) -> int:
    """Create a CUDA event handle."""
    lib = _load_lib()
    ev = c_uint64(0)
    _check(
        lib,
        lib.cw_event_create(c_int32(1 if enable_timing else 0), ctypes.byref(ev)),
    )
    return int(ev.value)


def event_destroy(event_ptr: int) -> None:
    """Destroy a CUDA event handle (no-op for 0)."""
    if event_ptr == 0:
        return
    lib = _load_lib()
    _check(lib, lib.cw_event_destroy(c_uint64(event_ptr)))


def event_record(event_ptr: int, stream_ptr: int = 0) -> None:
    """Record `event_ptr` on `stream_ptr`."""
    lib = _load_lib()
    _check(lib, lib.cw_event_record(c_uint64(event_ptr), c_uint64(stream_ptr)))


def event_query(event_ptr: int) -> bool:
    """Query whether all work before `event_ptr` has completed."""
    lib = _load_lib()
    ready = c_int32(0)
    _check(lib, lib.cw_event_query(c_uint64(event_ptr), ctypes.byref(ready)))
    return bool(ready.value)


def event_synchronize(event_ptr: int) -> None:
    """Block the host until `event_ptr` completes."""
    lib = _load_lib()
    _check(lib, lib.cw_event_synchronize(c_uint64(event_ptr)))


def event_elapsed_ms(start_ev: int, end_ev: int) -> float:
    """Return elapsed GPU time in milliseconds between `start_ev` and `end_ev`."""
    lib = _load_lib()
    ms = c_float(0.0)
    _check(
        lib,
        lib.cw_event_elapsed_ms(
            c_uint64(start_ev), c_uint64(end_ev), ctypes.byref(ms)
        ),
    )
    return float(ms.value)


def malloc(nbytes: int) -> int:
    """Allocate `nbytes` of CUDA device memory and return its device pointer as an int."""
    lib = _load_lib()
    ptr = c_uint64(0)
    _check(lib, lib.cw_malloc(c_uint64(nbytes), ctypes.byref(ptr)))
    return int(ptr.value)


def free(ptr: int) -> None:
    """Free a CUDA device pointer previously allocated by `malloc` (no-op for 0)."""
    if ptr == 0:
        return
    lib = _load_lib()
    _check(lib, lib.cw_free(c_uint64(ptr)))


def memcpy_h2d(
    dst: int,
    src: Union[bytes, bytearray, memoryview, ctypes.Array[Any], int],
    nbytes: Optional[int] = None,
) -> None:
    """Copy host bytes/buffer/pointer `src` into CUDA device pointer `dst`."""
    lib = _load_lib()
    if isinstance(src, int):
        if nbytes is None:
            raise ValueError("nbytes must be provided when src is a raw integer address")
        src_ptr = c_void_p(src)
        count = int(nbytes)
    elif isinstance(src, (bytes, bytearray, memoryview)):
        raw = bytes(src) if isinstance(src, memoryview) else src
        count = len(raw) if nbytes is None else int(nbytes)
        if count > len(raw):
            raise ValueError(f"nbytes ({count}) exceeds source buffer length ({len(raw)})")
        buf = (c_uint8 * count).from_buffer_copy(raw[:count])
        src_ptr = ctypes.cast(buf, c_void_p)
    elif isinstance(src, ctypes.Array):
        total_bytes = ctypes.sizeof(src)
        count = total_bytes if nbytes is None else int(nbytes)
        if count > total_bytes:
            raise ValueError(
                f"nbytes ({count}) exceeds ctypes array size ({total_bytes})"
            )
        src_ptr = ctypes.cast(src, c_void_p)
    else:
        raise TypeError(f"Unsupported host source buffer type: {type(src).__name__}")

    _check(lib, lib.cw_memcpy_h2d(c_uint64(dst), src_ptr, c_uint64(count)))


def memcpy_d2h(src: int, nbytes: int) -> bytes:
    """Copy `nbytes` bytes from CUDA device pointer `src` into a Python `bytes` object."""
    if nbytes < 0:
        raise ValueError("nbytes must be non-negative")
    lib = _load_lib()
    host = (c_uint8 * nbytes)()
    _check(
        lib,
        lib.cw_memcpy_d2h(
            ctypes.cast(host, c_void_p), c_uint64(src), c_uint64(nbytes)
        ),
    )
    return bytes(host)


def memset_i32(dst: int, val: int, count: int) -> None:
    """Fill `count` 32-bit signed integers starting at device pointer `dst` with `val`."""
    lib = _load_lib()
    _check(lib, lib.cw_memset_i32(c_uint64(dst), c_int32(val), c_int32(count)))


def memcpy_d2h_i32(src: int, count: int) -> list[int]:
    """Copy `count` 32-bit signed integers from device pointer `src` to a Python list."""
    lib = _load_lib()
    host = (c_int32 * count)()
    _check(
        lib,
        lib.cw_memcpy_d2h(
            ctypes.cast(host, c_void_p), c_uint64(src), c_uint64(count * 4)
        ),
    )
    return [int(host[i]) for i in range(count)]


def launch_fill_f32(stream_ptr: int, d_out: int, n: int, seed: int) -> None:
    """Fill `n` float32 elements at `d_out` with zero-mean PRNG values in [-0.5, 0.5]."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_launch_fill_f32(
            c_uint64(stream_ptr), c_uint64(d_out), c_int32(n), c_uint64(seed)
        ),
    )


def launch_fill_f16(
    stream_ptr: int,
    d_out: int,
    n: int,
    seed: int,
    half_range: float = 0.5,
) -> None:
    """Fill `n` float16 elements at `d_out` with zero-mean PRNG values in [-half_range, half_range]."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_launch_fill_f16(
            c_uint64(stream_ptr),
            c_uint64(d_out),
            c_int32(n),
            c_uint64(seed),
            c_float(half_range),
        ),
    )


def launch_probe_smids(
    stream_ptr: int,
    d_smids: int,
    n_blocks: int = 256,
    out_len: Optional[int] = None,
    spin_cycles: int = 3_000_000,
) -> None:
    """Launch `kernel_probe_smids` asynchronously onto `stream_ptr`, writing into `d_smids`."""
    lib = _load_lib()
    effective_out_len = n_blocks if out_len is None else out_len
    _check(
        lib,
        lib.cw_launch_probe_smids(
            c_uint64(stream_ptr),
            c_uint64(d_smids),
            c_int32(n_blocks),
            c_int32(effective_out_len),
            c_uint64(spin_cycles),
        ),
    )


def probe_smids(
    stream_ptr: int,
    n_blocks: int = 256,
    spin_cycles: int = 3_000_000,
) -> set[int]:
    """Launch kernel_probe_smids on stream_ptr and return observed hardware SM IDs."""
    if n_blocks <= 0:
        raise ValueError("n_blocks must be positive")
    d_smids = malloc(n_blocks * 4)
    try:
        memset_i32(d_smids, -99, n_blocks)
        launch_probe_smids(stream_ptr, d_smids, n_blocks, n_blocks, spin_cycles)
        stream_synchronize(stream_ptr)
        values = memcpy_d2h_i32(d_smids, n_blocks)
    finally:
        free(d_smids)

    if any(v == -1 for v in values):
        raise CoreWeirError(-1, "Intra-kernel SM migration detected (%smid enter != exit)")
    if any(v < 0 for v in values):
        raise CoreWeirError(-1, "Incomplete SMID probe output (sentinel value remained)")
    return set(values)


def launch_fma_compute(
    stream_ptr: int,
    d_out: int,
    n: int,
    iters: int,
    num_blocks: int,
) -> None:
    """Launch compute-bound FMA kernel onto `stream_ptr`."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_launch_fma_compute(
            c_uint64(stream_ptr),
            c_uint64(d_out),
            c_int32(n),
            c_int32(iters),
            c_int32(num_blocks),
        ),
    )


def launch_stream_triad(
    stream_ptr: int,
    d_a: int,
    d_b: int,
    d_c: int,
    alpha: float,
    n_vec4: int,
    num_blocks: int,
) -> None:
    """Launch float4 STREAM Triad (`c = a + alpha * b`) onto `stream_ptr`."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_launch_stream_triad(
            c_uint64(stream_ptr),
            c_uint64(d_a),
            c_uint64(d_b),
            c_uint64(d_c),
            c_float(alpha),
            c_int32(n_vec4),
            c_int32(num_blocks),
        ),
    )


def launch_stream_triad_throttled(
    stream_ptr: int,
    d_a: int,
    d_b: int,
    d_c: int,
    alpha: float,
    n_vec4: int,
    num_blocks: int,
    d_flag: int,
    throttle_ns: int,
    check_stride: int,
) -> None:
    """Launch cooperative DRAM-throttled float4 STREAM Triad polling `d_flag`."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_launch_stream_triad_throttled(
            c_uint64(stream_ptr),
            c_uint64(d_a),
            c_uint64(d_b),
            c_uint64(d_c),
            c_float(alpha),
            c_int32(n_vec4),
            c_int32(num_blocks),
            c_uint64(d_flag),
            c_uint32(throttle_ns),
            c_int32(check_stride),
        ),
    )


def launch_set_flag(stream_ptr: int, d_flag: int, value: int) -> None:
    """Write a single L2-visible int32 flag on `stream_ptr`."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_launch_set_flag(
            c_uint64(stream_ptr), c_uint64(d_flag), c_int32(value)
        ),
    )


def query_max_persisting_l2_bytes(device: int = 0) -> dict[str, int]:
    """Query max persisting L2 cache size and max access-policy window size on `device`."""
    lib = _load_lib()
    max_persisting = c_int32(0)
    max_window = c_int32(0)
    _check(
        lib,
        lib.cw_query_max_persisting_l2_bytes(
            c_int32(device),
            ctypes.byref(max_persisting),
            ctypes.byref(max_window),
        ),
    )
    return {
        "device": int(device),
        "max_persisting_bytes": int(max_persisting.value),
        "max_window_bytes": int(max_window.value),
    }


def set_persisting_l2_limit(nbytes: int) -> None:
    """Configure `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` on the active CUDA context (0 to release)."""
    lib = _load_lib()
    _check(lib, lib.cw_set_persisting_l2_limit(c_uint64(nbytes)))


def stream_set_l2_access_policy(
    stream_ptr: int,
    base_ptr: int,
    num_bytes: int,
    hit_ratio: float = 1.0,
    hit_prop: int = CW_L2_ACCESS_PERSISTING,
    miss_prop: int = CW_L2_ACCESS_STREAMING,
) -> None:
    """Configure `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` on `stream_ptr`."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_stream_set_l2_access_policy(
            c_uint64(stream_ptr),
            c_uint64(base_ptr),
            c_uint64(num_bytes),
            c_float(hit_ratio),
            c_int32(hit_prop),
            c_int32(miss_prop),
        ),
    )


def launch_urgent_reduce(
    stream_ptr: int,
    d_in: int,
    d_out: int,
    n: int,
    fma_steps: int,
    num_blocks: int,
) -> None:
    """Launch urgent reduction kernel onto `stream_ptr`."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_launch_urgent_reduce(
            c_uint64(stream_ptr),
            c_uint64(d_in),
            c_uint64(d_out),
            c_int32(n),
            c_int32(fma_steps),
            c_int32(num_blocks),
        ),
    )


def graph_capture_probe_smids(
    capture_stream: int,
    d_smids: int,
    n_blocks: int = 256,
    out_len: Optional[int] = None,
    spin_cycles: int = 3_000_000,
) -> int:
    """Capture `kernel_probe_smids` on `capture_stream` and return a `CUgraphExec` handle."""
    lib = _load_lib()
    effective_out_len = n_blocks if out_len is None else out_len
    graph_exec = c_uint64(0)
    _check(
        lib,
        lib.cw_graph_capture_probe_smids(
            c_uint64(capture_stream),
            c_uint64(d_smids),
            c_int32(n_blocks),
            c_int32(effective_out_len),
            c_uint64(spin_cycles),
            ctypes.byref(graph_exec),
        ),
    )
    return int(graph_exec.value)


def graph_launch(graph_exec: int, stream_ptr: int) -> None:
    """Launch an instantiated `CUgraphExec` handle onto `stream_ptr`."""
    lib = _load_lib()
    _check(lib, lib.cw_graph_launch(c_uint64(graph_exec), c_uint64(stream_ptr)))


def graph_exec_destroy(graph_exec: int) -> None:
    """Destroy an instantiated `CUgraphExec` handle (no-op for 0)."""
    if graph_exec == 0:
        return
    lib = _load_lib()
    _check(lib, lib.cw_graph_exec_destroy(c_uint64(graph_exec)))


def cublas_create(workspace_bytes: int = 4 * 1024 * 1024) -> tuple[int, int]:
    """Allocate a dedicated cuBLAS handle and device workspace, returning `(handle, workspace)`."""
    lib = _load_lib()
    handle = c_uint64(0)
    workspace = c_uint64(0)
    _check(
        lib,
        lib.cw_cublas_create(
            c_uint64(workspace_bytes),
            ctypes.byref(handle),
            ctypes.byref(workspace),
        ),
    )
    return int(handle.value), int(workspace.value)


def cublas_destroy(handle: int, workspace: int) -> None:
    """Destroy a cuBLAS handle and device workspace created by `cublas_create`."""
    if handle == 0 and workspace == 0:
        return
    lib = _load_lib()
    _check(lib, lib.cw_cublas_destroy(c_uint64(handle), c_uint64(workspace)))


def cublas_gemm_f16(
    handle: int,
    stream_ptr: int,
    m: int,
    n: int,
    k: int,
    d_a: int,
    d_b: int,
    d_c: int,
) -> None:
    """Run row-major FP16 GEMM `C[m,n] = A[m,k] * B[k,n]` on `stream_ptr`."""
    lib = _load_lib()
    _check(
        lib,
        lib.cw_cublas_gemm_f16(
            c_uint64(handle),
            c_uint64(stream_ptr),
            c_int32(m),
            c_int32(n),
            c_int32(k),
            c_uint64(d_a),
            c_uint64(d_b),
            c_uint64(d_c),
        ),
    )


class GreenContextSplit:
    """2-way CUDA Green Context SM split exposing urgent and background CUstreams."""

    def __init__(
        self,
        device: int = 0,
        urgent_sms: int = 16,
        ignore_coscheduling: bool = False,
        enable_balanced_wq: bool = True,
    ) -> None:
        self._lib = _load_lib()
        self._device = int(device)
        self._closed = False

        out_u_sms = c_int32(0)
        out_b_sms = c_int32(0)
        out_gctx_u = c_uint64(0)
        out_stream_u = c_uint64(0)
        out_gctx_b = c_uint64(0)
        out_stream_b = c_uint64(0)

        rc = self._lib.cw_create_green_split(
            c_int32(self._device),
            c_int32(urgent_sms),
            c_int32(1 if ignore_coscheduling else 0),
            c_int32(1 if enable_balanced_wq else 0),
            ctypes.byref(out_u_sms),
            ctypes.byref(out_b_sms),
            ctypes.byref(out_gctx_u),
            ctypes.byref(out_stream_u),
            ctypes.byref(out_gctx_b),
            ctypes.byref(out_stream_b),
        )
        _check(self._lib, rc)

        self._urgent_sms = int(out_u_sms.value)
        self._bg_sms = int(out_b_sms.value)
        self._gctx_urgent = int(out_gctx_u.value)
        self._stream_urgent = int(out_stream_u.value)
        self._gctx_bg = int(out_gctx_b.value)
        self._stream_bg = int(out_stream_b.value)

    @property
    def device(self) -> int:
        """CUDA device ordinal for this split."""
        return self._device

    @property
    def urgent_sms(self) -> int:
        """Actual hardware SM count assigned to the urgent Green Context partition."""
        return self._urgent_sms

    @property
    def bg_sms(self) -> int:
        """Actual hardware SM count assigned to the background Green Context partition."""
        return self._bg_sms

    @property
    def urgent_stream(self) -> int:
        """Raw CUstream handle for the urgent partition."""
        if self._closed:
            raise CoreWeirError(-1, "GreenContextSplit is closed")
        return self._stream_urgent

    @property
    def bg_stream(self) -> int:
        """Raw CUstream handle for the background partition."""
        if self._closed:
            raise CoreWeirError(-1, "GreenContextSplit is closed")
        return self._stream_bg

    def to_pytorch_streams(self, torch_module: Any) -> tuple[Any, Any]:
        """Bind the fixed urgent and background CUstreams to PyTorch ExternalStreams."""
        return (
            torch_module.cuda.ExternalStream(self.urgent_stream, device=self._device),
            torch_module.cuda.ExternalStream(self.bg_stream, device=self._device),
        )

    def probe_smids(
        self,
        stream_ptr: int,
        n_blocks: int = 256,
        spin_cycles: int = 3_000_000,
    ) -> set[int]:
        """Probe observed hardware SM IDs on `stream_ptr` while this split is open."""
        if self._closed:
            raise CoreWeirError(-1, "GreenContextSplit is closed")
        return probe_smids(stream_ptr, n_blocks=n_blocks, spin_cycles=spin_cycles)

    def close(self) -> None:
        """Destroy the underlying CUDA Green Contexts and streams (idempotent)."""
        if self._closed:
            return
        gctx_u, stream_u = self._gctx_urgent, self._stream_urgent
        gctx_b, stream_b = self._gctx_bg, self._stream_bg
        self._gctx_urgent = 0
        self._stream_urgent = 0
        self._gctx_bg = 0
        self._stream_bg = 0
        self._closed = True
        if gctx_u or stream_u or gctx_b or stream_b:
            rc = self._lib.cw_destroy_green_split(
                c_uint64(gctx_u),
                c_uint64(stream_u),
                c_uint64(gctx_b),
                c_uint64(stream_b),
            )
            _check(self._lib, rc)

    def __enter__(self) -> GreenContextSplit:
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
                    f"GreenContextSplit.close() failed during __del__: {exc}",
                    ResourceWarning,
                    stacklevel=2,
                )


class GreenContextNwaySplit:
    """N-way (2..8) CUDA Green Context SM split."""

    def __init__(
        self,
        device: int = 0,
        min_sms: Sequence[int] = (8, 16, 36),
        ignore_coscheduling: bool = False,
        enable_balanced_wq: bool = True,
    ) -> None:
        n = len(min_sms)
        if n < 2 or n > CW_MAX_GREEN_PARTITIONS:
            raise ValueError(
                f"min_sms length must be in 2..={CW_MAX_GREEN_PARTITIONS}, got {n}"
            )
        self._lib = _load_lib()
        self._device = int(device)
        self._num_partitions = n
        self._closed = False

        actual_sms, gctxs, streams = create_green_n_split(
            device=self._device,
            min_sms=min_sms,
            ignore_coscheduling=ignore_coscheduling,
            enable_balanced_wq=enable_balanced_wq,
        )
        self._actual_sms = actual_sms
        self._gctxs = gctxs
        self._streams = streams

    @property
    def device(self) -> int:
        """CUDA device ordinal for this N-way split."""
        return self._device

    @property
    def num_partitions(self) -> int:
        """Number of disjoint SM partitions in this split."""
        return self._num_partitions

    @property
    def actual_sms(self) -> tuple[int, ...]:
        """Actual hardware SM counts assigned to each partition in order."""
        return self._actual_sms

    @property
    def streams(self) -> tuple[int, ...]:
        """Tuple of raw CUstream handles, one per partition."""
        if self._closed:
            raise CoreWeirError(-1, "GreenContextNwaySplit is closed")
        return self._streams

    @property
    def gctxs(self) -> tuple[int, ...]:
        """Tuple of raw CUgreenCtx handles, one per partition."""
        if self._closed:
            raise CoreWeirError(-1, "GreenContextNwaySplit is closed")
        return self._gctxs

    def to_pytorch_streams(self, torch_module: Any) -> tuple[Any, ...]:
        """Bind every partition CUstream to a fixed PyTorch ExternalStream."""
        return tuple(
            torch_module.cuda.ExternalStream(ptr, device=self._device)
            for ptr in self.streams
        )

    def probe_smids(
        self,
        stream_ptr: int,
        n_blocks: int = 256,
        spin_cycles: int = 3_000_000,
    ) -> set[int]:
        """Probe observed hardware SM IDs on `stream_ptr` while this N-way split is open."""
        if self._closed:
            raise CoreWeirError(-1, "GreenContextNwaySplit is closed")
        return probe_smids(stream_ptr, n_blocks=n_blocks, spin_cycles=spin_cycles)

    def probe_all_smids(
        self,
        n_blocks: int = 256,
        spin_cycles: int = 3_000_000,
    ) -> tuple[set[int], ...]:
        """Probe observed hardware SM IDs for every partition stream in order."""
        if self._closed:
            raise CoreWeirError(-1, "GreenContextNwaySplit is closed")
        return tuple(
            probe_smids(ptr, n_blocks=n_blocks, spin_cycles=spin_cycles)
            for ptr in self._streams
        )

    def close(self) -> None:
        """Synchronize and destroy all underlying Green Contexts and streams (idempotent)."""
        if self._closed:
            return
        n = self._num_partitions
        gctxs = self._gctxs
        streams = self._streams
        self._gctxs = tuple(0 for _ in range(n))
        self._streams = tuple(0 for _ in range(n))
        self._closed = True
        if any(gctxs) or any(streams):
            destroy_green_n_split(gctxs, streams)

    def __enter__(self) -> GreenContextNwaySplit:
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
                    f"GreenContextNwaySplit.close() failed during __del__: {exc}",
                    ResourceWarning,
                    stacklevel=2,
                )

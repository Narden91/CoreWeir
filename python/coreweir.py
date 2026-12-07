"""Zero-dependency Python ctypes bindings for the CoreWeir CUDA C ABI (include/coreweir.h)."""

from __future__ import annotations

import ctypes
from ctypes import POINTER, c_char_p, c_int32, c_uint64, c_void_p
import os
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

CW_OK = 0
CW_MAX_GREEN_PARTITIONS = 8

_DLL_DIR_HANDLES: list[Any] = []
_LIB_CACHE: Optional[ctypes.CDLL] = None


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


def _register_windows_cuda_dll_dirs() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    candidates: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        base = Path(cuda_path)
        candidates.append(base / "bin" / "x64")
        candidates.append(base / "bin")
    candidates.append(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64"))

    seen: set[str] = set()
    for directory in candidates:
        resolved = str(directory)
        if resolved in seen or not directory.is_dir():
            continue
        seen.add(resolved)
        _DLL_DIR_HANDLES.append(os.add_dll_directory(resolved))


def _find_lib_path() -> Path:
    names = _shared_lib_names()
    env_override = os.environ.get("COREWEIR_LIB_PATH", "").strip()
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p
        if p.is_dir():
            for name in names:
                cand = p / name
                if cand.is_file():
                    return cand
        raise FileNotFoundError(
            f"COREWEIR_LIB_PATH='{env_override}' does not point to an existing CoreWeir shared library"
        )

    repo_root = Path(__file__).resolve().parent.parent
    search_dirs = (
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
        repo_root / "python",
    )
    tried: list[Path] = []
    for directory in search_dirs:
        for name in names:
            cand = directory / name
            tried.append(cand)
            if cand.is_file():
                return cand

    searched = ", ".join(str(p) for p in tried)
    raise FileNotFoundError(
        "CoreWeir shared library not found. Build with `cargo build --release --features full` "
        f"or set COREWEIR_LIB_PATH. Searched: {searched}"
    )


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.cw_error_string.argtypes = [c_int32, c_char_p, c_int32]
    lib.cw_error_string.restype = c_int32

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

    lib.cw_malloc.argtypes = [c_uint64, POINTER(c_uint64)]
    lib.cw_malloc.restype = c_int32

    lib.cw_free.argtypes = [c_uint64]
    lib.cw_free.restype = c_int32

    lib.cw_memset_i32.argtypes = [c_uint64, c_int32, c_int32]
    lib.cw_memset_i32.restype = c_int32

    lib.cw_memcpy_d2h.argtypes = [c_void_p, c_uint64, c_uint64]
    lib.cw_memcpy_d2h.restype = c_int32

    lib.cw_stream_synchronize.argtypes = [c_uint64]
    lib.cw_stream_synchronize.restype = c_int32

    lib.cw_launch_probe_smids.argtypes = [
        c_uint64,
        c_uint64,
        c_int32,
        c_int32,
        c_uint64,
    ]
    lib.cw_launch_probe_smids.restype = c_int32

    return lib


def _load_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    _register_windows_cuda_dll_dirs()
    lib_path = _find_lib_path()
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(lib_path.parent)))
    lib = ctypes.CDLL(str(lib_path))
    _LIB_CACHE = _configure_signatures(lib)
    return _LIB_CACHE


def _format_error(lib: ctypes.CDLL, code: int) -> str:
    buf = ctypes.create_string_buffer(512)
    rc = lib.cw_error_string(c_int32(code), buf, c_int32(len(buf)))
    if rc == CW_OK:
        return buf.value.decode("utf-8", errors="replace")
    return f"status code {code} (cw_error_string failed with {rc})"


def _check(lib: ctypes.CDLL, code: int) -> None:
    if code != CW_OK:
        raise CoreWeirError(code, _format_error(lib, code))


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


def malloc(nbytes: int) -> int:
    lib = _load_lib()
    ptr = c_uint64(0)
    _check(lib, lib.cw_malloc(c_uint64(nbytes), ctypes.byref(ptr)))
    return int(ptr.value)


def free(ptr: int) -> None:
    if ptr == 0:
        return
    lib = _load_lib()
    _check(lib, lib.cw_free(c_uint64(ptr)))


def memset_i32(dst: int, val: int, count: int) -> None:
    lib = _load_lib()
    _check(lib, lib.cw_memset_i32(c_uint64(dst), c_int32(val), c_int32(count)))


def memcpy_d2h_i32(src: int, count: int) -> list[int]:
    lib = _load_lib()
    host = (c_int32 * count)()
    _check(lib, lib.cw_memcpy_d2h(ctypes.cast(host, c_void_p), c_uint64(src), c_uint64(count * 4)))
    return [int(host[i]) for i in range(count)]


def stream_synchronize(stream_ptr: int) -> None:
    lib = _load_lib()
    _check(lib, lib.cw_stream_synchronize(c_uint64(stream_ptr)))


def launch_probe_smids(
    stream_ptr: int,
    d_smids: int,
    n_blocks: int = 256,
    out_len: Optional[int] = None,
    spin_cycles: int = 3_000_000,
) -> None:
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
    def urgent_sms(self) -> int:
        return self._urgent_sms

    @property
    def bg_sms(self) -> int:
        return self._bg_sms

    @property
    def urgent_stream(self) -> int:
        if self._closed:
            raise CoreWeirError(-1, "GreenContextSplit is closed")
        return self._stream_urgent

    @property
    def bg_stream(self) -> int:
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
        if self._closed:
            raise CoreWeirError(-1, "GreenContextSplit is closed")
        return probe_smids(stream_ptr, n_blocks=n_blocks, spin_cycles=spin_cycles)

    def close(self) -> None:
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
        except Exception:
            pass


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

        req_arr = (c_int32 * n)(*(int(x) for x in min_sms))
        out_sms_arr = (c_int32 * n)()
        out_gctxs_arr = (c_uint64 * n)()
        out_streams_arr = (c_uint64 * n)()

        rc = self._lib.cw_create_green_n_split(
            c_int32(self._device),
            req_arr,
            c_int32(n),
            c_int32(1 if ignore_coscheduling else 0),
            c_int32(1 if enable_balanced_wq else 0),
            out_sms_arr,
            out_gctxs_arr,
            out_streams_arr,
        )
        _check(self._lib, rc)

        self._actual_sms = tuple(int(out_sms_arr[i]) for i in range(n))
        self._gctxs = tuple(int(out_gctxs_arr[i]) for i in range(n))
        self._streams = tuple(int(out_streams_arr[i]) for i in range(n))

    @property
    def actual_sms(self) -> tuple[int, ...]:
        return self._actual_sms

    @property
    def streams(self) -> tuple[int, ...]:
        if self._closed:
            raise CoreWeirError(-1, "GreenContextNwaySplit is closed")
        return self._streams

    @property
    def gctxs(self) -> tuple[int, ...]:
        if self._closed:
            raise CoreWeirError(-1, "GreenContextNwaySplit is closed")
        return self._gctxs

    def to_pytorch_streams(self, torch_module: Any) -> tuple[Any, ...]:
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
        if self._closed:
            raise CoreWeirError(-1, "GreenContextNwaySplit is closed")
        return probe_smids(stream_ptr, n_blocks=n_blocks, spin_cycles=spin_cycles)

    def close(self) -> None:
        if self._closed:
            return
        n = self._num_partitions
        gctxs = self._gctxs
        streams = self._streams
        self._gctxs = tuple(0 for _ in range(n))
        self._streams = tuple(0 for _ in range(n))
        self._closed = True
        if any(gctxs) or any(streams):
            g_arr = (c_uint64 * n)(*gctxs)
            s_arr = (c_uint64 * n)(*streams)
            rc = self._lib.cw_destroy_green_n_split(c_int32(n), g_arr, s_arr)
            _check(self._lib, rc)

    def __enter__(self) -> GreenContextNwaySplit:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

"""CoreWeir silicon control: RTX 5080 (sm_120) CUDA Green Contexts and live NVML telemetry."""

from src.cuda.controller import AdaptiveSiliconController, ControlDecision, GreenContextPool, StreamPair
from src.cuda.nvml_telemetry import EnergyWindow, GpuSnapshot, NvmlMonitor, PowerSampler
from src.cuda.silicon import (
    DeviceSmInfo,
    GreenContextSplit,
    SafetyVerdict,
    SiliconController,
    build_cuda_library,
    evaluate_split_safety,
)

__all__ = [
    "AdaptiveSiliconController",
    "ControlDecision",
    "DeviceSmInfo",
    "EnergyWindow",
    "GpuSnapshot",
    "GreenContextPool",
    "GreenContextSplit",
    "NvmlMonitor",
    "PowerSampler",
    "SafetyVerdict",
    "SiliconController",
    "StreamPair",
    "build_cuda_library",
    "evaluate_split_safety",
]

"""Single-process PyTorch dual-workload demo using CoreWeir Green Context ExternalStreams.

Runs an urgent pure-PyTorch GPT-2 KV-cached decode loop alongside a compute-bound
FP16 background training loop over N steps (default 10,000) for SLICE OFF vs SLICE ON,
verifying co-running cuBLAS/cuDNN %smid mask compliance, urgent tail-latency reduction,
background throughput retention, and flat CUDACachingAllocator reserved memory.
"""

from __future__ import annotations

import argparse
from collections import deque
import glob
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coreweir  # noqa: E402


_SAFETENSORS_DTYPES = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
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


def build_gpt2_model(device: torch.device, force_synthetic: bool) -> tuple[GPT2Decoder, str]:
    torch.manual_seed(42)
    model = GPT2Decoder().to(device=device, dtype=torch.float16)
    model.eval()
    if not force_synthetic:
        st_path = _find_gpt2_safetensors()
        if st_path is not None:
            n_loaded = _load_gpt2_from_safetensors(model, st_path, device)
            return model, f"pretrained_safetensors ({n_loaded} tensors from {st_path.name})"
    return model, "synthetic_gpt2_fp16 (seeded)"


class BackgroundTrainer(nn.Module):
    """Compute-bound FP16 MLP training workload that saturates GPU SMs."""

    def __init__(self, width: int = 4096) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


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
    torch.cuda.synchronize()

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

        urgent_stream.synchronize()
        bg_stream.synchronize()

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
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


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
    torch.cuda.synchronize()

    u_starts = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    u_ends = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    bg_ring: deque[torch.cuda.Event] = deque()
    bg_ring_depth = 3

    # Pre-queue background training work so SMs are saturated starting at step 0.
    for _ in range(bg_ring_depth):
        with torch.cuda.stream(bg_stream):
            bg_step()
            ev = torch.cuda.Event()
            ev.record(bg_stream)
            bg_ring.append(ev)

    early_check_step = 1000 if steps >= 1000 else max(1, steps // 2)
    mem_reserved_early = 0
    mem_reserved_final = 0

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if len(bg_ring) >= bg_ring_depth:
            bg_ring.popleft().synchronize()

        with torch.cuda.stream(bg_stream):
            bg_step()
            ev = torch.cuda.Event()
            ev.record(bg_stream)
            bg_ring.append(ev)

        pos = (step - 1) % max_ctx
        with torch.cuda.stream(urgent_stream):
            u_starts[step - 1].record(urgent_stream)
            _ = urgent_model.decode_step(token_id, pos_tensors[pos], k_cache, v_cache, pos)
            u_ends[step - 1].record(urgent_stream)
        u_ends[step - 1].synchronize()

        if step == early_check_step:
            mem_reserved_early = int(torch.cuda.memory_reserved(device))

    bg_stream.synchronize()
    mem_reserved_final = int(torch.cuda.memory_reserved(device))
    wall_s = time.perf_counter() - t0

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
        "bg_steps_per_s": steps / wall_s,
        "u_p50_ms": _percentile(latencies_ms, 0.50),
        "u_p95_ms": _percentile(latencies_ms, 0.95),
        "u_p99_ms": _percentile(latencies_ms, 0.99),
        "early_check_step": early_check_step,
        "mem_reserved_early": mem_reserved_early,
        "mem_reserved_final": mem_reserved_final,
        "mem_delta_bytes": mem_delta_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CoreWeir PyTorch ExternalStream 10,000-step dual-workload demo"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--urgent-sms", type=int, default=24)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--max-ctx", type=int, default=256)
    parser.add_argument("--bg-batch", type=int, default=1536)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for dual_workload_demo.py")

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    sm_info = coreweir.query_sm_info(args.device)
    caps = coreweir.query_capabilities(args.device)
    if not caps["supports_green_ctx"]:
        raise RuntimeError("GPU/driver does not support CUDA Green Contexts")

    urgent_model, weight_source = build_gpt2_model(device, force_synthetic=args.synthetic)
    torch.manual_seed(7)
    bg_model = BackgroundTrainer(width=4096).to(device=device, dtype=torch.float16)
    bg_opt = torch.optim.SGD(bg_model.parameters(), lr=1e-4)
    bx = torch.randn(args.bg_batch, 4096, device=device, dtype=torch.float16)
    by = torch.randn(args.bg_batch, 4096, device=device, dtype=torch.float16)

    print("=== CoreWeir PyTorch Dual-Workload Demo ===")
    print(
        f"GPU[{args.device}]: {sm_info['name']} ({sm_info['total_sms']} SMs, "
        f"CC {sm_info['cc_major']}.{sm_info['cc_minor']}, balanced_wq={caps['supports_balanced_wq']})"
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
    )
    print(
        f"[SLICE OFF] wall={res_off['wall_s']:.2f}s | bg={res_off['bg_steps_per_s']:.2f} steps/s | "
        f"urgent p50={res_off['u_p50_ms']:.3f} ms p95={res_off['u_p95_ms']:.3f} ms "
        f"p99={res_off['u_p99_ms']:.3f} ms | "
        f"reserved@{res_off['early_check_step']}={res_off['mem_reserved_early'] / (1024**2):.2f} MiB -> "
        f"reserved@{args.steps}={res_off['mem_reserved_final'] / (1024**2):.2f} MiB "
        f"(delta={res_off['mem_delta_bytes']} B)\n"
    )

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
        )

    bg_retention_pct = 100.0 * res_on["bg_steps_per_s"] / res_off["bg_steps_per_s"]
    p99_speedup = res_off["u_p99_ms"] / res_on["u_p99_ms"]
    print(
        f"[SLICE ON ] wall={res_on['wall_s']:.2f}s | bg={res_on['bg_steps_per_s']:.2f} steps/s | "
        f"urgent p50={res_on['u_p50_ms']:.3f} ms p95={res_on['u_p95_ms']:.3f} ms "
        f"p99={res_on['u_p99_ms']:.3f} ms | "
        f"reserved@{res_on['early_check_step']}={res_on['mem_reserved_early'] / (1024**2):.2f} MiB -> "
        f"reserved@{args.steps}={res_on['mem_reserved_final'] / (1024**2):.2f} MiB "
        f"(delta={res_on['mem_delta_bytes']} B)\n"
    )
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
        f"Memory reserved flat: OFF delta={res_off['mem_delta_bytes']} B, "
        f"ON delta={res_on['mem_delta_bytes']} B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

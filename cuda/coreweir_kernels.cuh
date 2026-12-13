#ifndef COREWEIR_KERNELS_CUH
#define COREWEIR_KERNELS_CUH

#include <cuda_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float splitmix_uniform_signed(uint64_t seed, uint32_t index) {
    // Mix seed and element index via SplitMix64 for uncorrelated zero-mean streams.
    uint64_t z = seed ^ (static_cast<uint64_t>(index) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Map top 24 bits symmetrically onto (-1, 1) with zero expectation.
    const uint32_t bits = static_cast<uint32_t>(z >> 40);
    const float unit = (static_cast<float>(bits) + 0.5f) * (1.0f / 16777216.0f);
    return unit * 2.0f - 1.0f;
}

// ---------------------------------------------------------------------------
// Device kernels (64-bit grid-stride indexing prevents int32 overflow)
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(256)
void kernel_fill_i32(int32_t* __restrict__ out, int32_t val, int32_t count) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    const int64_t n64 = static_cast<int64_t>(count);
    for (int64_t i = idx; i < n64; i += stride) {
        out[i] = val;
    }
}

extern "C" __global__ __launch_bounds__(256)
void kernel_fill_f32(float* __restrict__ out, int32_t n, uint64_t seed) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    const int64_t n64 = static_cast<int64_t>(n);
    for (int64_t i = idx; i < n64; i += stride) {
        out[i] = 0.5f * splitmix_uniform_signed(seed, static_cast<uint32_t>(i));
    }
}

extern "C" __global__ __launch_bounds__(256)
void kernel_fill_f16(__half* __restrict__ out, int32_t n, uint64_t seed, float half_range) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    const int64_t n64 = static_cast<int64_t>(n);
    for (int64_t i = idx; i < n64; i += stride) {
        const float v = half_range * splitmix_uniform_signed(seed, static_cast<uint32_t>(i));
        out[i] = __float2half(v);
    }
}

// Records the hardware SM ID before and after a busy-wait so concurrent blocks
// spread across every SM assigned to the target Green Context and detect any
// intra-kernel SM migration.
extern "C" __global__ void kernel_probe_smids(int32_t* __restrict__ smids, unsigned long long spin_cycles) {
    if (threadIdx.x == 0) {
        unsigned int smid_enter = 0;
        unsigned int smid_exit = 0;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_enter));
        const unsigned long long start = clock64();
        while ((clock64() - start) < spin_cycles) {
            // Keep block resident on its assigned SM long enough to expose partitioning.
        }
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_exit));
        smids[blockIdx.x] = (smid_enter == smid_exit) ? static_cast<int32_t>(smid_enter) : -1;
    }
}

// Compute-bound FP32 FMA kernel: 4 independent accumulator chains hide FMA
// pipeline latency while issuing negligible global memory traffic.
extern "C" __global__ __launch_bounds__(256)
void kernel_fma_compute(float* __restrict__ out, int32_t n, int32_t iters) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    const int64_t n64 = static_cast<int64_t>(n);
    const float a = 1.000001f;
    const float b = 0.000001f;

    for (int64_t i = idx; i < n64; i += stride) {
        float x0 = static_cast<float>(i & 255LL) * 0.001f + 0.1f;
        float x1 = x0 + 0.25f;
        float x2 = x0 + 0.50f;
        float x3 = x0 + 0.75f;
        #pragma unroll 4
        for (int32_t k = 0; k < iters; ++k) {
            x0 = fmaf(x0, a, b);
            x1 = fmaf(x1, a, b);
            x2 = fmaf(x2, a, b);
            x3 = fmaf(x3, a, b);
        }
        out[i] = x0 + x1 + x2 + x3;
    }
}

// Memory-bandwidth-bound streaming triad (float4 = 16-byte coalesced transactions)
// demonstrating shared L2/GDDR7 contention that SM partitioning cannot isolate.
extern "C" __global__ __launch_bounds__(256)
void kernel_stream_triad_vec4(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ c,
    float alpha,
    int32_t n_vec4
) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    const int64_t n64 = static_cast<int64_t>(n_vec4);
    for (int64_t i = idx; i < n64; i += stride) {
        const float4 va = __ldg(&a[i]);
        const float4 vb = __ldg(&b[i]);
        float4 vc;
        vc.x = fmaf(alpha, vb.x, va.x);
        vc.y = fmaf(alpha, vb.y, va.y);
        vc.z = fmaf(alpha, vb.z, va.z);
        vc.w = fmaf(alpha, vb.w, va.w);
        c[i] = vc;
    }
}

// Cooperative DRAM-throttled streaming triad: every `check_stride` loop iterations,
// polls `urgent_active_flag` via `__ldcg` (L2-cached load bypassing L1) and yields
// memory issue pressure via `__nanosleep(throttle_ns)` while an urgent kernel runs.
extern "C" __global__ __launch_bounds__(256)
void kernel_stream_triad_throttled_vec4(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ c,
    float alpha,
    int32_t n_vec4,
    const int32_t* __restrict__ urgent_active_flag,
    uint32_t throttle_ns,
    int32_t check_stride
) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    const int64_t n64 = static_cast<int64_t>(n_vec4);
    const int32_t poll_stride = (check_stride > 0) ? check_stride : 1;
    const bool enable_poll = (throttle_ns > 0U);
    int32_t countdown = 0;

    for (int64_t i = idx; i < n64; i += stride) {
        if (enable_poll) {
            if (countdown == 0) {
                // Single lane-0 L2-bypass load + active-warp broadcast cuts flag traffic 32x
                // while staying sound on sm_70+ when tail iterations have partial active warps.
                const unsigned int active_mask = __activemask();
                int32_t active = 0;
                if ((threadIdx.x & 31) == 0) {
                    active = __ldcg(urgent_active_flag);
                }
                active = __shfl_sync(active_mask, active, 0);
                if (active != 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(throttle_ns);
#endif
                }
                countdown = poll_stride;
            }
            --countdown;
        }
        const float4 va = __ldg(&a[i]);
        const float4 vb = __ldg(&b[i]);
        float4 vc;
        vc.x = fmaf(alpha, vb.x, va.x);
        vc.y = fmaf(alpha, vb.y, va.y);
        vc.z = fmaf(alpha, vb.z, va.z);
        vc.w = fmaf(alpha, vb.w, va.w);
        c[i] = vc;
    }
}

extern "C" __global__ void kernel_set_i32_flag(int32_t* __restrict__ flag, int32_t value) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicExch(flag, value);
        __threadfence();
    }
}

// Latency-critical warp-shuffle reduction + light compute kernel.
extern "C" __global__ __launch_bounds__(256)
void kernel_urgent_reduce(
    const float* __restrict__ in,
    float* __restrict__ out,
    int32_t n,
    int32_t fma_steps
) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    const int64_t n64 = static_cast<int64_t>(n);
    float acc = 0.0f;
    for (int64_t i = idx; i < n64; i += stride) {
        float v = __ldg(&in[i]);
        #pragma unroll 4
        for (int32_t k = 0; k < fma_steps; ++k) {
            v = fmaf(v, 0.99999f, 0.00001f);
        }
        acc += v;
    }

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warp_rem = static_cast<int>(blockDim.x) - (warp_id << 5);
    const int warp_lanes = (warp_rem < 32) ? warp_rem : 32;
    const unsigned int warp_mask = __activemask();
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(warp_mask, acc, offset);
        if (lane + offset < warp_lanes) {
            acc += other;
        }
    }

    __shared__ float warp_sums[8];
    if (lane == 0 && warp_id < 8) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int num_warps = ((static_cast<int>(blockDim.x) + 31) >> 5);
        const int capped_warps = (num_warps < 8) ? num_warps : 8;
        float block_sum = (lane < capped_warps) ? warp_sums[lane] : 0.0f;
        const unsigned int w0_mask = __activemask();
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(w0_mask, block_sum, offset);
            if (lane + offset < warp_lanes) {
                block_sum += other;
            }
        }
        if (lane == 0) {
            out[blockIdx.x] = block_sum;
        }
    }
}

#endif /* COREWEIR_KERNELS_CUH */

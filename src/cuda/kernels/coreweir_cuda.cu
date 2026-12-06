// CoreWeir — Native CUDA C++ library for Blackwell (sm_120) SM control.
//
// Compiles directly against CUDA 13.1 <cuda.h> so CUdevResource / CUgreenCtx ABI
// matches the driver byte-for-byte. Exposes:
//   1. CUDA Green Context SM partitioning (cuDevSmResourceSplitByCount + cuGreenCtxCreate).
//   2. Hardware %smid probe kernel (proves spatial SM isolation on silicon).
//   3. Compute-bound FMA kernel (SM pipeline limited) vs. float4 streaming triad (GDDR7/L2 limited).
//   4. Latency-critical warp-shuffle reduction kernel (urgent collective / inference task).

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef _WIN32
#define CW_EXPORT __declspec(dllexport)
#else
#define CW_EXPORT
#endif

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

// Records the hardware SM ID of each block after a short busy-wait so concurrent blocks
// spread across every SM assigned to the target Green Context.
__global__ void kernel_probe_smids(int* __restrict__ smids, unsigned long long spin_cycles) {
    if (threadIdx.x == 0) {
        unsigned int smid = 0;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        unsigned long long start = clock64();
        while ((clock64() - start) < spin_cycles) {
            // Keep block resident on its assigned SM long enough to prevent instant SM reuse.
        }
        smids[blockIdx.x] = static_cast<int>(smid);
    }
}

// Compute-bound FP32 FMA kernel: 4 independent accumulator chains hide FMA pipeline latency
// while issuing almost zero global memory traffic (high arithmetic intensity).
__global__ __launch_bounds__(256)
void kernel_fma_compute(float* __restrict__ out, int n, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    const float a = 1.000001f;
    const float b = 0.000001f;

    for (int i = idx; i < n; i += stride) {
        float x0 = static_cast<float>(i & 255) * 0.001f + 0.1f;
        float x1 = x0 + 0.25f;
        float x2 = x0 + 0.50f;
        float x3 = x0 + 0.75f;
        #pragma unroll 4
        for (int k = 0; k < iters; ++k) {
            x0 = fmaf(x0, a, b);
            x1 = fmaf(x1, a, b);
            x2 = fmaf(x2, a, b);
            x3 = fmaf(x3, a, b);
        }
        out[i] = x0 + x1 + x2 + x3;
    }
}

// Memory-bandwidth-bound streaming triad (float4 = 16-byte coalesced transactions)
// to test the shared L2/GDDR7 hardware boundary where SM partitioning alone cannot isolate bandwidth.
__global__ __launch_bounds__(256)
void kernel_stream_triad_vec4(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ c,
    float alpha,
    int n_vec4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n_vec4; i += stride) {
        float4 va = __ldg(&a[i]);
        float4 vb = __ldg(&b[i]);
        float4 vc;
        vc.x = fmaf(alpha, vb.x, va.x);
        vc.y = fmaf(alpha, vb.y, va.y);
        vc.z = fmaf(alpha, vb.z, va.z);
        vc.w = fmaf(alpha, vb.w, va.w);
        c[i] = vc;
    }
}

// Latency-critical warp-shuffle reduction + light compute kernel, representing urgent
// telemetry/collective work competing for SM issue slots against a heavy background job.
__global__ __launch_bounds__(256)
void kernel_urgent_reduce(
    const float* __restrict__ in,
    float* __restrict__ out,
    int n,
    int fma_steps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        float v = __ldg(&in[i]);
        #pragma unroll 4
        for (int k = 0; k < fma_steps; ++k) {
            v = fmaf(v, 0.99999f, 0.00001f);
        }
        acc += v;
    }

    // Warp-level tree reduction (no shared-memory bank conflicts).
    unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(mask, acc, offset);
    }

    __shared__ float warp_sums[8];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(mask, block_sum, offset);
        }
        if (lane == 0) {
            out[blockIdx.x] = block_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// C ABI exports (Green Contexts + Kernel Launchers)
// ---------------------------------------------------------------------------

extern "C" {

CW_EXPORT int cw_query_sm_info(
    int device_index,
    int* out_total_sms,
    int* out_min_partition,
    int* out_cosched_align
) {
    if (cudaSetDevice(device_index) != cudaSuccess) {
        return -1;
    }
    if (cudaFree(nullptr) != cudaSuccess) {
        return -2;
    }
    CUdevice dev = 0;
    CUresult r = cuDeviceGet(&dev, device_index);
    if (r != CUDA_SUCCESS) return static_cast<int>(r);

    CUdevResource sm_res{};
    r = cuDeviceGetDevResource(dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM);
    if (r != CUDA_SUCCESS) return static_cast<int>(r);

    *out_total_sms = static_cast<int>(sm_res.sm.smCount);
    *out_min_partition = static_cast<int>(sm_res.sm.minSmPartitionSize);
    *out_cosched_align = static_cast<int>(sm_res.sm.smCoscheduledAlignment);
    return 0;
}

CW_EXPORT int cw_create_green_split(
    int device_index,
    int urgent_min_sms,
    int ignore_coscheduling,
    int* out_urgent_sms,
    int* out_bg_sms,
    uint64_t* out_gctx_urgent,
    uint64_t* out_stream_urgent,
    uint64_t* out_gctx_bg,
    uint64_t* out_stream_bg
) {
    if (cudaSetDevice(device_index) != cudaSuccess) return -1;
    if (cudaFree(nullptr) != cudaSuccess) return -2;

    CUdevice dev = 0;
    CUresult r = cuDeviceGet(&dev, device_index);
    if (r != CUDA_SUCCESS) return static_cast<int>(r);

    CUdevResource full_sm{};
    r = cuDeviceGetDevResource(dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM);
    if (r != CUDA_SUCCESS) return static_cast<int>(r);

    CUdevResource urgent_res{};
    CUdevResource bg_res{};
    unsigned int nb_groups = 1;
    unsigned int split_flags = ignore_coscheduling ? CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING : 0u;

    r = cuDevSmResourceSplitByCount(
        &urgent_res,
        &nb_groups,
        &full_sm,
        &bg_res,
        split_flags,
        static_cast<unsigned int>(urgent_min_sms)
    );
    if (r != CUDA_SUCCESS) return static_cast<int>(r);
    if (nb_groups < 1 || bg_res.type != CU_DEV_RESOURCE_TYPE_SM || bg_res.sm.smCount == 0) {
        return -10;
    }

    CUdevResourceDesc desc_urgent = nullptr;
    CUdevResourceDesc desc_bg = nullptr;
    CUgreenCtx gctx_urgent = nullptr;
    CUgreenCtx gctx_bg = nullptr;
    CUstream stream_urgent = nullptr;
    CUstream stream_bg = nullptr;

    r = cuDevResourceGenerateDesc(&desc_urgent, &urgent_res, 1);
    if (r != CUDA_SUCCESS) return static_cast<int>(r);

    r = cuDevResourceGenerateDesc(&desc_bg, &bg_res, 1);
    if (r != CUDA_SUCCESS) return static_cast<int>(r);

    r = cuGreenCtxCreate(&gctx_urgent, desc_urgent, dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (r != CUDA_SUCCESS) return static_cast<int>(r);

    r = cuGreenCtxCreate(&gctx_bg, desc_bg, dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (r != CUDA_SUCCESS) {
        cuGreenCtxDestroy(gctx_urgent);
        return static_cast<int>(r);
    }

    // Use identical stream priority (0) so benchmark differences reflect SM partitioning alone.
    r = cuGreenCtxStreamCreate(&stream_urgent, gctx_urgent, CU_STREAM_NON_BLOCKING, 0);
    if (r != CUDA_SUCCESS) {
        cuGreenCtxDestroy(gctx_bg);
        cuGreenCtxDestroy(gctx_urgent);
        return static_cast<int>(r);
    }

    r = cuGreenCtxStreamCreate(&stream_bg, gctx_bg, CU_STREAM_NON_BLOCKING, 0);
    if (r != CUDA_SUCCESS) {
        cuStreamDestroy(stream_urgent);
        cuGreenCtxDestroy(gctx_bg);
        cuGreenCtxDestroy(gctx_urgent);
        return static_cast<int>(r);
    }

    *out_urgent_sms = static_cast<int>(urgent_res.sm.smCount);
    *out_bg_sms = static_cast<int>(bg_res.sm.smCount);
    *out_gctx_urgent = reinterpret_cast<uint64_t>(gctx_urgent);
    *out_stream_urgent = reinterpret_cast<uint64_t>(stream_urgent);
    *out_gctx_bg = reinterpret_cast<uint64_t>(gctx_bg);
    *out_stream_bg = reinterpret_cast<uint64_t>(stream_bg);
    return 0;
}

CW_EXPORT int cw_destroy_green_split(
    uint64_t gctx_urgent,
    uint64_t stream_urgent,
    uint64_t gctx_bg,
    uint64_t stream_bg
) {
    int rc = 0;
    if (stream_urgent) {
        CUresult r = cuStreamDestroy(reinterpret_cast<CUstream>(stream_urgent));
        if (r != CUDA_SUCCESS) rc = static_cast<int>(r);
    }
    if (stream_bg) {
        CUresult r = cuStreamDestroy(reinterpret_cast<CUstream>(stream_bg));
        if (r != CUDA_SUCCESS) rc = static_cast<int>(r);
    }
    if (gctx_urgent) {
        CUresult r = cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(gctx_urgent));
        if (r != CUDA_SUCCESS) rc = static_cast<int>(r);
    }
    if (gctx_bg) {
        CUresult r = cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(gctx_bg));
        if (r != CUDA_SUCCESS) rc = static_cast<int>(r);
    }
    return rc;
}

CW_EXPORT int cw_launch_probe_smids(
    uint64_t stream_handle,
    uint64_t d_smids_ptr,
    int num_blocks,
    unsigned long long spin_cycles
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
    int* d_smids = reinterpret_cast<int*>(d_smids_ptr);
    kernel_probe_smids<<<num_blocks, 32, 0, s>>>(d_smids, spin_cycles);
    return static_cast<int>(cudaGetLastError());
}

CW_EXPORT int cw_launch_fma_compute(
    uint64_t stream_handle,
    uint64_t d_out_ptr,
    int n,
    int iters,
    int num_blocks
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
    float* d_out = reinterpret_cast<float*>(d_out_ptr);
    kernel_fma_compute<<<num_blocks, 256, 0, s>>>(d_out, n, iters);
    return static_cast<int>(cudaGetLastError());
}

CW_EXPORT int cw_launch_stream_triad(
    uint64_t stream_handle,
    uint64_t d_a_ptr,
    uint64_t d_b_ptr,
    uint64_t d_c_ptr,
    float alpha,
    int n_vec4,
    int num_blocks
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
    const float4* a = reinterpret_cast<const float4*>(d_a_ptr);
    const float4* b = reinterpret_cast<const float4*>(d_b_ptr);
    float4* c = reinterpret_cast<float4*>(d_c_ptr);
    kernel_stream_triad_vec4<<<num_blocks, 256, 0, s>>>(a, b, c, alpha, n_vec4);
    return static_cast<int>(cudaGetLastError());
}

CW_EXPORT int cw_launch_urgent_reduce(
    uint64_t stream_handle,
    uint64_t d_in_ptr,
    uint64_t d_out_ptr,
    int n,
    int fma_steps,
    int num_blocks
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
    const float* d_in = reinterpret_cast<const float*>(d_in_ptr);
    float* d_out = reinterpret_cast<float*>(d_out_ptr);
    kernel_urgent_reduce<<<num_blocks, 256, 0, s>>>(d_in, d_out, n, fma_steps);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

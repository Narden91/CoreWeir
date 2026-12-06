// CoreWeir — Native CUDA C++ library for Blackwell (sm_120) SM control.
//
// Compiles directly against CUDA 13.1 <cuda.h>, <cuda_runtime.h>, and <cublas_v2.h>
// so CUdevResource / CUgreenCtx ABI matches the driver byte-for-byte.
//
// Hardware Isolation Limits (RTX 5080 Laptop GPU, sm_120):
//   - CUgreenCtx partitions SMs (minimum 8 SMs, 8-SM co-scheduled alignment on
//     60 total SMs, leaving 52/44/36 remainder SMs) and optionally configures
//     CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED workqueues.
//   - Green Contexts do NOT partition the shared 48 MB L2 cache, GDDR7 memory
//     controllers, or PCIe bus. Memory-bandwidth-bound kernels saturate shared
//     memory channels regardless of SM slicing.
//   - cuDevSmResourceSplitByCount guarantees structured co-scheduling for urgent_res
//     only; the remainder partition (bg_res) is unstructured and experiences wave
//     quantization on fixed-grid background launches.

#include "coreweir_cuda.h"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

inline int32_t wrap_driver(CUresult r) {
    return (r == CUDA_SUCCESS) ? CW_OK : (CW_ERR_DRIVER_BASE + static_cast<int32_t>(r));
}

inline int32_t wrap_runtime(cudaError_t err) {
    return (err == cudaSuccess) ? CW_OK : (CW_ERR_RUNTIME_BASE + static_cast<int32_t>(err));
}

inline int32_t wrap_cublas(cublasStatus_t st) {
    return (st == CUBLAS_STATUS_SUCCESS) ? CW_OK : (CW_ERR_CUBLAS_BASE + static_cast<int32_t>(st));
}

inline int32_t copy_cstr_bounded(const char* src, char* dst, int32_t cap) {
    if (dst == nullptr || cap <= 0) {
        return CW_ERR_INVALID_ARG;
    }
    if (src == nullptr) {
        dst[0] = '\0';
        return CW_OK;
    }
    const size_t len = std::strlen(src);
    const size_t ucap = static_cast<size_t>(cap);
    if (len + 1 > ucap) {
        std::memcpy(dst, src, ucap - 1);
        dst[ucap - 1] = '\0';
        return CW_ERR_BUFFER_TOO_SMALL;
    }
    std::memcpy(dst, src, len + 1);
    return CW_OK;
}

__device__ __forceinline__ float splitmix_uniform_signed(uint64_t seed, uint32_t index) {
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

}  // namespace

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__global__ void kernel_fill_i32(int32_t* __restrict__ out, int32_t val, int32_t count) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t stride = static_cast<int32_t>(blockDim.x * gridDim.x);
    for (int32_t i = idx; i < count; i += stride) {
        out[i] = val;
    }
}

__global__ __launch_bounds__(256)
void kernel_fill_f32(float* __restrict__ out, int32_t n, uint64_t seed) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t stride = static_cast<int32_t>(blockDim.x * gridDim.x);
    for (int32_t i = idx; i < n; i += stride) {
        out[i] = 0.5f * splitmix_uniform_signed(seed, static_cast<uint32_t>(i));
    }
}

__global__ __launch_bounds__(256)
void kernel_fill_f16(__half* __restrict__ out, int32_t n, uint64_t seed, float half_range) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t stride = static_cast<int32_t>(blockDim.x * gridDim.x);
    for (int32_t i = idx; i < n; i += stride) {
        const float v = half_range * splitmix_uniform_signed(seed, static_cast<uint32_t>(i));
        out[i] = __float2half(v);
    }
}

// Records the hardware SM ID before and after a busy-wait so concurrent blocks
// spread across every SM assigned to the target Green Context and detect any
// intra-kernel SM migration.
__global__ void kernel_probe_smids(int32_t* __restrict__ smids, unsigned long long spin_cycles) {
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
__global__ __launch_bounds__(256)
void kernel_fma_compute(float* __restrict__ out, int32_t n, int32_t iters) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t stride = static_cast<int32_t>(blockDim.x * gridDim.x);
    const float a = 1.000001f;
    const float b = 0.000001f;

    for (int32_t i = idx; i < n; i += stride) {
        float x0 = static_cast<float>(i & 255) * 0.001f + 0.1f;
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
__global__ __launch_bounds__(256)
void kernel_stream_triad_vec4(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ c,
    float alpha,
    int32_t n_vec4
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t stride = static_cast<int32_t>(blockDim.x * gridDim.x);
    for (int32_t i = idx; i < n_vec4; i += stride) {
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

// Latency-critical warp-shuffle reduction + light compute kernel.
__global__ __launch_bounds__(256)
void kernel_urgent_reduce(
    const float* __restrict__ in,
    float* __restrict__ out,
    int32_t n,
    int32_t fma_steps
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t stride = static_cast<int32_t>(blockDim.x * gridDim.x);
    float acc = 0.0f;
    for (int32_t i = idx; i < n; i += stride) {
        float v = __ldg(&in[i]);
        #pragma unroll 4
        for (int32_t k = 0; k < fma_steps; ++k) {
            v = fmaf(v, 0.99999f, 0.00001f);
        }
        acc += v;
    }

    const unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(mask, acc, offset);
    }

    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < (static_cast<int>(blockDim.x) >> 5)) ? warp_sums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(mask, block_sum, offset);
        }
        if (lane == 0) {
            out[blockIdx.x] = block_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// C ABI exports
// ---------------------------------------------------------------------------

extern "C" {

CW_EXPORT int32_t cw_error_string(int32_t code, char* buf, int32_t cap) {
    if (buf == nullptr || cap <= 0) {
        return CW_ERR_INVALID_ARG;
    }

    char msg[512];
    msg[0] = '\0';

    if (code == CW_OK) {
        std::snprintf(msg, sizeof(msg), "CW_OK: success");
    } else if (code == CW_ERR_INVALID_ARG) {
        std::snprintf(msg, sizeof(msg), "CW_ERR_INVALID_ARG: invalid argument, null pointer, or non-positive dimension");
    } else if (code == CW_ERR_UNALIGNED_PTR) {
        std::snprintf(msg, sizeof(msg), "CW_ERR_UNALIGNED_PTR: device pointer does not meet required alignment");
    } else if (code == CW_ERR_INVALID_SPLIT) {
        std::snprintf(msg, sizeof(msg), "CW_ERR_INVALID_SPLIT: invalid SM split or zero background remainder");
    } else if (code == CW_ERR_BUFFER_TOO_SMALL) {
        std::snprintf(msg, sizeof(msg), "CW_ERR_BUFFER_TOO_SMALL: output buffer capacity is insufficient");
    } else if (code < 0) {
        std::snprintf(msg, sizeof(msg), "CoreWeir error %d", code);
    } else if (code >= CW_ERR_DRIVER_BASE && code < CW_ERR_RUNTIME_BASE) {
        const CUresult cu_err = static_cast<CUresult>(code - CW_ERR_DRIVER_BASE);
        const char* name = nullptr;
        const char* desc = nullptr;
        if (cuGetErrorName(cu_err, &name) != CUDA_SUCCESS || name == nullptr) {
            name = "CUDA_ERROR_UNKNOWN";
        }
        if (cuGetErrorString(cu_err, &desc) != CUDA_SUCCESS || desc == nullptr) {
            desc = "unknown CUDA driver error";
        }
        std::snprintf(msg, sizeof(msg), "CUDA Driver (%d): %s - %s", static_cast<int>(cu_err), name, desc);
    } else if (code >= CW_ERR_RUNTIME_BASE && code < CW_ERR_CUBLAS_BASE) {
        const cudaError_t rt_err = static_cast<cudaError_t>(code - CW_ERR_RUNTIME_BASE);
        const char* name = cudaGetErrorName(rt_err);
        const char* desc = cudaGetErrorString(rt_err);
        std::snprintf(
            msg,
            sizeof(msg),
            "CUDA Runtime (%d): %s - %s",
            static_cast<int>(rt_err),
            name ? name : "cudaErrorUnknown",
            desc ? desc : "unknown CUDA runtime error"
        );
    } else if (code >= CW_ERR_CUBLAS_BASE) {
        const cublasStatus_t blas_err = static_cast<cublasStatus_t>(code - CW_ERR_CUBLAS_BASE);
        const char* desc = cublasGetStatusString(blas_err);
        std::snprintf(
            msg,
            sizeof(msg),
            "cuBLAS (%d): %s",
            static_cast<int>(blas_err),
            desc ? desc : "unknown cuBLAS error"
        );
    } else {
        std::snprintf(msg, sizeof(msg), "Unknown CoreWeir status %d", code);
    }

    return copy_cstr_bounded(msg, buf, cap);
}

CW_EXPORT int32_t cw_init_device(int32_t device_index) {
    if (device_index < 0) {
        return CW_ERR_INVALID_ARG;
    }
    const CUresult r_init = cuInit(0);
    if (r_init != CUDA_SUCCESS) {
        return wrap_driver(r_init);
    }
    const cudaError_t rt_set = cudaSetDevice(device_index);
    if (rt_set != cudaSuccess) {
        return wrap_runtime(rt_set);
    }
    // Materialize the primary context once so Green Context creation retains an active context.
    const cudaError_t rt_ctx = cudaFree(nullptr);
    if (rt_ctx != cudaSuccess) {
        return wrap_runtime(rt_ctx);
    }
    return CW_OK;
}

CW_EXPORT int32_t cw_query_sm_info(
    int32_t device_index,
    int32_t* out_total_sms,
    int32_t* out_min_partition,
    int32_t* out_cosched_align,
    int32_t* out_l2_bytes,
    uint64_t* out_total_mem_bytes,
    int32_t* out_cc_major,
    int32_t* out_cc_minor,
    char* out_name,
    int32_t name_cap
) {
    if (device_index < 0 ||
        out_total_sms == nullptr ||
        out_min_partition == nullptr ||
        out_cosched_align == nullptr ||
        out_l2_bytes == nullptr ||
        out_total_mem_bytes == nullptr ||
        out_cc_major == nullptr ||
        out_cc_minor == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    if (out_name != nullptr && name_cap <= 0) {
        return CW_ERR_INVALID_ARG;
    }

    const int32_t init_rc = cw_init_device(device_index);
    if (init_rc != CW_OK) {
        return init_rc;
    }

    CUdevice dev = 0;
    const CUresult r_dev = cuDeviceGet(&dev, device_index);
    if (r_dev != CUDA_SUCCESS) {
        return wrap_driver(r_dev);
    }

    CUdevResource sm_res;
    std::memset(&sm_res, 0, sizeof(sm_res));
    const CUresult r_sm = cuDeviceGetDevResource(dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM);
    if (r_sm != CUDA_SUCCESS) {
        return wrap_driver(r_sm);
    }

    cudaDeviceProp props;
    std::memset(&props, 0, sizeof(props));
    const cudaError_t rt_prop = cudaGetDeviceProperties(&props, device_index);
    if (rt_prop != cudaSuccess) {
        return wrap_runtime(rt_prop);
    }

    *out_total_sms = static_cast<int32_t>(sm_res.sm.smCount);
    *out_min_partition = static_cast<int32_t>(sm_res.sm.minSmPartitionSize);
    *out_cosched_align = static_cast<int32_t>(sm_res.sm.smCoscheduledAlignment);
    *out_l2_bytes = static_cast<int32_t>(props.l2CacheSize);
    *out_total_mem_bytes = static_cast<uint64_t>(props.totalGlobalMem);
    *out_cc_major = static_cast<int32_t>(props.major);
    *out_cc_minor = static_cast<int32_t>(props.minor);

    if (out_name != nullptr) {
        return copy_cstr_bounded(props.name, out_name, name_cap);
    }
    return CW_OK;
}

CW_EXPORT int32_t cw_create_green_split(
    int32_t device_index,
    int32_t urgent_min_sms,
    int32_t ignore_coscheduling,
    int32_t enable_balanced_wq,
    int32_t* out_urgent_sms,
    int32_t* out_bg_sms,
    uint64_t* out_gctx_urgent,
    uint64_t* out_stream_urgent,
    uint64_t* out_gctx_bg,
    uint64_t* out_stream_bg
) {
    if (device_index < 0 ||
        urgent_min_sms <= 0 ||
        out_urgent_sms == nullptr ||
        out_bg_sms == nullptr ||
        out_gctx_urgent == nullptr ||
        out_stream_urgent == nullptr ||
        out_gctx_bg == nullptr ||
        out_stream_bg == nullptr) {
        return CW_ERR_INVALID_ARG;
    }

    *out_urgent_sms = 0;
    *out_bg_sms = 0;
    *out_gctx_urgent = 0;
    *out_stream_urgent = 0;
    *out_gctx_bg = 0;
    *out_stream_bg = 0;

    const int32_t init_rc = cw_init_device(device_index);
    if (init_rc != CW_OK) {
        return init_rc;
    }

    CUdevice dev = 0;
    CUresult r = cuDeviceGet(&dev, device_index);
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }

    CUdevResource full_sm;
    CUdevResource urgent_res;
    CUdevResource bg_res;
    std::memset(&full_sm, 0, sizeof(full_sm));
    std::memset(&urgent_res, 0, sizeof(urgent_res));
    std::memset(&bg_res, 0, sizeof(bg_res));

    r = cuDeviceGetDevResource(dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM);
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }

    unsigned int nb_groups = 1;
    const unsigned int split_flags =
        (ignore_coscheduling != 0) ? CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING : 0u;

    r = cuDevSmResourceSplitByCount(
        &urgent_res,
        &nb_groups,
        &full_sm,
        &bg_res,
        split_flags,
        static_cast<unsigned int>(urgent_min_sms)
    );
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }
    if (nb_groups < 1 ||
        urgent_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        urgent_res.sm.smCount == 0 ||
        bg_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        bg_res.sm.smCount == 0) {
        return CW_ERR_INVALID_SPLIT;
    }

    CUgreenCtx gctx_urgent = nullptr;
    CUgreenCtx gctx_bg = nullptr;
    CUstream stream_urgent = nullptr;
    CUstream stream_bg = nullptr;
    bool created_contexts = false;

    // Optional balanced workqueue isolation (CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED).
    // Any non-CUDA_SUCCESS at query, descriptor generation, or green context creation
    // cleans up partial handles and falls back cleanly to SM-only descriptors.
    if (enable_balanced_wq != 0) {
        CUdevResource wq_query;
        std::memset(&wq_query, 0, sizeof(wq_query));

        CUcontext primary_ctx = nullptr;
        CUresult r_wq = cuCtxGetCurrent(&primary_ctx);
        if (r_wq == CUDA_SUCCESS && primary_ctx != nullptr) {
            r_wq = cuCtxGetDevResource(primary_ctx, &wq_query, CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG);
        } else {
            r_wq = CUDA_ERROR_INVALID_CONTEXT;
        }
        if (r_wq != CUDA_SUCCESS) {
            std::memset(&wq_query, 0, sizeof(wq_query));
            r_wq = cuDeviceGetDevResource(dev, &wq_query, CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG);
        }

        if (r_wq == CUDA_SUCCESS &&
            wq_query.type == CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG &&
            wq_query.wqConfig.wqConcurrencyLimit >= 1u) {
            const unsigned int queried_limit = wq_query.wqConfig.wqConcurrencyLimit;
            const unsigned int clamped_limit = std::min(4u, std::max(1u, queried_limit));

            CUdevResource urgent_resources[2];
            CUdevResource bg_resources[2];
            std::memset(urgent_resources, 0, sizeof(urgent_resources));
            std::memset(bg_resources, 0, sizeof(bg_resources));

            urgent_resources[0] = urgent_res;
            urgent_resources[1] = wq_query;
            urgent_resources[1].type = CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG;
            urgent_resources[1].wqConfig.device = dev;
            urgent_resources[1].wqConfig.wqConcurrencyLimit = clamped_limit;
            urgent_resources[1].wqConfig.sharingScope = CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;

            bg_resources[0] = bg_res;
            bg_resources[1] = urgent_resources[1];

            CUdevResourceDesc desc_urgent = nullptr;
            CUdevResourceDesc desc_bg = nullptr;
            CUresult r_bwq = cuDevResourceGenerateDesc(&desc_urgent, urgent_resources, 2);
            if (r_bwq == CUDA_SUCCESS) {
                r_bwq = cuDevResourceGenerateDesc(&desc_bg, bg_resources, 2);
            }
            if (r_bwq == CUDA_SUCCESS) {
                r_bwq = cuGreenCtxCreate(&gctx_urgent, desc_urgent, dev, CU_GREEN_CTX_DEFAULT_STREAM);
            }
            if (r_bwq == CUDA_SUCCESS) {
                r_bwq = cuGreenCtxCreate(&gctx_bg, desc_bg, dev, CU_GREEN_CTX_DEFAULT_STREAM);
            }

            if (r_bwq == CUDA_SUCCESS) {
                created_contexts = true;
            } else {
                if (gctx_bg != nullptr) {
                    (void)cuGreenCtxDestroy(gctx_bg);
                    gctx_bg = nullptr;
                }
                if (gctx_urgent != nullptr) {
                    (void)cuGreenCtxDestroy(gctx_urgent);
                    gctx_urgent = nullptr;
                }
            }
        }
    }

    if (!created_contexts) {
        CUdevResourceDesc desc_urgent = nullptr;
        CUdevResourceDesc desc_bg = nullptr;

        r = cuDevResourceGenerateDesc(&desc_urgent, &urgent_res, 1);
        if (r != CUDA_SUCCESS) {
            return wrap_driver(r);
        }

        r = cuDevResourceGenerateDesc(&desc_bg, &bg_res, 1);
        if (r != CUDA_SUCCESS) {
            return wrap_driver(r);
        }

        r = cuGreenCtxCreate(&gctx_urgent, desc_urgent, dev, CU_GREEN_CTX_DEFAULT_STREAM);
        if (r != CUDA_SUCCESS) {
            return wrap_driver(r);
        }

        r = cuGreenCtxCreate(&gctx_bg, desc_bg, dev, CU_GREEN_CTX_DEFAULT_STREAM);
        if (r != CUDA_SUCCESS) {
            (void)cuGreenCtxDestroy(gctx_urgent);
            return wrap_driver(r);
        }
    }

    // Identical stream priority (0) isolates SM partitioning effects from stream priority.
    r = cuGreenCtxStreamCreate(&stream_urgent, gctx_urgent, CU_STREAM_NON_BLOCKING, 0);
    if (r != CUDA_SUCCESS) {
        (void)cuGreenCtxDestroy(gctx_bg);
        (void)cuGreenCtxDestroy(gctx_urgent);
        return wrap_driver(r);
    }

    r = cuGreenCtxStreamCreate(&stream_bg, gctx_bg, CU_STREAM_NON_BLOCKING, 0);
    if (r != CUDA_SUCCESS) {
        (void)cuStreamDestroy(stream_urgent);
        (void)cuGreenCtxDestroy(gctx_bg);
        (void)cuGreenCtxDestroy(gctx_urgent);
        return wrap_driver(r);
    }

    *out_urgent_sms = static_cast<int32_t>(urgent_res.sm.smCount);
    *out_bg_sms = static_cast<int32_t>(bg_res.sm.smCount);
    *out_gctx_urgent = reinterpret_cast<uint64_t>(gctx_urgent);
    *out_stream_urgent = reinterpret_cast<uint64_t>(stream_urgent);
    *out_gctx_bg = reinterpret_cast<uint64_t>(gctx_bg);
    *out_stream_bg = reinterpret_cast<uint64_t>(stream_bg);
    return CW_OK;
}

CW_EXPORT int32_t cw_destroy_green_split(
    uint64_t gctx_urgent,
    uint64_t stream_urgent,
    uint64_t gctx_bg,
    uint64_t stream_bg
) {
    int32_t first_err = CW_OK;
    auto record_err = [&first_err](CUresult r) {
        if (r != CUDA_SUCCESS && first_err == CW_OK) {
            first_err = wrap_driver(r);
        }
    };

    if (stream_urgent != 0) {
        record_err(cuStreamSynchronize(reinterpret_cast<CUstream>(stream_urgent)));
    }
    if (stream_bg != 0) {
        record_err(cuStreamSynchronize(reinterpret_cast<CUstream>(stream_bg)));
    }
    if (stream_urgent != 0) {
        record_err(cuStreamDestroy(reinterpret_cast<CUstream>(stream_urgent)));
    }
    if (stream_bg != 0) {
        record_err(cuStreamDestroy(reinterpret_cast<CUstream>(stream_bg)));
    }
    if (gctx_urgent != 0) {
        record_err(cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(gctx_urgent)));
    }
    if (gctx_bg != 0) {
        record_err(cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(gctx_bg)));
    }
    return first_err;
}

// ---------------------------------------------------------------------------
// Streams, Events, Memory
// ---------------------------------------------------------------------------

CW_EXPORT int32_t cw_stream_create(uint64_t* out_stream) {
    if (out_stream == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_stream = 0;
    cudaStream_t s = nullptr;
    const cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        return wrap_runtime(err);
    }
    *out_stream = reinterpret_cast<uint64_t>(s);
    return CW_OK;
}

CW_EXPORT int32_t cw_stream_destroy(uint64_t stream) {
    if (stream == 0) {
        return CW_OK;
    }
    const cudaError_t sync_err = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
    const cudaError_t dest_err = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
    if (sync_err != cudaSuccess) {
        return wrap_runtime(sync_err);
    }
    return wrap_runtime(dest_err);
}

CW_EXPORT int32_t cw_stream_synchronize(uint64_t stream) {
    return wrap_runtime(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

CW_EXPORT int32_t cw_device_synchronize(void) {
    return wrap_runtime(cudaDeviceSynchronize());
}

CW_EXPORT int32_t cw_event_create(int32_t enable_timing, uint64_t* out_event) {
    if (out_event == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_event = 0;
    const unsigned int flags = (enable_timing != 0) ? cudaEventDefault : cudaEventDisableTiming;
    cudaEvent_t ev = nullptr;
    const cudaError_t err = cudaEventCreateWithFlags(&ev, flags);
    if (err != cudaSuccess) {
        return wrap_runtime(err);
    }
    *out_event = reinterpret_cast<uint64_t>(ev);
    return CW_OK;
}

CW_EXPORT int32_t cw_event_destroy(uint64_t event) {
    if (event == 0) {
        return CW_OK;
    }
    return wrap_runtime(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event)));
}

CW_EXPORT int32_t cw_event_record(uint64_t event, uint64_t stream) {
    if (event == 0) {
        return CW_ERR_INVALID_ARG;
    }
    return wrap_runtime(cudaEventRecord(
        reinterpret_cast<cudaEvent_t>(event),
        reinterpret_cast<cudaStream_t>(stream)
    ));
}

CW_EXPORT int32_t cw_event_query(uint64_t event, int32_t* out_ready) {
    if (event == 0 || out_ready == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    const cudaError_t err = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event));
    if (err == cudaSuccess) {
        *out_ready = 1;
        return CW_OK;
    }
    if (err == cudaErrorNotReady) {
        *out_ready = 0;
        return CW_OK;
    }
    *out_ready = 0;
    return wrap_runtime(err);
}

CW_EXPORT int32_t cw_event_synchronize(uint64_t event) {
    if (event == 0) {
        return CW_ERR_INVALID_ARG;
    }
    return wrap_runtime(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event)));
}

CW_EXPORT int32_t cw_event_elapsed_ms(uint64_t start_ev, uint64_t end_ev, float* out_ms) {
    if (start_ev == 0 || end_ev == 0 || out_ms == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_ms = 0.0f;
    return wrap_runtime(cudaEventElapsedTime(
        out_ms,
        reinterpret_cast<cudaEvent_t>(start_ev),
        reinterpret_cast<cudaEvent_t>(end_ev)
    ));
}

CW_EXPORT int32_t cw_malloc(uint64_t bytes, uint64_t* out_ptr) {
    if (bytes == 0 || out_ptr == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_ptr = 0;
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, static_cast<size_t>(bytes));
    if (err != cudaSuccess) {
        return wrap_runtime(err);
    }
    *out_ptr = reinterpret_cast<uint64_t>(ptr);
    return CW_OK;
}

CW_EXPORT int32_t cw_free(uint64_t ptr) {
    if (ptr == 0) {
        return CW_OK;
    }
    return wrap_runtime(cudaFree(reinterpret_cast<void*>(ptr)));
}

CW_EXPORT int32_t cw_memcpy_h2d(uint64_t dst, const void* src, uint64_t bytes) {
    if (bytes == 0) {
        return CW_OK;
    }
    if (dst == 0 || src == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    return wrap_runtime(cudaMemcpy(
        reinterpret_cast<void*>(dst),
        src,
        static_cast<size_t>(bytes),
        cudaMemcpyHostToDevice
    ));
}

CW_EXPORT int32_t cw_memcpy_d2h(void* dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0) {
        return CW_OK;
    }
    if (dst == nullptr || src == 0) {
        return CW_ERR_INVALID_ARG;
    }
    return wrap_runtime(cudaMemcpy(
        dst,
        reinterpret_cast<const void*>(src),
        static_cast<size_t>(bytes),
        cudaMemcpyDeviceToHost
    ));
}

CW_EXPORT int32_t cw_memset_i32(uint64_t dst, int32_t val, int32_t count) {
    if (count < 0) {
        return CW_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return CW_OK;
    }
    if (dst == 0) {
        return CW_ERR_INVALID_ARG;
    }
    if ((dst & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    if (val == 0 || val == -1) {
        const int byte_val = (val == 0) ? 0 : 0xFF;
        return wrap_runtime(cudaMemset(
            reinterpret_cast<void*>(dst),
            byte_val,
            static_cast<size_t>(count) * sizeof(int32_t)
        ));
    }

    (void)cudaGetLastError();
    const int threads = 256;
    const int blocks = std::min((count + threads - 1) / threads, 1024);
    kernel_fill_i32<<<blocks, threads>>>(reinterpret_cast<int32_t*>(dst), val, count);
    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        return wrap_runtime(launch_err);
    }
    return wrap_runtime(cudaStreamSynchronize(nullptr));
}

// ---------------------------------------------------------------------------
// Kernel Launchers & cuBLAS FP16 GEMM
// ---------------------------------------------------------------------------

CW_EXPORT int32_t cw_launch_fill_f32(
    uint64_t stream,
    uint64_t d_out,
    int32_t n,
    uint64_t seed
) {
    if (d_out == 0 || n <= 0) {
        return CW_ERR_INVALID_ARG;
    }
    if ((d_out & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    (void)cudaGetLastError();
    const int threads = 256;
    const int blocks = std::min((n + threads - 1) / threads, 1024);
    kernel_fill_f32<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float*>(d_out),
        n,
        seed
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_launch_fill_f16(
    uint64_t stream,
    uint64_t d_out,
    int32_t n,
    uint64_t seed,
    float half_range
) {
    if (d_out == 0 || n <= 0 || !std::isfinite(half_range) || half_range < 0.0f) {
        return CW_ERR_INVALID_ARG;
    }
    if ((d_out & 0x1ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    (void)cudaGetLastError();
    const int threads = 256;
    const int blocks = std::min((n + threads - 1) / threads, 1024);
    kernel_fill_f16<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__half*>(d_out),
        n,
        seed,
        half_range
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_launch_probe_smids(
    uint64_t stream,
    uint64_t d_smids,
    int32_t n_blocks,
    int32_t out_len,
    uint64_t spin_cycles
) {
    if (d_smids == 0 || n_blocks <= 0 || out_len <= 0) {
        return CW_ERR_INVALID_ARG;
    }
    if (out_len < n_blocks) {
        return CW_ERR_BUFFER_TOO_SMALL;
    }
    if ((d_smids & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    (void)cudaGetLastError();
    kernel_probe_smids<<<n_blocks, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<int32_t*>(d_smids),
        static_cast<unsigned long long>(spin_cycles)
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_launch_fma_compute(
    uint64_t stream,
    uint64_t d_out,
    int32_t n,
    int32_t iters,
    int32_t num_blocks
) {
    if (d_out == 0 || n <= 0 || iters <= 0 || num_blocks <= 0) {
        return CW_ERR_INVALID_ARG;
    }
    if ((d_out & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    (void)cudaGetLastError();
    kernel_fma_compute<<<num_blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float*>(d_out),
        n,
        iters
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_launch_stream_triad(
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_c,
    float alpha,
    int32_t n_vec4,
    int32_t num_blocks
) {
    if (d_a == 0 || d_b == 0 || d_c == 0 || n_vec4 <= 0 || num_blocks <= 0 || !std::isfinite(alpha)) {
        return CW_ERR_INVALID_ARG;
    }
    if (((d_a | d_b | d_c) & 0xFULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    (void)cudaGetLastError();
    kernel_stream_triad_vec4<<<num_blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_a),
        reinterpret_cast<const float4*>(d_b),
        reinterpret_cast<float4*>(d_c),
        alpha,
        n_vec4
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_launch_urgent_reduce(
    uint64_t stream,
    uint64_t d_in,
    uint64_t d_out,
    int32_t n,
    int32_t fma_steps,
    int32_t num_blocks
) {
    if (d_in == 0 || d_out == 0 || n <= 0 || fma_steps < 0 || num_blocks <= 0) {
        return CW_ERR_INVALID_ARG;
    }
    if (((d_in | d_out) & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    (void)cudaGetLastError();
    kernel_urgent_reduce<<<num_blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float*>(d_in),
        reinterpret_cast<float*>(d_out),
        n,
        fma_steps
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_cublas_create(
    uint64_t workspace_bytes,
    uint64_t* out_handle,
    uint64_t* out_workspace
) {
    if (out_handle == nullptr || out_workspace == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_handle = 0;
    *out_workspace = 0;

    cublasHandle_t handle = nullptr;
    cublasStatus_t st = cublasCreate(&handle);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return wrap_cublas(st);
    }

    void* workspace = nullptr;
    if (workspace_bytes > 0) {
        const cudaError_t err = cudaMalloc(&workspace, static_cast<size_t>(workspace_bytes));
        if (err != cudaSuccess) {
            (void)cublasDestroy(handle);
            return wrap_runtime(err);
        }
        st = cublasSetWorkspace(handle, workspace, static_cast<size_t>(workspace_bytes));
        if (st != CUBLAS_STATUS_SUCCESS) {
            (void)cudaFree(workspace);
            (void)cublasDestroy(handle);
            return wrap_cublas(st);
        }
    }

    *out_handle = reinterpret_cast<uint64_t>(handle);
    *out_workspace = reinterpret_cast<uint64_t>(workspace);
    return CW_OK;
}

CW_EXPORT int32_t cw_cublas_destroy(uint64_t handle, uint64_t workspace) {
    int32_t first_err = CW_OK;
    if (handle != 0) {
        const cublasStatus_t st = cublasDestroy(reinterpret_cast<cublasHandle_t>(handle));
        if (st != CUBLAS_STATUS_SUCCESS) {
            first_err = wrap_cublas(st);
        }
    }
    if (workspace != 0) {
        const cudaError_t err = cudaFree(reinterpret_cast<void*>(workspace));
        if (err != cudaSuccess && first_err == CW_OK) {
            first_err = wrap_runtime(err);
        }
    }
    return first_err;
}

CW_EXPORT int32_t cw_cublas_gemm_f16(
    uint64_t handle,
    uint64_t stream,
    int32_t m,
    int32_t n,
    int32_t k,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_c
) {
    if (handle == 0 || m <= 0 || n <= 0 || k <= 0 || d_a == 0 || d_b == 0 || d_c == 0) {
        return CW_ERR_INVALID_ARG;
    }
    if (((d_a | d_b | d_c) & 0x1ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(handle);
    const cublasStatus_t st_stream = cublasSetStream(h, reinterpret_cast<cudaStream_t>(stream));
    if (st_stream != CUBLAS_STATUS_SUCCESS) {
        return wrap_cublas(st_stream);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st_gemm = cublasGemmEx(
        h,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        reinterpret_cast<const void*>(d_b),
        CUDA_R_16F,
        n,
        reinterpret_cast<const void*>(d_a),
        CUDA_R_16F,
        k,
        &beta,
        reinterpret_cast<void*>(d_c),
        CUDA_R_16F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return wrap_cublas(st_gemm);
}

}  // extern "C"

// CoreWeir — Native Multi-Arch CUDA C++ library for Hardware Green Contexts,
// Stream Priority scheduling, SM migration probes, and cuBLAS FP16 GEMM.
//
// Compiles against CUDA 12.4+ (SM Green Contexts) and CUDA 13.1+ (atomic
// cuDevSmResourceSplit + CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED workqueues)
// across Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_120).

#include "coreweir_cuda.h"
#include "coreweir_kernels.cuh"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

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

// Wraps a cuBLAS handle alongside its pre-allocated device workspace so
// cw_cublas_gemm_f16 can re-bind the workspace after every cublasSetStream()
// call (cublasSetStream resets the handle workspace to cuBLAS's default pool).
struct CwCublasContext {
    cublasHandle_t handle;
    void* workspace;
    size_t workspace_bytes;
    int32_t device_index;
};

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13010)
inline CUresult query_workqueue_template(CUdevice dev, CUdevResource* out_wq) {
    std::memset(out_wq, 0, sizeof(*out_wq));
    CUcontext primary_ctx = nullptr;
    CUresult r_wq = cuCtxGetCurrent(&primary_ctx);
    if (r_wq == CUDA_SUCCESS && primary_ctx != nullptr) {
        r_wq = cuCtxGetDevResource(primary_ctx, out_wq, CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG);
    } else {
        r_wq = CUDA_ERROR_INVALID_CONTEXT;
    }
    if (r_wq != CUDA_SUCCESS) {
        std::memset(out_wq, 0, sizeof(*out_wq));
        r_wq = cuDeviceGetDevResource(dev, out_wq, CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG);
    }
    return r_wq;
}
#endif

}  // namespace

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
        std::snprintf(msg, sizeof(msg), "CW_ERR_INVALID_SPLIT: invalid SM split or insufficient partition remainder");
    } else if (code == CW_ERR_BUFFER_TOO_SMALL) {
        std::snprintf(msg, sizeof(msg), "CW_ERR_BUFFER_TOO_SMALL: output buffer capacity is insufficient");
    } else if (code == CW_ERR_UNSUPPORTED) {
        std::snprintf(msg, sizeof(msg), "CW_ERR_UNSUPPORTED: requested capability or feature is not supported on this device/driver");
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

CW_EXPORT int32_t cw_device_count(int32_t* out_count) {
    if (out_count == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_count = 0;

    const CUresult r_init = cuInit(0);
    if (r_init == CUDA_ERROR_NO_DEVICE) {
        *out_count = 0;
        return CW_OK;
    }
    if (r_init != CUDA_SUCCESS) {
        return wrap_driver(r_init);
    }

    int count = 0;
    const CUresult r_cnt = cuDeviceGetCount(&count);
    if (r_cnt == CUDA_ERROR_NO_DEVICE) {
        *out_count = 0;
        return CW_OK;
    }
    if (r_cnt != CUDA_SUCCESS) {
        return wrap_driver(r_cnt);
    }

    *out_count = static_cast<int32_t>(std::max(0, count));
    return CW_OK;
}

CW_EXPORT int32_t cw_can_access_peer(int32_t dev_a, int32_t dev_b, int32_t* out_can_access) {
    if (dev_a < 0 || dev_b < 0 || out_can_access == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_can_access = 0;

    const CUresult r_init = cuInit(0);
    if (r_init != CUDA_SUCCESS) {
        return wrap_driver(r_init);
    }

    CUdevice cu_a = 0;
    CUdevice cu_b = 0;
    CUresult r = cuDeviceGet(&cu_a, dev_a);
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }
    r = cuDeviceGet(&cu_b, dev_b);
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }

    if (dev_a == dev_b) {
        *out_can_access = 0;
        return CW_OK;
    }

    int can_access = 0;
    r = cuDeviceCanAccessPeer(&can_access, cu_a, cu_b);
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }
    *out_can_access = (can_access != 0) ? 1 : 0;
    return CW_OK;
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

CW_EXPORT int32_t cw_set_device(int32_t device_index) {
    if (device_index < 0) {
        return CW_ERR_INVALID_ARG;
    }
    return wrap_runtime(cudaSetDevice(device_index));
}

CW_EXPORT int32_t cw_current_device(int32_t* out_device_index) {
    if (out_device_index == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    int dev = 0;
    const cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        *out_device_index = 0;
        return wrap_runtime(err);
    }
    *out_device_index = static_cast<int32_t>(dev);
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

    cudaDeviceProp props;
    std::memset(&props, 0, sizeof(props));
    const cudaError_t rt_prop = cudaGetDeviceProperties(&props, device_index);
    if (rt_prop != cudaSuccess) {
        return wrap_runtime(rt_prop);
    }

    CUdevResource sm_res;
    std::memset(&sm_res, 0, sizeof(sm_res));
    const CUresult r_sm = cuDeviceGetDevResource(dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM);
    if (r_sm == CUDA_SUCCESS &&
        sm_res.type == CU_DEV_RESOURCE_TYPE_SM &&
        sm_res.sm.smCount > 0) {
        *out_total_sms = static_cast<int32_t>(sm_res.sm.smCount);
        *out_min_partition = static_cast<int32_t>(sm_res.sm.minSmPartitionSize);
        *out_cosched_align = static_cast<int32_t>(sm_res.sm.smCoscheduledAlignment);
    } else if (r_sm == CUDA_ERROR_NOT_SUPPORTED || r_sm == CUDA_ERROR_INVALID_VALUE) {
        *out_total_sms = static_cast<int32_t>(props.multiProcessorCount);
        *out_min_partition = 0;
        *out_cosched_align = 0;
    } else if (r_sm != CUDA_SUCCESS) {
        return wrap_driver(r_sm);
    } else {
        *out_total_sms = static_cast<int32_t>(props.multiProcessorCount);
        *out_min_partition = 0;
        *out_cosched_align = 0;
    }

    *out_l2_bytes = static_cast<int32_t>(props.l2CacheSize);
    *out_total_mem_bytes = static_cast<uint64_t>(props.totalGlobalMem);
    *out_cc_major = static_cast<int32_t>(props.major);
    *out_cc_minor = static_cast<int32_t>(props.minor);

    if (out_name != nullptr) {
        return copy_cstr_bounded(props.name, out_name, name_cap);
    }
    return CW_OK;
}

CW_EXPORT int32_t cw_query_capabilities(
    int32_t device_index,
    int32_t* out_supports_green_ctx,
    int32_t* out_supports_balanced_wq,
    int32_t* out_prio_least,
    int32_t* out_prio_greatest,
    char* out_pci_bus_id,
    int32_t pci_cap
) {
    if (device_index < 0 ||
        out_supports_green_ctx == nullptr ||
        out_supports_balanced_wq == nullptr ||
        out_prio_least == nullptr ||
        out_prio_greatest == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    if (out_pci_bus_id != nullptr && pci_cap <= 0) {
        return CW_ERR_INVALID_ARG;
    }

    *out_supports_green_ctx = 0;
    *out_supports_balanced_wq = 0;
    *out_prio_least = 0;
    *out_prio_greatest = 0;
    if (out_pci_bus_id != nullptr) {
        out_pci_bus_id[0] = '\0';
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

    int prio_least = 0;
    int prio_greatest = 0;
    const cudaError_t rt_prio = cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
    if (rt_prio != cudaSuccess) {
        return wrap_runtime(rt_prio);
    }
    *out_prio_least = static_cast<int32_t>(prio_least);
    *out_prio_greatest = static_cast<int32_t>(prio_greatest);

    CUdevResource full_sm;
    std::memset(&full_sm, 0, sizeof(full_sm));
    const CUresult r_sm = cuDeviceGetDevResource(dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM);
    if (r_sm == CUDA_SUCCESS &&
        full_sm.type == CU_DEV_RESOURCE_TYPE_SM &&
        full_sm.sm.minSmPartitionSize > 0 &&
        full_sm.sm.smCount > full_sm.sm.minSmPartitionSize) {
        CUdevResource u_res;
        CUdevResource b_res;
        std::memset(&u_res, 0, sizeof(u_res));
        std::memset(&b_res, 0, sizeof(b_res));
        unsigned int nb_groups = 1;
        const unsigned int min_req = std::max(
            full_sm.sm.minSmPartitionSize,
            full_sm.sm.smCoscheduledAlignment
        );
        CUresult r_sp = CUDA_ERROR_INVALID_VALUE;
        if (min_req > 0 && min_req < full_sm.sm.smCount) {
            r_sp = cuDevSmResourceSplitByCount(&u_res, &nb_groups, &full_sm, &b_res, 0u, min_req);
        }
        if (r_sp != CUDA_SUCCESS) {
            nb_groups = 1;
            r_sp = cuDevSmResourceSplitByCount(
                &u_res,
                &nb_groups,
                &full_sm,
                &b_res,
                CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING,
                full_sm.sm.minSmPartitionSize
            );
        }

        if (r_sp == CUDA_SUCCESS &&
            nb_groups >= 1 &&
            u_res.type == CU_DEV_RESOURCE_TYPE_SM &&
            u_res.sm.smCount > 0 &&
            b_res.type == CU_DEV_RESOURCE_TYPE_SM &&
            b_res.sm.smCount > 0) {
            CUdevResourceDesc desc_sm = nullptr;
            if (cuDevResourceGenerateDesc(&desc_sm, &u_res, 1) == CUDA_SUCCESS) {
                CUgreenCtx probe_gctx = nullptr;
                if (cuGreenCtxCreate(&probe_gctx, desc_sm, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                    *out_supports_green_ctx = 1;
                    (void)cuGreenCtxDestroy(probe_gctx);
                }
            }

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13010)
            if (*out_supports_green_ctx != 0) {
                CUdevResource wq_query;
                if (query_workqueue_template(dev, &wq_query) == CUDA_SUCCESS &&
                    wq_query.type == CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG &&
                    wq_query.wqConfig.wqConcurrencyLimit >= 1u) {
                    const unsigned int clamped_limit =
                        std::min(4u, std::max(1u, wq_query.wqConfig.wqConcurrencyLimit));
                    CUdevResource pair_res[2];
                    std::memset(pair_res, 0, sizeof(pair_res));
                    pair_res[0] = u_res;
                    pair_res[1] = wq_query;
                    pair_res[1].type = CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG;
                    pair_res[1].wqConfig.device = dev;
                    pair_res[1].wqConfig.wqConcurrencyLimit = clamped_limit;
                    pair_res[1].wqConfig.sharingScope = CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;

                    CUdevResourceDesc desc_wq = nullptr;
                    if (cuDevResourceGenerateDesc(&desc_wq, pair_res, 2) == CUDA_SUCCESS) {
                        CUgreenCtx probe_wq_gctx = nullptr;
                        if (cuGreenCtxCreate(&probe_wq_gctx, desc_wq, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                            *out_supports_balanced_wq = 1;
                            (void)cuGreenCtxDestroy(probe_wq_gctx);
                        }
                    }
                }
            }
#endif
        }
    } else if (r_sm != CUDA_SUCCESS &&
               r_sm != CUDA_ERROR_NOT_SUPPORTED &&
               r_sm != CUDA_ERROR_INVALID_VALUE) {
        return wrap_driver(r_sm);
    }

    if (out_pci_bus_id != nullptr) {
        char pci_buf[64];
        std::memset(pci_buf, 0, sizeof(pci_buf));
        const CUresult r_pci = cuDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), dev);
        if (r_pci == CUDA_SUCCESS) {
            pci_buf[sizeof(pci_buf) - 1] = '\0';
            return copy_cstr_bounded(pci_buf, out_pci_bus_id, pci_cap);
        }
        if (r_pci == CUDA_ERROR_NOT_SUPPORTED || r_pci == CUDA_ERROR_INVALID_VALUE) {
            out_pci_bus_id[0] = '\0';
            return CW_OK;
        }
        return wrap_driver(r_pci);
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

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13010)
    if (enable_balanced_wq != 0) {
        CUdevResource wq_query;
        const CUresult r_wq = query_workqueue_template(dev, &wq_query);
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
#else
    (void)enable_balanced_wq;
#endif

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

CW_EXPORT int32_t cw_create_green_n_split(
    int32_t device_index,
    const int32_t* min_sms_per_partition,
    int32_t num_partitions,
    int32_t ignore_coscheduling,
    int32_t enable_balanced_wq,
    int32_t* out_actual_sms,
    uint64_t* out_gctxs,
    uint64_t* out_streams
) {
    if (device_index < 0 ||
        num_partitions < 2 ||
        num_partitions > CW_MAX_GREEN_PARTITIONS ||
        min_sms_per_partition == nullptr ||
        out_actual_sms == nullptr ||
        out_gctxs == nullptr ||
        out_streams == nullptr) {
        return CW_ERR_INVALID_ARG;
    }

    for (int32_t i = 0; i < num_partitions; ++i) {
        out_actual_sms[i] = 0;
        out_gctxs[i] = 0;
        out_streams[i] = 0;
    }

    int64_t requested_sum = 0;
    for (int32_t i = 0; i < num_partitions; ++i) {
        if (min_sms_per_partition[i] <= 0) {
            return CW_ERR_INVALID_ARG;
        }
        requested_sum += static_cast<int64_t>(min_sms_per_partition[i]);
    }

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
    std::memset(&full_sm, 0, sizeof(full_sm));
    r = cuDeviceGetDevResource(dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM);
    if (r == CUDA_ERROR_NOT_SUPPORTED) {
        return CW_ERR_UNSUPPORTED;
    }
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }
    if (full_sm.type != CU_DEV_RESOURCE_TYPE_SM || full_sm.sm.minSmPartitionSize == 0) {
        return CW_ERR_UNSUPPORTED;
    }
    if (requested_sum > static_cast<int64_t>(full_sm.sm.smCount)) {
        return CW_ERR_INVALID_SPLIT;
    }

    CUdevResource part_res[CW_MAX_GREEN_PARTITIONS];
    std::memset(part_res, 0, sizeof(part_res));

#if !(defined(CUDA_VERSION) && (CUDA_VERSION >= 13010))
    CUgreenCtx temp_rem_gctxs[CW_MAX_GREEN_PARTITIONS];
    for (int32_t i = 0; i < CW_MAX_GREEN_PARTITIONS; ++i) {
        temp_rem_gctxs[i] = nullptr;
    }
    auto cleanup_temp_rems = [&temp_rem_gctxs]() {
        for (int32_t j = CW_MAX_GREEN_PARTITIONS - 1; j >= 0; --j) {
            if (temp_rem_gctxs[j] != nullptr) {
                (void)cuGreenCtxDestroy(temp_rem_gctxs[j]);
                temp_rem_gctxs[j] = nullptr;
            }
        }
    };
#endif

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13010)
    // CUDA 13.1+ provides cuDevSmResourceSplit to carve (num_partitions - 1)
    // structured SM groups plus an unstructured remainder in a single driver call.
    const unsigned int cosched = (ignore_coscheduling != 0)
        ? 2u
        : std::max(2u, full_sm.sm.smCoscheduledAlignment);
    const unsigned int min_part_floor = (ignore_coscheduling != 0)
        ? 2u
        : std::max(2u, full_sm.sm.minSmPartitionSize);

    CU_DEV_SM_RESOURCE_GROUP_PARAMS group_params[CW_MAX_GREEN_PARTITIONS];
    std::memset(group_params, 0, sizeof(group_params));

    uint64_t carved_total = 0;
    const int32_t nb_carved = num_partitions - 1;
    for (int32_t i = 0; i < nb_carved; ++i) {
        const unsigned int raw_req = static_cast<unsigned int>(min_sms_per_partition[i]);
        const unsigned int floored = std::max(raw_req, min_part_floor);
        const unsigned int aligned = ((floored + cosched - 1u) / cosched) * cosched;
        group_params[i].smCount = aligned;
        group_params[i].coscheduledSmCount = cosched;
        group_params[i].preferredCoscheduledSmCount = 0u;
        group_params[i].flags = CU_DEV_SM_RESOURCE_GROUP_DEFAULT;
        carved_total += static_cast<uint64_t>(aligned);
    }

    const unsigned int final_min = std::max(
        static_cast<unsigned int>(min_sms_per_partition[num_partitions - 1]),
        min_part_floor
    );
    if (carved_total + static_cast<uint64_t>(final_min) > static_cast<uint64_t>(full_sm.sm.smCount)) {
        return CW_ERR_INVALID_SPLIT;
    }

    CUdevResource rem_res;
    std::memset(&rem_res, 0, sizeof(rem_res));
    r = cuDevSmResourceSplit(
        part_res,
        static_cast<unsigned int>(nb_carved),
        &full_sm,
        &rem_res,
        0u,
        group_params
    );
    if (r == CUDA_ERROR_INVALID_VALUE || r == CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION) {
        return CW_ERR_INVALID_SPLIT;
    }
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }

    for (int32_t i = 0; i < nb_carved; ++i) {
        if (part_res[i].type != CU_DEV_RESOURCE_TYPE_SM ||
            part_res[i].sm.smCount < static_cast<unsigned int>(min_sms_per_partition[i])) {
            return CW_ERR_INVALID_SPLIT;
        }
    }
    if (rem_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        rem_res.sm.smCount == 0 ||
        rem_res.sm.smCount < final_min) {
        return CW_ERR_INVALID_SPLIT;
    }
    part_res[num_partitions - 1] = rem_res;
#else
    // CUDA 12.4..13.0 fallback: materialize intermediate Green Contexts on each
    // remainder step so cuGreenCtxGetDevResource yields a splittable SM resource.
    // Intermediate contexts are kept alive until after child descriptors/contexts
    // are created below.
    CUdevResource remaining = full_sm;

    const unsigned int split_flags =
        (ignore_coscheduling != 0) ? CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING : 0u;

    for (int32_t i = 0; i < num_partitions - 1; ++i) {
        const unsigned int req_i = static_cast<unsigned int>(min_sms_per_partition[i]);
        if (remaining.type != CU_DEV_RESOURCE_TYPE_SM || remaining.sm.smCount <= req_i) {
            cleanup_temp_rems();
            return CW_ERR_INVALID_SPLIT;
        }
        unsigned int nb_groups = 1;
        CUdevResource next_remaining;
        std::memset(&next_remaining, 0, sizeof(next_remaining));

        r = cuDevSmResourceSplitByCount(
            &part_res[i],
            &nb_groups,
            &remaining,
            &next_remaining,
            split_flags,
            req_i
        );
        if (r == CUDA_ERROR_INVALID_VALUE || r == CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION) {
            cleanup_temp_rems();
            return CW_ERR_INVALID_SPLIT;
        }
        if (r != CUDA_SUCCESS) {
            cleanup_temp_rems();
            return wrap_driver(r);
        }
        if (nb_groups < 1 ||
            part_res[i].type != CU_DEV_RESOURCE_TYPE_SM ||
            part_res[i].sm.smCount < req_i ||
            next_remaining.type != CU_DEV_RESOURCE_TYPE_SM ||
            next_remaining.sm.smCount == 0) {
            cleanup_temp_rems();
            return CW_ERR_INVALID_SPLIT;
        }

        if (i + 1 < num_partitions - 1) {
            CUdevResourceDesc rem_desc = nullptr;
            r = cuDevResourceGenerateDesc(&rem_desc, &next_remaining, 1);
            if (r == CUDA_SUCCESS) {
                r = cuGreenCtxCreate(&temp_rem_gctxs[i], rem_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
            }
            if (r == CUDA_SUCCESS) {
                std::memset(&remaining, 0, sizeof(remaining));
                r = cuGreenCtxGetDevResource(temp_rem_gctxs[i], &remaining, CU_DEV_RESOURCE_TYPE_SM);
            }
            if (r != CUDA_SUCCESS) {
                cleanup_temp_rems();
                return wrap_driver(r);
            }
        } else {
            remaining = next_remaining;
        }
    }

    const unsigned int final_min =
        static_cast<unsigned int>(min_sms_per_partition[num_partitions - 1]);
    if (remaining.type != CU_DEV_RESOURCE_TYPE_SM ||
        remaining.sm.smCount == 0 ||
        remaining.sm.smCount < final_min) {
        cleanup_temp_rems();
        return CW_ERR_INVALID_SPLIT;
    }
    part_res[num_partitions - 1] = remaining;
#endif

    CUgreenCtx gctxs[CW_MAX_GREEN_PARTITIONS];
    CUstream streams[CW_MAX_GREEN_PARTITIONS];
    for (int32_t i = 0; i < CW_MAX_GREEN_PARTITIONS; ++i) {
        gctxs[i] = nullptr;
        streams[i] = nullptr;
    }

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13010)
    auto cleanup_all = [&gctxs, &streams, num_partitions]() {
#else
    auto cleanup_all = [&gctxs, &streams, &cleanup_temp_rems, num_partitions]() {
#endif
        for (int32_t j = 0; j < num_partitions; ++j) {
            if (streams[j] != nullptr) {
                (void)cuStreamDestroy(streams[j]);
                streams[j] = nullptr;
            }
        }
        for (int32_t j = 0; j < num_partitions; ++j) {
            if (gctxs[j] != nullptr) {
                (void)cuGreenCtxDestroy(gctxs[j]);
                gctxs[j] = nullptr;
            }
        }
#if !(defined(CUDA_VERSION) && (CUDA_VERSION >= 13010))
        cleanup_temp_rems();
#endif
    };

    bool created_contexts = false;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13010)
    if (enable_balanced_wq != 0) {
        CUdevResource wq_query;
        const CUresult r_wq = query_workqueue_template(dev, &wq_query);
        if (r_wq == CUDA_SUCCESS &&
            wq_query.type == CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG &&
            wq_query.wqConfig.wqConcurrencyLimit >= 1u) {
            const unsigned int clamped_limit =
                std::min(4u, std::max(1u, wq_query.wqConfig.wqConcurrencyLimit));
            CUresult r_bwq = CUDA_SUCCESS;

            for (int32_t i = 0; i < num_partitions; ++i) {
                CUdevResource res_pair[2];
                std::memset(res_pair, 0, sizeof(res_pair));
                res_pair[0] = part_res[i];
                res_pair[1] = wq_query;
                res_pair[1].type = CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG;
                res_pair[1].wqConfig.device = dev;
                res_pair[1].wqConfig.wqConcurrencyLimit = clamped_limit;
                res_pair[1].wqConfig.sharingScope = CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;

                CUdevResourceDesc desc = nullptr;
                r_bwq = cuDevResourceGenerateDesc(&desc, res_pair, 2);
                if (r_bwq != CUDA_SUCCESS) {
                    break;
                }
                r_bwq = cuGreenCtxCreate(&gctxs[i], desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
                if (r_bwq != CUDA_SUCCESS) {
                    gctxs[i] = nullptr;
                    break;
                }
            }

            if (r_bwq == CUDA_SUCCESS) {
                created_contexts = true;
            } else {
                cleanup_all();
            }
        }
    }
#else
    (void)enable_balanced_wq;
#endif

    if (!created_contexts) {
        for (int32_t i = 0; i < num_partitions; ++i) {
            CUdevResourceDesc desc = nullptr;
            r = cuDevResourceGenerateDesc(&desc, &part_res[i], 1);
            if (r != CUDA_SUCCESS) {
                cleanup_all();
                return wrap_driver(r);
            }
            r = cuGreenCtxCreate(&gctxs[i], desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
            if (r != CUDA_SUCCESS) {
                gctxs[i] = nullptr;
                cleanup_all();
                return wrap_driver(r);
            }
        }
    }

    for (int32_t i = 0; i < num_partitions; ++i) {
        r = cuGreenCtxStreamCreate(&streams[i], gctxs[i], CU_STREAM_NON_BLOCKING, 0);
        if (r != CUDA_SUCCESS) {
            streams[i] = nullptr;
            cleanup_all();
            return wrap_driver(r);
        }
    }

    for (int32_t i = 0; i < num_partitions; ++i) {
        out_actual_sms[i] = static_cast<int32_t>(part_res[i].sm.smCount);
        out_gctxs[i] = reinterpret_cast<uint64_t>(gctxs[i]);
        out_streams[i] = reinterpret_cast<uint64_t>(streams[i]);
    }
#if !(defined(CUDA_VERSION) && (CUDA_VERSION >= 13010))
    cleanup_temp_rems();
#endif
    return CW_OK;
}

CW_EXPORT int32_t cw_destroy_green_n_split(
    int32_t num_partitions,
    const uint64_t* gctxs,
    const uint64_t* streams
) {
    if (num_partitions < 0 || num_partitions > CW_MAX_GREEN_PARTITIONS) {
        return CW_ERR_INVALID_ARG;
    }
    if (num_partitions == 0) {
        return CW_OK;
    }
    if (gctxs == nullptr || streams == nullptr) {
        return CW_ERR_INVALID_ARG;
    }

    int32_t first_err = CW_OK;
    auto record_err = [&first_err](CUresult r) {
        if (r != CUDA_SUCCESS && first_err == CW_OK) {
            first_err = wrap_driver(r);
        }
    };

    // Synchronize every partition stream before destroying any stream or Green Context.
    for (int32_t i = 0; i < num_partitions; ++i) {
        if (streams[i] != 0) {
            record_err(cuStreamSynchronize(reinterpret_cast<CUstream>(streams[i])));
        }
    }
    for (int32_t i = 0; i < num_partitions; ++i) {
        if (streams[i] != 0) {
            record_err(cuStreamDestroy(reinterpret_cast<CUstream>(streams[i])));
        }
    }
    for (int32_t i = 0; i < num_partitions; ++i) {
        if (gctxs[i] != 0) {
            record_err(cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(gctxs[i])));
        }
    }
    return first_err;
}

// ---------------------------------------------------------------------------
// Streams, Events, Memory
// ---------------------------------------------------------------------------

CW_EXPORT int32_t cw_stream_priority_range(
    int32_t device_index,
    int32_t* out_least,
    int32_t* out_greatest
) {
    if (device_index < 0 || out_least == nullptr || out_greatest == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_least = 0;
    *out_greatest = 0;

    const int32_t init_rc = cw_init_device(device_index);
    if (init_rc != CW_OK) {
        return init_rc;
    }

    int least = 0;
    int greatest = 0;
    const cudaError_t err = cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (err != cudaSuccess) {
        return wrap_runtime(err);
    }
    *out_least = static_cast<int32_t>(least);
    *out_greatest = static_cast<int32_t>(greatest);
    return CW_OK;
}

CW_EXPORT int32_t cw_stream_create_with_priority(
    int32_t device_index,
    int32_t priority,
    uint64_t* out_stream
) {
    if (device_index < 0 || out_stream == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_stream = 0;

    const int32_t init_rc = cw_init_device(device_index);
    if (init_rc != CW_OK) {
        return init_rc;
    }

    cudaStream_t s = nullptr;
    const cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, priority);
    if (err != cudaSuccess) {
        return wrap_runtime(err);
    }
    *out_stream = reinterpret_cast<uint64_t>(s);
    return CW_OK;
}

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
        const cudaError_t mem_err = cudaMemset(
            reinterpret_cast<void*>(dst),
            byte_val,
            static_cast<size_t>(count) * sizeof(int32_t)
        );
        if (mem_err != cudaSuccess) {
            return wrap_runtime(mem_err);
        }
        // Synchronize the legacy default stream so subsequent non-blocking-stream
        // launches (e.g. %smid probes) cannot race with host-asynchronous cudaMemset.
        return wrap_runtime(cudaStreamSynchronize(nullptr));
    }

    (void)cudaGetLastError();
    const int64_t threads = 256;
    const int64_t needed = (static_cast<int64_t>(count) + threads - 1) / threads;
    const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(needed, 1024)));
    kernel_fill_i32<<<blocks, static_cast<int>(threads)>>>(
        reinterpret_cast<int32_t*>(dst),
        val,
        count
    );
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
    const int64_t threads = 256;
    const int64_t needed = (static_cast<int64_t>(n) + threads - 1) / threads;
    const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(needed, 1024)));
    kernel_fill_f32<<<blocks, static_cast<int>(threads), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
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
    const int64_t threads = 256;
    const int64_t needed = (static_cast<int64_t>(n) + threads - 1) / threads;
    const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(needed, 1024)));
    kernel_fill_f16<<<blocks, static_cast<int>(threads), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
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
    if (d_smids == 0 || n_blocks <= 0 || n_blocks > (1 << 20) || out_len <= 0) {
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

    const int64_t max_blocks = std::max<int64_t>(1LL, (static_cast<int64_t>(n) + 255LL) / 256LL);
    const int32_t clamped_blocks = static_cast<int32_t>(
        std::min<int64_t>(static_cast<int64_t>(num_blocks), max_blocks)
    );

    (void)cudaGetLastError();
    kernel_fma_compute<<<clamped_blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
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

    const int64_t max_blocks =
        std::max<int64_t>(1LL, (static_cast<int64_t>(n_vec4) + 255LL) / 256LL);
    const int32_t clamped_blocks = static_cast<int32_t>(
        std::min<int64_t>(static_cast<int64_t>(num_blocks), max_blocks)
    );

    (void)cudaGetLastError();
    kernel_stream_triad_vec4<<<clamped_blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_a),
        reinterpret_cast<const float4*>(d_b),
        reinterpret_cast<float4*>(d_c),
        alpha,
        n_vec4
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_launch_stream_triad_throttled(
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_c,
    float alpha,
    int32_t n_vec4,
    int32_t num_blocks,
    uint64_t d_flag,
    uint32_t throttle_ns,
    int32_t check_stride
) {
    if (d_a == 0 || d_b == 0 || d_c == 0 || d_flag == 0 ||
        n_vec4 <= 0 || num_blocks <= 0 || check_stride <= 0 || !std::isfinite(alpha)) {
        return CW_ERR_INVALID_ARG;
    }
    if (((d_a | d_b | d_c) & 0xFULL) != 0 || (d_flag & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    const int64_t max_blocks =
        std::max<int64_t>(1LL, (static_cast<int64_t>(n_vec4) + 255LL) / 256LL);
    const int32_t clamped_blocks = static_cast<int32_t>(
        std::min<int64_t>(static_cast<int64_t>(num_blocks), max_blocks)
    );

    (void)cudaGetLastError();
    kernel_stream_triad_throttled_vec4<<<clamped_blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_a),
        reinterpret_cast<const float4*>(d_b),
        reinterpret_cast<float4*>(d_c),
        alpha,
        n_vec4,
        reinterpret_cast<const int32_t*>(d_flag),
        throttle_ns,
        check_stride
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_launch_set_flag(
    uint64_t stream,
    uint64_t d_flag,
    int32_t value
) {
    if (d_flag == 0) {
        return CW_ERR_INVALID_ARG;
    }
    if ((d_flag & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    (void)cudaGetLastError();
    kernel_set_i32_flag<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<int32_t*>(d_flag),
        value
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_query_max_persisting_l2_bytes(
    int32_t device_index,
    int32_t* out_max_persisting_bytes,
    int32_t* out_max_window_bytes
) {
    if (device_index < 0 || out_max_persisting_bytes == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    *out_max_persisting_bytes = 0;
    if (out_max_window_bytes != nullptr) {
        *out_max_window_bytes = 0;
    }

    const int32_t init_rc = cw_init_device(device_index);
    if (init_rc != CW_OK) {
        return init_rc;
    }

    CUdevice dev = 0;
    CUresult r = cuDeviceGet(&dev, device_index);
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }

    int max_persist = 0;
    r = cuDeviceGetAttribute(
        &max_persist,
        CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
        dev
    );
    if (r == CUDA_ERROR_NOT_SUPPORTED || r == CUDA_ERROR_INVALID_VALUE) {
        max_persist = 0;
    } else if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }
    *out_max_persisting_bytes = static_cast<int32_t>(std::max(0, max_persist));

    if (out_max_window_bytes != nullptr) {
        int max_win = 0;
        r = cuDeviceGetAttribute(
            &max_win,
            CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
            dev
        );
        if (r == CUDA_ERROR_NOT_SUPPORTED || r == CUDA_ERROR_INVALID_VALUE) {
            max_win = 0;
        } else if (r != CUDA_SUCCESS) {
            return wrap_driver(r);
        }
        *out_max_window_bytes = static_cast<int32_t>(std::max(0, max_win));
    }

    return CW_OK;
}

CW_EXPORT int32_t cw_set_persisting_l2_limit(uint64_t bytes) {
    CUcontext cur = nullptr;
    const CUresult r_ctx = cuCtxGetCurrent(&cur);
    if (r_ctx != CUDA_SUCCESS) {
        return wrap_driver(r_ctx);
    }
    if (cur == nullptr) {
        return CW_ERR_DRIVER_BASE + static_cast<int32_t>(CUDA_ERROR_INVALID_CONTEXT);
    }
    return wrap_driver(cuCtxSetLimit(
        CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
        static_cast<size_t>(bytes)
    ));
}

CW_EXPORT int32_t cw_stream_set_l2_access_policy(
    uint64_t stream,
    uint64_t base_ptr,
    uint64_t num_bytes,
    float hit_ratio,
    int32_t hit_prop,
    int32_t miss_prop
) {
    if (stream == 0 ||
        !std::isfinite(hit_ratio) ||
        hit_ratio < 0.0f ||
        hit_ratio > 1.0f ||
        hit_prop < 0 ||
        hit_prop > 2 ||
        miss_prop < 0 ||
        miss_prop > 1) {
        return CW_ERR_INVALID_ARG;
    }
    if (num_bytes > 0 && base_ptr == 0) {
        return CW_ERR_INVALID_ARG;
    }

    CUstreamAttrValue attr_val;
    std::memset(&attr_val, 0, sizeof(attr_val));
    attr_val.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(base_ptr);
    attr_val.accessPolicyWindow.num_bytes = static_cast<size_t>(num_bytes);
    attr_val.accessPolicyWindow.hitRatio = hit_ratio;
    attr_val.accessPolicyWindow.hitProp = static_cast<CUaccessProperty>(hit_prop);
    attr_val.accessPolicyWindow.missProp = static_cast<CUaccessProperty>(miss_prop);

    return wrap_driver(cuStreamSetAttribute(
        reinterpret_cast<CUstream>(stream),
        CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
        &attr_val
    ));
}

CW_EXPORT int32_t cw_launch_urgent_reduce(
    uint64_t stream,
    uint64_t d_in,
    uint64_t d_out,
    int32_t n,
    int32_t fma_steps,
    int32_t num_blocks
) {
    if (d_in == 0 || d_out == 0 || n <= 0 || fma_steps < 0 || num_blocks <= 0 || num_blocks > (1 << 22)) {
        return CW_ERR_INVALID_ARG;
    }
    if (((d_in | d_out) & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }

    // Note: every block b in [0, num_blocks) writes out[b] (0.0f for tail blocks past ceil(n/256)
    // via 64-bit grid-stride indexing), so all caller-expected partial-sum slots are overwritten.
    (void)cudaGetLastError();
    kernel_urgent_reduce<<<num_blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float*>(d_in),
        reinterpret_cast<float*>(d_out),
        n,
        fma_steps
    );
    return wrap_runtime(cudaGetLastError());
}

CW_EXPORT int32_t cw_graph_capture_probe_smids(
    uint64_t capture_stream,
    uint64_t d_smids,
    int32_t n_blocks,
    int32_t out_len,
    uint64_t spin_cycles,
    uint64_t* out_graph_exec
) {
    if (capture_stream == 0 ||
        d_smids == 0 ||
        n_blocks <= 0 ||
        n_blocks > (1 << 20) ||
        out_len <= 0 ||
        out_graph_exec == nullptr) {
        return CW_ERR_INVALID_ARG;
    }
    if (out_len < n_blocks) {
        return CW_ERR_BUFFER_TOO_SMALL;
    }
    if ((d_smids & 0x3ULL) != 0) {
        return CW_ERR_UNALIGNED_PTR;
    }
    *out_graph_exec = 0;

    const CUstream cu_stream = reinterpret_cast<CUstream>(capture_stream);
    CUresult r = cuStreamBeginCapture(cu_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (r != CUDA_SUCCESS) {
        return wrap_driver(r);
    }

    (void)cudaGetLastError();
    kernel_probe_smids<<<n_blocks, 32, 0, reinterpret_cast<cudaStream_t>(capture_stream)>>>(
        reinterpret_cast<int32_t*>(d_smids),
        static_cast<unsigned long long>(spin_cycles)
    );
    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        CUgraph cleanup_graph = nullptr;
        (void)cuStreamEndCapture(cu_stream, &cleanup_graph);
        if (cleanup_graph != nullptr) {
            (void)cuGraphDestroy(cleanup_graph);
        }
        return wrap_runtime(launch_err);
    }

    CUgraph graph = nullptr;
    r = cuStreamEndCapture(cu_stream, &graph);
    if (r != CUDA_SUCCESS) {
        if (graph != nullptr) {
            (void)cuGraphDestroy(graph);
        }
        return wrap_driver(r);
    }
    if (graph == nullptr) {
        return CW_ERR_DRIVER_BASE + static_cast<int32_t>(CUDA_ERROR_INVALID_HANDLE);
    }

    CUgraphExec graph_exec = nullptr;
    r = cuGraphInstantiate(&graph_exec, graph, 0ULL);
    (void)cuGraphDestroy(graph);
    if (r != CUDA_SUCCESS) {
        if (graph_exec != nullptr) {
            (void)cuGraphExecDestroy(graph_exec);
        }
        return wrap_driver(r);
    }

    *out_graph_exec = reinterpret_cast<uint64_t>(graph_exec);
    return CW_OK;
}

CW_EXPORT int32_t cw_graph_launch(uint64_t graph_exec, uint64_t stream) {
    if (graph_exec == 0 || stream == 0) {
        return CW_ERR_INVALID_ARG;
    }
    return wrap_driver(cuGraphLaunch(
        reinterpret_cast<CUgraphExec>(graph_exec),
        reinterpret_cast<CUstream>(stream)
    ));
}

CW_EXPORT int32_t cw_graph_exec_destroy(uint64_t graph_exec) {
    if (graph_exec == 0) {
        return CW_OK;
    }
    return wrap_driver(cuGraphExecDestroy(reinterpret_cast<CUgraphExec>(graph_exec)));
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

    int active_dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&active_dev);
    if (dev_err != cudaSuccess) {
        return wrap_runtime(dev_err);
    }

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

    CwCublasContext* ctx = new (std::nothrow) CwCublasContext{
        handle,
        workspace,
        static_cast<size_t>(workspace_bytes),
        static_cast<int32_t>(active_dev)
    };
    if (ctx == nullptr) {
        if (workspace != nullptr) {
            (void)cudaFree(workspace);
        }
        (void)cublasDestroy(handle);
        return wrap_runtime(cudaErrorMemoryAllocation);
    }

    *out_handle = reinterpret_cast<uint64_t>(ctx);
    *out_workspace = reinterpret_cast<uint64_t>(workspace);
    return CW_OK;
}

CW_EXPORT int32_t cw_cublas_destroy(uint64_t handle, uint64_t workspace) {
    int32_t first_err = CW_OK;
    void* freed_ws = nullptr;

    if (handle != 0) {
        CwCublasContext* ctx = reinterpret_cast<CwCublasContext*>(handle);
        (void)cudaSetDevice(ctx->device_index);
        if (ctx->handle != nullptr) {
            const cublasStatus_t st = cublasDestroy(ctx->handle);
            if (st != CUBLAS_STATUS_SUCCESS) {
                first_err = wrap_cublas(st);
            }
        }
        if (ctx->workspace != nullptr) {
            freed_ws = ctx->workspace;
            const cudaError_t err = cudaFree(ctx->workspace);
            if (err != cudaSuccess && first_err == CW_OK) {
                first_err = wrap_runtime(err);
            }
        }
        delete ctx;
    }

    if (workspace != 0 && reinterpret_cast<void*>(workspace) != freed_ws) {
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

    CwCublasContext* ctx = reinterpret_cast<CwCublasContext*>(handle);
    if (ctx->handle == nullptr) {
        return CW_ERR_INVALID_ARG;
    }

    const cudaError_t dev_err = cudaSetDevice(ctx->device_index);
    if (dev_err != cudaSuccess) {
        return wrap_runtime(dev_err);
    }

    const cublasStatus_t st_stream =
        cublasSetStream(ctx->handle, reinterpret_cast<cudaStream_t>(stream));
    if (st_stream != CUBLAS_STATUS_SUCCESS) {
        return wrap_cublas(st_stream);
    }

    // Re-bind the pre-allocated workspace because cublasSetStream() resets the
    // handle workspace back to cuBLAS's default internal pool.
    if (ctx->workspace != nullptr && ctx->workspace_bytes > 0) {
        const cublasStatus_t st_ws =
            cublasSetWorkspace(ctx->handle, ctx->workspace, ctx->workspace_bytes);
        if (st_ws != CUBLAS_STATUS_SUCCESS) {
            return wrap_cublas(st_ws);
        }
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st_gemm = cublasGemmEx(
        ctx->handle,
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

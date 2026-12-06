/*
 * CoreWeir — C FFI ABI for Blackwell (sm_120) CUDA Green Contexts & Kernels.
 *
 * Status code domains (strictly non-overlapping, returned as int32_t):
 *   0                   : CW_OK (success)
 *   < 0                 : CoreWeir validation / contract errors
 *                           -1 = CW_ERR_INVALID_ARG (null pointer, invalid device/dim/value)
 *                           -2 = CW_ERR_UNALIGNED_PTR (pointer fails required alignment)
 *                           -3 = CW_ERR_INVALID_SPLIT (invalid SM split or zero remainder)
 *                           -4 = CW_ERR_BUFFER_TOO_SMALL (caller output buffer too small)
 *   10000 + CUresult    : CUDA Driver API error
 *   20000 + cudaError_t : CUDA Runtime API error
 *   30000 + cublasStatus_t : cuBLAS API error
 *
 * Hardware Isolation Boundaries (NVIDIA RTX 5080 Laptop GPU, sm_120):
 *   1. SM & Workqueue Isolation Only:
 *      cuGreenCtxCreate partitions SMs (minimum 8 SMs, 8-SM co-scheduling alignment on
 *      60 total SMs, leaving 52/44/36 remainder SMs) and, when supported, configures
 *      CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED. It does NOT partition the shared 48 MB L2
 *      cache, GDDR7 memory controllers, or PCIe bus. Memory-bandwidth-bound workloads
 *      (e.g., 384 MB streaming triad >> 48 MB L2) experience shared L2/GDDR7 contention.
 *   2. Co-scheduled Remainder Caveat:
 *      cuDevSmResourceSplitByCount guarantees structured co-scheduling for urgent_res,
 *      while bg_res (remainder) is unstructured (52/44/36 SMs are not multiples of 8)
 *      and may observe wave quantization on fixed-grid launches.
 */

#ifndef COREWEIR_CUDA_H
#define COREWEIR_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(CW_STATIC_LIB)
#  ifdef CW_BUILD_DLL
#    define CW_EXPORT __declspec(dllexport)
#  else
#    define CW_EXPORT __declspec(dllexport)
#  endif
#else
#  define CW_EXPORT
#endif

/* Status codes and domain bases */
#define CW_OK                   0
#define CW_ERR_INVALID_ARG     -1
#define CW_ERR_UNALIGNED_PTR   -2
#define CW_ERR_INVALID_SPLIT   -3
#define CW_ERR_BUFFER_TOO_SMALL -4

#define CW_ERR_DRIVER_BASE     10000
#define CW_ERR_RUNTIME_BASE    20000
#define CW_ERR_CUBLAS_BASE     30000

/* ------------------------------------------------------------------------- */
/* Status formatting                                                         */
/* ------------------------------------------------------------------------- */

/* Formats a human-readable description for any status code into buf[0..cap].
 * Returns CW_OK on success, CW_ERR_INVALID_ARG if buf is null or cap <= 0,
 * or CW_ERR_BUFFER_TOO_SMALL if the formatted string was truncated. */
CW_EXPORT int32_t cw_error_string(int32_t code, char* buf, int32_t cap);

/* ------------------------------------------------------------------------- */
/* Device & Green Context management                                         */
/* ------------------------------------------------------------------------- */

CW_EXPORT int32_t cw_init_device(int32_t device_index);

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
);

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
);

CW_EXPORT int32_t cw_destroy_green_split(
    uint64_t gctx_urgent,
    uint64_t stream_urgent,
    uint64_t gctx_bg,
    uint64_t stream_bg
);

/* ------------------------------------------------------------------------- */
/* Streams, Events, Memory                                                   */
/* ------------------------------------------------------------------------- */

CW_EXPORT int32_t cw_stream_create(uint64_t* out_stream);
CW_EXPORT int32_t cw_stream_destroy(uint64_t stream);
CW_EXPORT int32_t cw_stream_synchronize(uint64_t stream);
CW_EXPORT int32_t cw_device_synchronize(void);

CW_EXPORT int32_t cw_event_create(int32_t enable_timing, uint64_t* out_event);
CW_EXPORT int32_t cw_event_destroy(uint64_t event);
CW_EXPORT int32_t cw_event_record(uint64_t event, uint64_t stream);
CW_EXPORT int32_t cw_event_query(uint64_t event, int32_t* out_ready);
CW_EXPORT int32_t cw_event_synchronize(uint64_t event);
CW_EXPORT int32_t cw_event_elapsed_ms(uint64_t start_ev, uint64_t end_ev, float* out_ms);

CW_EXPORT int32_t cw_malloc(uint64_t bytes, uint64_t* out_ptr);
CW_EXPORT int32_t cw_free(uint64_t ptr);
CW_EXPORT int32_t cw_memcpy_h2d(uint64_t dst, const void* src, uint64_t bytes);
CW_EXPORT int32_t cw_memcpy_d2h(void* dst, uint64_t src, uint64_t bytes);
CW_EXPORT int32_t cw_memset_i32(uint64_t dst, int32_t val, int32_t count);

/* ------------------------------------------------------------------------- */
/* Kernels & cuBLAS FP16 Tensor Core GEMM                                    */
/* ------------------------------------------------------------------------- */

/* Deterministic zero-mean bounded PRNG fill in [-0.5, 0.5] (float32). */
CW_EXPORT int32_t cw_launch_fill_f32(
    uint64_t stream,
    uint64_t d_out,
    int32_t n,
    uint64_t seed
);

/* Deterministic zero-mean bounded PRNG fill in [-half_range, half_range] (float16). */
CW_EXPORT int32_t cw_launch_fill_f16(
    uint64_t stream,
    uint64_t d_out,
    int32_t n,
    uint64_t seed,
    float half_range
);

/* Probes %smid before and after spin_cycles; writes smid_enter or -1 on SM migration. */
CW_EXPORT int32_t cw_launch_probe_smids(
    uint64_t stream,
    uint64_t d_smids,
    int32_t n_blocks,
    int32_t out_len,
    uint64_t spin_cycles
);

CW_EXPORT int32_t cw_launch_fma_compute(
    uint64_t stream,
    uint64_t d_out,
    int32_t n,
    int32_t iters,
    int32_t num_blocks
);

/* Validates 16-byte alignment on d_a, d_b, d_c before float4 vector launch. */
CW_EXPORT int32_t cw_launch_stream_triad(
    uint64_t stream,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_c,
    float alpha,
    int32_t n_vec4,
    int32_t num_blocks
);

CW_EXPORT int32_t cw_launch_urgent_reduce(
    uint64_t stream,
    uint64_t d_in,
    uint64_t d_out,
    int32_t n,
    int32_t fma_steps,
    int32_t num_blocks
);

/* Allocates a dedicated cuBLAS handle and pre-allocated device workspace. */
CW_EXPORT int32_t cw_cublas_create(
    uint64_t workspace_bytes,
    uint64_t* out_handle,
    uint64_t* out_workspace
);

CW_EXPORT int32_t cw_cublas_destroy(uint64_t handle, uint64_t workspace);

/* Row-major FP16 GEMM C[m,n] = A[m,k] * B[k,n] with FP32 Tensor Core accumulation. */
CW_EXPORT int32_t cw_cublas_gemm_f16(
    uint64_t handle,
    uint64_t stream,
    int32_t m,
    int32_t n,
    int32_t k,
    uint64_t d_a,
    uint64_t d_b,
    uint64_t d_c
);

#ifdef __cplusplus
}
#endif

#endif /* COREWEIR_CUDA_H */

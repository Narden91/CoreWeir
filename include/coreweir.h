/*
 * CoreWeir — Public C FFI ABI for Multi-Arch CUDA Green Contexts, Stream Priorities & Kernels.
 *
 * Toolchain & Driver Requirements:
 *   - CUDA 12.4+ : Hardware SM Green Context partitioning (2-way and iterative N-way),
 *                  stream priorities, events, memory management, and compute/GEMM kernels.
 *   - CUDA 13.1+ : Single-call structured N-way cuDevSmResourceSplit and
 *                  CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED workqueue isolation.
 *
 * Status code domains (strictly non-overlapping, returned as int32_t):
 *   0                      : CW_OK (success)
 *   < 0                    : CoreWeir validation / contract errors
 *                              -1 = CW_ERR_INVALID_ARG (null pointer, invalid device/dim/value)
 *                              -2 = CW_ERR_UNALIGNED_PTR (pointer fails required alignment)
 *                              -3 = CW_ERR_INVALID_SPLIT (invalid SM split or insufficient remainder)
 *                              -4 = CW_ERR_BUFFER_TOO_SMALL (caller output buffer too small)
 *                              -5 = CW_ERR_UNSUPPORTED (feature unsupported on device/driver)
 *   10000 + CUresult       : CUDA Driver API error
 *   20000 + cudaError_t    : CUDA Runtime API error
 *   30000 + cublasStatus_t : cuBLAS API error
 *
 * Hardware Isolation Boundaries (e.g., NVIDIA RTX 5080 Laptop GPU, sm_120):
 *   1. SM & Workqueue Isolation Only:
 *      cuGreenCtxCreate partitions SMs (minimum 8 SMs, 8-SM co-scheduling alignment on
 *      60 total SMs, leaving 52/44/36 remainder SMs) and, on CUDA 13.1+ when supported,
 *      configures CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED. It does NOT partition the shared
 *      L2 cache, GDDR/HBM memory controllers, or PCIe/NVLink bus. Memory-bandwidth-bound
 *      workloads experience shared L2/DRAM contention.
 *   2. Co-scheduled Remainder Caveat:
 *      Structured co-scheduling applies to explicitly carved partitions, while the final
 *      remainder partition may have an unstructured SM count (not a multiple of alignment)
 *      and observe wave quantization on fixed grids.
 *   3. Tier-2 Stream Priority Fallback:
 *      On GPUs or drivers without Green Context support, cw_stream_create_with_priority
 *      provides hardware work-distributor priority scheduling without spatial SM isolation.
 *
 * Build & Minimal C Lifecycle:
 *   Build shared library (target/release/coreweir_cuda.dll or libcoreweir_cuda.so):
 *     cargo build --release --features cuda
 *   Link with -DCW_IMPORT_DLL (Windows shared build) and -lcoreweir_cuda.
 *   Minimal call sequence:
 *     int32_t count = 0;
 *     cw_device_count(&count);
 *     cw_query_capabilities(0, &green_ok, &bal_ok, &p_lo, &p_hi, pci, sizeof(pci));
 *     cw_create_green_split(0, 16, 0, 1, &u_sms, &b_sms, &g_u, &s_u, &g_b, &s_b);
 *     // ... launch CUDA work on s_u / s_b ...
 *     cw_destroy_green_split(g_u, s_u, g_b, s_b);
 */

#ifndef COREWEIR_CUDA_H
#define COREWEIR_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Static library is the default linkage; define CW_BUILD_DLL or CW_IMPORT_DLL for shared builds. */
#if defined(_WIN32) && defined(CW_BUILD_DLL)
#  define CW_EXPORT __declspec(dllexport)
#elif defined(_WIN32) && defined(CW_IMPORT_DLL)
#  define CW_EXPORT __declspec(dllimport)
#elif defined(__GNUC__) && (defined(CW_BUILD_DLL) || defined(CW_IMPORT_DLL))
#  define CW_EXPORT __attribute__((visibility("default")))
#else
#  define CW_EXPORT
#endif

/* Status codes and domain bases */
#define CW_OK                    0
#define CW_ERR_INVALID_ARG      -1
#define CW_ERR_UNALIGNED_PTR    -2
#define CW_ERR_INVALID_SPLIT    -3
#define CW_ERR_BUFFER_TOO_SMALL -4
#define CW_ERR_UNSUPPORTED      -5

#define CW_ERR_DRIVER_BASE      10000
#define CW_ERR_RUNTIME_BASE     20000
#define CW_ERR_CUBLAS_BASE      30000

/* Maximum disjoint SM partitions supported by cw_create_green_n_split */
#define CW_MAX_GREEN_PARTITIONS 8

/* ------------------------------------------------------------------------- */
/* Status formatting                                                         */
/* ------------------------------------------------------------------------- */

/* Formats a human-readable description for any status code into buf[0..cap].
 * Returns CW_OK on success, CW_ERR_INVALID_ARG if buf is null or cap <= 0,
 * or CW_ERR_BUFFER_TOO_SMALL if the formatted string was truncated. */
CW_EXPORT int32_t cw_error_string(int32_t code, char* buf, int32_t cap);

/* ------------------------------------------------------------------------- */
/* Multi-GPU Discovery, Capabilities & Green Context Management              */
/* ------------------------------------------------------------------------- */

/* Queries visible CUDA device count (writes 0 and returns CW_OK if no GPU is present). */
CW_EXPORT int32_t cw_device_count(int32_t* out_count);

/* Queries whether dev_a can directly access peer memory on dev_b (writes 0 or 1). */
CW_EXPORT int32_t cw_can_access_peer(int32_t dev_a, int32_t dev_b, int32_t* out_can_access);

CW_EXPORT int32_t cw_init_device(int32_t device_index);

/* Lightweight thread-local active CUDA device switch (cudaSetDevice) for multi-GPU callers. */
CW_EXPORT int32_t cw_set_device(int32_t device_index);

/* Queries the calling host thread's active CUDA device ordinal. */
CW_EXPORT int32_t cw_current_device(int32_t* out_device_index);

/* Queries SM count, Green Context alignment constraints (0 on unsupported GPUs),
 * L2 cache size, total VRAM, compute capability, and device name. */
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

/* Empirically probes Green Context support, balanced workqueue support, stream
 * priority range [greatest, least], and PCI bus ID string on device_index. */
CW_EXPORT int32_t cw_query_capabilities(
    int32_t device_index,
    int32_t* out_supports_green_ctx,
    int32_t* out_supports_balanced_wq,
    int32_t* out_prio_least,
    int32_t* out_prio_greatest,
    char* out_pci_bus_id,
    int32_t pci_cap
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

/* Creates k (2 <= num_partitions <= CW_MAX_GREEN_PARTITIONS) disjoint hardware
 * Green Context SM partitions by carving num_partitions - 1 structured slices
 * and assigning the remaining SMs (>= min_sms_per_partition[num_partitions - 1])
 * to the final partition. Cleans up all partial handles on any failure. */
CW_EXPORT int32_t cw_create_green_n_split(
    int32_t device_index,
    const int32_t* min_sms_per_partition,
    int32_t num_partitions,
    int32_t ignore_coscheduling,
    int32_t enable_balanced_wq,
    int32_t* out_actual_sms,
    uint64_t* out_gctxs,
    uint64_t* out_streams
);

/* Synchronizes all non-zero streams before destroying streams and Green Contexts. */
CW_EXPORT int32_t cw_destroy_green_n_split(
    int32_t num_partitions,
    const uint64_t* gctxs,
    const uint64_t* streams
);

/* ------------------------------------------------------------------------- */
/* Streams (Standard & Tier-2 Priority Fallback), Events, Memory             */
/* ------------------------------------------------------------------------- */

CW_EXPORT int32_t cw_stream_priority_range(
    int32_t device_index,
    int32_t* out_least,
    int32_t* out_greatest
);

CW_EXPORT int32_t cw_stream_create_with_priority(
    int32_t device_index,
    int32_t priority,
    uint64_t* out_stream
);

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

/* Cooperative DRAM-throttled float4 triad polling d_flag via __ldcg every check_stride
 * iterations and sleeping throttle_ns nanoseconds when non-zero. */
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
);

/* Writes a single int32_t flag on stream (L2-visible via __threadfence). */
CW_EXPORT int32_t cw_launch_set_flag(
    uint64_t stream,
    uint64_t d_flag,
    int32_t value
);

/* Queries CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE and (if non-null)
 * CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE for device_index. */
CW_EXPORT int32_t cw_query_max_persisting_l2_bytes(
    int32_t device_index,
    int32_t* out_max_persisting_bytes,
    int32_t* out_max_window_bytes
);

/* Configures CU_LIMIT_PERSISTING_L2_CACHE_SIZE on the active CUDA context (0 to release). */
CW_EXPORT int32_t cw_set_persisting_l2_limit(uint64_t bytes);

/* Applies CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW to stream.
 * hit_prop / miss_prop map: 0 = NORMAL, 1 = STREAMING, 2 = PERSISTING.
 * Pass num_bytes = 0 (with hit_ratio = 0.0f, hit_prop = 0, miss_prop = 0) to reset. */
CW_EXPORT int32_t cw_stream_set_l2_access_policy(
    uint64_t stream,
    uint64_t base_ptr,
    uint64_t num_bytes,
    float hit_ratio,
    int32_t hit_prop,
    int32_t miss_prop
);

CW_EXPORT int32_t cw_launch_urgent_reduce(
    uint64_t stream,
    uint64_t d_in,
    uint64_t d_out,
    int32_t n,
    int32_t fma_steps,
    int32_t num_blocks
);

/* Captures kernel_probe_smids on capture_stream and instantiates a reusable CUgraphExec. */
CW_EXPORT int32_t cw_graph_capture_probe_smids(
    uint64_t capture_stream,
    uint64_t d_smids,
    int32_t n_blocks,
    int32_t out_len,
    uint64_t spin_cycles,
    uint64_t* out_graph_exec
);

/* Launches an instantiated CUgraphExec onto target stream. */
CW_EXPORT int32_t cw_graph_launch(uint64_t graph_exec, uint64_t stream);

/* Destroys an instantiated CUgraphExec (no-op when graph_exec == 0). */
CW_EXPORT int32_t cw_graph_exec_destroy(uint64_t graph_exec);

/* Allocates a dedicated cuBLAS context and pre-allocated device workspace.
 * Re-binds the pre-allocated workspace after every cublasSetStream call. */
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

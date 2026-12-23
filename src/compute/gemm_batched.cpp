#include "compute/gemm.h"
#include "compute/gemm_internal.cuh"
#include "compute/gemm_lt_ex.h"

#include "core/cublas_check.h"
#include "core/logging.h"
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace imp {

// Bridge the file-local cuBLAS internals (defined in gemm.cu) to the original
// symbol names so the moved function bodies stay byte-identical.

static inline cublasLtHandle_t get_cublaslt_handle() { return gemm_internal_cublaslt_handle(); }
static inline cudaDataType_t dtype_to_cuda(QType dt) { return gemm_internal_dtype_to_cuda(dt); }

// ---------------------------------------------------------------------------
// Batched K/V projection via one strided cuBLASLt batch
// ---------------------------------------------------------------------------

void gemm_kv_batched(const Tensor& input, const Tensor& weight_kv, Tensor& k_out, Tensor& v_out,
                     cudaStream_t stream) {
    int M = static_cast<int>(input.shape[0]);  // n_tokens
    int K = static_cast<int>(input.shape[1]);  // d_model
    int N = static_cast<int>(k_out.shape[1]);  // nkv * hd

    cudaDataType_t dt = dtype_to_cuda(input.qtype);
    float alpha = 1.0f, beta = 0.0f;

    // Col-major interpretation (same trick as gemm()): weight[N,K] row-major = [K,N]
    // col-major, OP_T -> [N,K]; input[M,K] row-major = [K,M] col-major, OP_N; result[N,M]
    // col-major = [M,N] row-major.
    long long weight_stride = static_cast<long long>(N) * K;  // stride between wk and wv in weight_kv
    // strideC derived from the actual pointer distance between the two output views (like
    // gemm_pair_batched), not M*N: that only matches the workspace layout when M equals the
    // buffer's max_tokens, which the raw-executor path does not maintain, so for M <
    // max_tokens the V batch landed inside the K buffer and stayed stale (#677: first-forward
    // V silently zero).
    long long output_stride = (static_cast<const char*>(v_out.data) -
                               static_cast<const char*>(k_out.data)) /
                              static_cast<long long>(dtype_size(input.qtype));
    if (output_stride < static_cast<long long>(M) * N) {
        // Outputs not laid out batched-compatibly (or overlapping): fall back
        // to two separate GEMMs rather than corrupting V.
        int64_t w_shape[2] = {N, K};
        Tensor wk(weight_kv.data, weight_kv.qtype, 2, w_shape, true);
        Tensor wv(static_cast<char*>(weight_kv.data) +
                      (weight_stride * static_cast<long long>(dtype_size(weight_kv.qtype))),
                  weight_kv.qtype, 2, w_shape, true);
        gemm(input, wk, k_out, alpha, beta, stream);
        gemm(input, wv, v_out, alpha, beta, stream);
        return;
    }

    cublasStatus_t st = lt_gemm_strided_batched({.transa = CUBLAS_OP_T,
                                                 .transb = CUBLAS_OP_N,
                                                 .m = N,
                                                 .n = M,
                                                 .k = K,
                                                 .alpha = &alpha,
                                                 .A = weight_kv.data,  // weight
                                                 .a_type = dt,
                                                 .lda = K,
                                                 .stride_a = weight_stride,  // offset to wv
                                                 .B = input.data,
                                                 .b_type = dt,
                                                 .ldb = K,
                                                 .stride_b = 0,  // same input for both
                                                 .beta = &beta,
                                                 .C = k_out.data,
                                                 .c_type = dt,
                                                 .ldc = N,
                                                 .stride_c = output_stride,  // offset to v_out
                                                 .batch = 2,                 // K and V
                                                 .compute = lt_compute_32f(dt),
                                                 .stream = stream});

    if (st != CUBLAS_STATUS_SUCCESS) {
        IMP_LOG_ERROR("imp::gemm_kv_batched: lt_gemm_strided_batched failed (status %d)", (int)st);
    }
}

void gemm_pair_batched(const Tensor& input, const Tensor& weight_fused, Tensor& out1, Tensor& out2,
                       cudaStream_t stream) {
    int M = static_cast<int>(input.shape[0]);  // n_tokens
    int K = static_cast<int>(input.shape[1]);  // d_model
    int N = static_cast<int>(out1.shape[1]);   // d_ff (or nkv*hd)

    cudaDataType_t dt = dtype_to_cuda(input.qtype);
    float alpha = 1.0f, beta = 0.0f;

    long long weight_stride = static_cast<long long>(N) * K;
    // Compute actual byte offset between out1 and out2, then convert to element offset
    long long output_stride = (static_cast<const char*>(out2.data) - static_cast<const char*>(out1.data)) /
                              dtype_size(input.qtype);

    cublasStatus_t st = lt_gemm_strided_batched({.transa = CUBLAS_OP_T,
                                                 .transb = CUBLAS_OP_N,
                                                 .m = N,
                                                 .n = M,
                                                 .k = K,
                                                 .alpha = &alpha,
                                                 .A = weight_fused.data,
                                                 .a_type = dt,
                                                 .lda = K,
                                                 .stride_a = weight_stride,
                                                 .B = input.data,
                                                 .b_type = dt,
                                                 .ldb = K,
                                                 .stride_b = 0,
                                                 .beta = &beta,
                                                 .C = out1.data,
                                                 .c_type = dt,
                                                 .ldc = N,
                                                 .stride_c = output_stride,
                                                 .batch = 2,
                                                 .compute = lt_compute_32f(dt),
                                                 .stream = stream});

    if (st != CUBLAS_STATUS_SUCCESS) {
        IMP_LOG_ERROR("imp::gemm_pair_batched: lt_gemm_strided_batched failed (status %d)", (int)st);
    }
}

}  // namespace imp

#include "exec/gemm/smallm_producers.h"

#include "compute/activation.h"
#include "compute/ssm.h"
#include "exec/gemm/gemm_router.h"
#include "model/model.h"

namespace imp {

TensorID moe_norm_consumer(const TransformerLayer& ly) {
    return ly.ffn_pre_norm_2.data != nullptr ? kInvalidTensorID : ly.w_up_shared_id;
}

void group_rmsnorm_for_smallm(const ExecServices& svc, GemmRouter& gemm, Tensor& y, const Tensor& w,
                              int n_groups, float eps, const SmallMConsumer& to, cudaStream_t stream) {
    const int K = static_cast<int>(y.shape[1]);
    uint8_t* scales = nullptr;
    float as = 1.0f;
    uint8_t* packed = gemm.smallm_producer_xq_(to.id, to.n, K, to.mode, stream, &scales, &as, 64);
    if (packed != nullptr && group_rmsnorm_nvfp4(y, w, y, packed, scales, n_groups, eps, stream, as)) {
        svc.smallm_xq_tag.stamp_producer(y.data, to.n, K, as);
        return;
    }
    group_rmsnorm(y, w, y, n_groups, eps, stream);
    svc.smallm_xq_tag.touch(y.data);
}

void relu_sqr_for_smallm(const ExecServices& svc, GemmRouter& gemm, Tensor& x, const SmallMConsumer& to,
                         cudaStream_t stream) {
    const int K = static_cast<int>(x.shape[1]);
    uint8_t* scales = nullptr;
    float as = 1.0f;
    uint8_t* packed = gemm.smallm_producer_xq_(to.id, to.n, K, to.mode, stream, &scales, &as, 64);
    if (packed != nullptr && relu_sqr_quantize_nvfp4(x, packed, scales, stream, as)) {
        svc.smallm_xq_tag.stamp_producer(x.data, to.n, K, as);
        return;
    }
    relu_sqr_inplace(x, stream);
    svc.smallm_xq_tag.touch(x.data);
}

}  // namespace imp

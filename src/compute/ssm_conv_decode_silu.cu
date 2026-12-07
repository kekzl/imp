// Mamba2 decode conv1d (kernel 4, one sequence) + SiLU in one launch: the same expressions and roundings
// as ssm_conv1d_decode_kernel then silu_inplace_fp16_kernel (ssm.cu), so the output and the conv state
// carry their bits. Weights and bias load before the PDL wait. Nemotron-3-Nano decode: the pair cost
// 1.70 + 0.83 us per Mamba layer.
#include "compute/ssm.h"
#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace imp {
namespace {

__global__ void ssm_conv1d_decode_silu_k4_kernel(float* __restrict__ conv_state,
                                                 const half* __restrict__ x_in,
                                                 const half* __restrict__ weight,
                                                 const half* __restrict__ bias, half* __restrict__ x_out,
                                                 int channels) {
    const int ch = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (ch >= channels)
        return;
    float* state = conv_state + (static_cast<int64_t>(ch) * 4);
    asm volatile("prefetch.global.L2 [%0];" ::"l"(state));
    const uint2 wraw = *reinterpret_cast<const uint2*>(weight + (static_cast<int64_t>(ch) * 4));
    const half b = bias ? bias[ch] : __float2half(0.0f);
    pdl_wait();  // x_in is the in_proj output; conv_state is this layer's own (last step)
    pdl_trigger();
    float4 s = *reinterpret_cast<const float4*>(state);
    s = make_float4(s.y, s.z, s.w, __half2float(x_in[ch]));
    *reinterpret_cast<float4*>(state) = s;
    const half2 w01 = *reinterpret_cast<const half2*>(&wraw.x);
    const half2 w23 = *reinterpret_cast<const half2*>(&wraw.y);
    float sum = fmaf(s.w, __high2float(w23),
                     fmaf(s.z, __low2float(w23), fmaf(s.y, __high2float(w01), s.x * __low2float(w01))));
    if (bias)
        sum += __half2float(b);
    float val = __half2float(__float2half(sum));
    val = val / (1.0f + expf(-val));
    x_out[ch] = __float2half(val);
}

}  // namespace

bool ssm_conv1d_decode_silu(void* conv_state, const Tensor& x_in, const Tensor& weight, const Tensor& bias,
                            Tensor& x_out, int conv_kernel, cudaStream_t stream) {
    if (conv_kernel != 4 || x_in.qtype != QType::F16 || x_out.qtype != QType::F16 ||
        weight.qtype != QType::F16 || (bias.data != nullptr && bias.qtype != QType::F16))
        return false;
    const int channels = static_cast<int>(x_in.shape[x_in.ndim - 1]);
    constexpr int kThreads = 256;
    const int blocks = (channels + kThreads - 1) / kThreads;
    const half* b = bias.data ? static_cast<const half*>(bias.data) : nullptr;
    pdl::enable_kernel(ssm_conv1d_decode_silu_k4_kernel);
    pdl::launch(ssm_conv1d_decode_silu_k4_kernel, dim3(blocks), dim3(kThreads), size_t(0), stream,
                static_cast<float*>(conv_state), static_cast<const half*>(x_in.data),
                static_cast<const half*>(weight.data), b, static_cast<half*>(x_out.data), channels);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

}  // namespace imp

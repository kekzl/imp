// ssm_conv1d_decode_silu (one launch, src/compute/ssm_conv_decode_silu.cu) against ssm_conv1d_decode +
// silu_inplace: output and conv state equal bit for bit over 3 decode steps, Nemotron-3-Nano xBC width
// 6144 and a partial block (1000), with and without bias.
#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "compute/ssm.h"
#include "core/tensor.h"

#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

#include "test_cuda_skip.h"

namespace imp {
namespace {

Tensor fp16_gpu(std::initializer_list<int64_t> shape, const float* host = nullptr) {
    Tensor t;
    t.qtype = QType::F16;
    t.ndim = static_cast<int>(shape.size());
    int i = 0;
    for (auto s : shape)
        t.shape[i++] = s;
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    std::vector<half> h(t.numel(), __float2half(0.0f));
    if (host != nullptr)
        for (int64_t j = 0; j < t.numel(); j++)
            h[j] = __float2half(host[j]);
    cudaMemcpy(t.data, h.data(), t.nbytes(), cudaMemcpyHostToDevice);
    return t;
}

Tensor no_bias() {
    Tensor t;
    t.qtype = QType::F16;
    return t;
}

std::vector<uint16_t> bits(const Tensor& t) {
    std::vector<uint16_t> h(t.numel());
    cudaMemcpy(h.data(), t.data, t.nbytes(), cudaMemcpyDeviceToHost);
    return h;
}

void release(Tensor& t) {
    cudaFree(t.data);
    t.data = nullptr;
}

}  // namespace

TEST(SSMConv1dDecodeSilu, FusedMatchesPair) {
    SKIP_IF_NO_CUDA();
    constexpr int kernel_size = 4;
    for (const int channels : {6144, 1000}) {
        for (const bool with_bias : {true, false}) {
            std::mt19937 rng(channels + (with_bias ? 1 : 0));
            std::normal_distribution<float> dist(0.0f, 1.0f);
            std::vector<float> h_state(static_cast<size_t>(channels) * kernel_size),
                h_weight(static_cast<size_t>(channels) * kernel_size), h_bias(channels);
            for (auto& v : h_state)
                v = 2.0f * dist(rng);
            for (auto& v : h_weight)
                v = 0.5f * dist(rng);
            for (auto& v : h_bias)
                v = 0.3f * dist(rng);
            const size_t sbytes = h_state.size() * sizeof(float);
            float *s_pair = nullptr, *s_fused = nullptr;
            cudaMalloc(&s_pair, sbytes);
            cudaMalloc(&s_fused, sbytes);
            cudaMemcpy(s_pair, h_state.data(), sbytes, cudaMemcpyHostToDevice);
            cudaMemcpy(s_fused, h_state.data(), sbytes, cudaMemcpyHostToDevice);
            Tensor w = fp16_gpu({channels, kernel_size}, h_weight.data());
            Tensor b = with_bias ? fp16_gpu({channels}, h_bias.data()) : no_bias();
            Tensor o_pair = fp16_gpu({channels}), o_fused = fp16_gpu({channels});
            for (int step = 0; step < 3; ++step) {
                std::vector<float> h_x(channels);
                for (auto& v : h_x)
                    v = 3.0f * dist(rng);
                Tensor x = fp16_gpu({channels}, h_x.data());
                ssm_conv1d_decode(s_pair, x, w, b, o_pair, kernel_size, nullptr);
                silu_inplace(o_pair, nullptr);
                ASSERT_TRUE(ssm_conv1d_decode_silu(s_fused, x, w, b, o_fused, kernel_size, nullptr));
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                EXPECT_EQ(bits(o_pair), bits(o_fused))
                    << channels << " bias " << with_bias << " step " << step;
                release(x);
            }
            std::vector<float> sp(h_state.size()), sf(h_state.size());
            cudaMemcpy(sp.data(), s_pair, sbytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(sf.data(), s_fused, sbytes, cudaMemcpyDeviceToHost);
            EXPECT_EQ(std::memcmp(sp.data(), sf.data(), sbytes), 0) << "conv state " << channels;
            cudaFree(s_pair);
            cudaFree(s_fused);
            release(w);
            if (with_bias)
                release(b);
            release(o_pair);
            release(o_fused);
        }
    }
}

TEST(SSMConv1dDecodeSilu, RefusesOtherKernelSizes) {
    SKIP_IF_NO_CUDA();
    Tensor x = fp16_gpu({8}), w = fp16_gpu({8, 5}), o = fp16_gpu({8});
    EXPECT_FALSE(ssm_conv1d_decode_silu(nullptr, x, w, no_bias(), o, 5, nullptr));
    release(x);
    release(w);
    release(o);
}

}  // namespace imp

// paged_attention_decode with an ancestor mask (draft tree, speculative.dspark_tree).

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "compute/attention_paged.h"
#include "core/tensor.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace imp {
namespace {

constexpr int BLOCK_SIZE = 16;

// ---- GPU helpers ----

Tensor make_gpu_tensor_fp16(const float* host_data, std::initializer_list<int64_t> shape_list) {
    Tensor t;
    t.qtype = QType::F16;
    t.ndim = static_cast<int>(shape_list.size());
    int i = 0;
    for (auto s : shape_list)
        t.shape[i++] = s;
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    std::vector<half> h(t.numel());
    for (int64_t j = 0; j < t.numel(); j++)
        h[j] = __float2half(host_data[j]);
    cudaMemcpy(t.data, h.data(), t.nbytes(), cudaMemcpyHostToDevice);
    return t;
}

Tensor alloc_gpu_tensor_fp16(std::initializer_list<int64_t> shape_list) {
    Tensor t;
    t.qtype = QType::F16;
    t.ndim = static_cast<int>(shape_list.size());
    int i = 0;
    for (auto s : shape_list)
        t.shape[i++] = s;
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    cudaMemset(t.data, 0, t.nbytes());
    return t;
}

std::vector<float> read_gpu_fp16(const Tensor& t) {
    std::vector<half> h(t.numel());
    cudaMemcpy(h.data(), t.data, t.nbytes(), cudaMemcpyDeviceToHost);
    std::vector<float> result(t.numel());
    for (int64_t j = 0; j < t.numel(); j++)
        result[j] = __half2float(h[j]);
    return result;
}

void free_gpu(Tensor& t) {
    if (t.data) {
        cudaFree(t.data);
        t.data = nullptr;
    }
}

// ---- CPU reference for single-head attention ----
// Q: [head_dim], K: [seq_len, head_dim], V: [seq_len, head_dim]
// Returns O: [head_dim] using softmax(Q.K^T / scale) @ V
void cpu_attention(const float* Q, const float* K, const float* V, float* O, int seq_len, int head_dim,
                   float scale) {
    // Compute scores
    std::vector<float> scores(seq_len);
    for (int s = 0; s < seq_len; s++) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++)
            dot += Q[d] * K[s * head_dim + d];
        scores[s] = dot * scale;
    }

    // Softmax
    float max_s = -FLT_MAX;
    for (int s = 0; s < seq_len; s++)
        max_s = std::max(max_s, scores[s]);
    float sum_exp = 0.0f;
    for (int s = 0; s < seq_len; s++) {
        scores[s] = expf(scores[s] - max_s);
        sum_exp += scores[s];
    }
    for (int s = 0; s < seq_len; s++)
        scores[s] /= sum_exp;

    // Weighted sum of V
    for (int d = 0; d < head_dim; d++) {
        float sum = 0.0f;
        for (int s = 0; s < seq_len; s++)
            sum += scores[s] * V[s * head_dim + d];
        O[d] = sum;
    }
}

// Draft-tree rows: each row equals a CPU softmax over the slots below the tree plus its own ancestors, the
// sliding window counting attended tokens. 2 KV heads x 16 Q heads, the Muse-Glimmer-1.5-30B shape.
TEST(PagedAttentionTree, RowsAttendTheirAncestorsOnly) {
    constexpr int kHeads = 32, kKv = 2, HD = 128, kRows = 32, kBase = 205;
    constexpr int kBlocks = (kBase + kRows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    constexpr size_t kSlots = static_cast<size_t>(kBlocks) * BLOCK_SIZE;
    std::mt19937 rng(9);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    // Values an FP16 round trip keeps, so the reference reads what the kernel reads.
    const auto draw = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v)
            x = __half2float(__float2half(dist(rng)));
        return v;
    };
    const std::vector<float> q = draw(static_cast<size_t>(kRows) * kHeads * HD);
    const std::vector<float> k = draw(kSlots * kKv * HD), v = draw(kSlots * kKv * HD);
    std::vector<int> tree{kBase, 1}, lens{kBase + 1}, table;
    for (int r = 1; r < kRows; ++r) {
        const int parent = std::uniform_int_distribution<int>(0, r - 1)(rng);
        tree.push_back(static_cast<int>(static_cast<uint32_t>(tree[1 + parent]) | (1u << r)));
        lens.push_back(kBase + r + 1);
    }
    for (int r = 0; r < kRows; ++r)
        for (int b = 0; b < kBlocks; ++b)
            table.push_back(b);
    const auto upload = [](const std::vector<int>& h) {
        int* d = nullptr;
        cudaMalloc(&d, h.size() * sizeof(int));
        cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice);
        return d;
    };
    int *d_tree = upload(tree), *d_lens = upload(lens), *d_table = upload(table);
    Tensor dq = make_gpu_tensor_fp16(q.data(), {kRows, 1, kHeads, HD});
    Tensor dk = make_gpu_tensor_fp16(k.data(), {kBlocks, BLOCK_SIZE, kKv, HD});
    Tensor dv = make_gpu_tensor_fp16(v.data(), {kBlocks, BLOCK_SIZE, kKv, HD});
    Tensor dout = alloc_gpu_tensor_fp16({kRows, 1, kHeads, HD});
    constexpr size_t kScratch = 32u << 20;
    void* scratch = nullptr;
    ASSERT_EQ(cudaMalloc(&scratch, kScratch), cudaSuccess);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (const int window : {0, 40}) {
        paged_attention_decode({.Q = &dq,
                                .K_cache = &dk,
                                .V_cache = &dv,
                                .O = &dout,
                                .block_tables = d_table,
                                .context_lens = d_lens,
                                .block_size = BLOCK_SIZE,
                                .scale = scale,
                                .max_context_len = 4096,
                                .sliding_window = window,
                                .max_blocks_per_seq = kBlocks,
                                .splitk = {.ptr = scratch, .size = kScratch},
                                .tree = d_tree});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const std::vector<float> got = read_gpu_fp16(dout);
        float worst = 0.0f;
        for (int r = 0; r < kRows; ++r) {
            std::vector<int> slots;
            for (int s = 0; s <= kBase + r; ++s)
                if (s < kBase || ((static_cast<uint32_t>(tree[1 + r]) >> (s - kBase)) & 1u) != 0)
                    slots.push_back(s);
            if (window > 0)
                slots.erase(slots.begin(), slots.end() - window);
            for (int h = 0; h < kHeads; ++h) {
                std::vector<float> kk, vv, want(HD);
                for (const int s : slots) {
                    const size_t at = ((static_cast<size_t>(s) * kKv) + (h / (kHeads / kKv))) * HD;
                    kk.insert(kk.end(), k.begin() + at, k.begin() + at + HD);
                    vv.insert(vv.end(), v.begin() + at, v.begin() + at + HD);
                }
                const size_t row = ((static_cast<size_t>(r) * kHeads) + h) * HD;
                cpu_attention(&q[row], kk.data(), vv.data(), want.data(), static_cast<int>(slots.size()), HD,
                              scale);
                for (int d = 0; d < HD; ++d)
                    worst = std::max(worst, std::abs(want[d] - got[row + d]));
            }
        }
        EXPECT_LT(worst, 2e-3f) << "window " << window;
    }
    for (Tensor* t : {&dq, &dk, &dv, &dout})
        free_gpu(*t);
    for (void* p :
         {static_cast<void*>(d_tree), static_cast<void*>(d_lens), static_cast<void*>(d_table), scratch})
        cudaFree(p);
}

}  // namespace
}  // namespace imp

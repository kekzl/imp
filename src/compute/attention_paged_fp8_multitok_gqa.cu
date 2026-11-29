// FP8 E4M3 grouped paged decode: the HD=128 instances and the entry points. Kernel and layout
// per head_dim: attention_paged_fp8_multitok_gqa.cuh.
#include "compute/attention_paged_fp8_multitok_gqa.cuh"

namespace imp {

namespace fp8_gqa {
template void launch_gqa_hpc<128>(int, bool, const PagedDecodeArgs&, int);
}  // namespace fp8_gqa

namespace {

int hpc_max(int head_dim) {
    switch (head_dim) {
        case 64:
            return fp8_gqa::Shape<64>::HPC_MAX;
        case 128:
            return fp8_gqa::Shape<128>::HPC_MAX;
        case 256:
            return fp8_gqa::Shape<256>::HPC_MAX;
        case 512:
            return fp8_gqa::Shape<512>::HPC_MAX;
        default:
            return 0;
    }
}

bool launch(const PagedDecodeArgs& a, bool split) {
    const int n_q_per_kv = (a.n_kv_heads > 0) ? a.n_heads / a.n_kv_heads : 0;
    const int hpc = paged_attention_fp8_multitok_heads_per_cta(a.head_dim, n_q_per_kv, a.heads_per_cta);
    if (hpc == 0 || (split && (a.partial == nullptr || a.num_splits < 1)))
        return false;
    switch (a.head_dim) {
        case 64:
            fp8_gqa::launch_gqa_hpc<64>(hpc, split, a, n_q_per_kv);
            break;
        case 128:
            fp8_gqa::launch_gqa_hpc<128>(hpc, split, a, n_q_per_kv);
            break;
        case 256:
            fp8_gqa::launch_gqa_hpc<256>(hpc, split, a, n_q_per_kv);
            break;
        default:
            fp8_gqa::launch_gqa_hpc<512>(hpc, split, a, n_q_per_kv);
            break;
    }
    return true;
}

}  // namespace

int paged_attention_fp8_multitok_heads_per_cta(int head_dim, int n_q_per_kv, int requested) {
    const int cap = hpc_max(head_dim);
    if (cap == 0)
        return 0;
    if (n_q_per_kv < 1 || n_q_per_kv > 16)
        return 0;
    // The largest of 5 / 4 / 3 / 2 / 1 (at most the head_dim's cap) dividing the GQA ratio
    // (Qwen3-14B 40/8 = 5, Qwen3-8B and Llama 32/8 = 4, Qwen3-32B 64/8 -> 4), or the caller's
    // choice when it divides.
    int hpc = requested;
    if (hpc < 1 || hpc > cap)
        hpc = 0;
    if (hpc == 0 || n_q_per_kv % hpc != 0) {
        hpc = 1;
        for (int c = cap; c > 1; c--) {
            if (n_q_per_kv % c == 0) {
                hpc = c;
                break;
            }
        }
    }
    return hpc;
}

bool paged_attention_fp8_multitok_gqa_launch(const PagedDecodeArgs& a) { return launch(a, false); }

bool paged_attention_splitk_fp8_multitok_gqa_launch(const PagedDecodeArgs& a) { return launch(a, true); }

}  // namespace imp

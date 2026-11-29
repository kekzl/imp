// FP8 E4M3 grouped paged decode, HD=256 instances (Qwen3.8 full-attention layers).
#include "compute/attention_paged_fp8_multitok_gqa.cuh"

namespace imp::fp8_gqa {
template void launch_gqa_hpc<256>(int, bool, const PagedDecodeArgs&, int);
}  // namespace imp::fp8_gqa

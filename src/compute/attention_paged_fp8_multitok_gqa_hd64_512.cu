// FP8 E4M3 grouped paged decode, HD=64 and HD=512 (Gemma-4 global layers) instances.
#include "compute/attention_paged_fp8_multitok_gqa.cuh"

namespace imp::fp8_gqa {
template void launch_gqa_hpc<64>(int, bool, const PagedDecodeArgs&, int);
template void launch_gqa_hpc<512>(int, bool, const PagedDecodeArgs&, int);
}  // namespace imp::fp8_gqa

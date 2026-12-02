#pragma once

namespace imp {
// bool, not void (#1584): each returns early with no CUDA device, previously silently exit 0.
// A benchmark that measured nothing must be visible to a CI job or shell script as a failure.
bool bench_gemm();
bool bench_gemm_nvfp4_sfatom();
bool bench_q8_imma();
bool bench_attention();
bool bench_paged_attention();
bool bench_paged_attention_batched();
bool bench_e2e();
}  // namespace imp

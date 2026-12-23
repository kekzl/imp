# imp - structural-debt audit - 2026-12-23

Audit of what landed since [`AUDIT_DEBT_2026_12_07.md`](AUDIT_DEBT_2026_12_07.md): 121 commits, 325 files under `src/` and `tools/`, +14440 / -3945. Tree `789bd8590` (main after #3692). Two readers (data plane, control plane), ledger first ([`SETTLED.md`](SETTLED.md)); the lead re-read the sites of every row marked FIXED or REFUTED.

Status vocabulary as in [`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md).

## 1. MTP and gates

| ID | claim | status |
|---|---|---|
| M-1 | `src/compute/mtp_forward.cu`: 1471 code lines, host code and kernels in one nvcc TU, `mtp_add_shared_kernel` a copy of `mtp_add_kernel` | FIXED (#3695): kernels, draft step, feed and workspace in 4 files |
| M-2 | `tests/test_gpu_lock.sh` 29/30 and the kernel-resource gate red on a stale local `libimp.a` | FIXED (#3695) |
| M-3 | `MtpQwen4ExpReference.BatchedFeedWritesThePerPairKvRows` depends on test order: worst row 9.37e-04 alone, 4.05e-03 after the other MTP tests (limit 1.95e-03), same values on `789bd8590` | FIXED (B-186): an engine leaves FP16 accumulate on; the test pins FP32 accumulate, 9.02e-04 under the failing filter |

## 2. Data plane

| ID | claim | status |
|---|---|---|
| P-1 | `gemv_gate_topk_fused_kernel` reachable only from its test: `MoeRoutingBuffers::allocate` always sets `gate_logits` and `max_experts` | FIXED: deleted, the test compares with `gemv_gate_fp32` + `moe_topk_gating` |
| P-2 | attention output gate rows carved in `split_output_gate`, charged in `Workspace::compute_shared_sizes`, nothing compares the two | FIXED: IMP_CHECK on the end of the carve |
| P-3 | `gemv_gate_rows_one_read` and the switch it predicts, the row ceiling 4 in `gemm.h`, `gemm_gate_rows.cu`, `gated_residual.h`, `gemm_mode.h` | FIXED: the launcher asks the predicate, `static_assert` ties the ceilings |
| P-4 | `hc_read_verify_rows` per-row fallback runs only where the row kernels declined, on the same conditions | FIXED: IMP_CHECK |
| P-5 | `DenseL2Prefetch` and `GdnL2Prefetch` each own the same stream / event / pending / failed code | FIXED: `exec/l2_side_stream.h` |
| P-6 | 4 `MoeRunner` members pass arguments from phase 3 to `compute_moe_routing` | FIXED: `RouteRows` argument, bool result |
| P-7 | `mla_rope_key_` may hold another layer's rows | REFUTED: `project_qkv_mla` sets it on both exits, `write_kv_cache` of the same layer reads it |
| P-8 | `released_source_gemm_` loops over rows where only one row can arrive | FIXED |
| P-9 | `prefill_chunked_latent` repeats the tail of `prefill_chunked` | REFUTED: three shared calls; window, capture replay and gather differ |
| P-10 | the conv snapshot block pasted twice in `ssm_conv_tile.cu` | FIXED: `conv_snap_row` |
| P-11 | `workspace_sizes.cpp` re-derives sizes the carvers know | CONFIRMED and FIXED (B-188): plan and executor read `workspace_rows`; dp4a, split-K, MLA and FP8 formulas have one definition. Kimi-Linear with host experts: 277.5 MiB high-water in a 282.1 MiB arena with 40.5 MiB still promised, now 405.3 MiB reserved |
| P-12 | a non-void function without `return` in a `.cu` built without a message (met while writing P-6) | FIXED: nvcc `--diag-error=940`, g++ `-Werror=return-type`; a mutant without the return fails the build |

## 3. Control plane

| ID | claim | status |
|---|---|---|
| C-1 | the unread-key WARN re-parses the printed line: a model directory named `*vision*` or `*audio*` lost it | FIXED (#3696) |
| C-2 | copies: whole-reply constraint 5x, encoder GEMM literal 6x, JSON field helpers 9x, `call_imp_` writers 12x, E4M3 / BF16 widening, `cuda_ok` 3x, verify attention route 2x | FIXED (#3696) |
| C-3 | `lm_head_argmax_only` decided by two predicates (`decode_step_forward.cpp`, `forward_decode_async`) | REFUTED: the burst body applies bans and penalties only and checks exactly those |
| C-4 | `SpecVerifier::snap_rows` repeats which recurrent mixers write later snapshot rows, away from the writers | FIXED (B-187): `RecurrentMixer::writes_later_snapshots`, beside the mixer dispatch |
| C-5 | the DSpark and DFlash2 drafters each build block inputs and store-and-attend; the NVFP4 embedding row decoder exists twice | FIXED (B-187): `enqueue_block_inputs`, `store_and_attend`, `nvfp4_row_to_float` |

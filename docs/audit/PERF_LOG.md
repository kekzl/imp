# PERF_LOG — Agentic Server Hardening

Append-only. Each entry: date, build, protocol, before/after. Newest first.

---

## 2027-01-02 · Muse-Glimmer-1.5-30B + DFlash2: the drafter drafts for 2 to 6 chats at once

RTX 5090, `imp-server` defaults + `speculative.dspark_model`, 300 tokens per chat (`ignore_eos`), all chats started together, aggregate wall tok/s including prefill, rounds 1 / 2 of one server start. Before = the tree of v0.86.0.

| Chats | before, greedy | after, greedy | after, T 0.7 |
|---|---:|---:|---:|
| 1 | 348 / 349 | 349 / 349 | 302 / 325 |
| 2 | 171 / 175 | 424 / 455 | 419 / 403 |
| 3 | 246 / 246 | 533 / 573 | 530 / 536 |
| 4 | 321 / 321 | 574 / 583 | 533 / 584 |
| 5 | 397 / 397 | 494 / 530 | 512 / 478 |
| 6 | 469 / 465 | 494 / 525 | 508 / 505 |
| 8 | 611 / 596 | 598 / 600 | 585 / 595 |
| 2, 60000-char prompts (one round) | 248 | 298 | 302 |
| 4, 60000-char prompts (one round) | 106 | 109 | 112 |
| file rewrite, 900 tokens: 1 | 1099 / 1180 | 1176 / 1182 | - |
| file rewrite: 2 | 809 / 829 | 1345 / 1472 | - |
| file rewrite: 4 | 952 / 1052 | 1328 / 1480 | - |

- One forward over 32 rows, shared out evenly; attention launches once per chat, one propose pass serves all chats. Step cost at 2 / 4 / 6 chats: draft 4.1 / 8.3 / 11.8 ms, verify 15.1 / 15.9 / 16.3 ms, 10.0 / 16.5 / 18.7 tokens.
- A chat that copies verifies the n-gram matcher's tokens in its rows, no propose: 4 chats 30 tokens in 17.9 ms. With the drafter's tree alone the 4-chat rewrite was 876, below the old 952 / 1052.
- 8 chats with 4 rows each: 530 / 547 tok/s, below plain decode, so the limit is 6. The round-robin single verify of a batch no longer uses the block drafter: with 6 contexts it took 8 chats from 600 to 490 tok/s.
- A chat whose thinking limit forces the closing text (~12 tokens) keeps its own row in the joint step. Before that it sent every chat to plain decode: 4 chats 393 / 443 tok/s.
- VRAM after the run 24933 -> 25741 MiB (6 drafter contexts); context stays 262144.

## 2027-01-01 · Muse-Glimmer-1.5-30B holds 262144 tokens by default (131072 before): window layers keep their window only

RTX 5090, `imp-server` defaults, F16 KV, one image, `kv_cache.swa_snapshot_mb` 0 (full KV) against unset (512), one start per arm. 39 of 52 layers read a 2048-token window; their KV of the whole chat is gone, 53248 -> 13312 B per token, pool ceiling 192k -> 545k tokens.

| One chat growing by ~20k tokens per turn | full KV | window KV |
|---|---:|---:|
| largest turn answered | 120961 | 241809 |
| time to first token per turn | 2.1-3.2 s | 2.2-4.0 s |
| decode at the end of the chat | 76.7 tok/s at 121k | 70.7 at 242k |
| an old turn elided, same chat resent | 6.1 s, 61088 of 101382 cached | 17.1 s, 120960 of 221320 cached |
| the same without the host tier for snapshots | - | 32.7 s, 0 cached |
| VRAM of the card at the end | 28.1 GB | 28.1 GB |

- Same numbers: 77825 tokens scored in 2048-token chunks give the same NLL on every token (PPL 2.5206), and 300 greedy tokens after 690 to 40662 prompt tokens have equal logprobs (`server.prefix_cache=false`). With the prefix cache the last prompt chunk splits at the snapshot, so near ties can flip, as they do between a cold and a cached prompt with full KV.
- Needle: 13 of 14 questions right up to 241832 tokens. The miss (61k) is a tie, 54 to 46 %; full KV reads 46 to 54 %.

| Cost and gain, decode tok/s | full KV | window KV |
|---|---:|---:|
| 1 stream, 12.6k / 75.6k prompt | 98.8 / 88.8 | 98.7 / 88.6 |
| 1 stream, rewrite a file at 76.7k, n-gram drafts | 453.5 | 633.8 |
| 1 stream, json_schema | 99.2 | 94.3 |
| 2 / 8 / 32 streams, aggregate, ~3k prompts (mean of 2) | 138.6 / 319.9 / 445.6 | 130.5 / 289.9 / 401.4 |
| 1 stream with the DFlash2 drafter, rewrite a file at 13.7k | 170.3 | 90.3 |

- SWA sizing turns off batched prefill, the decode pipeline, captured json_schema decode and the captured verify. A Muse server with `speculative.dspark_model` therefore keeps full KV.

## 2027-01-02 · Muse-Glimmer-1.5-30B + DFlash2: n-gram copies beside the block drafter, draft tree over one K/V walk, on NVFP4 and window KV

RTX 5090, `imp-server`, `speculative.dspark_model` = the DFlash2 assistant, one stream, greedy, one run per cell on an idle card, main = #3776, decode tok/s = (n - 1) / (total - ttft) from the server log.

| tok/s | FP16 KV main | FP16 KV here | NVFP4 KV main | NVFP4 KV here |
|---|---:|---:|---:|---:|
| 9.5k prompt: rename / variable | 627.6 / 627.0 | 1809.8 / 1606.6 | 941.4 / 946.7 | 1705.9 / 1605.3 |
| 9.5k: translate comments / drop comments | 630.2 / 624.6 | 1731.4 / 1279.9 | 930.5 / 902.0 | 1638.2 / 1240.2 |
| 9k: table column + 7 / JSON prices doubled | 643.9 / 633.9 | 899.7 / 875.5 | 946.5 / 929.4 | 898.0 / 874.2 |
| 9.5k: one-line fix in a file | 634.1 | 1951.6 | 944.3 | 1951.9 |
| 9.2k: prose | 136.1 | 191.4 | 147.3 | 220.6 |
| 100k: rename / one-line fix | 207.3 / 210.1 | 1487.3 / 1587.5 | 793.5 / 811.3 | 1486.2 / 1584.7 |
| 100k: prose | 54.5 | 171.8 | 138.4 | 165.6 |
| 8 thinking chats, short prompts | 260.1 | 256.1 | 218.0 | 254.3 |

- Tree rows take the walk of #3773 (`attention_paged_shared_rows.cu`, ancestor mask as a template flag): one staged pass over K and V for 32 rows instead of one per row. Verify at 100k 75.25 -> 20.56 ms. The per-row kernel `attention_paged_f16_tree.cu` is gone.
- `NgramTurn` (`src/runtime/spec/ngram_turn.h`): a matcher draft of 16+ tokens goes first on dense models. A copy that matched fewer tokens than the block drafter's recent mean hands 1, 2, 4 .. 32 verifies over.
- Whole blocks accepted (mean >= 14 of 15): the 16-row chain instead of the 32-row tree, table 823.6 -> 899.7, JSON 804.2 -> 875.5 tok/s. NVFP4 KV still loses 5-6 % on those two against main, which verified the chain from the first step.
- FP16 KV: the seven edits have the same lines as main at 9k and at 100k.
- Window KV beside the drafter (`kv_cache.swa_snapshot_mb=512`) now captures its verify: context cap 173891 -> 695565 tokens on FP16 KV, same speed for one stream. It stays opt-in: it turns batched prefill and the decode pipeline off.
- NVFP4 KV and a lost space (#3775): the token that counts the spaces of an aligned column has a margin of 12.0 nats on FP16 KV and 1.2 to 10.8 on NVFP4 KV with the kernel before #3775, 2.4 to 7.3 after it, one run on the wrong side. Tokens that lose more than 7 nats: 12 before, 9 after over 48 copies each. It is the 4-bit KV, not the kernel.
- Tests: `PagedSharedRows` (fp64 reference, FP16 and NVFP4, tree with and without window and holes), `KvRowMove` (NVFP4 scales, window blocks), `SpecGates.NgramTurn*`.

## 2027-01-02 · NVFP4 KV decode on tensor cores for up to 16 Q heads per KV head: Muse-Glimmer-1.5-30B at 80k context 80.0 -> 92.6 tok/s

RTX 5090, `imp-server`, `kv_cache.dtype=nvfp4`, window KV (default), greedy, main = #3774, one build per arm, decode tok/s = (n - 1) / (total - ttft) from the server log.

| Muse-Glimmer-1.5-30B-NVFP4 | main | two head tiles |
|---|---:|---:|
| 1 stream, 80.7k prompt, prose (mean of 6 answers, 2 starts) | 80.0 | 92.6 |
| 1 stream, 80.7k prompt, rewrite a file, n-gram drafts (1 run) | 966.1 | 1022.3 |
| 1 stream, 8.4k prompt (1 run) | 90.5 | 92.6 |
| 8 streams, ~8k prompts, per stream (1 run) | 60.3 | 63.6 |

- `_splitk_nvfp4_mma_kernel<HD,HT>`: rows 8..15 of the QK^T MMA were zero, they now hold heads 8..15; PV runs one MMA per head tile on the same V fragments. HD 64 / 128, ratio 9..16; before, these shapes ran the scalar four-token kernel (4 heads per CTA).
- HT = 1 (ratio 2..8) is byte-identical in SASS at HD 64, 128 and 256. Registers HT = 2: 160 at HD 128, 124 at HD 64, no frame.
- `PagedNvfp4Decode.LongContextMicrobench`, HD 128, K/V copies rotating over 400 MB, median us per launch with the reduce:

| Heads | Batch x context | scalar | 64 splits | 128 splits |
|---|---|---:|---:|---:|
| 32/2 | 1 x 4000 | 21.2 | 11.4 | 11.4 |
| 32/2 | 1 x 80000 | 126.5 | 29.4 | 24.9 |
| 24/2 | 1 x 80000 | 104.4 | 29.0 | 24.6 |
| 32/2 | 8 x 8000 | 139.8 | 21.6 | - |

- Ratio > 8 splits up to 128 ways, ratio <= 8 stays at 64.
- Error against the fp64 reference equals the scalar kernel's (32/2, 40000 tokens: max_rel 0.001461 both). Needles 3/3 up to 400k characters in both arms.
- Text: NVFP4 KV turns rounding into 4-bit code flips, so greedy text leaves main (main against its own prefix-cached rerun: mean margin change 0.52, main against this kernel 0.49, FP16 KV rerun 0.008). Distance of the token margins to the FP16 KV run, verbatim copies: 1 stream, 8 files, 0.719 main, 0.724 here (paired t 0.9); 8 streams 0.837 and 0.840. Wrong lines: 8 streams 0 of 32 copies in both arms; 1 stream 0 of 16 main, 1 of 16 here (one space of an aligned column, the same spot on every rerun).
- Not served: HD 256 above ratio 8 (Qwen3.8-Flash-Next 24/2), registers.

## 2027-01-02 · N-gram drafts go on behind a difference: Muse-Glimmer-1.5-30B table edit 215 -> 547 tok/s, rename 1086 -> 1558

RTX 5090, `imp-server`, one greedy stream, up to 1000 tokens, thinking off: output a file from the prompt with one edit. main = #3773, one start per arm, decode tok/s = (n - 1) / (total - ttft).

| Edit | Muse 7k | Muse 78k | Qwen3-8B-NVFP4 7k | Qwen3.8-27B-NVFP4 7k, `mtp_k=0 ngram=true` | Qwen3-Coder-30B-A3B-FP4 7k |
|---|---:|---:|---:|---:|---:|
| namespace renamed | 1085.9 -> 1558.0 | 942.7 -> 1339.3 | 3820.3 -> 3826.1 | 1169.9 -> 1316.6 | 957.1 -> 962.4 |
| variable renamed | 740.7 -> 1084.5 | 654.5 -> 927.7 | 1345.5 -> 2945.2 | 655.6 -> 811.5 | 683.7 -> 684.3 |
| comments translated | 1190.7 -> 1712.4 | 327.3 -> 367.0 | 587.4 -> 678.8 | 215.3 -> 223.1 | 546.0 -> 558.3 |
| comments removed | 1213.3 -> 1747.7 | 564.3 -> 964.0 | 3943.9 -> 4227.7 | 579.4 -> 692.6 | 1138.9 -> 1156.0 |
| one table column + 7 | 214.6 -> 547.0 | 186.4 -> 470.8 | 523.3 -> 803.8 | 181.1 -> 191.7 | 362.9 -> 370.8 |
| JSON: prices doubled, one key renamed | 193.4 -> 474.7 | 167.9 -> 408.4 | 323.3 -> 464.1 | 125.0 -> 151.6 | 313.8 -> 315.7 |
| two lines added | 984.7 -> 1412.8 | 863.1 -> 1185.3 | 2805.4 -> 4172.9 | 1173.8 -> 1147.1 | 1018.1 -> 1026.9 |
| free prose | 92.4 -> 92.7 | 82.1 -> 82.6 | 227.6 -> 226.2 | 91.5 -> 91.4 | 316.7 -> 317.4 |

- Draft length: a verify of 17 rows takes 14.2 ms, 32 rows 15.8, 33 and 65 rows 47.2 (Muse, 7k): past 32 rows the small-M GEMMs end. Dense models draft at most 31 (was 64). MoE and hybrids keep 64.
- Resume (`SuffixDraftIndex::draft_resumed`): the source position stays known behind a difference; the draft goes on token for token (up to 4 tokens without an equal one), from the rejoin point, and through replacements seen before. Before: 6 equal tokens first, then 16 drafts.
- Between leaving and rejoining the source a miss runs 4 plain tokens, else 8.
- Wall time decides when a request stops drafting; the 15 % acceptance rule only measures plain decode first and makes a time stop final. Qwen3-8B table: with the 15 % rule 296.1 tok/s, 808.5 without.
- MoE does not resume: Qwen3-Coder comments 555.6 -> 384.7 tok/s with it (plain token 3 ms, verify 30 ms).
- Text: Muse 16 of 16 equal to main.

## 2027-01-01 · One K/V walk for all rows of an n-gram verify: Muse-Glimmer-1.5-30B code rewrite at 80k context 440 -> 677 tok/s

RTX 5090, `imp-server`, one stream, 400 tokens per request, v0.85.3 image against a dev build of this tree, one start each, decode tok/s = (n - 1) / (total - ttft) from the server log. Rewrite = repeat a 6 kB source file from the prompt with one name changed (25 verifies over 3 requests, 86 % of 1262 drafts accepted); the rewrite texts of both arms are identical in the first four rows; in the 138.2k row one of three differs (byte 187, verify steps 28 vs 26).

| KV | Context | Rewrite 1 | Rewrite 2 | Rewrite, temperature 0.7 | ms per verify |
|---|---:|---:|---:|---:|---:|
| F16, window KV (default) | 79.9k | 439.7 -> 676.6 | 422.2 -> 685.6 | 457.1 -> 740.9 | 88.1 -> 44.4 |
| NVFP4, window KV | 79.9k | 437.9 -> 696.9 | 406.5 -> 661.7 | 443.3 -> 760.1 | 87.5 -> 43.7 |
| F16, full KV | 79.9k | 354.9 -> 767.2 | 323.1 -> 724.5 | 360.4 -> 775.4 | 114.0 -> 43.0 |
| F16, window KV | 9.1k | 672.6 -> 818.1 | 667.3 -> 824.0 | 709.3 -> 881.0 | 52.2 -> 38.0 |
| NVFP4, window KV, `max_seq_len` 786432 | 138.2k | 269.7 -> 627.4 | 330.5 -> 638.6 | 359.3 -> 683.2 | 115.1 -> 48.6 |

- `attention_paged_shared_rows.cu`: a CTA stages each K/V tile once in smem, one warp per 16 queries reads it (m16n8k16). Before, every row walked the K/V itself.
- Window KV (`kv_cache.swa_sizing`) ran the verify eager over a K/V gather; it now takes the paged decode route and is captured.
- `PagedSharedRows.VerifyChunkMicrobench`, 32/2 heads, hd 128, 90000 tokens, K/V copies rotating over 480 MB, us per launch with the reduce:

| Rows | F16 per row | F16 shared | NVFP4 per row | NVFP4 shared |
|---:|---:|---:|---:|---:|
| 2 | 179.3 | 71.9 | 393.2 | 41.7 |
| 9 | 878.3 | 120.1 | 1606.7 | 114.7 |
| 17 | 2165.0 | 202.4 | 4733.6 | 199.9 |
| 33 | 3507.7 | 303.7 | 4818.1 | 306.5 |

- Registers held across the compute cost: block rows as 64-bit registers and the next tile's packed bytes in registers (stack 128-304 B) read 439.7 (F16) / 464.3 us (NVFP4) at 33 rows, both in smem (stack 64-128 B) 303.7 / 306.5.

## 2027-01-01 · Muse-Glimmer-1.5-30B at 76k context: plain 64.6 -> 88.6 tok/s, code rewrite with n-gram drafts 125.5 -> 196.6

RTX 5090, `imp-server` defaults (F16 KV), one greedy stream, 400 tokens per request, v0.85.2 image against this tree, one start each, decode tok/s = 399 / (total - ttft) from the server log. The texts of all 12 request pairs are identical.

| Prompt | v0.85.2 | now |
|---|---:|---:|
| 12.6k, prose | 90.5 | 98.7 |
| 13.7k, rewrite a file, n-gram drafts | 257.7 | 303.4 |
| 75.6k, prose | 64.6 | 88.5 |
| 76.7k, plain | 65.8 | 88.8 |
| 76.7k, rewrite a file, n-gram drafts | 125.5 | 196.7 |

- `attention_paged_f16_multitok.cu` refused GQA ratios above 8; Muse has 32/2 heads, so each Q head read the K/V by itself. Up to 16 now, 4 heads per CTA. Same path: Qwen3.8-Flash-Next (24/2, hd 256) with F16 KV, kernel bench at 2051 tokens 19.4 -> 11.3 us (1 row), 180 -> 76 (16 rows), 373 -> 176 (32 rows); no model run.
- `PagedF16Decode.ServingShapeMicrobench`, 32/2 heads, hd 128, all rows on one K/V (`IMP_F16_BENCH_SHARED=1`), us per launch, `IMP_F16_BENCH_MULTITOK` 1 -> 4:

| Rows | 2048 tokens | 32000 | 90000 |
|---:|---:|---:|---:|
| 1 | 13.8 -> 9.0 | 136.1 -> 40.1 | 371.6 -> 112.1 |
| 9 | 69.6 -> 25.9 | 996.7 -> 349.2 | 2774.6 -> 966.6 |
| 28 | 185.7 -> 89.2 | 2774.8 -> 1267.5 | 7775.6 -> 3511.1 |

- A lone verify whose rows ride paged decode attention is captured up to `max_seq_len` (was 32768). Its share of the gain was not measured apart.
- N-gram drafts stop when 8 (later 32) verifies cost more per token than plain decode within 4096 tokens of this context. Tables with changed numbers at 76.5k (12 of 127 and 9 of 126 drafts accepted): stopped after 8 verifies, 87.9 / 87.5 tok/s against 88.8 without drafts.

## 2026-12-27 · DFlash2 on Qwen4-35B-A3B verifies only likely drafts: 300 -> 345 tok/s over 8 thinking chats

RTX 5090 with foreign CPU builds running (load 10-18; the same chats read 379 tok/s on a quiet host), `imp-server`, `speculative.dspark_model=/models/Qwen4-35B-A3B-Dflash2`, one greedy stream, 400 tokens per chat, decode tok/s, one dev build, `speculative.dspark_min_p` 0 / 0.4 / 0.4 / 0 on alternating server starts.

| Chat | all 7 drafts (0) | cut (0.4) |
|---|---:|---:|
| C++ merge with tests | 326.2 | 350.8 |
| Python LRU cache | 339.6 | 400.4 |
| arithmetic, steps shown | 471.0 | 524.2 |
| table of countries | 327.8 | 369.7 |
| short story | 245.0 | 279.4 |
| German explanation | 230.5 | 274.2 |
| page tables | 305.8 | 355.1 |
| email | 266.1 | 320.7 |
| all, per start | 302.0 / 298.8 | 344.5 / 346.4 |
| 4625-token prompt, 3 requests per start | 278.4 | 326.6 |
| tokens per verify | 3.54 | 3.15 / 3.11 |
| draft + verify | 11.42 / 11.51 ms | 9.00 / 9.00 ms |

- The chain stops before the first draft whose joint selector probability is below the threshold, then fills the verify bucket (2, 3, 4, 5 or 7 drafts). Accepted drafts 36.2 -> 63 %.
- Threshold, arms switched per request inside one server, 8 chats x 2 rounds x 300 tokens, paired against 0. Greedy: 0.15 +10.5 %, 0.25 +10.7 %, 0.35 +15.2 / +15.6 %, 0.45 +14.9 %, 0.50 +14.8 %, 0.55 +13.4 %, 0.70 +11.9 %, 0.85 +12.2 %. Temperature 0.7 (another text per arm): 0.35 +24.9 %, 0.45 +30.3 %, 0.55 +22.7 %, 0.70 +20.2 %, 0.85 +19.9 %.
- A fixed length gains less, one start each at drifting load (7 drafts 307.6 / 277.4): 5 drafts 311.4, 4 drafts 314.5, 3 drafts 298.8.
- Not built: a draft tree on this model. 30 of its 41 layers are recurrent, each branch would need its own state, and an extra verify row is not close to free as on the dense Muse.

## 2026-12-27 · Draft tree for sampled requests: Muse-Glimmer-1.5-30B 188 -> 258 tok/s at temperature 0.7

RTX 5090, `imp-server`, `speculative.dspark_model` = the `-assistant` checkpoint, one stream, 8 thinking chats x 2 seeds x 300 tokens, top_p 0.95, top_k 64, decode tok/s, one dev build, chain (`speculative.dspark_tree=0`) and tree (31) in alternation, 2 starts each.

| Temperature | chain | tree | tokens per verify |
|---|---:|---:|---:|
| 0.7 | 188.1 / 188.5 | 257.5 / 258.8 | 3.50 -> 4.57 |
| 1.0 | 181.6 / 181.6 | 241.2 / 241.1 | 3.31 -> 4.27 |

- Every chunk row draws from its own distribution with the seed of its output index (depth), as in a linear chunk; siblings share it, only one path is kept.
- Plain decode vs tree, temperature 1.0, 120 seeds, one reply each of random digits and coin flips: share of digits >= 5 0.5066 -> 0.5035 (t=-1.75; seeds 5000-5059 -1.84, 6000-6059 -0.61), repeated digits t=-0.50, P(H) 0.4450 -> 0.4456 (t=+0.23), repeated flips t=-0.46.
- Refuted: selector scores divided by the request's temperature, 246.5 vs 258.6 / 258.9 tok/s at 0.7. Paired on 708 recorded greedy steps, tokens per verify against 1.0: 0.7 -0.158 (t=-6.84), 1.25 +0.031 (t=+1.92), 1.5 +0.042 (t=+1.89), 2.0 -0.121 (t=-3.03).

## 2026-12-25 · DFlash2 draft tree: Muse-Glimmer-1.5-30B 211 -> 267 tok/s over 8 thinking chats

RTX 5090, `imp-server`, `speculative.dspark_model` = the `-assistant` checkpoint, one greedy stream, 400 tokens per chat, thinking on, decode tok/s, one dev build, `speculative.dspark_tree` 0 / 15 / 31. Plain decode: 99.4. Base: 43971e283 (without #3753).

| Chat | chain (0) | 15 nodes | 31 nodes |
|---|---:|---:|---:|
| C++ merge with tests | 340.1 | 362.3 | 396.2 |
| Python LRU cache | 240.9 | 286.4 | 306.4 |
| arithmetic, steps shown | 449.3 | 489.6 | 543.0 |
| table of countries | 254.9 | 266.8 | 305.9 |
| short story | 128.4 | 165.1 | 197.0 |
| German explanation | 153.0 | 162.9 | 175.7 |
| page tables | 215.8 | 247.2 | 247.5 |
| email | 176.8 | 239.7 | 237.3 |
| all | 211.5 | 246.6 | 267.4 |
| all, further starts | 211.3 | - | 266.3 / 267.6 / 267.5 |
| tokens per verify | 4.07 | 4.52 | 5.01 |
| draft + verify | 17.56 ms | 16.75 ms | 16.92 ms |

- The tree is best-first by the product of the selector's softmax probabilities; a row attends the context plus its ancestors, RoPE position = depth, KV slot = chunk row. The accepted path's KV rows move to consecutive slots.
- 32 rows is the limit: the same tree padded to 33 rows takes 45.58 ms per cycle (107.4 tok/s).
- Replies scored by plain prefill, 3040 tokens: top-1 share 91.55 % plain, 92.27 % chain, 91.68 % tree; mean logprob -0.3222 / -0.2942 / -0.3072. Texts differ from plain decode with the chain as well as with the tree.
- 8180-token prompt, 600 tokens, end to end: 5.54 s chain, 4.13 s tree; the follow-up turn on the cached reply gives the same answer.
- The chain stays for sampled requests, penalties, constraints, logprobs and MoE targets. Qwen4-35B-A3B: 379.4 tok/s (381.3 / 381.6 on earlier main starts).

## 2026-12-25 · Block drafter give-up without a plain price pauses 32 tokens instead of 128: Muse-Glimmer-1.5-30B + DFlash2 201 -> 213 tok/s over 8 thinking chats

RTX 5090, `imp-server`, one greedy stream, 400 tokens per chat, thinking on, prose chats first after the start, decode tok/s over all chats, dev builds, order main, new, new, main.

| Model + DFlash2 | main (43971e283) | this change |
|---|---:|---:|
| Muse-Glimmer-1.5-30B-NVFP4 | 200.7 / 200.8 | 213.4 / 213.5 |
| Muse, qa chat | 149.9 / 150.0 | 215.7 / 215.8 |
| Qwen4-35B-A3B-NVFP4 | 381.3 / 381.6 | 381.0 / 380.9 |

- Until a give-up burst has priced plain decode, a window stops below 2.7 tokens per verify, the Qwen4 break-even. Muse breaks even near 1.7: one window stopped at 8.0 ms per token (77 tokens in 619 ms) against 10.07 plain.
- That stop only learns the plain speed, so its burst is `kSpecPriceBurst` = 32 tokens; every later window compares measured times.
- Verify cost by rows (Muse, draft + verify, 3 chats, dev build): 16 rows 17.8 ms, 24 18.5, 32 18.8, 48 48.1.

## 2026-12-25 · W4A16 verify LM head in one weight pass: Muse-Glimmer-1.5-30B + DFlash2 196 -> 211 tok/s over 8 thinking chats

RTX 5090, `imp-server`, `speculative.dspark_model` = the `-assistant` checkpoint, one greedy stream, 400 tokens per chat, thinking on, decode tok/s, dev builds, order main, new, new, main.

| Start | main (a9104b532) | this change |
|---|---:|---:|
| 1 | 196.3 | 211.4 |
| 2 | 196.0 | 211.3 |
| draft + verify | 18.81 ms | 17.57 ms |
| tokens per verify | 4.09 | 4.07 |

- nsys on main, 18.7 ms per cycle: 52 layers 13.4 ms, verify LM head 1.86 ms (4 passes of 464 us, 4 rows each), draft 2.96 ms.
- `nvfp4_head_rows_fp32`: up to 4 rows the GEMV, bit-identical to one-row decode as before; 5 to 32 rows the small-M GEMM with one K split into the FP32 logits.

## 2026-12-25 · Block drafter inside a budgeted think block: Muse-Glimmer-1.5-30B 115 -> 190 tok/s over 8 thinking chats

RTX 5090, desktop session running, `imp-server`, `speculative.dspark_model` = the model's DFlash2 checkpoint, one greedy stream, 400 tokens per chat, thinking on, decode tok/s, 1 server start per arm (Muse twice, same order of gain). main = 65576d0c2.

| Chat | Muse main | Muse now | Qwen4-35B-A3B main | Qwen4 now |
|---|---:|---:|---:|---:|
| C++ merge with tests | 137.9 | 308.1 | 389.5 | 465.7 |
| Python LRU cache | 119.8 | 219.4 | 383.2 | 432.8 |
| arithmetic, steps shown | 137.7 | 409.5 | 438.2 | 602.1 |
| table of countries | 124.7 | 231.3 | 360.2 | 410.4 |
| short story | 95.6 | 120.4 | 295.6 | 310.0 |
| German explanation | 95.7 | 139.5 | 294.3 | 284.5 |
| page tables | 118.0 | 195.3 | 349.9 | 377.5 |
| email | 107.3 | 145.0 | 322.1 | 329.8 |

- The gate `think_budget_in_block` refused every verify inside the block, so 208 of 400 tokens per chat ran plain; only an MTP binding was exempt (#1796). The accept loop already ends a chunk at the budget.
- `thinking_token_budget` 17 / 40 / 150: Muse stops at 17 / 40 / 150 reasoning tokens, Qwen4 at 18 / 41 as on main, the answer follows.
- 4 streams unchanged: Muse 320.3 -> 319.5, Qwen4 710.8 -> 708.9 tok/s. Sampled (0.7, top_k 64, 1 run, wall): Muse 140.9 / 150.9 / 96.7 -> 227.3 / 363.7 / 116.2, Qwen4 375.3 / 408.0 / 286.6 -> 319.4 / 615.7 / 309.0.

## 2026-12-22 · Kimi-Linear-48B-A3B: the KV pool keeps MLA latents, 8 streams 565 -> 766 tok/s, context 18716 -> 50646

RTX 5090, desktop idle, `imp-server` on defaults without n-gram drafts, N parallel greedy chats x 384 tokens, aggregate wall time, mean of 3 starts per arm in alternation. main = 9be0cd383 (v0.81.0).

| Streams | main | now | |
|---|---:|---:|---:|
| 1 | 334.0 | 352.4 | +5.5 % |
| 2 | 398.8 | 477.1 | +19.6 % |
| 4 | 482.3 | 605.4 | +25.5 % |
| 8 | 564.5 | 765.9 | +35.7 % |

| `attention.mla_absorb` | false | true |
|---|---:|---:|
| KV per token, Kimi-Linear (7 attention layers) | 168 KiB | 7.9 KiB |
| automatic context (follows free VRAM; main: 18716) | - | 50646 |
| expert slots per layer | 587 | 641 |
| prefill 10621 tokens | 1525 / 1734 ms | 1297 / 1275 ms |
| decode behind 10621 tokens | 219.3 / 264.6 tok/s | 338.7 / 340.3 tok/s |
| decode PPL, 6000 tokens prefilled in chunks of 512, 1966 scored | 24.3137 | 24.2574 |
| Ling-3.0-tiny (bf16) decode behind 16330 tokens | 377.0 / 367.9 tok/s | 433.8 / 423.0 tok/s |
| Ling-3.0-tiny decode PPL, 2821 scored | 24.1118 | 24.1368 |

- A pool row is [latent 512, RoPE key 64] instead of 32 heads x 192 for K and V. Decode folds W_UK into the query and W_UV into the output (`compute/mla_latent.cu`) and skips the kv_b GEMM; a prefill chunk expands one layer's past back to K/V (24 KiB per token on Kimi, in the VRAM plan).
- Ling-3.0-tiny at 1 / 2 / 4 / 8 streams of 384 tokens, median of 7 alternating pairs: 476.4 / 441.0 / 585.4 / 792.9 -> 475.7 / 438.8 / 572.2 / 798.4, no gain without history. A foreign compile job ran on the host; single starts fell by up to 28 % (now) and 13 % (main).
- `attend_split_k` takes 48768 B of shared memory; the first version took 50816 and the sm_120 PTX fallback stops at 49152.
- The chunk-capture scratch (444 MiB on Kimi) is no longer reserved for MLA models, which never capture a chunk.
- Needles at 10 / 40 / 70 / 95 % of 31053 tokens: 4 of 4 on Kimi, 4 of 4 at 35971 on Ling. 3-turn recall over reused prefixes, 7 sessions per model, 6 in parallel: 14 of 14. Checkable questions 7 of 8 on Kimi (the known miss), 8 of 8 on Ling.
- `imp-cli --perplexity` without `--perplexity-decode` runs one forward over the whole text and never reads the pool: it cannot judge this change.

## 2026-12-22 · Screened LM head only up to width 2048: Qwen3-8B-NVFP4 one stream 288 -> 310 tok/s

RTX 5090, `imp-server` without n-gram drafts, greedy chats x 384 tokens one after another. Host shared with other jobs (load 4 to 18), arms alternated.

| Model (head width) | screen on | screen off |
|---|---:|---:|
| Qwen4-35B-A3B (2048) | 301.3-315.7 | 241.6-269.9 (one start, busy host) |
| LFM2.5-24B-A2B (2048) | 551.3-552.7 | 550.3-552.2 |
| Qwen3-30B-A3B (2048) | 384.4 | 385.5 |
| Nemotron-3-Nano-30B-A3B (2688) | 504.3-509.3 | 505.5-508.2 |
| Gemma-4-26B-A4B (2816) | 289.4 | 289.5 |
| Qwen3-8B (4096) | 263.6 | 295.1 |
| Qwen3-14B (5120) | 165.0 | 174.8 |
| Qwen3.8-27B (5120) | 169.9 | 170.0 |
| Muse-Glimmer-1.5-30B (6656) | 93.3 | 93.1 |

- Fix: heads wider than 2048 build no screen (`lm_head_screen_pays`). Qwen3-8B, 2 starts per arm: main 284.2-292.5, now 303.9-312.1.
- `imp-cli --bench` tg128 against the released v0.80.1 image, 5 pairs: 278.7-281.8 -> 265.0-275.3 on main 5802c99cf. The regression came with #3660 and stayed below the 8 % gate.

## 2026-12-22 · Nemotron-3-Nano-30B-A3B-NVFP4 at 2 to 4 streams: 711 -> 752, 890 -> 928, 1026 -> 1078 tok/s

RTX 5090, desktop idle, `imp-server` on defaults without n-gram drafts, N parallel greedy chats x 384 tokens, aggregate wall time, 2 starts per arm in alternation. main = 26d351e69.

| Streams | main | now | |
|---|---:|---:|---:|
| 1 | 515.5 / 506.9 | 509.0 / 515.2 | same bytes |
| 2 | 713.0 / 709.8 | 750.7 / 753.3 | +5.7 % |
| 3 | 888.1 / 892.4 | 924.5 / 930.5 | +4.2 % |
| 4 | 1025.8 / 1026.0 | 1076.4 / 1078.5 | +5.0 % |
| 8 | 1354.3 / 1368.4 | 1375.7 / 1372.5 | inside the spread |

- 2-4 decode rows with a router of K 2048, 2304 or 2688 read the FP32 gate once for all rows and get the one-row step's logits (`gemv_gate_fp32_rows`); the fused router read it per row group.
- The NVFP4 activation quantize runs inside the launch that writes the activations: RMSNorm (K % 64, the K % 256 gate refused d_model 2688), Mamba2 group norm, squared ReLU, the shared expert's SwiGLU.
- Gemma-4 keeps the separate quantize after the first MoE norm: it rewrites that buffer for its second pre-norm (`moe_norm_consumer`).
- One start per arm at 1 / 2 / 4 streams: Kimi-Linear-48B-A3B 331.4 / 384.8 / 471.0 -> 330.8 / 401.0 / 477.9, Qwen4-35B-A3B 311.2 / 508.4 / 739.1 -> 311.8 / 519.1 / 736.8; Gemma-4-26B-A4B and Ling-3.0-tiny unchanged. One stream returns the same bytes on all five.
- Checkable questions right: 8 of 8 on Nemotron, Qwen4, Gemma-4 and Ling, 7 of 8 on Kimi (the same miss as before); no repeated passage in 20 long texts.

## 2026-12-22 · Kimi-Linear-48B-A3B: the automatic plan serves 8 requests with 18748 tokens of context (was 1 and 4096)

RTX 5090, desktop session running, `imp-server` on defaults without n-gram drafts, N parallel greedy chats x 384 tokens, aggregate wall time, one start per arm. main = 7f948ded5.

| Streams | main (batch 1, 4096 tokens) | now (batch 8, 18748 tokens) |
|---|---:|---:|
| 1 | 303.6 | 273.1 |
| 2 | 355.9 | 373.3 |
| 4 | 357.9 | 455.7 |
| 8 | 363.4 | 525.1 |

| Cause | Fix |
|---|---|
| `model_max_length` unread, the context fell back to 4096 | read for `kimi_linear` |
| KV priced on 27 layers, 7 hold KV (KDA layers have none); Ling-3.0 the same, 24 for 6 | `n_kv_heads_per_layer` 0 on KDA layers |
| the resolver expected every expert on the card, the upload left all 26 MoE layers on the host: no host-expert batch | the estimate charges the experts' scales, 10 % overhead and 1.5 GiB of reserve |
| expert cache credited with the KV of a 131072-token default context (19.9 GiB) that never fit: KV pool 256 tokens | no credit when that context exceeds half of the free VRAM |

- KV costs 168 KiB per token here. A 50627-token context left the expert cache 433 of 768 slots per layer and 8 streams at 274.2 tok/s, so the context floor is an eighth of the room from 64 KiB per token on: 580 slots, a KV ceiling of two full contexts.
- `runtime.max_batch_size=8` with the old 4096-token context read 323.1 / 471.9 / 656.1 / 824.0 tok/s: the longer context is paid with cache slots. `--set runtime.max_seq_len=4096` gives them back. Desktop idle (same day, 2 starts per arm): 1 stream 330.8 / 330.7 with the automatic context, 345.2 / 315.8 with 4096 tokens; 8 streams 560.6 / 558.8 against 904.7 / 897.4.
- A 13320-token prompt answers its question, alone and two at once; 7 of 8 checkable questions right (the miss reverses "stop" to "tops").
- Unchanged plans: Qwen4-35B-A3B, Qwen3.8-Flash-Next.

## 2026-12-22 · Muse-Glimmer-1.5-30B-NVFP4 with its DFlash2 drafter: 99.1 -> 125.4 tok/s at 1 stream

RTX 5090, `imp-server`, 12 greedy one-stream chats of up to 400 tokens, decode tok/s over all of them, `speculative.dspark_model` = the `-assistant` checkpoint (block 16, 5 layers, W4A16 NVFP4, 2735 MiB on the card).

| Prompt | plain | DFlash2 |
|---|---:|---:|
| all 12 | 99.1 | 125.4 |
| C++ merge with tests | 99.0 | 160.3 |
| arithmetic, steps shown | 98.9 | 154.3 |
| table of countries | 98.4 | 155.3 |
| Python LRU cache | 99.0 | 147.0 |
| short story | 99.0 | 96.6 |
| German explanation | 99.0 | 98.5 |

- Verify rows above 4 on the small-M block now run q, k, v in one launch and gate, up in one, as batched decode does: verify + propose 22.5 -> 20.4 ms at 15 drafts, 19.2 -> 17.2 ms at 7 (desktop load, plain 90.5).
- Refuted: a shorter chunk. 3 / 5 / 7 / 8 / 15 drafts before that change 104.5 / 110.2 / 112.6 / 112.4 / 109.5 tok/s, after it 7 / 15 drafts 118.2 / 117.4, switching between 7 and 15 by the last acceptance 116.3: inside the spread.
- The drafter against the FP32 reference: 44 of 45 ids over contexts of 24, 57 and 2500 tokens.
- Unchanged: Qwen3.8-27B-NVFP4-QAD (MTP) 551.3 vs 550.3 tok/s at 4 streams, 8 runs per arm.
- The text differs from plain decode (rows in a verify chunk are not bit-equal to one-row steps); 8 of 8 checkable questions right without the drafter; the 12 drafted texts hold no repeated passage (distinct 8-word runs 0.970 to 1.000).
## 2026-12-22 · Qwen4-35B-A3B-NVFP4 at 2 and 3 streams: 409 -> 481 and 558 -> 621 tok/s

RTX 5090, desktop session running (1 stream 292-294 tok/s in both arms, 319 on a quiet host), `imp-server` without n-gram drafts, N parallel greedy chats x 384 tokens `ignore_eos`, aggregate wall time with prefill, 3 server starts per arm. main = 7f948ded5.

| Streams | main | this change |
|---|---:|---:|
| 1 | 293.8 / 294.0 / 292.5 | 293.8 / 292.2 / 292.6, same text |
| 2 | 409.8 / 408.5 / 407.6 | 478.1 / 481.7 / 482.4 |
| 3 | 553.8 / 563.5 / 558.1 | 618.0 / 626.5 / 617.1 |
| 4 | 695.0 / 684.9 / 680.0 | 699.1 / 691.1 / 694.3 |
| 8 | 1075.5 | 1072.5 |
| 1, `mtp_k=2` (6 requests) | 328.5-345.6, mean 339.7 | 342.9-350.2, mean 347.8, same text |

A 2-row step on main spent about 1070 of 4538 us in the hyper-connection reads (norm + inject, cuBLAS down GEMM, split-K reduce, up-mix) and 992 us in five FP8 projections per GDN layer. 2 to 4 decode rows now take the row kernels MTP verify already had (`few_step_rows`, `src/exec/gemm_mode.h`): the hyper-connection reads with one weight pass at 2 and 3 rows, one GEMV over the GDN input pack, the out-projection with the residual in its epilogue, the FP16 pair GEMV. The GDN input prefetch (`gdn.l2_prefetch`) runs at 2 to 4 rows too, which MTP verify also uses.

- Batched vs alone on the same 4 x 95 forced tokens (`Qwen4PipelineParity.FewRowLogprobsMatchTheOneRowStep`), mean difference in nats per row: main 0.0147 / 0.0727 / 0.0420 / 0.1303, now 0.0119 / 0.0676 / 0.0373 / 0.1594. Mean of the four 0.065 -> 0.069, widest single token 3.12 -> 5.81. The attention and expert paths still differ between one row and several.

## 2026-12-22 · MoE and Mamba2 decode at 2 to 32 streams: Nemotron-3-Nano-30B-A3B-NVFP4 2 streams 549.8 -> 710.6 tok/s

RTX 5090, quiet host, `imp-server` without n-gram drafts, N parallel greedy chats x 384 tokens `ignore_eos`, aggregate wall time with prefill. main = e3e2c28b4.

| Streams | Nemotron-3-Nano main | now, two runs | LFM2.5-24B-A2B main | now | Gemma-4-26B-A4B main | now |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 501.2 | 515.7 / 515.2 | 559.2 | 559.2 | 293.4 | 295.0 |
| 2 | 549.8 | 710.6 / 710.7 | 662.2 | 786.7 | 398.9 | 454.9 |
| 4 | 854.7 | 1032.2 / 1032.6 | 1032.9 | 1142.4 | 653.3 | 686.1 |
| 8 | 1243.7 | 1351.2 / 1351.5 | 1537.8 | 1610.4 | 1026.2 | 1032.7 |
| 16 | 1921.5 | 2195.8 / 2033.0 | - | - | - | - |
| 32 | 2840.3 | 3090.2 / 3200.6 | - | - | - | - |

Nemotron step at 2 streams (nsys): 3486 -> 2476 us, idle 235 -> 55 us, launches 748 -> 626.

| Part | Before | After |
|---|---|---|
| Resident NVFP4 experts, 2 rows up to 32 routed slots | permute, 4-bit activations, grouped GEMM, scatter | the one-row GEMVs with one slot per (row, expert), FP16 activations |
| Mamba2 split + conv + SiLU + scan | six 2D copies per layer (160 us idle per step), separate SiLU | `ssm_decode_rows`: two launches read the projection rows in place, bit-equal to the one-row kernels; also serves 1 stream |
| F16 projections with an FP8 row-scale sidecar | cuBLAS on the F16 source | one FP8 weight pass, 2 to 32 rows |
| NVFP4 LM head, 2 to 4 rows, d_model % 256 != 0 | tile GEMM 201.6 us | batched GEMV 122.3 us |

- Slot limit: with every row count on the per-slot path Nemotron lost 1.0 % at 8 rows (48 slots) and 31.5 % at 32; Gemma-4 5.4 % at 8 (64 slots).
- The scan's first form read the state in 32-byte pieces: 7.57 us, 32 streams 2364.9 tok/s. One warp per state chunk, full 128-byte lines: 2.71 us, 3116.5.
- Refuted: FP16 activations on the dense small-M GEMMs of Nemotron (`gemm.nvfp4_smallm_a4=false`): 2 streams 670.3 -> 559.7 tok/s.
- Unchanged: Qwen4-35B-A3B 311.4 / 432.2 / 739.9 / 1134.6 and Muse-Glimmer-1.5-30B 98.2 / 169.7 / 333.3 / 646.6 tok/s at 1 / 2 / 4 / 8 streams.
- 4 parallel requests on each of the three models: 24 of 24 checkable questions right, 12 long texts without a repeated passage.

## 2026-12-22 · Qwen3.8-27B-NVFP4: MTP verify for up to 8 parallel requests (5 streams 404.5 -> 651-677 tok/s)

RTX 5090, quiet host, `imp-server` on defaults, N parallel greedy chats x 384 tokens `ignore_eos`, aggregate wall time with prefill. main = 37c9811f9 (`speculative.mtp_batch_verify` 4: a fifth request turned the whole batch to plain decode).

| Streams | main | this change |
|---|---:|---:|
| 1 | 172.2 | 172.0 / 170.6 |
| 4 | 543.5 / 557.1 | 557.5 / 574.8 |
| 5 | 404.5 | 650.9 / 677.1 |
| 6 | 480.6 | 787.4 / 765.9 |
| 7 | - | 862.3 / 855.8 |
| 8 | 632.3 / 631.8 | 899.2 / 860.7 (earlier pair 900.9 / 835.6) |
| 32 x 256 tokens | 1403.0 / 1307.8 | 1375.1 / 1395.1 |

| Doc prompts from the prefix cache | 4 rows | auto |
|---|---:|---:|
| 5 chats | 373.8 | 538.7 |
| 7 chats | 505.5 | 670.1 |
| 1 chat x 59069 tokens, 6 requests (head window 16384 / 12288) | 155.5-157.8 | 157.3-165.5 |

- Window 16384 at 7 rows, 5 / 7 doc-prompt chats: 569.2 / 735.7 tok/s, one run each.
- Price: one spare recurrent slot and one head KV slot per row. 8 rows at window 16384: KV pool 18090 -> 16166 blocks, one 262144-token sequence needs 16384. Init therefore cuts the head window to 12288 (16539 blocks at 8 rows), then rows. All 29 slots together: 9980 -> about 9100 tokens each.
- 16 rows: 12 streams 909.1 -> 994.1, 16 streams 1162.6 -> 1231.9 tok/s, not taken. 2 drafts instead of 3 from 4 requests up, 5 / 6 / 7 / 8 streams: 630 / 783 / 837 / 928 vs 687 / 746 / 873 / 889.
- Qwen4-35B-A3B has no grouped verify scan (PLE layers): unchanged.

## 2026-12-22 · Dense NVFP4 batch decode: Muse-Glimmer-1.5-30B 4 streams 280.4 -> 333.3 tok/s, Qwen3-8B 1047.8 -> 1125.6 tok/s

RTX 5090, quiet host, `imp-server --set speculative.ngram=false`, N parallel greedy chats x 384 tokens `ignore_eos`, aggregate wall time with prefill, main = 7da55f4bf.

| Muse-Glimmer-1.5-30B-NVFP4, streams | main (2 starts) | this change (2 starts) |
|---|---:|---:|
| 1 | 98.4 / 98.4 | 95.6 (first start after a build) / 98.3 |
| 2 | 142.6 / 142.7 | 168.9 / 169.7 |
| 4 | 280.6 / 280.4 | 331.4 / 333.3 |
| 8 | 545.4 / 545.4 | 641.9 / 645.2 |

| `gemm.dense_l2_prefetch` off / on, streams | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B-NVFP4 | - | 318.8 / 332.7 | - | 1054.5 / 1098.8 | 1962.8 / 2037.0 |
| Qwen3-8B-NVFP4 | 539.1 / 575.7 | 1047.8 / 1125.6 | 2021.9 / 2145.8 | 3878.1 / 3951.7 | 6698.7 / 6708.0 |
| Qwen3-14B-NVFP4 | 335.5 / 347.8 | 659.2 / 687.0 | 1298.4 / 1346.9 | - | - |
| Qwen3.8-27B-NVFP4-QAD | 290.7 / 309.0 | 556.9 / 577.0 | 632.1 / 629.1 | 1165.4 / 1163.1 | - |

- Cause (nsys, 4 streams, 14.08 ms per step): W4A16 q, k, v ran as three split-K launches, 37.5 + 14.2 + 14.4 us per layer (k and v 24 blocks each) for 32.6 MB, 20 us at 1628 GB/s. One launch over all rows (`gemm_nvfp4_smallm_multi`): 278.8 -> 311.9 tok/s with 3 K splits, 318.5 with 6.
- The prefetch ran for one row only; now for 1 to 32 decode rows. Text equal off / on on Qwen3-8B and Qwen3-14B at 2, 4 and 8 streams.
- With the prefetch, K splits 3 / 4 / 6 / 8: 325.5 / 330.0 / 332.7 / 333.7. The output projection on 6 splits instead of 3: 335.1, not taken (other models' bits). Prefetch pace 200 / 300 / 400 / 500 ns: 317.2 / 332.7 / 332.7 / 332.8; 25 / 45 / 60 MiB: 320.1 / 332.7 / 333.7.
- Qwen3.8-27B loses 0.2-1.0 % at 8 and 16 streams (2 starts per arm).

## 2026-12-22 · Qwen4-35B-A3B mtp_k=2 388.7 -> 402-408 tok/s, Muse-Glimmer-1.5-30B 86.9 -> 92.3 tok/s (bit-identical)

RTX 5090 under desktop load (plain Qwen4 299.3-302.1 tok/s, quiet host 317.4), `imp-server`, 1 greedy stream, 3 chats x 512 tokens `ignore_eos`, arms alternated per start, main = 78fa0916d.

| Model, arm | main or off | this change | Text |
|---|---:|---:|---|
| Qwen4-35B-A3B-NVFP4, `mtp_k=2`, `ngram=false`, 2 starts per arm | 388.7 / 388.6 | 407.9 / 402.1 | md5 equal |
| the same, 4 starts, plain beside it 299.3-301.9 | - | 401.7-405.2 | md5 equal to plain |
| Quiet host, `mtp_k=2` on defaults, 4 starts, 2 requests per chat ([GOAL](../GOAL.md) method), plain beside it 319.0-319.1 | - | 426.3-426.7 | md5 equal to plain, 24 of 24 |
| Qwen4-35B-A3B-NVFP4, plain, 2 starts per arm | 301.6 / 302.1 | 301.4 / 301.7 | - |
| Muse-Glimmer-1.5-30B-NVFP4, `gemm.dense_l2_prefetch` off / on, 2 starts per arm | 86.4 / 87.3 | 92.0 / 92.6 | md5 equal per prompt date (below) |
| the same on a quiet host, one start off, two on | 93.4 | 98.6 / 98.6 | md5 equal |
| the same, `imp-cli --bench` pp128 tg256 | 91.40 / 89.93 | 95.25 / 94.91 | - |
| the same, pp8000 tg256 | 81.51 / 81.95 | 88.06 / 87.46 | - |
| Qwen3-14B-NVFP4, pp128 tg256 | 158.29 / 158.99 | 162.92 / 162.64 | md5 equal (server) |
| Qwen3-8B-NVFP4, pp128 tg256, 4 runs per arm | 243.8-262.0 | 264.4-277.6 | - |
| Qwen3-8B-NVFP4, `make verify-ab`, 3 pairs vs main | - | +5.15 % (4.31-6.16) | - |
| Qwen3.8-27B-NVFP4, pp128 tg256 | 87.47 / 88.43 | 87.66 / 88.41 | - |

- Verify rows of the hyper-connections (`src/compute/gated_residual_rows.cu`): one staging of the weights serves 2..3 token rows. hc_read at 3 rows 9.90 -> 1.54 us norm + 5.61 us read, hc_up_mix 4.01 -> 3.63 us, 81 calls each per cycle.
- PDL launch of the read (weights staged while the norm runs): 393.9 / 395.0 -> 398.1 / 397.7 tok/s.
- Dense prefetch (`src/exec/dense_l2_prefetch.h`): 45 MiB per layer paced into L2 while attention leaves DRAM idle (Muse 35 of 205 us per layer).
- Refuted: a second prefetch fork before QKV (Muse QKV 21.8 -> 16.9 us, the norm before it 3.6 -> 9.8 us); prefetch unpaced or at 200 ns: no gain; more than 40 % of the gate / up rows (Qwen3-8B 248.7-263.9 vs 256.2-257.3 off); the norm inside every read block (9.66 us); `mtp_k=3` 364.7 / 363.4 vs `mtp_k=2` 389.4 / 389.9.
- Refuted on the quiet host (`mtp_k=2`, controls 425.4 / 425.7 tok/s, one start per arm): FP8 GEMV with all weight loads issued before the PDL wait on GDN out-projection 427.4, plus attention rows 428.9, plus M = 1 kernels 428.1, plus the shared-expert FP16 pair 426.1; plain decode with it 313.3 / 309.2 vs 318.5 / 318.7 and other text, although the kernels alone were bit-equal. Prefetch of `out_proj` in the scan window 421.6, plus the hc MLP weights 419.6. Expert gather with 16 or 64 flat blocks 426.5. Conv window commit inside the tile kernel 428.5.
- Refuted on the quiet host: Muse QKV (21.6 us for 17 MB, 1088 blocks of 8 rows) on the 4352-block one-row kernel 98.4 / 98.7 vs 98.6 / 98.5 tok/s, other text; Qwen3-8B and Qwen3-14B unchanged.
- Muse decode step, nsys per kernel, 10.24 ms: gate / up 75.7 us and down 46.6 us per layer (down at 1628 GB/s), QKV 21.6, attention 26 with the prefetch beside it, LM head 448 us per step; 0.06 ms without a kernel.
- Muse text hashes hold for one date: its chat template writes `Current date`, a run across midnight UTC changes the prompt (same image, 2026-12-21 vs 2026-12-22: 9f8f061b vs ecc7f70a) and the cached prefix (128 -> 32 tokens).

## 2026-12-21 · Qwen4-35B-A3B: speculative.mtp_k=2 over 24 held-out prompts (greedy 379.4 -> 400.9, sampled 303.0 -> 396.9 tok/s)

RTX 5090, `imp-server --set speculative.mtp_k=2 --set speculative.ngram=false`, 24 chats x 512 tokens `ignore_eos`, thinking off, 1 stream, wall time with prefill, 2 fresh starts per arm in alternating order. main = #3675.

| Arm | Greedy | Temperature 0.7 |
|---|---:|---:|
| plain (no server flags) | 317.7 / 317.4 | 305.4 / 305.5 |
| main, mtp_k=2 | 379.3 / 379.5 | 303.4 / 302.7 |
| this change without the guard margin | 387.4 / 387.3 | 369.7 / 369.4 |
| this change | 400.9 / 400.9 | 396.9 / 396.9 |

- Greedy text: 24 of 24 md5 equal to plain in every arm and round.
- Guard margin: `mtp_econ_min_emit` < 0 stops drafting only past 1.5 x sqrt(verifies) emitted tokens of shortfall. 9 of 24 prompts stayed at plain speed before, 4 of them now run at 364-367 instead of 310-313 tok/s.
- Cached follow-up turns, 3 documents x 3 turns: 6 of 18 replies differed from plain, 0 of 18 now (`GemmDraftPins`: the head's history feed no longer picks the model's cuBLASLt algo for a shared row bucket).
- Not measured on a quiet host: the 3-chat method of [GOAL](../GOAL.md). 4 starts under desktop load: 350.4-384.6 with, 286.7-306.6 without MTP, text equal.

## 2026-12-21 · Qwen4-35B-A3B: MTP with speculative.mtp_k=2 against plain, before #3675 (1 stream 317.0 -> 365.3 tok/s)

RTX 5090, `imp-server` without flags, main 9661f5569 vs `speculative.mtp_k=2` (then the auto value, now opt-in), images alternated per start.

| Load | main | k=2 | Delta |
|---|---:|---:|---:|
| 1 greedy stream, 3 chats x 512, 4 + 4 starts | 316.98 (316.7-317.1) | 365.25 (365.1-365.5) | +15.2 % |
| 2 greedy streams, 5 rounds x 2 | 423.39 | 422.18 | -0.3 % |
| 4 greedy streams, 5 rounds x 2 | 718.83 | 716.12 | -0.4 % |
| 1 sampled stream (t 0.7, top_p 0.8, top_k 20), 5 rounds | 303.18 (303.0-303.4) | 301.08 (301.0-301.2) | -0.7 % |

Sampled requests draft nothing on this MoE (`sampling_verify_numerics`); the head takes 973 MiB, the expert cache starts at 468 instead of 489 slots per layer.

DET gate (`decode_gate.sh` with `GATE_DET`, 20 x 255 forced rows, reference = plain decode in a fresh process per sequence):

| Arm, 20 sequences in one process | Bit-equal rows | Top-1 | KL mean |
|---|---:|---:|---:|
| mtp_k=2 | 5100 | 100.00 % | 0 |
| mtp_k=2 + `gemm.nvfp4_lm_head=on` (known-bad) | 0 | 97.16 % | 0.0070 |
| plain | 255 | 96.16 % | 0.0204 |
| plain, step graph re-planned per request (one-line test build) | 5100 | 100.00 % | 0 |

Plain decode is the arm that moves: its step graph keeps the largest split plan it captured ([LIMITATIONS](../LIMITATIONS.md)).

## 2026-12-21 · Qwen4-35B-A3B MTP verify cycle: 6.25 -> 5.74 ms (20 prompts, mtp_k=2 351.1 -> 374.6 tok/s, bit-equal)

RTX 5090, 768 expert slots, release images, fresh server per arm and round, arms alternated, 20 chat prompts of `tools/analysis/decode_gate_prompts.txt` x 512 greedy tokens, thinking off, `speculative.mtp_k=2 speculative.ngram=false`. One md5 per prompt over all arms, plain included.

| Arm | round 1 | round 2 | ms per verify |
|---|---:|---:|---:|
| main (9661f5569) | 351.1 | 351.0 | 6.25 / 6.25 |
| this change | 374.6 | 366.8 (727 slots, desktop took VRAM) | 5.74 / 5.84 |
| this change, `mtp_econ_min_emit=0` | 375.5 | 373.1 (727 slots) | 5.70 / 5.72 |
| this change, MTP off | 313.0 | 316.4 | - |

| Step (dev builds, 3 chats x 512, control main 6.33-6.43 in the same runs) | ms per verify |
|---|---:|
| shared-expert gate/up FP16 row pair, expert gate/up pair to 2048 blocks | 6.19 |
| GDN verify input written sliced (5 copies per layer gone) | 6.08 |
| draft readback deferred, state copy staged at settle, tables sent on change, no expert walk per step | 5.98 |
| top-k of the verify rows inside `expert_cache_resolve_kernel`, router row loads batched | 5.83 / 5.88 |

2 / 4 streams, 512 tokens, 2 rounds: defaults 412.4-413.0 -> 419.3-422.7 and 699.1-700.7 -> 715.5-720.1 tok/s; mtp_k=2 408.0-414.2 -> 417.9-422.6 and 692.7-696.8 -> 710.6-718.0. Temperature 0.7: 292.5-296.5 -> 293.7-297.6. Qwen3.8-27B-NVFP4-QAD (MTP on by default): 7 chats md5-equal to main, 162.6-322.3 vs 159.3-314.2 tok/s.

Refuted:
- A side stream for the recurrent state copies: 5.98 ms per verify either way.
- Economics guard off: +0.2 % over 20 prompts (prompt 16 308 -> 343, prompt 7 300 -> 270). The best choice per prompt in hindsight simulates to 390.3 vs 387.6 tok/s. Break-even 5.71 ms / 3.16 ms = 1.81 tokens per verify, the guard's 1.80 holds.

## 2026-12-20 · Qwen4-35B-A3B MTP: lone chain depth floor 2 (mtp_k=3 365.9 -> 404.8 tok/s)

RTX 5090, 768 expert slots, `tools/analysis/mtp_k_sweep.sh`, images alternated per start. The lone verify's AIMD shed one draft per rejection down to 1: at mtp_k=3 a verify drafted 2.16 tokens on average, and every 2-row verify paid most of a 4-row verify (6.66 vs 6.81 ms per verify). `mtp_next_chain_k` (spec_gates.h) stops the shed at min(2, mtp_k).

| Arm | k=2 | k=3 | k=4 |
|---|---:|---:|---:|
| main (788263364) | 365.1 / 373.4 / 373.4 | 358.6 / 365.9 / 366.0 / 365.6 | 368.7 |
| floor 2 | 380.6 / 388.6 / 389.0 | 403.2 / 404.8 / 404.8 / 404.9 | 381.2 |
| fixed depth (no shed) | 384.0 / 380.4 | 347.5 / 356.4 | 345.2 / 363.0 |

k=3: 1861 drafted / 1234 accepted / 863 verifies -> 1949 / 1336 / 761. MTP greedy text depends on the verify row count (k=0 md5 equal across arms, MTP md5 differ per depth, as on main between depths); `degen_suite.py` 52 checks 0 FAIL at mtp_k=3, repeated 3-grams 0.01-0.03. Qwen3.8-27B-NVFP4-QAD (batched verify path): identical counts and 171.0 / 179.9 tok/s in both arms.

## 2026-12-20 · Qwen4-35B-A3B MTP verify: host-expert rows route unsorted (mtp_k=2 363.5 -> 373.7 tok/s, bit-equal)

RTX 5090, 768 expert slots, `tools/analysis/mtp_k_sweep.sh`, images alternated per start. Verify rows (2-8) on host-resident NVFP4 experts run `run_moe_decode_rows_host_`, which reads only `expert_indices` / `expert_weights`; the top-k still sorted (`moe_permute_tile_hist`, `moe_permute_scatter`) and recorded `moe_imbalance_kernel`, 3.3 us per MoE layer. nsys k=3: 6.396 -> 6.244 ms per verify cycle.

| Arm | k=2 | k=3 |
|---|---:|---:|
| main (7db1db0d8) | 363.6 / 363.4 | 357.1 / 357.4 |
| unsorted rows | 373.6 / 373.7 | 366.5 / 367.3 |

Same drafted / accepted counts.

## 2026-12-20 · Qwen4-35B-A3B MTP: full expert coverage from the regrow tail (mtp_k=2 346.0 -> 361.9 tok/s, bit-equal)

RTX 5090, desktop 1.9-2.2 GiB VRAM, `tools/analysis/mtp_k_sweep.sh` (now prints the expert slots per start), images alternated per start.

The MTP head (1.60 GiB) leaves the expert-cache regrow 14-16 slots/layer short of the 768 that hold every expert (754/756 at 2.1 GiB desktop, 765 at 1.8 GiB): nsys k=3, `expert_cache_gather_kernel` 0.295 ms per verify cycle (9-15 us per 72-96-row call, PCIe misses) vs 0.04 at 768 slots, cycle 6.741 -> 6.396 ms. `expert_regrow_target` takes a shortfall within the 640 MiB the 1536 MiB tail holds above the 896 MiB library reserve.

| Arm | slots | k=2 | k=3 |
|---|---|---:|---:|
| main | 754 / 756 | 346.0 / 346.4 | 338.9 / 340.1 |
| regrow rule | 768 / 768 | 361.9 / 363.4 | 356.8 / 357.2 |
| + GDN input L2 prefetch on verify rows | 768 / 768 | 362.9 / 362.5 | 355.0 / 355.0 |

Same drafted / accepted counts in every arm. The prefetch arm is not shipped (neutral).

Refuted on the verify step (2-4 rows), nsys k=3 per verify cycle at 768 slots (6.40 ms):
- `gemv_fp16_rows` for F16 `gemm()` at M 2-4 (decode bits per row), replacing cuBLAS + split-K: one warp per weight row 1.86 ms, grid rows 1.30, grid rows + 4-step load batch 1.05 vs cuBLAS 1.11; per verify 6.41 vs 6.40 ms.
- `hc_read_decode` / `hc_up_mix_decode` with one grid row per activation row: 9.3 / 3.9 us at 3 rows (5.3 / 3.4 at 1) beside `hc_write`, 6.48 vs 6.40 ms per verify.
- Idle between kernels 0.40 ms per cycle, of it draft -> verify 89 us and verify -> draft 52 us (host syncs).

## 2026-12-20 · Qwen4-35B-A3B MTP verify: FP8 rows GEMV + multi-block MTP router (mtp_k=2 293.7 -> 344.1 tok/s, bit-equal)

RTX 5090, Qwen4-35B-A3B-NVFP4 (HF b5e5f103, MTP head of 2026-12-07), `tools/analysis/mtp_k_sweep.sh` (3 prompts x 700 greedy tokens, `speculative.ngram=false`, `mtp_econ_min_emit=0`, prefix cache off, fresh server per arm, arms alternated).

nsys node trace, mtp_k=1 vs plain: one verify cycle 6.37 ms (1.83 tokens) vs 3.14 ms per plain token. Excess per cycle: dense FP8 GEMVs +0.92 ms (`gemm_router_released.cpp`: rows <= 4 ran the M=1 GEMV once per row), F16 weights via cuBLAS +0.77, MoE +0.62, MTP router `gemv_gate_topk_fused_kernel` 93 us per draft on one block, host idle +0.26, chunk-shaped GDN/attention +0.21.

| Step | k=1 | k=3 | accepted / drafted |
|---|---:|---:|---|
| base | 284.4 / 284.5 | 281.1 / 280.9 | equal in every arm |
| + `gemv_fp8_rowscale_rows` (2-4 rows, one weight pass, M=1 bits per row) | 305.5 / 305.5 | 325.1 / 325.0 | equal |
| + `gate_logits_warp_kernel` + `topk_gating_launch` (MTP router over 32 blocks) | 314.0 / 313.8 | 338.5 / 336.9 | equal |

Final sweep, 2 rounds: k=0 319.0 / 302.8, k=1 314.2 / 314.0, k=2 346.2 / 342.0, k=3 339.6 / 339.7, k=4 342.5 / 342.5, k=5 342.8 / 342.6. Base sweep the same day: k=0 318.3, k=1 285.0, k=2 293.7, k=3 281.3.

Refuted: `hc_read_rows` / `hc_up_mix_rows` (decode hyper-connection kernels for 2-4 rows): 17.2 + 5.2 us per call vs 8.2 + 5.4 us on the prefill route (norm + cuBLAS), k=3 339.7 -> 307-312 tok/s; 33 blocks of 8 warps stream the 4.2 MiB [down; inject] weight too thinly.

## 2026-12-20 · Qwen4-35B-A3B GDN input L2 prefetch + screened FP8 LM head (1 stream 306.1 -> 317.4 tok/s, bit-equal)

RTX 5090, Qwen4-35B-A3B-NVFP4, `build-dev` imp-server in `imp:toolchain`, same binary per arm, `--set gdn.l2_prefetch=false --set gemm.lm_head_screen=false` for "off"; greedy `ignore_eos`, `enable_thinking=false`, 3 prompts x 2 x 512 tokens per server start, arm order reversed every other round.

| Arm | round 1 | round 2 | round 3 | round 4 | mean tok/s |
|---|---|---|---|---|---|
| off (= the 2026-12-17 resolve) | 306.2 | 306.1 | 306.1 | 305.9 | 306.1 |
| on (defaults) | 317.4 | 317.3 | 317.5 | 317.5 | 317.4 |

Per lever (rounds 1-2 of a 3-arm run, per prompt story / code / explain):

| Arm | story | code | explain | mean |
|---|---|---|---|---|
| off | 306.3 | 306.0 | 306.2 | 306.2 |
| `gemm.lm_head_screen` only | 302.9 | 315.6 | 314.5 | 311.0 |
| both | 308.9 | 322.1 | 321.1 | 317.4 |
| `gdn.l2_prefetch` only (earlier run, 1 round) | 312.2 | 312.2 | 312.2 | 312.2 |

Answer md5 equal per prompt in every arm and to main (54f1c575, afe18174, 421b8e61).

- Screen: the NVFP4 copy (272.8 MiB) scores all 248320 rows, a load-time bound c = ||w8 - w4||_2 per row (Cauchy-Schwarz with ||x||_2) picks the 8-row tiles that can reach max(s - c ||x||); those run fp8_head_mma_kernel's chain. nsys (prototype): screen GEMV 170 us + threshold 5.5 us + exact 43 us vs FP8 head 309 us. Flat distributions (story) leave ~10 % of rows as candidates; a margin of 12 above the bound cost 290.1 tok/s.
- Prefetch: 4 blocks, 400 ns per line round, first 50 % of the next GDN layer's FP8 input weight. Unpaced 310.2, 200 ns 309.5, slower pacing 154-247 (the side stream lags the step), adding out_proj 293.2.
- Refuted the same day (bit-equal, slower): SwiGLU folded into the MoE down GEMV per warp / via smem / smem + weight preload 300.2 / 302.8 / 303.8; MoE `pair_mr` loading all 4 micro-blocks per lane before the dots 304.5; `vram.library_reserve_mb` +273 MiB 306.1 (experts stay at 768/768 slots).

## 2026-12-17 · Qwen4-35B-A3B MoE resolve: rank top-k and table loads beside it (1 stream 299.2 -> 305.9 tok/s, bit-equal)

RTX 5090, Qwen4-35B-A3B-NVFP4, `build-dev` imp-server (main 6f02800f vs this change) in `imp:toolchain`, greedy `ignore_eos`, `enable_thinking=false`, 3 prompts x 2 x 512 tokens per server start, 4 rounds, arm order reversed every other round.

| Arm | round 1 | round 2 | round 3 | round 4 | mean tok/s |
|---|---|---|---|---|---|
| main | 299.1 | 299.5 | 299.3 | 298.9 | 299.2 |
| new | 306.0 | 306.1 | 306.2 | 305.5 | 305.9 |

Answer md5 equal per prompt in both arms (54f1c575, afe18174, 421b8e61).

nsys (2 chats x 300 tokens, step p50 3319.7 us): router GEMV -> `expert_cache_resolve_kernel` (1 block) -> gather -> `pair_mr` is the critical MoE chain; resolve 5.2-7.4 us in situ, while its busy-union share read 3.19 us (the shared expert overlaps it on the other stream).

Phases inside the resolve kernel, `%globaltimer` from thread 0, every 64th call, 600 samples, p50 ns:

| Phase | before | after |
|---|---|---|
| softmax (logits load) | 768 | 768 |
| top-8 of 256 | 2208 | 896 |
| row write (thread 0 serial) | 288 | 32 |
| lookup (`slot_of`, `pf_count` loads) | 992 | 512 |
| commit | 352 | 320 |
| finish | 96 | 96 |
| sum | 4704 | 2624 |

- Top-8: `topk_select_warp` ran 8 serial rounds of a 5-stage butterfly. `topk_select_rank` keeps each warp's top 8 by in-warp rank, then 4 threads per candidate count the 64 candidates that beat it; same total order (score, then the butterfly key), same indices and values (`MoeTopkWarp.PicksWhatTheBlockFormPicks`, a mutant with the key not inverted fails it).
- `__brev` per shuffle step in the in-warp tie test: top-8 2240 ns; the tie decided by `lane & (o & -o)` instead: 896 ns.
- Loading `slot_of` before the routing: softmax 768 -> 1216 ns (a warp's loads return in order and the table is cold after ~3 ms of weight streaming). Final form: `prefetch.global.L2` at kernel start, register loads after the scores, `++clock` split into an early load and a late store.
- Skipping the final barrier when nothing missed: commit 320 ns either way, not kept.

## 2026-12-13 · Qwen4-35B-A3B levers measured after #3643 and not shipped

`tools/analysis/decode_gate.sh` (KL < 0.01 and top-1 >= 99 %), Qwen4-35B-A3B-NVFP4, `build-dev`:

| Arm | KL mean | Top-1 | 1 stream tok/s |
|---|---|---|---|
| hc down/up fake-quant FP8 per row | 0.038 | 95.35 % | - |
| hc FP8 per 32 | 0.041 | 95.08 % | - |
| hc int8 per 32 | 0.036 | 95.00 % | - |
| `gemm.nvfp4_lm_head=on` (head 486 -> 273 MiB) | 0.0067 | 97.86 % | 300.0 -> 313.0 |
| shared expert `gemm.i8_ffn_proj` / `gemm.fp8_ffn_proj=on` | 0.022 / 0.025 | 96.73 / 96.24 % | 276 / 275 |

- All fail the gate; owner decision 2026-12-16: quality over speed, the NVFP4 LM head stays off.
- GDN out_proj L2 prefetch from the conv1d tail: out_proj -37 us, conv1d +42, scan +21, step +24 us per token. Not kept.
- hc_read: prefetch at its input +144 us; own rows under PDL, TMA bulk and rows in registers before the PDL wait (`moe_post_fused` +95 us) all slower; 1 or 2 rows per block 7.05 / 5.21 us vs 4 rows 4.66 us.

---

## 2026-12-16 · DFlash2 on Qwen4-35B-A3B without the batch-1 clamp: drafts while its request decodes alone (1 stream 355.9 -> 373.1 tok/s, c4 unchanged)

RTX 5090, Qwen4-35B-A3B-NVFP4, `build-dev` imp-server in `imp:toolchain`, greedy `ignore_eos`, `enable_thinking=false`, one server start per arm and round, arm order reversed in round 2. Drafter arms `--set speculative.dspark_model=/models/Qwen4-35B-A3B-Dflash2`; "batch 1" adds `runtime.max_batch_size=1` (the old clamp); default batch resolves to auto 32.

| Workload (2 rounds) | plain, auto 32 | drafter, batch 1 | drafter, auto 32 |
|---|---|---|---|
| 1 stream, 3 chats x 512 tokens x 2, mean tok/s | 300.1 | 355.9 | 373.1 |
| 4 requests x 512 at once, aggregate tok/s | 696.1 / 697.3 | - | 695.2 / 696.1 |
| A 1536 tokens, B 384 joins after 2 s: A tok/s | 257.1 / 257.1 | - | 388.8 / 388.7 |
| A 768 tokens, B 2048 joins after 0.5 s: B tok/s | 264.3 / 264.3 | - | 293.1 / 294.2 |

- B joins through the mixed ragged prefill (A rides as one row); that path never fed the drafter, so B stayed unbound and decoded alone at plain speed: 264.5 / 264.6 tok/s before the ragged feed.
- Binding rule in the ragged path: a new member binds unless the bound request rides along with a larger token budget left. Newest-always binding cost the 2-s case A 388.7 -> 379.4 tok/s.
- Deletion mutant of the batched-decode stash (bound row kept only at batch 1): B 292.6 tok/s, md5 differs (the path ran), within the arms' spread: kept for a gap-free drafter context, not for speed.
- Drafter 1143 + 160 MiB at auto 32: planned KV pool 55652 (plain) -> 38869 blocks (drafter); 51709 with drafter at batch 1.

---

## 2026-12-13 · Qwen4-35B-A3B 1-stream decode: hc_read prefetches hc_up_mix's weights into L2 (291.0 -> 300.3 tok/s)

RTX 5090, Qwen4-35B-A3B-NVFP4, imp-server default config, plain decode, 3 chats x 512 tokens greedy `ignore_eos`, 2 requests per chat and start, 4 alternating starts per arm. Step classes: nsys `--cuda-graph-trace=node`, exclusive time over the fastest third of the steady steps (300-token chat).

| Arm | tok/s per start | nsys step p50 | hc_up_mix_decode us/step | hc_read_decode us/step |
|---|---|---|---|---|
| main 3b1f3cf8 | 291.1 / 291.0 / 291.0 / 291.1 | 3411 us | 303.7 | 396.9 |
| prefetch after the block's rows landed | 300.3 / 300.4 / 300.4 / 300.2 | 3303 us | 184.8 | 410.0 |

- Binding (isolated, 400 launches): hc_read hot 4.66 / cold 4.49 us = latency chain (x load, norm, dot), not bytes; hc_up_mix hot 2.27 / cold 4.00 us = memory. Greedy replies md5-equal in both arms.
- Refuted: prefetch at hc_read entry (up_mix 304 -> 186 but hc_read 396 -> 540 us, step +26 us); L2 prefetch of hc_read's own rows under PDL + hc_write trigger (hc_read 400 -> 416 us); TMA bulk staging of hc_read (hot 4.43, cold 5.56 us); weight rows in registers before a PDL wait (hc_read -40 us, moe_post_fused +95 us, step 3407 -> 3445 us).
- Refuted, quality: shared expert as I8B32 / FP8 decode copy (`gemm.i8_ffn_proj` / `gemm.fp8_ffn_proj=on`): +4.2 / +3.6 % tok/s but `decode_gate.sh` KL mean 0.022 / 0.025 nats, top-1 96.73 / 96.24 % (gate: < 0.01, >= 99 %).
- Environment, not imp: under KDE 294 of 294 slow steps (layer-27 q projection or the step boundary +150-400 us) hold a GPU context switch to an untraced context (`--gpuctxsw=true`), fast steps 2 of 324; it moves single-stream tok/s by up to 5 % between runs.

---

## 2026-12-13 · DFlash2 on Qwen4-35B-A3B: plain bursts feed the drafter, wall-time give-up (4602-token prompt 244.4 -> 270.2 tok/s)

RTX 5090, Qwen4-35B-A3B-NVFP4 + `speculative.dspark_model=/models/Qwen4-35B-A3B-Dflash2`, imp-server, 1 slot, `enable_thinking=false`, top_p 0.95, top_k 20, seed 7, request wall including prefill. Arms alternate per server start; the first request of a start is dropped (cold prefill). Before = v0.80.0, plain = `runtime.max_batch_size=1` without drafter.

| Request | v0.80.0 tok/s | this tok/s | plain tok/s |
|---|---|---|---|
| 4602-token prompt, 700 tokens, T 0 / 1.0 | 217.1-252.8, mean 244.4 (5 starts) | 268.1-273.2, mean 270.2 (2 starts) | 285.5-289.1, mean 287.7 (3 starts) |
| prose (600 words), T 0 | 289.8-290.1 (2 starts) | 273.2-288.0 (2 starts) | 289.1-291.5 (2 starts) |
| code (ISO 8601 parser), T 0 | 573.6-579.0 | 573.7 / 578.9 | |
| arithmetic (two trains), T 0 | 621.7-630.9 | 625.8 / 631.0 | |
| code / arithmetic, T 0.7 | 528.0 / 597.9 | 528.4 / 598.2 | |

- Defect: a given-up request decodes a 128-token plain burst whose feature rows never reached the drafter. v0.80.0 re-armed over that context gap: 4 of 6 give-ups per start on the long prompt read `draft-poor: verifies=2 accepted=0/14`. Now every plain step keeps its tap row (one D2D copy) and the next draft appends them: 1 such give-up per start.
- Rule (`spec_time_stop`): a window stops when its ms per emitted token exceed the plain burst measured in the same server (first window at 8 verifies, later ones whole at 32). Plain speed unknown: only a window under 2.7 tokens per verify stops to measure it.
- Two rule variants lost and are not in: judged at every verify, a 4500-token code generation ran 434.1 against 512.2 tok/s; with a 3.5 tokens per verify probe bound the arithmetic answer at T 0.7 ran 433.2 against 597.0.
- Coherence set on this build (4602-token prompt, 4500-token generation, second turn, thinking on): 264.4 / 514.2 / 582.2 / 343.7 tok/s, distinct-4gram 1.00 / 0.87 / 1.00 / 0.98, 0 server errors.
- Still open: the long prompt stays 6 % under plain decode (270.2 vs 287.7).

---

## 2026-12-09 · Sampled requests draft with DFlash2 on Qwen4-35B-A3B (T 0.7 / 1.0: 273 -> 396 tok/s over 6 chats)

RTX 5090, Qwen4-35B-A3B-NVFP4 + `speculative.dspark_model=/models/Qwen4-35B-A3B-Dflash2`, imp-server, 1 slot, `enable_thinking=false`, top_p 0.95, top_k 20, seed 7, request wall including prefill, 1 round. Baseline `runtime.max_batch_size=1`, no drafter.

| Chat | T | nospec tok/s | DFlash2 tok/s |
|---|---|---|---|
| code (ISO 8601 parser) | 0.7 | 277.1 | 481.9 |
| prose (300 words) | 0.7 | 267.8 | 274.3 |
| arithmetic (two trains) | 0.7 | 271.8 | 564.3 |
| code | 1.0 | 268.1 | 446.7 |
| prose | 1.0 | 282.6 | 256.9 |
| arithmetic | 1.0 | 269.6 | 508.3 |
| B-tree tutorial, 4500 tokens | 1.0 | 287.7 | 424.4 |
| 4602-token prompt, 700 tokens | 1.0 | 269.2 | 232.6 |
| second turn, 137 tokens | 1.0 | 275.7 | 530.6 |
| thinking on, 889 / 1204 tokens | 1.0 | 288.2 | 321.7 |

- Sum over the first six: 2678 tokens in 6767 ms = 396 tok/s against 2663 in 9764 ms = 273. All 10 coherent, 0 server errors, distinct-4gram 1.00 / 0.93 / 1.00 / 0.99 on the last four.
- Coin test (150 flips, T 1.0, 80 seeds per arm, plain decode vs drafter): P(H) per seed 0.4297 -> 0.4357 (t=+1.06) on seeds 5000-5079, 0.4693 -> 0.4687 (t=-0.13) on seeds 6000-6079; flips per seed 223.1 -> 212.3 (t=-1.17), 203.6 -> 199.4 (t=-0.59). Two server starts per arm on the first set: identical outputs per arm. 5401 sampled verifies at 3.14 tok/verify on the drafter arm.
- Scope of the release (`sampled_moe_verify_ok`): MoE target, block drafter loaded, experts on the host-row path. The verify then runs the decode's own F16 row GEMV on the experts. Resident experts (A4 grouped GEMM, Qwen3-30B-A3B t=+3.96) and MTP on Qwen4 stay refused, not measured here.

---

## 2026-12-09 · DFlash2 block drafter on Qwen4-35B-A3B (greedy 264 -> 396 tok/s over 3 chats)

RTX 5090 32 GB, imp-server, Qwen4-35B-A3B-NVFP4 (experts host-resident, device expert cache), `speculative.dspark_model=RadixArk/Qwen4-35B-A3B-Dflash2` (790 MB BF16, 5 layers, block 8 = anchor + 7 drafts), 1 slot, greedy, `enable_thinking=false`, up to 500 tokens, 1 round, request wall including prefill. Baseline `runtime.max_batch_size=1`.

| Prompt | nospec tok/s | DFlash2 tok/s | tok/verify |
|---|---|---|---|
| code (ISO 8601 parser) | 263.1 | 473.5 | 4.69 |
| prose (300 words) | 265.3 | 256.7 | 2.44 |
| arithmetic (two trains) | 264.0 | 590.4 | 5.42 |
| B-tree tutorial, 4500 tokens | 268.1 | 474.5 | 4.45 |
| 4602-token prompt, 700 tokens | 246.7 | 242.7 | 2.96 |
| second turn, 119 / 153 tokens | 262.4 | 573.2 | - |
| thinking on, 818 / 1007 tokens | 273.4 | 305.0 | - |

- Sum over the first three: 1392 tokens in 3511 ms = 396 tok/s against 1337 in 5063 ms = 264. All 7 coherent, 0 server errors; tok/verify from a `diagnostics.spec_trace` run of the same chats. Break-even is 2.7 tok/verify (10.3 ms per step, 3.8 ms per plain token). The checkpoint card reports 4.66 tok/verify greedy (SGLang, concurrency 64).
- Sampled requests did not draft in this build (`sampling_verify_numerics`, T 0.7 at 260 tok/s); released in the entry above.
- Step cost, nsys `--cuda-graph-trace=node`: 8-row verify graph 7.7 ms (MoE GEMV 2.8, FP8 projections 1.4), head 0.3, drafter 1.0.
- FP16 residual stream in the drafter went non-finite in layer 1 (absmax 32384 after layer 0): the stream is FP32, o / down stay FP16 through cuBLAS.
- Feature tap: block input of layer id + 1 (after the gated-residual read) 3.78 tok/verify, layer output 2.56.
- Verify rows 5 .. 8 on a released-source FP8 weight take one `gemv_fp8_rowscale_f16` pass instead of one GEMV per row: 1469 -> 190 launches per step, verify 12.9 -> 9.2 ms. Greedy text against plain decode differed before and after (first differing byte 17 / 147 / 75 vs 17 / 181 / 75).
- Top-16 over 64 CTAs per row plus a merge: 820 -> 42 us for 8 x 248320 logits, same drafts.
- Partial acceptance (2 .. 6 of 7, 141 of 350 steps) replayed the 8-row chunk for the GDN state: 7 snapshot slabs (`kSpecBlockSnapSlabs`, 8 x 33.9 MiB) adopt the state of any row, same text, code 359.7 -> 445.2, arithmetic 402.7 -> 523.7 (the build before the last kernel edit).
- FP16 drafter weights instead of FP8: 3.58 vs 3.78 tok/verify, 1766 vs 1143 MiB: FP8 stays.
- Refuted after the merge, 1 round each. Grouped A4 expert GEMM for the 8-row verify (`kHostDecodeRowsMax` 4, captured): verify 10.6 -> 8.9 ms with trace, but 4-bit activations move the target text and the drafter follows it worse: 3.60 vs 3.78 tok/verify, code 343.3 vs 473.5, prose 212.6 vs 256.7, arithmetic 469.4 vs 590.4 tok/s. Drafts cut to 3 (4-row chunk): step 9.4 -> 8.6 ms under nsys (MoE 2.69 -> 1.36 ms, the M <= 4 projections fall back to one GEMV per row), not enough for the lost rows.
- Step floor: the MR expert GEMV reads 34 MiB in 23 us (1.5 TB/s); 8 rows cost the plain step (3.8 ms) plus 2.4 ms of expert reads, measured 7.7 ms.
- MTP head after the 2026-12-07 weight sync (RadixArk b5e5f103), `mtp_k=2`, same chats: acceptance 70.9 -> 78.9 %, 2.15 -> 2.36 tok/verify, code 249.3 -> 278.9, prose 218.9 -> 219.0, arithmetic 253.3 -> 274.1 tok/s.

---

## 2026-12-07 · 1-stream decode launch gaps: Nemotron-3-Nano, LFM2.5, Kimi-Linear, Gemma-4, Qwen4 (all bit-identical)

RTX 5090 32 GB, imp-server, 6 x 1024-token greedy chats, 1 stream, nsys `--cuda-graph-trace=node`, step period = median between `argmax_reduce` kernels, alternating images. Bits: `runtime.deterministic=true` logprob and natural-stop md5 equal to main.

| PR | Path | Before | After |
|---|---|---|---|
| #3592 | post-decode stop scan one thread per id (Nemotron) | 61.8 us per step | 5.0 |
| #3593 | FP16-input router GEMV 8 loads ahead, PDL (Nemotron) | step 2328 us | 2301 |
| #3594 | Mamba2 conv1d + SiLU in one launch, register scan under PDL | step 2327 us | 2270 |
| #3595 | Mamba2 group RMSNorm in registers, 2 barriers instead of 9 | step 2301 us | 2267 |
| #3596 | Mamba2 block adds into h in place, 2 memcpy nodes per layer fewer | step 2192 us | 2111 |
| #3597 | LFM2 short-conv and KDA blocks add into h in place | LFM2.5 step 1934 us | 1844 |
| #3598 | expert cache resolve routes sigmoid + score-bias rows | Kimi step 2711 us | 2635 |
| #3599 | `rmsnorm_quantize_q8_1` x and weights in compile-time-indexed registers | - | - |
| #3600 | MLA decode rows and Gemma-4 K=V layers without memcpy nodes | Kimi step 2615 us, idle 168 | 2596, 149 |
| #3601 | one-row decode pipeline on PLE n-gram models; REVERTED 2026-12-16: replays reused host-staged n-gram rows, greedy output wrong (`pipeline_rows.h`) | Qwen4 step 3438 us | 3421 |
| #3602 | router GEMV weight row in registers before the PDL wait, 2-warp blocks | Nemotron step 2072 us | 2033 |
| #3603 | FP32-input router GEMV on the register kernel | Gemma-4 step 3445 us | 3417 |
| #3604 | NVFP4 KPAR and FP16 GEMVs trigger right after the PDL wait | Kimi 2589 us, LFM2.5 1803, Nemotron 2034 | 2562, 1769, 2022 |
| #3605 | KDA q / k / v GEMMs write the conv input directly at one row | Kimi step 2575 us, 64.1 memcpy per step | 2496, 4.1 |

After #3605 the decode graphs hold 0.5-7.1 memcpy per step (H2D / D2H around the argmax, one 4 KB D2D after Qwen4 `hc_up_mix`).

Refuted:

| Lever | Main | Variant |
|---|---|---|
| Qwen4 `hc_read` split into a norm kernel + dot kernel | step 3414 us | 3456 |
| Qwen4 `hc_up_mix` loads its `up` rows before the PDL wait, `hc_read` triggers after its cp.async loads | step 3413 us | 3812 |
| Qwen4 shared-expert join moved earlier | step 3438 us | 3444 |
| n = 1 decode pipeline on non-PLE models | Gemma-4 step | +5.5 us |
| MoE decode MR GEMVs trigger at entry (no wait) | Qwen4 idle 115.2-117.3 us per step | 115.9-116.4 |

## 2026-12-07 · Qwen4-35B-A3B decode + prefill, Gemma-4-26B-A4B decode router (all bit-identical)

RTX 5090 32 GB, imp-server; decode: `mtp_chat`-style 6 x 1024-token greedy chats (1 stream) and 300-token waves (8 / 32 streams), alternating images; prefill: nsys `--cuda-graph-trace=node` kernel sums of 2 x 56053-token prompts. Bits: memcmp unit test per kernel against the replaced one (each with a mutant that fails it) plus `runtime.deterministic=true` top-5 logprob md5 (Qwen4 `5347ce3ff261`, Gemma-4 `6e4706d8cacf`) equal to main.

| PR | Path | Before | After |
|---|---|---|---|
| #3575 | Qwen4 `hc_read_decode` 4 weight rows per block | 255.4-256.1 tok/s (1 stream) | 266.5-267.2 |
| #3576 | Qwen4 host-expert decode stages inline at >= half a layer cached | 267.1 / 970-976 tok/s (1 / 8 streams) | 277.0 / 1046-1048 |
| #3577 | gate + up in one pair launch below a wave | 277.0-277.3 tok/s | 281.3-281.5 |
| #3578 | MoE top-k in one warp, resolve skips the stamp copy | 1045-1046 / 2998-3057 tok/s (8 / 32) | 1095-1098 / 3107-3151 |
| #3581 | MoE hc_write folded into the next hc_read norm | 60k-token TTFT 2792-2793 ms | 2743-2751 |
| #3582 | `moe_post_fused`: weighted sum, both adds, hc_write in one launch | 283.3 tok/s, 32 streams 3066-3113 | 288.5, 3173-3207 |
| #3584 | prefill conv1d + SiLU, 2 channels x 16 tokens per thread | 394.9 us per call | 270.1 |
| #3585 | GDN RMSNormGated one warp per (token, head) | 241.4 us per call (floor 124) | 122.4 |
| #3589 | Gemma-4 router norm + 1/sqrt(d) register form, gate GEMV 8 loads ahead | step 3668.0 us, 274.1 tok/s (nsys) | 3516.3 us, 285.7 |
| #3590 | top-k gating one warp per row up to 256 experts | 5.02 us per layer (Gemma-4) | 3.78 |

Refuted (`sm120-cuda-expert/references/known-issues.md`, #3583, #3586):

| Lever | Main | Variant |
|---|---|---|
| `hc_read_decode` as a cluster with DSMEM exchange | 5.05 us per call | 10.73 |
| `hc_up_mix` split-K over a 4-CTA cluster, n <= 64 | 1100.0-1104.7 / 3015.7-3078.9 tok/s (8 / 32) | 989.6-993.0 / 2889.6-2906.5 |
| prefill `hc_up_mix` at 128-row CTAs | 230.7 us per 8192 rows | 244.9 |
| warp-shared expert search in the MoE NVFP4 activation quantize | 106.4 us per call | 104.5 |
| embedding lookup with 16 B loads (host-mapped table, Qwen3.8-27B 30k prompt) | 35.28 ms per 2581 ms burst | 33.18 |

At floor (no lever): Gemma-4 LM head 523 us for 738 MB FP8 (87 % of 1628 GB/s), Qwen3.8-27B 30k prefill = NVFP4 GEMM 48 % + FA2 16 % + chunkpar 21 % (closed classes).

---

## 2026-12-02 · I8B32 FFN GEMV default on 16-bit Gemma-4 (B-137)

RTX 5090, main 615278cc + `gemm.i8_ffn_proj`, `tools/analysis/decode_gate.sh`, 5100 forced rows, 3 alternating
trials x 10 x 300 tokens.

- gemma-4-E4B-it (BF16), ref = main default (i8 q/k/v/o), arm `--set gemm.i8_ffn_proj=on`: KL mean 0.000164, p99
  0.002104, max 0.017561 nats, top-1 5081 / 5100 (99.63 %); math 30 / 30, tools 4 / 20 in both. Decode ref
  149.84 / 149.84 / 149.61, arm 211.91 / 212.19 / 212.24 tok/s (149.76 -> 212.11, +41.6 %). VRAM after start
  14526-14528 -> 17862-17872 MiB; sidecar 132 projections 595.0 MiB -> 258 projections 3941.9 MiB.
- Same model, ref `gemm.i8_attn_proj=off` (pure BF16), arm i8 q/k/v/o + FFN: KL mean 0.000301, top-1 5069 / 5100
  (99.39 %); decode 146.24 -> 222.09 tok/s (+51.9 %, third arm trial 226.16); VRAM 14025-14070 -> 17935-18044 MiB.
- Gemma-4-26B-A4B-it-NVFP4, ref = main default (FP8 FFN copy), arm i8 FFN: KL mean 0.003183, p99 0.058074, max
  0.530844 nats, top-1 5045 / 5100 (98.92 %, fails the 99 % gate); decode 255.92 -> 245.04 tok/s (-4.3 %).
- `ModelProfile::i8_ffn_proj_auto` = Gemma-4 without NVFP4 prequant; the NVFP4 26B keeps its FP8 FFN copy.

## 2026-12-02 · I8B32 attention GEMV default on Nemotron-3-Nano-30B NVFP4 (B-137)

Nemotron-3-Nano-30B-A3B-NVFP4 (attention q/k/v/o BF16), RTX 5090, main a1f2b33f, `tools/analysis/decode_gate.sh`,
arms `--set gemm.i8_attn_proj=on` and `--set gemm.fp8_attn_proj=on` vs ref.

- Quality, 5100 forced rows: i8 KL mean 0.000594, p99 0.011037, max 0.156579 nats, top-1 5060 / 5100 (99.22 %);
  fp8 KL mean 0.002920, p99 0.048580, max 1.109655 nats, top-1 5026 / 5100 (98.55 %, fails the 99 % gate).
- Tasks: math 30 / 30, tools 19 / 20 in all three arms.
- Speed, 3 alternating trials x 10 x 300 tokens: ref 408.78 / 391.96 / 397.47, i8 415.81 / 400.41 / 417.06, fp8
  423.17 / 411.69 / 422.48 tok/s (ref -> i8 mean 399.40 -> 411.09, +2.9 %). VRAM after start ref 24777 / 24754 /
  24756, i8 24843 / 24885 / 24897 MiB.
- i8 passes, fp8 does not: `ModelProfile::i8_attn_proj_auto` adds Nemotron-H NVFP4 checkpoints.

## 2026-12-02 · Host expert tier warms its arena after load (Qwen3.8-Flash-Next, B-60)

Qwen3.8-Flash-Next-NVFP4, RTX 5090, 91 GiB host RAM, `--set moe.host_expert_pool_mib=61450` (tier-served: 67159 units x
0.89 MiB = 60.01 GiB pinned of 64.41 GiB host-resident experts, 48 layers). `tools/analysis/flashnext_prefetch_ab.sh`,
fresh server per arm, one warm request, 6 prompts x 400 greedy tokens, 3 alternating pairs; main a1f2b33f vs
`DeviceExpertCache::tier_warm_` (16 units per lock hold, key order, background thread started at load).

- Decode median tok/s: main 55.27 / 55.91 / 57.01, warm 64.53 / 65.19 / 65.00 (mean 56.06 -> 64.91, +15.8 %).
- Tier per run (all 3 pairs equal): hit rate 91.0 -> 99.1 %, checkpoint reads on the decode path 58.23 -> 6.07 GiB
  (13.9-14.6 -> 1.6-2.5 s), tier serving 7297.2 -> 868.0 ms (pair 1).
- Warm-up: 67159 of 67159 units, 57.64 GiB in 10.3 / 11.5 / 11.3 s, beside the first requests.
- Greedy answers of the 6 prompts byte-equal across all 6 runs.
- Not measured: the pinned (no tier) default, which builds no tier and runs no warm-up.

## 2026-12-02 · I8B32 attention GEMV default on the all-BF16 gemma-4-E4B-it (B-137)

gemma-4-E4B-it (BF16), RTX 5090, main a1f2b33f, `tools/analysis/decode_gate.sh` arm `--set gemm.i8_attn_proj=on`
vs ref (`auto` = off for this checkpoint before this change).

- Quality, 20 prompts x 255 forced rows (5100), deterministic, graphs off: KL mean 0.000140, p99 0.001860, max
  0.012802 nats; top-1 5087 / 5100 (99.75 %). Control ref vs ref KL 0, top-1 100 %.
- Tasks: math 30 / 30 both arms, tools 4 / 20 both arms.
- Speed, 3 alternating trials x 10 requests x 300 tokens: ref 137.50 / 136.44 / 136.13 tok/s, on 148.11 / 146.32 /
  146.62 tok/s (mean 136.69 -> 147.02, +7.6 %). VRAM after start 14403 / 14448 / 14628 -> 14965 / 15151 / 15194 MiB.
- Owner gate (KL mean < 0.01, top-1 >= 99 %, tasks within 1) passed: `ModelProfile::i8_attn_proj_auto` = every Gemma-4.

## 2026-12-01 · I8B32 attention GEMV: q, k, v in one PDL launch (Gemma-4-26B-A4B NVFP4, B-137)

Gemma-4-26B-A4B-it-NVFP4, RTX 5090, `gemm.i8_attn_proj` default on, 115 `i8_proj_kernel` calls per decode step.

- Diagnosis, ncu over one eager step (caches flushed): achieved occupancy 8.2 % (1024 x 2816) to 48.3 % (8192 x
  2816), SM active / elapsed cycles 0.53-0.79, long-scoreboard stall 8.7-35.5 warps per issue; the block scales
  were loaded from DRAM one stage ahead of their use, which is why a deeper weight ring alone did nothing.
- Bench `I8b32ProjHotCold.DISABLED_Bench` (graph of 400 launches, cold > 400 MB, every instance memcmp-equal):
  q + k + v of a sliding layer, old kernel in three launches 21.76 us, shipped one launch 17.34 us; 8 / 12 ring
  slots slower (4096 x 2816: 9.55 -> 12.09 / 12.67 us); x staged as a whole row in smem slower (2816 x 8192:
  17.07 -> 22.58 us).
- Shipped: one launch for q, k, v (q, k on K=V layers), PDL consumer (weights and scales before the wait),
  scales in smem, x in the cp.async ring. Launches 115 -> 60 per step; ncu 1169.1 -> 924.4 us (56.4 -> 71.3 %).
- `imp-cli --bench` pp512 tg128, 3 alternating rounds: 256.60 / 256.63 / 256.51 -> 269.25 / 269.16 / 269.17
  tok/s (+4.9 %). Greedy ids, 20 prompts x 256, eager and graphs: 0 of 20 differ. Earlier session (main
  243.44-245.69): no i8 launch at all (deletion mutant) 330.31 / 331.84.
- Trap: x read with `__ldg` after `griddepcontrol.wait` gave 258.99 / 258.30 / 257.28 tok/s (main 243.84-245.22)
  and ids that diverged run to run (stale x); `__ldcg` / `cp.async.cg` give the non-PDL bits
  (rule in `core/pdl_device.cuh`).

## 2026-11-30 · Host-resident experts prefill in 8192-row chunks (Qwen3.8-Flash-Next)

Qwen3.8-Flash-Next-NVFP4, 48 MoE layers host-resident, RTX 5090 32 GB (myOS host), NVFP4 KV.

- nsys pp16384 (chunk 2048): `expert_stage_touched_range_kernel` 73.8 % of GPU kernel time, 952 / 1904 us per
  128-expert block (1 / 2 projections); grouped NVFP4 GEMMs 3.7 %. pp flat over length: 2048 / 8192 / 32768
  tokens 2405.78 / 2570.74 / 2390.54 tok/s.
- PCIe 5.0 x16 H2D, 112.6 MiB from pinned memory: `cudaMemcpyAsync` 54.3 GB/s, zero-copy kernel 51.9 GB/s.
  Copy-engine prefetch of the misses was REFUTED as a bandwidth lever before it was built.
- `imp-cli --bench-pp 32768`, `runtime.prefill_chunk_size` 2048 / 4096 / 8192: 2378.06 / 3447.55 / 4757.25 tok/s;
  workspace 411 / 740 / 1398 MiB; expert cache 456 / 444 / 419 slots/layer.
- Server, same image, chunk 2048 (control) vs 8192 (default with host-resident experts):
  TTFT one 41k prompt 23.2 -> 12.6 s; 4 x 41k concurrent 83.5 -> 46.3 s; decode 1 stream (5 x 700 tokens,
  3 alternating pairs) 146.57 / 146.59 / 146.50 -> 144.12 / 144.10 / 144.05 tok/s (-1.7 %) at 418 -> 395 slots/layer;
  a 987 MiB VRAM hog under chunk 2048 reads 143.88 tok/s at 394 slots: the decode cost is the slots.
  PPL 45k (deterministic) 4.5123 -> 4.4935. KV pool reached 16384 -> 13750 blocks.
- Next: the device-args MoE path leaves `gathered` (expanded x d) and `expert_swiglu` unused and the GDN fused
  M=1 buffer is charged per prefill row; trimming them returns part of the 987 MiB.

## 2026-11-29 · FP4 KV paged decode: fast kernels at head_dim 64 / 512, MXFP4-KV on them

`PagedNvfp4Decode.LongContextMicrobench`, dev build of a9e6d328, RTX 5090 32 GB (myOS host), KV ring >= 400 MB
(L2-defeating), min of 7 rounds, one process per shape; `tools/analysis/paged_fp4_headdim_sweep.sh` (md5
92870ee27702). Heads: hd64 64/8 (gpt-oss), hd128 32/8, hd256 24/4, hd512 16/2 (Gemma-4-26B-A4B global). Arms:
scalar kernels (main's route at these shapes) vs multitok / grouped vs MMA split-K; us per launch, GB/s of KV +
scales vs 1628.

| dtype hd | b x ctx | scalar | multitok | MMA | best GB/s |
|---|---|---|---|---|---|
| NVFP4 64 | 1 x 4k / 32k / 128k | 49.5 / 430.1 / 1678.2 | 16.4 / 89.2 / 363.9 | 6.7 / 18.6 / 59.9 | 352 / 1017 / 1259 |
| NVFP4 64 | 8 x 4k / 32k / 128k | 357.2 / 2725.9 / 11022.6 | 190.9 / 1520.1 / 6121.7 | 19.2 / 136.5 / 567.6 | 981 / 1106 / 1064 |
| NVFP4 512 | 1 x 4k / 32k / 128k | 20.7 / 152.1 / 618.4 | 11.6 / 61.1 / 212.4 | - | 406 / 618 / 711 |
| NVFP4 512 | 8 x 4k / 32k / 128k | 129.0 / 929.8 / 3625.0 | 74.4 / 487.8 / 1897.9 | - | 507 / 619 / 636 |
| MXFP4 64 | 1 x 4k / 32k / 128k | 49.7 / 431.0 / 1708.6 | 16.4 / 88.7 / 350.0 | - | 144 / 213 / 216 |
| MXFP4 64 | 8 x 4k / 32k / 128k | 365.6 / 2711.0 / 11149.2 | 192.6 / 1545.6 / 5995.9 | - | 98 / 98 / 101 |
| MXFP4 128 | 1 x 4k / 32k / 128k | 26.3 / 172.3 / 682.4 | 11.7 / 72.4 / 211.4 | - | 404 / 521 / 714 |
| MXFP4 128 | 8 x 4k / 32k / 128k | 168.0 / 1254.9 / 4896.3 | 80.4 / 586.9 / 2315.6 | - | 470 / 515 / 522 |
| MXFP4 256 | 1 x 4k / 32k / 128k | 30.9 / 169.7 / 643.4 | 10.9 / 57.2 / 201.9 | - | 433 / 660 / 748 |
| MXFP4 256 | 8 x 4k / 32k / 128k | 151.6 / 1158.8 / 4507.0 | 56.1 / 417.7 / 1683.4 | - | 673 / 723 / 718 |
| MXFP4 512 | 1 x 4k / 32k / 128k | 20.6 / 150.8 / 615.0 | 11.5 / 60.3 / 210.8 | - | 409 / 626 / 716 |
| MXFP4 512 | 8 x 4k / 32k / 128k | 130.0 / 917.5 / 3609.9 | 72.4 / 488.2 / 1897.4 | - | 521 / 619 / 637 |

- Multitok / grouped beat the scalar kernels at all 36 shapes (1.73x .. 4.88x): routed everywhere.
- MMA at hd64 beats the grouped kernel 2.45x .. 11.14x (gpt-oss 64/8: the grouped kernel spends 5 warp
  shuffles per head-token dot, 98-101 GB/s at batch 8): routed (split-K route, NVFP4).
- MMA at hd512 refused without building: o[32][4] + qa[32][2] = 192 registers per lane before any K/V word.
- Open: MXFP4-KV has no MMA route (the kernel folds E4M3 scale pairs into fp16 fragments); hd64 MXFP4 stays at
  98-216 GB/s against NVFP4's 352-1259.

## 2026-11-29 · FP8 KV fast paged decode at head_dim 64 / 256 / 512 (grouped + split-K + four-token)

`PagedFp8Decode.HeadDimSweepMicrobench` (`tests/bench/test_attention_paged_oracle_bench.cu`), dev build of
8716b326 + this change, RTX 5090 on the myOS host, clocks during the run 2877 MHz SM / 13803 MHz mem / 345 W
(83 loaded samples). KV copies rotate over >= 400 MB, 1 s warm per shape, arms alternate per round, min of 7
rounds, block size 16, e4m3 KV. `generic` = `process_diag_paged_fp8_multitok` 1 = the route main ran at
head_dim != 128 (pipelined split-K / scalar kernel, SASS byte-identical in both builds); `fast` = the default
route (grouped split-K kernel here). FP16 multitok at the same shape for the byte comparison.

| model | hd | heads | ctx | batch | generic us | fast us | fast GB/s (% of 1628) | speedup | FP16 multitok us | FP8 vs FP16 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 256 | 24/2 | 4096 | 1 | 29.4 | 12.8 | 327 (20 %) | 2.30x | 32.2 | 2.52x |
| Qwen3.8-Flash-Next | 256 | 24/2 | 4096 | 8 | 133.8 | 39.9 | 841 (52 %) | 3.35x | 175.5 | 4.40x |
| Qwen3.8-Flash-Next | 256 | 24/2 | 32768 | 1 | 160.6 | 43.1 | 779 (48 %) | 3.73x | 182.0 | 4.22x |
| Qwen3.8-Flash-Next | 256 | 24/2 | 32768 | 8 | 1066.2 | 277.8 | 966 (59 %) | 3.84x | 1406.8 | 5.06x |
| Qwen3.8-Flash-Next | 256 | 24/2 | 131072 | 1 | 611.9 | 148.6 | 903 (55 %) | 4.12x | 700.9 | 4.72x |
| Qwen3.8-Flash-Next | 256 | 24/2 | 131072 | 8 | 4525.1 | 1074.5 | 999 (61 %) | 4.21x | 6370.4 | 5.93x |
| Qwen3.8-27B | 256 | 24/4 | 4096 | 1 | 31.1 | 11.5 | 730 (45 %) | 2.70x | 17.4 | 1.51x |
| Qwen3.8-27B | 256 | 24/4 | 4096 | 8 | 149.3 | 48.1 | 1397 (86 %) | 3.10x | 85.1 | 1.77x |
| Qwen3.8-27B | 256 | 24/4 | 32768 | 1 | 165.8 | 49.3 | 1360 (84 %) | 3.36x | 89.8 | 1.82x |
| Qwen3.8-27B | 256 | 24/4 | 32768 | 8 | 1128.3 | 337.0 | 1593 (98 %) | 3.35x | 692.5 | 2.05x |
| Qwen3.8-27B | 256 | 24/4 | 131072 | 1 | 628.0 | 172.5 | 1556 (96 %) | 3.64x | 332.9 | 1.93x |
| Qwen3.8-27B | 256 | 24/4 | 131072 | 8 | 4632.6 | 1318.8 | 1628 (100 %) | 3.51x | 3660.1 | 2.78x |
| Gemma-4-26B global | 512 | 16/2 | 4096 | 1 | 23.3 | 14.6 | 574 (35 %) | 1.60x | 17.7 | 1.21x |
| Gemma-4-26B global | 512 | 16/2 | 4096 | 8 | 134.3 | 55.1 | 1219 (75 %) | 2.44x | 117.3 | 2.13x |
| Gemma-4-26B global | 512 | 16/2 | 32768 | 1 | 153.3 | 57.2 | 1174 (72 %) | 2.68x | 94.5 | 1.65x |
| Gemma-4-26B global | 512 | 16/2 | 32768 | 8 | 993.2 | 379.7 | 1414 (87 %) | 2.62x | 887.8 | 2.34x |
| Gemma-4-26B global | 512 | 16/2 | 131072 | 1 | 627.0 | 195.5 | 1373 (84 %) | 3.21x | 347.9 | 1.78x |
| Gemma-4-26B global | 512 | 16/2 | 131072 | 8 | 4165.9 | 1498.5 | 1433 (88 %) | 2.78x | 3743.9 | 2.50x |
| gpt-oss | 64 | 64/8 | 4096 | 1 | 31.1 | 10.8 | 389 (24 %) | 2.88x | 17.4 | 1.61x |
| gpt-oss | 64 | 64/8 | 4096 | 8 | 279.3 | 35.4 | 948 (58 %) | 7.89x | 85.5 | 2.42x |
| gpt-oss | 64 | 64/8 | 32768 | 1 | 234.8 | 29.9 | 1124 (69 %) | 7.85x | 76.3 | 2.55x |
| gpt-oss | 64 | 64/8 | 32768 | 8 | 2295.4 | 261.2 | 1028 (63 %) | 8.79x | 624.1 | 2.39x |
| gpt-oss | 64 | 64/8 | 131072 | 1 | 921.7 | 98.1 | 1368 (84 %) | 9.40x | 266.0 | 2.71x |
| gpt-oss | 64 | 64/8 | 131072 | 8 | 9469.5 | 1024.6 | 1048 (64 %) | 9.24x | 2559.5 | 2.50x |

Unsplit routes (no split-K scratch), same run:

| model | hd | heads | ctx | batch | generic unsplit us | grouped unsplit us | per-head unsplit us |
|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 256 | 24/2 | 4096 | 1 | 462.4 | 141.2 | 237.0 |
| Qwen3.8-Flash-Next | 256 | 24/2 | 4096 | 8 | 444.5 | 138.7 | 223.3 |
| Qwen3.8-Flash-Next | 256 | 24/2 | 32768 | 1 | 3673.4 | 1117.5 | 1883.1 |
| Qwen3.8-Flash-Next | 256 | 24/2 | 32768 | 8 | 3533.4 | 1152.2 | 1864.1 |
| Qwen3.8-Flash-Next | 256 | 24/2 | 131072 | 1 | 14838.0 | 4487.9 | 7598.7 |
| Qwen3.8-Flash-Next | 256 | 24/2 | 131072 | 8 | 14301.7 | 4463.1 | 7415.6 |
| Qwen3.8-27B | 256 | 24/4 | 4096 | 1 | 465.7 | 114.5 | 233.1 |
| Qwen3.8-27B | 256 | 24/4 | 4096 | 8 | 441.4 | 110.6 | 217.3 |
| Qwen3.8-27B | 256 | 24/4 | 32768 | 1 | 3717.5 | 916.3 | 1882.9 |
| Qwen3.8-27B | 256 | 24/4 | 32768 | 8 | 3519.8 | 851.7 | 1708.3 |
| Qwen3.8-27B | 256 | 24/4 | 131072 | 1 | 14588.1 | 3515.8 | 7397.0 |
| Qwen3.8-27B | 256 | 24/4 | 131072 | 8 | 14357.8 | 3460.9 | 7085.8 |
| Gemma-4-26B global | 512 | 16/2 | 4096 | 1 | 484.6 | 137.4 | 186.4 |
| Gemma-4-26B global | 512 | 16/2 | 4096 | 8 | 445.5 | 131.2 | 178.0 |
| Gemma-4-26B global | 512 | 16/2 | 32768 | 1 | 3709.6 | 1053.3 | 1500.3 |
| Gemma-4-26B global | 512 | 16/2 | 32768 | 8 | 3536.6 | 1009.0 | 1394.1 |
| Gemma-4-26B global | 512 | 16/2 | 131072 | 1 | 14813.6 | 4116.6 | 5961.2 |
| Gemma-4-26B global | 512 | 16/2 | 131072 | 8 | 14169.6 | 3983.3 | 5737.1 |
| gpt-oss | 64 | 64/8 | 4096 | 1 | 310.5 | 34.3 | 114.1 |
| gpt-oss | 64 | 64/8 | 4096 | 8 | 279.3 | 35.3 | 107.8 |
| gpt-oss | 64 | 64/8 | 32768 | 1 | 2464.8 | 265.6 | 889.4 |
| gpt-oss | 64 | 64/8 | 32768 | 8 | 2343.0 | 262.8 | 845.8 |
| gpt-oss | 64 | 64/8 | 131072 | 1 | 9910.9 | 1028.1 | 3607.8 |
| gpt-oss | 64 | 64/8 | 131072 | 8 | 9476.5 | 1097.4 | 3583.3 |

- Lane layout: 8 bytes per lane at 64 / 128 / 256 (LPR 8 / 16 / 32), 16 at 512 (LPR 32, HPC <= 2: 108-127
  registers, no spill). hd256 at LPR 16 (16 bytes, two rows per load) spills at HPC >= 3 (STACK 40-328 B); at HPC
  2 it read Flash-Next 128k batch 1 144.2 vs 151.1 us but batch 8 1197.5 vs 1090.8 and 4k batch 1 13.9 vs 12.9:
  not taken. LPR 32 pinned to HPC 2 lost everywhere (Flash-Next 128k batch 8 1496.7 us).
- Flash-Next (GQA ratio 12) stays at 55-61 % of 1628 at 32k-128k against 96-100 % for Qwen3.8-27B (ratio 6) on
  the same kernel: twice the q-head work per KV byte, issue-bound. Next lever there: tensor-core QK / PV (the
  NVFP4 `paged_attention_nvfp4_mma_launch` pattern), not bytes.
- HD=96 keeps the scalar kernels: 3 bytes per lane fit no vector load.
- End to end, Qwen3.8-27B-NVFP4-vllm, `kv_cache.dtype=fp8`, `imp-cli --bench --bench-pp 32768 --max-tokens 256
  --bench-reps 3`, `speculative.ngram=false`, `imp:test` (8716b326) vs this branch, 3 alternating pairs, decode
  tok/s: dense (`attention.sparse_topk_tokens=0`) 72.44 / 72.27 / 72.44 -> 84.15 / 84.23 / 83.85 (+16.2 %);
  default sparse decode (4096-token budget, `sparse decode attention ACTIVE`) 82.71 / 83.02 / 83.44 -> 85.20 /
  85.51 / 85.56 (+3.0 %). Main logs `FP8 KV at head_dim 256: the fast decode kernels cover head_dim 128 only`,
  this branch does not.
- Oracle (`PagedOracle.HD64_Sweep` / `HD512_Sweep`, `PagedFp8Multitok.*`): FP8 max_rel 0.0146 (hd64), 0.0135
  (hd256), 0.0220 (hd512) under the 0.035 envelope; grouped split-K instances 0.0023-0.0034.

---

## 2026-11-29 · Inkling 2-slot batched step: time outside the forward attributed, pinned staging REFUTED (B-146)

Inkling-2-Mini, imp-server dev build of af7247f2, 2 concurrent streams, temp 0, RTX 5090 32 GB on the myOS host
(KDE desktop on the same card). nsys `-t cuda --cuda-graph-trace=node` (+ `--gpuctxsw=true`), one step = one
launch of the 2-row peer graph to the next; `tools/analysis/inkling_step_nsys.py`.

| per step (us) | quiet profile, 667 steps | desktop active, 696 steps |
|---|---|---|
| period | 5606.7 | 6215.6 |
| 2-row graph span (the batched forward) | 5173.8 | 5635.1 |
| FP8 LM head, 2 rows in one launch | 318.5 | 318.5 |
| other GPU work outside the graph (sampler, embedding, copies) | 29.4 | 33.4 |
| GPU idle | 85.1 | 228.6 |
| host window, sampler sync -> graph launch, p50 / p90 / p99 | 43.1 / 108.1 / 510.5 | 192.1 / 331.5 / 946.0 |
| foreign GPU context resident | not traced | 14.60 % of 4954 ms, 3488 intervals; 42.7 % of the idle gaps >= 50 us |

- LM head: 201024 x 2304 FP8 = 463.2 MB in 318.5 us = 1.45 TB/s, 89 % of 1628 GB/s: at the floor.
- Host phases (`diagnostics.step_timing`, now split on the eager branch): build 9-10 us, forward enqueue 133-187 us
  (under the GPU), sample incl. the GPU wait 5673-5951 us, distribute 1-10 us; `worker_timing` admit 0-38 us,
  stage 1 us. The host is not on the critical path beyond the ~43 us window.
- The ~1.2 ms of the brief (6.15 ms step at 162 tok/s vs the 4.95 ms bench call) = LM head 0.32 + in-situ graph
  above the bench (+0.23 quiet, +0.69 with the desktop) + idle 0.09-0.23 + 0.03 small ops. The level moves with
  the desktop: the same build read 182 tok/s per stream (1 stream 272.2) at 16:04 and 164 later with the card at
  29-42 % utilisation before the runs.
- REFUTED: pinned staging of the decode upload (`GPUBatchPool`), the Inkling row readback and the peer-row table
  (the slow call was the 16 B pageable D2H of `run_inkling_`: 190.2 us mean in the 484 of 696 loaded steps whose window exceeded 100 us). 3 alternating
  server starts, 3 pairs x 500 tokens each: per stream 164.0 / 165.2 / 164.7 base vs 164.9 / 165.2 / 162.7;
  inkspeed 2 streams 180.4 / 185.5 / 183.4 vs 184.8 / 183.8 / 181.2; 1 stream 243.4 / 247.6 / 247.6 vs
  248.3 / 246.7 / 245.1 tok/s. The stall is the foreign context's GPU time, not the copy kind (same verdict as
  the 32-stream one-H2D staging, #1834).
- Not built, priced from the profile: dropping the row readback round trip (<= 10 us of the 43 us window, 0.2 %);
  the LM head is already one 2-row launch; the post-graph kernels are 10 us. Open lever of a different class:
  a batched step runs no drafts (2 x 182 = 364 tok/s aggregate vs 272 for 1 stream with lookahead).

---

## 2026-11-23 · M=1 FP16 GEMV: load order and PDL prefetch REFUTED, hot/cold bench in the tree (B-87)

`GemvFp16HotCold.DISABLED_Bench` (`tests/test_gemv_hot_cold_bench.cu`, test-compute): 400 back-to-back launches per
arm on one stream, hot = the same weight copy, cold = a ring of copies above 400 MB, 7 rounds, min / median / max.
RTX 5090 32 GB, dev build in `imp:toolchain`, card free (1296 MiB, 2 % before the run). Every variant is bit-equal
to the shipped kernel on all four shapes (memcmp of y).

| shape (bytes) | shipped hot min / med | shipped cold min / med | variants cold min |
|---|---|---|---|
| 4096 x 2304 (18.9 MB) | 8.37 / 9.18 us | 15.08 / 15.87 us | 14.86-15.34 us |
| 2304 x 3072 (14.2 MB) | 8.41 / 10.02 us | 12.78 / 14.07 us | 12.52-13.09 us |
| 5120 x 5120 (52.4 MB) | 13.12 / 20.98 us | 35.39 / 35.72 us | 35.20-36.16 us |
| 96 x 2312 (0.44 MB) | 6.63 / 7.40 us | 6.89 / 9.46 us | 6.55-6.97 us |

- Variants: shipped loop as a plain launch (U1), 8 lane iterations of weight loads before the first use (U8), 4
  with the x loads (U4+x), PDL wait first, PDL trigger + wait first, PDL trigger with 2 / 4 / 8 iterations of weight
  loads before the wait. An earlier run also had 128 / 512 / 1024 threads per block: cold minimum 14.76-14.94 us.
- Reading: memory-bound (hot 8.37 vs cold 15.08 us). The 0.44 MB shape puts the back-to-back launch floor of this
  harness at 6.4-6.9 us, so hot readings near 8 us are the floor, not the kernel.
- The hot side is bistable (4096 x 2304 shipped: 8.37 to 22.36 us across rounds); the 2026-11-22 reading
  "hot = cold 15.4 us" that classed this kernel as compute-bound was that spread.

---

## 2026-11-20 · Hybrid verify: second state snapshot, one of two MTP drafts accepted no longer re-forwards

nsys exclusive time on the 3-row MTP verify (Qwen3.8-27B-NVFP4-vllm, 175 steps): 145.6 gate/up GEMV launches per
step against 128 per forward = 1.14 forwards per verify; the surplus is the replay after a partial accept (26 of
190 verifies), a full forward each. The GDN conv and the fused scan now write a second snapshot (state after the
chunk's second row) beside the first; `matched == 1` of 2 drafts adopts it with one device copy. Cost: one more
recurrent slot of VRAM (79.5 MiB on this model, staging 159.0 -> 238.5 MiB; KV pool on the RTX 5090 32 GB unchanged
at 2025 blocks). GDN models only (not Mamba2, KDA, the PLE conv); multi-candidate chunks keep one snapshot.
`imp-cli --prompt`, 400 tokens, temperature 0, `--mtp-spec-decode 2`, `speculative.ngram=false`.

| prompt | main tok/s (2 runs) | this tok/s (2 runs) | main ms/verify | this ms/verify | drafted / accepted |
|---|---|---|---|---|---|
| TCP congestion control prose | 111.17 / 113.38 | 123.78 / 124.91 | 18.75 / 18.42 | 16.86 / 16.71 | 308 / 207 both |
| JSON array of 25 cities | 112.52 / 115.15 | 126.58 / 125.81 | 19.26 / 18.83 | 17.12 / 17.22 | 300 / 213 both |

- `MtpGreedyIdentityTest` 6 of 6, per-token regret unchanged (mtp max 0.096 nats); mutant (adopt the first slab
  at `matched == 1`): 4 / 2 / 3 tokens above 3.272 nats, max 17.128, both MTP tests FAILED.
- Kernel tests: second slab equals a 2-row scan (max abs diff 0, f32 / bf16 / chunkwise) and a 2-row conv window.
- Final tree (scan change without a kernel signature change): 124.55 / 128.14 tok/s, 16.76 / 16.91 ms/verify.
- `make verify-fast` OK: tg128 286.76 tok/s (baseline 283.59, dense model, path untouched), PPL 11.2352.

---

## 2026-11-20 · Spec verify: captured chunks <= 4 rows read FP16 activations, MTP greedy matches plain decode (narrows #2802)

Graph-captured verify chunks up to `kSpecVerifyA16MaxRows` (4) rows moved from the small-M block (4-bit
activations, every captured verify chunk since #2802, key `speculative.verify_smallm_captured` hardcoded since
#3109) to the batched GEMV (FP16 activations), as on eager verify steps. #2802 now covers chunks above 4 rows only
(n-gram, DSpark 8 rows, DFlash 16 rows). Qwen3.8-27B-NVFP4-vllm, RTX 5090, `imp-cli --prompt`, 400 tokens,
temperature 0, `--mtp-spec-decode 2`, `speculative.ngram=false`.

| prompt | main tok/s (2 runs) | fix tok/s (2 runs) | main ms/verify | fix ms/verify | plain decode (mtp_k=0) |
|---|---|---|---|---|---|
| TCP congestion control prose | 128.38 / 132.56 | 114.93 / 114.95 | 16.70 | 18.17 | 97.17 |
| JSON array of 25 cities | 122.52 / 123.39 | 116.92 / 116.53 | 16.36 | 18.55 / 18.61 | 97.16 |

- Cost accepted: the 4-bit rows parted from the M=1 decode, `MtpGreedyIdentityTest` JSON arm gap at the first
  differing token 3.870 / 12.180 nats (main) -> 0.002 nats, 2 of 3 JSON prompts identical (44 / 127 tokens).
- DSpark / DFlash: tokens unchanged, 4.83 / 5.36 ms per verify (main 4.80 / 5.46).
- `make verify-fast`: tg128 290.99 tok/s (baseline 283.59), pp512 48001.07 (baseline 48138.68), PPL 11.2352.

---

## 2026-11-18 · Flash-Next: host experts pin with 6 GiB RAM headroom, 63.6 -> 102.6 tok/s at 69.7 GiB available (B-60)

`host_ram_holds` (pin decision, also asked by the auto max_batch_size resolver) keeps a flat 6 GiB instead of
max(6 GiB, 10 % RAM); the host expert tier budget and the weight snapshot keep 10 %. Qwen3.8-Flash-Next-NVFP4,
`flashnext_prefetch_ab.sh` 6 x 400 tokens, container `--memory=71.5g --memory-swap=71.5g` (69.71-69.80 GiB
available inside: between the new need 63.28 + 6 = 69.28 and the old 63.28 + 7.15 = 70.43), A/B/A/B.

| image | host experts | median decode tok/s | hit rate | prefetched |
|---|---|---|---|---|
| `ghcr.io/kekzl/imp:0.69.0` (2 runs) | not pinned, 7.15 GiB headroom | 63.84 / 63.55 | 87.1 % | 0 |
| this change (2 runs) | pinned | 102.10 / 102.62 | 92.5 % | 350620 |

- No OOM kill, every run complete inside the 71.5 GiB limit. At a 70 GiB limit (68.15-68.24 GiB available) both
  stay unpinned (63.07 / 64.07 tok/s).

---

## 2026-11-18 · Flash-Next decode: unpinned host experts cost 38 %, tier layers get no prefetch (B-60)

`ghcr.io/kekzl/imp:0.69.0`, Qwen3.8-Flash-Next-NVFP4, `tools/analysis/flashnext_prefetch_ab.sh` (6 real prompts x 400
greedy tokens, decode tok/s median), 2 rounds of 3 arms; RTX 5090 32 GB, host 78 GiB. Raw logs
`/mnt/data/scratch/fn_vram_ab/` (not in the repo).

| run | host experts | expert cache slots | median tok/s | hit rate | prefetched |
|---|---|---|---|---|---|
| base, round 1 / 2 | not pinned (68.00 / 70.59 GiB available) | 10704 | 63.62 / 63.70 | 87.1 % | 0 |
| `runtime.no_vision=true`, round 1 | not pinned (70.43 GiB) | 11472 | 65.19 | 87.7 % | 0 |
| `runtime.no_vision=true`, round 2 | pinned | 11472 | 102.90 | 92.9 % | 338094 |
| `kv_cache.dtype=fp8`, round 1 | not pinned (70.69 GiB) | 10704 | 66.29 | 88.0 % | 0 |
| `kv_cache.dtype=fp8`, round 2 | pinned | 10704 | 103.94 | 92.7 % | 335997 |

- Pinning needs experts + max(6 GiB, 10 % of RAM): 63.28 + 7.85 = 71.13 GiB; this host sat 0.4-3.1 GiB below and
  flipped between runs. Unpinned, the host expert tier serves the experts, max_batch_size drops 8 -> 1 and
  `predict_next_experts_` skips tiered layers (`src/exec/executor_moe_decode_overlap.cpp`, `layer_tiered`): no
  prefetch, 63.6 tok/s against 102.9-103.9 pinned. October's tier gap was ~10 % (78-83 vs 87-98 tok/s), before
  the N=6 prefetch (#3085) that only pinned layers take.
- `runtime.no_vision=true` frees 768 slots (+7 %) for +2.5 % decode unpinned; `kv_cache.dtype=fp8` leaves the
  cache size unchanged (10704 slots). Neither is near the pinned/unpinned step.

---

## 2026-11-18 · Flint W4A4 (B-85): only prefill quantizes activations; routed experts and attention carry the loss

Text: the first 4096 tokens of `tools/analysis/ppl_corpus_45k.txt` (no BOS, `flint_tokenize.py`), 4095 rows,
the same ids in the CPU reference and in imp. Weights: the NVFP4 repack (`flint-nvfp4-official`) throughout.

CPU reference (`tools/analysis/flint_a4_sites.sh`: `flint_quant_eval.py --ckpt NAME:DIR:A4REGEX`), NVFP4
activations only at the named sites, against the BF16 forward (PPL 12.7174):

| A4 at | KL to BF16 (se) | KL - W4A16 | PPL | argmax agrees |
|---|---|---|---|---|
| none (W4A16) | 0.22143 (0.01350) | | 12.8613 | 82.15 % |
| every Linear input | 0.34740 (0.01555) | +0.12597 | 13.8320 | 77.70 % |
| routed experts (gate/up + down) | 0.28616 (0.01457) | +0.06473 | 14.0715 | 80.44 % |
| routed down_proj only | 0.25265 (0.01319) | +0.03122 | 13.6527 | 80.98 % |
| attention (qkv + o) | 0.27442 (0.01599) | +0.05299 | 13.2682 | 80.22 % |
| shared expert | 0.24512 (0.01331) | +0.02369 | 12.5249 | 80.61 % |
| dense layers 0-1 | 0.23268 (0.01403) | +0.01125 | 13.1873 | 82.12 % |
| attention + dense + shared | 0.30660 (0.01506) | +0.08517 | 13.1499 | 78.71 % |

imp (`imp:rtx` = 990d5301, `tools/analysis/flint_ppl_arms.sh`, `runtime.deterministic`), per-token NLL paired:

| `imp-cli --perplexity` | PPL | NLL vs decode path (se) |
|---|---|---|
| `--prefill-chunk-size 1` (every row through decode: `gemv_nvfp4_moe`, FP16 activations) | 12.9108 | |
| `--prefill-chunk-size 2048` (prefill) | 13.8409 | +0.06956 (0.01452) |
| chunk 16 | 13.7792 | |
| chunk 16, `gemm.nvfp4_smallm_a4=false` | 13.7775 | +0.06497 (0.01179) |

- Decode is W4A16 already (12.9108 vs the reference's 12.8613); prefill matches the reference's all-A4 arm
  (13.8409 vs 13.8320). B-85 is a prompt-processing loss: prompt K/V and the first token come from A4.
- The groups add up (0.065 + 0.085 = 0.150 vs 0.126 together). A16 attention alone takes back ~42 %,
  A16 routed experts ~51 %. PPL on 4095 rows does not rank the groups (shared: 12.52, below W4A16); KL does.
- `nvfp4_smallm_a4=false` leaves chunk-16 prefill at A4: the MoE small-M path quantizes regardless.

Attention route, `gemm.nvfp4_prompt_a16_attn=true` (`gemm_nvfp4_f16_tile`: the W4A16 decode tile reading the
plain NVFP4 bytes, bit-equal to `gemm_f16_tile` on the exact fp16 weight; route log `W4A16 prompt GEMM ACTIVE`),
same image both arms, default arm's NLL dump byte-identical to 990d5301:

| arm | PPL | NLL vs decode path (se) | pp512 tok/s | pp4096 tok/s |
|---|---|---|---|---|
| default | 13.8409 | +0.06956 (0.01452) | 24904.24 / 25323.01 | 49188.32 / 49454.72 |
| attention W4A16 | 13.3597 | +0.03418 (0.01317) | 16382.92 / 16564.66 | 33189.48 / 33255.73 |

- Half the prefill gap for -33 % prefill (2 process starts each, ABAB, `--bench-reps 3`); decode is untouched.
  Opt-in. The tile runs fp32 accumulate at FP16 MMA rate (2048x4096x2048: 202.9 us vs 207.0 for
  `gemm_f16_tile` on an FP16 W); the cost is FP16 MMA against FP4 MMA.
- fp16 accumulate (the tile's 256x128 / 128x128 acc16 configs) REFUTED: PPL 13.9146, NLL vs decode path
  +0.07488 (0.01332), worse than the W4A4 default, for pp512 19897.37 / pp4096 38950.66 tok/s (1 run).

Routed experts, `gemm.nvfp4_prompt_a16_moe=true` (`gemm_grouped_nvfp4_f16_tile`: 64-row tiles of one expert per
CTA over the gathered FP16 rows, per expert bit-equal to `gemm_nvfp4_f16_tile`; gate, up, SwiGLU in FP16, down;
the NVFP4 gather-quantize is skipped; route log `W4A16 grouped expert GEMMs ACTIVE`; prompt chunks past the
64 decode rows only):

| arm | PPL | NLL vs decode path (se) | pp512 tok/s | pp4096 tok/s |
|---|---|---|---|---|
| default | 13.8409 | +0.06956 (0.01452) | 25413.72 / 25295.83 | 49959.77 / 49759.61 |
| routed experts W4A16 | 13.4125 | +0.03813 (0.01195) | 14155.12 / 14196.43 | 30556.18 / 30387.51 |
| routed + attention W4A16 | 12.8211 | -0.00697 (0.00991) | 10963.24 / 11079.52 | 23667.12 / 23637.85 |

- Both routes put prefill at the decode path (12.9108) and the reference W4A16 (12.8613): the W4A4 loss is gone
  for -56 % pp512 / -53 % pp4096. 128-row tiles first: pp512 9592.28 / 9596.27, pp4096 24190.60 / 24323.08
  (Flint pp512 averages 12 rows per expert); 64-row tiles produce the same NLL bytes.

Cheaper activation formats, CPU reference, every Linear input (`flint_quant_eval.py --ckpt NAME:DIR:.:FMT`):

| activations | KL to BF16 (se) | share of the W4A4 loss recovered | PPL |
|---|---|---|---|
| FP16 (W4A16) | 0.22143 (0.01350) | 100 % | 12.8613 |
| per-token FP8 E4M3 (`fp8`) | 0.22624 (0.01342) | 96 % | 13.0847 |
| two-term NVFP4, q(x) + q(x - q(x)) (`nvfp4x2`) | 0.23612 (0.01477) | 88 % | 13.0523 |
| NVFP4 (W4A4, shipped default) | 0.34740 (0.01555) | 0 % | 13.8320 |

- FP8 has no exact sm_120 MMA with NVFP4 weights: f8f6f4 takes k = 32 per MMA, the weight's E4M3 scale changes
  every 16. Two-term NVFP4 keeps the block-scaled FP4 MMA (2 per product, weights read once): the candidate
  for a default-on route.

Two-term NVFP4 in imp, REFUTED as a cheaper route (unfused: q1 into the shared activation staging, q2 into its
own, every NVFP4 prompt GEMM run twice and the second output added; dense and grouped-expert halves; local
commits 8c18c0a0 + 7e5835e0, not merged). Quantizer test: q1 bytes equal the one-term quantizer, q1 + q2 cuts
the reconstruction error 10.3x. Flint, 4096 tokens, same image both arms, default NLL byte-identical to main:

| arm | PPL | NLL vs decode path (se) | pp512 tok/s | pp4096 tok/s |
|---|---|---|---|---|
| default (W4A4) | 13.8409 | +0.06956 (0.01452) | 25366.60-25566.84 | 50383.00-50503.25 |
| two-term dense, experts on W4A16 | 12.9125 | +0.00013 (0.00713) | | |
| two-term dense and experts | 13.1835 | +0.02090 (0.00820) | 11367.96-11387.77 | 20507.85-20536.09 |
| W4A16 routes (#3162 + #3163) | 12.8211 | -0.00697 (0.00991) | 10963.24-11079.52 | 23637.85-23667.12 |

- Two-term recovers 70 % of the prefill gap at the same pp512 and -13 % pp4096 against the W4A16 routes, which
  recover all of it: worse on both axes. The cost is not the second MMA but the extra passes (second GEMM, add,
  unfused SwiGLU) and the fusions it loses (SwiGLU + down-quantize epilogue).
- First attempt with q1 in its own buffer gave NaN: the dense up GEMM's SwiGLU epilogue reads the gate's quantized
  input from the shared staging under the act-quant hint.

---

## 2026-11-18 · Flint at 74k tokens: FP8 KV costs 2.2 % PPL, the server caches cost no decode

Build 990d5301 (`imp:rtx`), Flint NVFP4 (`flint-nvfp4-official`), RTX 5090 32 GB. Text: the first 245000
bytes of `docs/*.md` + `docs/internals/*.md` (74079 tokens). Raw logs `/mnt/data/scratch/flint_kv/`,
`/mnt/data/scratch/flint_cache/` (not in the repo).

FP8 KV quality, `tools/analysis/flint_kv_dtype_ppl.sh` + `flint_kv_dtype_cmp.sh`: one `--perplexity` pass,
prefill chunk 2048 (every chunk after the first reads cached K/V in the arm's dtype), `kv_cache.swa_sizing=on`,
`speculative.mtp_k=0`, per-token NLL dumped. Not `runtime.deterministic` (it ignores SWA sizing, the FP16 pool
then holds 43376 tokens); the repeated FP16 run is byte-identical (all 74078 rows, delta 0).

| positions | tokens | NLL FP16 | NLL FP8 | FP8 - FP16 | se |
|---|---|---|---|---|---|
| 0-4096 | 4096 | 3.07774 | 3.10413 | +0.02640 | 0.01899 |
| 4096-16384 | 12288 | 3.18107 | 3.19282 | +0.01175 | 0.01492 |
| 16384-32768 | 16384 | 3.54259 | 3.54253 | -0.00006 | 0.01784 |
| 32768-49152 | 16384 | 3.18946 | 3.21723 | +0.02777 | 0.01349 |
| 49152-65536 | 16384 | 3.18758 | 3.23451 | +0.04693 | 0.01434 |
| 65536-74078 | 8542 | 3.06263 | 3.08262 | +0.01999 | 0.01621 |
| all | 74078 | 3.24496 | 3.26718 | +0.02222 | 0.00673 |

- PPL 25.6606 -> 26.2372 (+2.25 %), against +4.1 % decode at 64k (264.68 -> 275.47 tok/s, entry below): FP8 KV
  stays opt-in on Flint. No growth with position beyond the standard errors.

Server caches vs decode, `tools/analysis/flint_cache_decode_ab.sh`: imp-server per arm, the 74078-token prompt 3x
(cold, then cached), streamed, `ignore_eos`, 512 tokens, speculation off; tok/s from client-side SSE delta
timestamps; arms ABAB, 2 server starts each.

| arm | decode tok/s (6 requests) | ttft cold | ttft resend |
|---|---|---|---|
| default (prefix cache, SWA snapshots 256 MiB) | 252.45-254.36 | 4258-4272 ms | 135-137 ms (74032 cached) |
| `server.prefix_cache=false` | 251.70-252.54 | 4155-4227 ms | 4169-4190 ms |

- Decode with the caches is not slower (+0.5 %, inside the spread); hashes and snapshots cost 31-117 ms of cold
  prefill (0.7-2.8 %); a resend is 30x faster to first token.
- `kv_cache.swa_snapshot_mb=0` is no arm at this length: prefix caching then turns SWA sizing off, context 47216
  tokens, HTTP 400.
- These runs found #3160: streamed `ignore_eos` logged `ttft=0.0` and sent Flint's reasoning as content.

---

## 2026-11-16 · Flint decode: shared expert on the side stream, one-launch sigmoid router (#3135)

Protocol: `tools/analysis/flint_ctx_decode.sh` (`imp-cli --bench`, tg128, `--bench-reps 5`,
`speculative.ngram=false`, one process per point), 3 alternating pairs v0.68.0 vs the PR image; 64k arm with
`kv_cache.swa_sizing=on kv_cache.max_blocks=8192`; RTX 5090 32 GB.

| tg128 tok/s | v0.68.0 | #3135 |
|---|---|---|
| Flint NVFP4, context 512 | 372.58 / 371.97 / 372.42 | 417.77 / 417.17 / 417.06 |
| Flint NVFP4, context 65536 | 245.54 / 245.54 / 245.56 | 264.68 / 264.92 / 264.71 |
| Nemotron-3-Nano-30B-A3B NVFP4, context 512 | 414.47 / 413.73 / 413.89 | 435.69 / 435.62 / 437.98 |

Greedy output byte-identical to v0.68.0 (`tools/analysis/flint_greedy_parity.sh`, 3 x 399 tokens Flint, 3 x 400
Nemotron). Flint at 64k: global attention ~90 us per layer against an 82 us floor for 134 MB FP16 KV (nsys
exclusive time), bandwidth-bound; `--kv-fp8` reads 275.47 tok/s there, quality unmeasured: a needle test on real agent text (`tools/analysis/kv_dtype_longctx_ab.py`, `runtime.deterministic`) cannot judge it, Flint copies the 6-digit code wrong at FP16 too (16k 0/3, 32k 1/3; FP8 0/3, 2/3, 64k 1/3), so `--kv-fp8` stays opt-in.

---

## 2026-11-15 · Flash-Next expert cache: pre-mixer prediction, eviction policy, miss-drop refuted in simulation (B-64)

Protocol: `diagnostics.moe_expert_trace` with route probes (local experiment d9aea8bf, not shipped: tags 2000 + L
pre-mixer norm-sum, 3000 + L pre-mixer full hc read, 4000 + L control at the routing point; a trace run issues no
prefetch), Qwen3.8-Flash-Next-NVFP4, 4 prompts x 600 decode tokens, 424 slots = 141 experts per layer; CPU
simulation over the trace. Raw data and scripts `/mnt/data/scratch/fn67/` (not in the repo). No tok/s measured.

| predictor of layer L's routing | top-10 ids | routing mass |
|---|---|---|
| control at the routing point | 100.00 % | 100.00 % |
| shipped (L-1 MoE, norm-sum) | 70.08 % | 77.65 % |
| pre-mixer norm-sum | 71.30 % | 78.29 % |
| pre-mixer full hc read | 79.87 % | 85.49 % |

| cache lever (LRU baseline 57.49 missed experts per token, 11.98 %; Belady bound 29.84) | misses |
|---|---|
| decayed frequency, best half-life 32 tokens | -2.2 % / -3.8 % held-out |
| LFU | +82 % |
| slots redistributed across layers, same total | -6.1 % / -8.1 % held-out, -8.5 % in-sample |
| drop low-weight misses | not viable: misses carry 10.19 % of the routing mass, 8.5 % of their layer-step each |
| cache +0.87 / +1.73 / +2.60 / +3.59 GiB | -5.8 % / -11.2 % / -16.2 % / -21.4 % |

- Predicting one mixer later buys 1.22 points; the gap to 79.87 % is the hc mix (B-64), not the prediction point.
- Cache bytes are the lever; the gather is 3.96 ms of ~9.7 ms per token (B-59).

---

## 2026-11-15 · Flint (RecursiveSI/flint): port check against a CPU reference, quantization and calibration (B-85, B-86)

Protocol: CPU FP32 reference `tools/analysis/flint_reference.py` (written from Recursive's SGLang model code
0.1.4; BF16 SafeTensors or a ModelOpt NVFP4 checkpoint dequantized per tensor), rows of
`tools/analysis/ppl_corpus_45k.txt` without BOS; imp `imp-cli --perplexity` on the decoded text of the same ids,
`runtime.deterministic=true`, `speculative.mtp_k=0`; RTX 5090 32 GB. Calibration corpus `calib_corpus.txt`, 16384
tokens, disjoint from the scored text. Raw logs `/mnt/data/scratch/flint_ref/` (not in the repo).

Port check, 1023 rows:

| weights | runtime | PPL |
|---|---|---|
| BF16 | reference | 10.5095 |
| `imp-quantize` round-to-nearest NVFP4 | reference, W4A16 | 11.6228 |
| same | reference, W4A4 emulation (`--a4`) | 12.3226 |
| same | imp | 12.8507 |

- Layer 0 output, imp vs reference variants on the same NVFP4 weights (relative error, mean over 1024 rows):
  reference 0.285, without sinks 0.516, sink logit x sqrt(128) 0.899, with RoPE on a NoPE layer 0.378, without
  QK norm 0.892, attention skipped 0.934. The reference's own W4A16 vs W4A4 outputs differ by 0.303: the residual
  after layer 0 (rms 0.022) is a difference of terms of rms 0.090 and 0.054.
- 109612 tensors assigned, 0 skipped; tokenizer ids equal HF `tokenizers` on the 1024- and 4096-token texts
  (same count and PPL rows; ids not compared one by one).

Where round-to-nearest hurts, 1023 rows, only the named group quantized (min/max block scales), KL to BF16:
attention 0.143, shared experts 0.139, routed experts 0.099, attention + dense + shared (5 % of the parameters)
0.207, everything 0.215. Data-free MSE search of the block scale: 0.228 (no gain). GPTQ on attention + dense +
shared with BF16 Hessians: 0.166 / 0.129 / 0.134 at damp 0.01 / 0.1 / 1; the same tensors in FP8: 0.071, with
routed experts in NVFP4 0.123. Standard errors 0.02-0.03: 1023 rows resolve a factor, not 10 %.

Checkpoints, 4095 rows, reference W4A16 unless noted, BF16 PPL 12.7174:

| checkpoint | PPL | NLL - BF16 | KL to BF16 | argmax agrees |
|---|---|---|---|---|
| `imp-quantize` round-to-nearest | 13.7794 | +0.0802 +- 0.0171 | 0.2721 +- 0.0135 | 79.22 % |
| `imp-quantize --gptq` damp 0.1 (196 Hessians, 24407 tensors, output loss 50.2 % of round-to-nearest) | 13.9732 | +0.0942 +- 0.0160 | 0.2202 +- 0.0139 | 82.61 % |
| `imp-quantize --gptq` damp 10 | 13.3926 | +0.0517 +- 0.0155 | 0.2158 +- 0.0144 | 82.15 % |
| Recursive's NVFP4 GGUF, repacked | 12.8613 | +0.0113 +- 0.0162 | 0.2214 +- 0.0135 | 82.15 % |
| the repack in imp (W4A4 prefill) | 13.8409 | | | |

imp on the repack: pp512 25311.22 / 23997.42 / 25367.52, tg128 371.77 / 368.68 / 372.63 tok/s (3 process
starts, `--bench-reps 5`, `speculative.ngram=false`), own peak 25007-25047 MiB; server smoke: chat, reasoning
split, OpenAI and Anthropic tool calls; `degen_suite.py` 49 checks, 1 FAIL (turn-2 prefix-snapshot resend), 2
skipped, 0 stderr hits. vLLM 0.33.0 on the same card: loads with `quantization_config` in `config.json`
(31125 MiB at `--gpu-memory-utilization 0.90`), fails with `hf_quant_config.json` alone ("Unquantized MoE
backend", CUDA out of memory).

---

## 2026-11-15 · Qwen3.8-27B MTP lane: NVFP4 body copy replaces the E4M3 copy (B-83), deeper base depth refuted (B-84)

Protocol: Qwen3.8-27B-NVFP4-vllm, RTX 5090 32 GB, default `imp-server` (concurrent GDN hybrid, bound verify lane), fresh server per arm, `tools/analysis/agent_turn_replay.py --serial --seed 1000`, 3 recorded familiar dev50k sessions x 30 turns, step table from `diagnostics.spec_trace`. "Padded" = `diagnostics.mtp_verify_pin=7`, `speculative.mtp_k=7`, `runtime.deterministic=true` (texts md5-equal across arms). Control = the same branch with the E4M3 copy. Raw logs `/mnt/data/scratch/dec_2026_11_15/` (not in the repo).

Profile, v0.67.0, `runtime.no_pdl=true`, 3 x 8 turns, 2485 steps (nsys graph-node trace):

| per step | ms |
|---|---|
| step = verify forward + MTP head | 16.460 = 13.596 + 2.863 |
| `gemm_nvfp4_smallm_v2_kernel` grids 272 / 80 / 160 / 96 / 192 | 4.285 / 3.209 / 1.037 / 0.658 / 0.444 |
| draft LM head `gemv_nvfp4_kpar_mb_fp32_kernel` | 0.846 |
| verify LM head `fp8_head_cpasync_kernel` | 0.844 |
| MTP body `fp8_proj_cpasync_kernel` grids 2176 / 640 / 1536 / 128 | 0.569 / 0.562 / 0.201 / 0.057 |

Body format, 1 chat:

| arm | tok/s decode per chat | tok/step | head ms | tok/ms |
|---|---|---|---|---|
| E4M3, default mode, 2 runs | 224.49 / 224.57 | 3.466 | 2.698 / 2.699 | 0.2253 / 0.2254 |
| NVFP4, default mode, 2 runs | 229.03 / 229.39 | 3.456 | 2.269 / 2.266 | 0.2300 / 0.2303 |
| E4M3, padded | 219.94 | 3.560 | 2.847 | 0.2208 |
| NVFP4, padded (3 of 3 session md5 equal) | 224.08 | 3.520 | 2.361 | 0.2250 |

| | E4M3 | NVFP4 | both copies |
|---|---|---|---|
| KV plan, blocks | 13233 | 13728 | 12570 |
| MTP workspace, MiB | 772.70 | 602.70 | - |

- Both copies (NVFP4 at one row, E4M3 at 2-32 rows), padded depth 4: tok/step 3.640 vs 3.657 E4M3, head 2.407 vs 2.890 ms. Not shipped: 663 KV blocks below today for 0.6 % tok/step over NVFP4 alone at padded depth 6 (3.878 vs 3.854).
- 2 overlapping chats, padded, 2 runs each: `n=2 T=8` head 3.928 / 3.982 -> 3.912 / 3.883 ms, tok/step 8.064 / 8.254 -> 8.028 / 8.028.
- 4 overlapping chats x 15 turns, unpaired (texts differ), 2 runs each: `n=4 T=4` head 2.597 / 2.595 -> 2.534 / 2.532 ms; 164.61 / 162.68 -> 171.49 / 171.13 tok/s decode per chat.

Base depth (`speculative.mtp_batch_verify_k`), 1 chat:

| depth | padded, E4M3, v0.67.0, tok/ms | unpadded, NVFP4, tok/ms (2 runs) | unpadded tok/s per chat |
|---|---|---|---|
| 4 | 0.2193 (repeats 0.2243, 0.2208) | 0.2348 / 0.2378 | 234.03 / 236.95 |
| 5 | 0.2270 | 0.2249 / 0.2219 | 224.08 / 221.13 |
| 6 | 0.2273 | 0.2293 / 0.2303 | 228.46 / 229.45 |
| 7 | 0.2280 | - | - |

Verdict: the pad stages 8 rows in every arm, so depth 4 pays the 8-row forward (13.4-13.7 ms) it does not pay unpadded (12.90-13.08 ms vs 13.23-13.28 at depth 6). Depth stays 4. A padded run compares draft policies at equal rows, not depths.

---

## 2026-11-04 · Nemotron-3-Nano-30B-A3B-NVFP4 pp512 v0.62.0 -> v0.63.0 -1.01 %: does not reproduce

Protocol: `imp-cli --bench --bench-pp 512 --bench-reps 5 --max-tokens 128 --temperature 0 --set speculative.ngram=false`, one `--rm` process per run, arms alternating, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; old = `ghcr.io/kekzl/imp:0.62.0` (1cc8e453), new = `ghcr.io/kekzl/imp:0.63.0` (ed26f253). Both images resolve cuBLASLt 13.8.0.4 and cudart 13.4.92 (#3035 moved no library). KV FP8_E4M3 (checkpoint `kv_cache_quant_algo`). Logs `/mnt/data/scratch/nemobisect_2026_11_04`.

| run | pairs | pp512 old median (min-max) | pp512 new median (min-max) | new > old | tg128 old -> new |
|---|---|---|---|---|---|
| release sweep, new = `imp:rel-0.63-cand` | 3 | 34406.70 (34167.38-34476.51) | 34058.33 (33965.28-34076.84) | 0/3 | 414.85 -> 415.28 |
| pp512 only | 8 | 34277.40 (34053.08-34422.79) | 34313.60 (34135.84-34451.77) | 6/8 | 414.71 -> 414.81 |
| `tools/analysis/release_ab.sh` (md5 c5346186), `LONG_PP="4096 8192"` | 4 | 34268.26 (34210.79-34353.46) | 34411.18 (33587.37-34458.19) | 3/4 | 414.70 -> 414.86 |

- The 33587.37 new arm is a whole-process outlier (tg128 409.21 vs 414.03-415.47 in the other 7 arms of that run, cause not identified); the other 11 new arms read 34135.84-34458.19.
- pp4096 / pp8192 in the release_ab.sh run, old -> new medians: 58929.10 -> 58791.92, 55369.04 -> 55427.93.
- Verdict: no Nemotron prompt regression in v0.63.0; the release-sweep delta belongs to the candidate image or that sweep's host state. #3026 was cleared for Nemotron the day before (identical dense tile launches, entry below).

---

## 2026-11-03 · Qwen3-Coder-30B-A3B pp512 v0.61.0 -> v0.62.0 -2.6 %: three causes, one fixed

Protocol: `imp-cli --bench --bench-pp 512 --bench-reps 5 --max-tokens 128 --set speculative.ngram=false` (release_ab.sh shape), one process per run, arms rotated per trial; old = `ghcr.io/kekzl/imp:latest` v0.61.0 (e2109f84), new = v0.62.0 `make build` (tree a09cd68f), fix = new + 128x64 no-workspace plan. Coder runs FP8 KV (checkpoint `kv_cache_quant_algo`). Logs `/mnt/data/scratch/coderbisect_*`.

Knob A/B on new, synthetic prompt (token ids 0..511), 5 rotations, pp512 median (min-max):

| arm | pp512 tok/s |
|---|---|
| v0.61.0 | 33434.44 (33192.22-33600.57) |
| v0.62.0 | 32547.17 (32439.37-32619.31) |
| `gemm.nvfp4_prompt_streamk=on` | 32922.40 (32769.83-32999.00) |
| `moe.router_fused=false` | 32606.05 (32325.89-32799.35) |
| `gemm.nvfp4_static_act_scale=false` | 32619.82 (32479.54-32892.87) |
| `gemm.swiglu_quant_epilogue=false` | 32579.20 (32404.47-32677.44) |
| `runtime.prefill_graph_prewarm=0` | 32594.68 (32540.22-32720.94) |

nsys `--cuda-graph-trace=node`, kernel sum per steady pp512 forward (11 forwards), us, v0.61.0 -> v0.62.0: total 14995.2 -> 15504.3 (+509.2).

| class | v0.61.0 | v0.62.0 | delta | cause |
|---|---:|---:|---:|---|
| dense NVFP4 tile (q, k, v, o) | 1550.0 | 1706.9 | +156.9 | #3006 prompt stream-K off on MoE: o_proj (M 512, N 2048, K 4096) 64 tiles of 128x128 on 170 SMs, was split-2 stream-K on 128 CTAs |
| MoE grouped expert GEMM | 8806.5 | 9078.2 | +271.7 | routing: same kernel source and grid (170); per-launch ratio 0.896-1.533 (median 1.020), 110 of 144 launch positions slower; M tiles (`diagnostics.moe_expert_hist`, ceil(rows / 128) per expert) 5240 -> 5298 (+1.11 %), per-layer correlation with the time ratio 0.767 |
| router (cuBLAS + top-k -> fused) | 573.0 | 558.5 | -14.5 | #3001, neutral |
| `round_kv_fp8_inplace_kernel` | 0 | 61.7 | +61.7 | #3002 FP8 KV prefill reads its own K/V at the cached E4M3 value (resend bit-equal), accepted |
| NVFP4 MoE act quantize | 398.5 | 426.2 | +27.7 | #3015 static act scale |

- Routing, not code: with `gemm.nvfp4_static_act_scale=false`, `moe.router_fused=false`, `gemm.nvfp4_prompt_streamk=on` the grouped GEMM gap halves (8806.5 -> 8942.4, total +241.8); the rest follows #3019's 2^-9 clamp (no knob). These are deliberate numerics fixes (PPL), and the synthetic prompt magnifies the shift: on real text (`--bench-prompt-file ppl_4k.txt`, 6 rotations) v0.61.0 33291.46 vs v0.62.0 32762.93 (-1.59 %), stream-K on 33156.94.
- Fix: up to 0.4 wave of 128x128 tiles the no-workspace plan picks the 128x64 data-parallel tile (`nvfp4_gemm_tile_plan.h`), the same k order per row, so the #3006 resend property holds (`Nvfp4PromptStreamK.NarrowTileRowsMatchWideTile`, `Nvfp4GemmTile.DataParallelRowsInvariantToM`). Deterministic PPL (`ppl_4k.txt`, `runtime.deterministic=true`) 11.4972 on v0.62.0 and fix.
- Per launch, nsys: Coder o_proj (M 512, N 2048, K 4096, 64 tiles) v0.61.0 stream-K 11.67 us, v0.62.0 14.63, 128x64 11.83. A first cut at half a wave also took Nemotron-3-Nano's N 2688 GEMMs (84 tiles): 14.04 -> 14.48 us, hence the 0.4-wave bound.

| pp512 tok/s, median (min-max) | v0.61.0 | v0.62.0 | fix |
|---|---|---|---|
| synthetic, 5 rotations | 33373.44 (33322.33-33654.51) | 32518.85 (32456.03-32747.95) | 33001.79 (32933.11-33116.71) |
| `ppl_4k.txt`, 4 rotations | 33274.94 (33228.20-33305.44) | 32785.19 (32626.00-32883.51) | 33147.62 (33095.18-33198.92) |

Other MoE models, v0.62.0 -> fix, alternating pairs, medians (Qwen3-30B-A3B and Gemma-4 on the half-wave build, whose plan for their shapes, 64 and 68 tiles, equals the 0.4-wave one):

| model, pairs | pp512 | tg128 | pp4096 |
|---|---|---|---|
| Qwen3-30B-A3B-NVFP4-Modelopt, 3 | 34262.19 -> 34414.19 | 386.10 -> 385.75 | 47309.68 -> 47466.96 |
| Gemma-4-26B-A4B-it-NVFP4, 3 | 37256.60 -> 37544.63 | 302.22 -> 302.33 | 47395.21 -> 47475.84 |
| Qwen3-Coder-30B-A3B, 0.4-wave build, 4 | 32707.62 -> 32904.67 | 384.93 -> 384.83 | 46373.18 -> 46572.61 |
| Nemotron-3-Nano-30B-A3B, 0.4-wave build, 4 | 34530.45 -> 34400.31 | 415.51 -> 415.59 | 59284.35 -> 59263.03 |

- Nemotron on the 0.4-wave build runs the same dense tile launches as v0.62.0 (nsys: 4 x 21 at 14.04 us, 4 x 29 at 11.16 us both), so its pp512 delta is process-start spread (fix range 34040.15-34520.40, v0.62.0 34379.61-34668.93).

---

## 2026-11-01 · Block drafter priced per verify; z-lab DFlash b16 below DSpark (ROADMAP row 49)

Protocol: `tools/analysis/block_drafter_ab.sh` (2026-10-19 protocol: Qwen3-8B-NVFP4-cortecs, `--max-batch 1`, greedy 256 tokens, `ignore_eos`, /no_think, one server start per arm and round, warmup, prose / code / list x 2), `build-dev` imp-server in `imp:toolchain`, 3 rounds, arm order reversed every round; tok/verify from the `/metrics` delta per request.

| tok/s, min-max of 6 (tok/verify) | prose | code | list |
|---|---|---|---|
| nospec | 287.32-288.61 | 281.32-287.32 | 286.35-287.96 |
| DSpark, n-gram 15 % rule (`dspark_min_emit=0`, before) | 287.00-289.92 (2.00) | 558.95-593.97 (4.18) | 377.58-390.24 (2.63) |
| DSpark, `dspark_min_emit=1.8` (default) | 335.52-352.62 (2.34) | 544.68-615.38 (4.18) | 375.92-392.64 (2.63) |
| DFlash b16 (z-lab/Qwen3-8B-DFlash-b16), 1.8 | 280.70-293.24 (2.20) | 475.84-496.12 (3.75) | 248.06-255.74 (1.74) |

- Prose parity was the economics, not the drafter: the n-gram rule (accepted < 15 % of drafted after 8 verifies, final) stopped DSpark after 12 verifies (24 of 256 tokens drafted); priced per verify it runs 109 verifies at 2.34 tok/verify: min 335.52 vs nospec max 288.61 = +16.3 %.
- Threshold, 1 round: `dspark_min_emit` 2.0 prose 300.12 tok/s (60 verifies, gives up half way), 1.8 348.30, 0 287.32; code and list unchanged.
- DFlash b16 (MT-Bench tau 4.24 in its paper) loses on every workload: 2.20 / 3.75 / 1.74 vs 2.34 / 4.18 / 2.63 tok/verify, and its 16-row verify costs more; `dspark_min_emit` 2.3 list 272.05, 0 list 282.56. Feature tap at id - 1 / id + 1: DFlash prose 2.12 / 2.12, DSpark code 3.75 / 3.59 vs 4.18 at id.
- DFlash fix on the way: Qwen3-8B-NVFP4 residual features reach 7096; the b16 fc (absmax 6.56 vs DSpark 1.33) overflowed an FP16 fc output (48 of 65536 inf, every draft NaN, argmax INT_MAX into the target embedding). fc now writes FP32 (`DFlashDrafterTest`, red under an FP16-output mutant).
- Refuted beside it, 1 round: `dspark_min_prob` 0.3 (verify cut at the first draft below 0.3 drafter probability) prose 351.17 vs 348.30, code 595.35 vs 592.59: neutral, not shipped; DFlash capped at 8 drafts prose 272.92.
- Gates: `MtpGreedyIdentityTest.DSpark*` margins 0.686 / 0.394 nats (unchanged), `DFlash*` same margins (1995 drafted, 248 accepted); degen_suite `--quick` with DSpark 52 checks 0 FAIL (8855 drafted, 6933 accepted), stderr clean.

---

## 2026-11-01 · KV pool growth on the run-13 shape: ~40 ms per growth, doubling refuted as a default

Protocol: Qwen3-14B-NVFP4 server, `max_batch_size 32`, `max_seq_len 4096`, `kv_cache.max_blocks 8192`, 32 x 1000-token prompts x 300 tokens, 3 waves (`ttft_client.py`), main e654c654 + growth timing in the `grew` log line; 3 alternating pairs.

| | +25 % steps (main) | doubling (`have + max(64, have)`) |
|---|---|---|
| growths per run | 6 (2025 -> 7720 blocks) | 2 (2025 -> 8100) |
| time per growth | 31.2-108.8 ms | 47.8-95.8 ms |
| growth time per run | 249 / 242 / 307 ms | 109 / 108 / 169 ms |
| wall, 3 waves | 11.08 / 11.00 / 11.12 s | 10.91 / 10.90 / 11.13 s |

- Zero + stream-0 sync is 0.8-3.8 ms of a growth (13.8-17.5 ms for the 4050-block doubling step); the rest is the per-region VMM commit, so a growth costs about the same at 800 and at 1920 MiB.
- Not shipped: -0.8 % wall (2 of 3 pairs, third neutral) is paid once per process (the pool never shrinks), and doubling commits up to ~60 % more VRAM than a workload needs. Admission growth for the whole round instead of per request: same 6 growths, no change.

---

## 2026-10-27 · Qwen3.8-Flash-Next server decode: three rate definitions on one run (v0.59.0 notes corrected)

Protocol: `ghcr.io/kekzl/imp:latest` v0.59.0, README `docker run`, `tools/analysis/decode_rate_methods.py`: the 6 prompts of `seq_stream_client.py`, 400 greedy tokens, `ignore_eos`, thinking at the model default (~200 reasoning deltas, ~197 content deltas per request). Raw: [`docs/audit/launch_2026_10_27/decode_rate_methods_flashnext.txt`](https://github.com/kekzl/imp/blob/d53d594b/docs/audit/launch_2026_10_27/decode_rate_methods_flashnext.txt).

| definition | median tok/s | per prompt |
|---|---:|---|
| A: completion tokens / time from the first delta of any kind | **90.24** | 88.17-94.69 |
| C: content deltas / time from the first content delta | **91.91** | 87.28-99.86 |
| B: completion tokens / time from the first content delta | 187.10 | 177.68-203.28 |

- Thinking and answer phase decode at the same rate (A = C within 2 %); the v0.59.0 notes' 143.50 -> 150.3 tok/s (#2876, #2877) matches no correct definition, B shows the size of a clock that skips the thinking phase. The client behind those figures is not in the tree.
- v0.59.0 release title and first highlight corrected on GitHub the same day; CHANGELOG `[Unreleased]` carries the correction.

---

## 2026-10-27 · MTP one stream, imp vs vLLM 0.31.0: the "vLLM leads with MTP" row is refuted

Protocol: `tools/analysis/mtp_vs_vllm.sh`, Qwen3.8-27B-NVFP4-vllm, fresh server per arm, one warm request, then `seq_stream_client.py`: 6 real chat prompts x 400 greedy tokens x 2 rounds, identical text for both engines (`conc_client.py` puts the arm tag into every prompt), decode tok/s = median per request; spec counters from `/metrics` around the timed rounds. imp `--max-concurrent 1 --set runtime.max_batch_size=1 --set speculative.mtp_k=K`, vLLM `--max-num-seqs 1 --speculative-config {"method":"mtp","num_speculative_tokens":K}`. Raw: [`docs/audit/launch_2026_10_27/mtp_vs_vllm_*.txt`](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/launch_2026_10_27).

| k=2, real prompts | start 1 | start 2 | start 3 | median | tokens / verify | ms / verify |
|---|---:|---:|---:|---:|---:|---:|
| imp v0.59.0 | 126.76 | 126.49 | 126.17 | **126.49** | 2.114 | 16.67-16.75 |
| vLLM 0.31.0 | 118.50 | 116.84 | 116.47 | 116.84 | 2.191-2.233 | 18.49-19.17 |

- k=1, real prompts: imp 128.00 (1.839 tokens / verify, 14.37 ms) vs vLLM 100.87 (1.727, 17.12 ms); imp MTP-only acceptance 74.5 % vs vLLM 72.7 %.
- imp k=2 `mtp_adaptive_k=false` 128.34 vs default 126.76 (2.333 vs 2.114 tokens / verify at 18.18 vs 16.67 ms): neutral. `mtp_nvfp4_head=false` at k=1: 123.97 vs 128.00, accepted 1082 vs 1087: the NVFP4 draft head costs no acceptance.
- Template completions (`conc_client.py`, `/v1/completions`, one prompt shape, tag in the prompt): engine3 sweep 116.2 vs 124.4 (3 waves incl. the first per trial, imp waves 95.7-132.5), the same shape with a warm wave and 4 waves 134.7 vs 125.1. Prompt-dependent within noise, no lead either way; vLLM accepts more there (70.1 vs 60.2 %).
- Verdict: no MTP deficit to fix in the engine; imp's step is 9-13 % cheaper (16.67-16.75 vs 18.49-19.17 ms) at equal acceptance on chat traffic. The LIMITATIONS row and the README note are corrected.

---

## 2026-10-27 · Launch re-measure: README commands, Qwen3.8-Flash-Next and Qwen3.8-27B (launch dispatch Phase 2)

Protocol: `tools/analysis/launch_server_bench.sh` = the README `docker run` of `ghcr.io/kekzl/imp:latest` v0.59.0 (`sha256:7a52810d`), one fresh container per trial, `seq_stream_client.py`: 6 different real chat prompts one after another, 400 tokens each, greedy, `ignore_eos`, thinking at the model default; decode = (completion tokens - 1) / (last delta - first delta). Host 78 GiB RAM, RTX 5090 PCIe 5.0 x16, WSL2. Raw: [`docs/audit/launch_2026_10_27/`](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/launch_2026_10_27).

| Qwen3.8-Flash-Next-NVFP4 (123.6 GiB, experts 56.25 GiB host-resident) | start 1 | start 2 | start 3 | start 4 |
|---|---:|---:|---:|---:|
| no cache volume: decode median tok/s | 91.79 | 91.82 | 91.84 | - |
| `-v imp-cache` volume (start 1 records the library reserve): decode median tok/s | 91.87 | 91.78 | 92.17 | 92.10 |
| volume: TTFT median ms | 390.4 | 391.8 | 394.5 | 392.2 |
| volume: start to `/health` ok, s | 50 | 38 | 43 | 39 |
| volume: host `MemAvailable` before -> after load, GiB | 77.0 -> 9.3 | 76.7 -> 9.2 | 77.0 -> 8.9 | 76.6 -> 8.9 |
| volume: card VRAM peak (idle 754 MiB), MiB | 27069 | 27069 | 27069 | 27069 |

- Per prompt (volume starts 2-4): 89.20 to 96.39 tok/s. Expert cache 423 slots/layer, 0 layers on the host expert tier.
- `imp-cli --bench --bench-pp 512 --bench-reps 5 --max-tokens 128 --bench-prompt-file novel_prose_2026.txt`, 3 processes: pp512 1331.51 / 1341.98 / 1338.18 tok/s, tg128 116.44 / 116.29 / 116.29 tok/s (README 2026-10-25: 114.90-115.53, 1302.95-1327.26).
- Server variants, one lifetime each (`fn_client_ab.txt`): same 6 prompts twice 93.89 (round 2 +3 %), thinking off 90.20, thinking off with natural EOS 93.71, `runtime.max_batch_size=1` 92.23. None reaches the 148.4-150.3 tok/s of CHANGELOG [0.59.0] (#2876, #2877); that client is not in the tree, the gap is unexplained.

| Qwen3.8-27B-NVFP4-vllm, README install command | start 1 | start 2 | start 3 |
|---|---:|---:|---:|
| no volume: decode median tok/s / TTFT ms | 96.48 / 28.5 | 96.50 / 28.6 | 96.52 / 28.4 |
| `-v imp-cache` volume: decode median tok/s / TTFT ms | 96.52 / 27.0 | 96.53 / 27.6 | - |
| volume: start to ready, s | 17 | 8 | - |

- Card VRAM peak 20949-20951 MiB (idle 754), `max_batch_size: auto -> 32`, no speculation (MTP auto needs `max_batch_size=1`), KV NVFP4, `/health` 4750 blocks / 76000 tokens after the run.
- `scripts/bench-community.sh` on this card: Qwen3-8B Q8_0 pp512 16521.65, tg128 283.16; gpt-oss-20b MXFP4 pp512 35342.88, tg128 402.62 (`community_rtx5090.md`).

---

## 2026-10-27 · Launch re-measure: Qwen3.8-27B, imp vs vLLM vs llama.cpp (launch dispatch Phase 2)

Protocol: `tools/analysis/engine3_conc.sh`, fresh server per arm, `conc_client.py` 300-token greedy answers, `ignore_eos`, 3 waves per arm (value = wave median), 3 trials with alternating arm order, each engine on its defaults. Images: imp `ghcr.io/kekzl/imp:latest` = v0.59.0 (`sha256:7a52810d`), vLLM `v0.31.0` (`sha256:c1c9f6fd`), llama.cpp `server-cuda` (`sha256:9d835c2f`). NVFP4 = `Qwen3.8-27B-NVFP4-vllm` (imp, vLLM), GGUF = ggml-org `Qwen3.8-27B-Q4_K_M.gguf` (imp, llama.cpp). Raw logs: [`docs/audit/launch_2026_10_27/`](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/launch_2026_10_27).

| arm | 1 stream: trials | median | 32 streams: trials | median |
|---|---|---:|---|---:|
| imp NVFP4, default (MTP k=2 auto, n-gram off) | 113.9 121.8 116.2 | **116.2** | 1978.6 1979.1 1980.1 | **1979.1** |
| imp NVFP4, `speculative.mtp_k=0 speculative.ngram=false` | 95.4 96.3 96.4 | **96.3** | - | - |
| vLLM NVFP4, default | 69.9 68.7 70.4 | **69.9** | 1404.7 1414.2 1415.6 | **1414.2** |
| vLLM NVFP4, `--speculative-config {"method":"mtp","num_speculative_tokens":2}` | 124.4 119.4 126.9 | **124.4** | 913.6 906.0 941.5 | **913.6** |
| imp GGUF, default | 76.8 77.1 77.8 | **77.1** | 1365.2 1364.7 1365.3 | **1365.2** |
| llama.cpp GGUF, default | 62.2 62.9 63.8 | **62.9** | 177.2 178.7 182.4 | **178.7** |

- llama.cpp 1 stream trial 1 read 29.4: a stray `scripts/check-release.sh` (GPU gate on) ran during that arm; discarded, re-run as `e3_llama_redo.txt` (63.8).
- imp default at 1 stream drafts with the checkpoint's MTP head (server log `mtp_auto.cpp:56 auto -> 2`); at 32 streams it runs no speculation.
- With MTP on both engines, vLLM leads at 1 stream (124.4 vs 116.2, +7.1 %); vLLM MTP at 32 streams loses 35 % against its own default.
- Against 2026-10-11 (`54921da6`): imp 1 stream 91.0 / 93.7 -> 116.2 (MTP was default then too, #1809; the verify-path changes since moved it), 32 streams 1977.0 / 1963.5 -> 1979.1; imp GGUF 32 streams 244.4 / 240.0 -> 1365.2.

---

## 2026-10-20 · DSpark propose: FP8 weights + captured graph (ROADMAP row 49, R-049.2)

Protocol: as 2026-10-19 (Qwen3-8B-NVFP4-cortecs, `--max-batch 1`, greedy 256 tokens, `ignore_eos`, /no_think), `build-dev` imp-server in `imp:toolchain`, one server start per arm and round, warmup, then prose / code / list x 2; tok/s = completion tokens / request wall.

| propose host wall per draft (`[dspark] 64 drafts`) | eager | graph |
|---|---|---|
| FP16 weights | 3.07 ms | 2.37 ms |
| FP8 weights (q, o, gate, up, down, lm_head per-row E4M3) | 2.26 ms | 1.76 ms |

| tok/s, 2 rounds x (prose / code / list) x 2 | prose | code | list |
|---|---|---|---|
| nospec | 281.01 284.10 282.21 283.67 | 275.50 281.87 281.52 281.76 | 278.68 281.45 272.89 281.87 |
| DSpark FP16 + graph | 274.67 275.58 274.78 277.26 | 468.12 540.53 494.69 529.03 | 388.10 436.55 425.02 428.59 |
| DSpark FP8 + graph (default) | 280.13 284.01 275.28 281.65 | 531.28 589.02 539.32 590.96 | 428.99 464.19 420.92 462.36 |

- nsys, layer-0 attention to argmax end per draft: FP16 span 1991.6 us, kernels 1581.8 us, LM head 750.4 us; FP8 span 1280.4 us, kernels 1055.9 us, LM head 434.5 us.
- Drafter VRAM 4013.1 -> 2540.9 MiB (`dspark` allocator tag).
- FP8 drafts vs the FP32 reference (`DSparkDrafterTest.Fp8WeightsTrackReference`): 6 of 7 ids; FP16 7 of 7.
- Greedy identity (`MtpGreedyIdentityTest.DSparkDoesNotChangeGreedyTokens`): margins 0.686 / 0.394 nats, unchanged.
- Prose: -7.7 % -> parity with nospec, no gain; code and list about 2x and 1.6x nospec.

---

## 2026-10-19 · DSpark block drafter on Qwen3-8B (ROADMAP row 49)

Protocol: `imp-server --max-batch 1`, one image per comparison, greedy, 256 tokens (`ignore_eos`), one warmup request, then prose / code / list chat prompts (/no_think); DSpark arm `--set speculative.dspark_model=/models/dflash_qwen3_8b_block7`, nospec arm `speculative.ngram=false`, n-gram arm default config. vLLM v0.31.0 `--speculative-config {"method":"dspark","num_speculative_tokens":6}` `--max-num-seqs 1`.

| tok/s, prose / code / list | nospec | n-gram | DSpark |
|---|---|---|---|
| Qwen3-8B-NVFP4-cortecs | 282.25 / 280.70 / 281.63 | 278.56 / 273.80 / 318.41 | 260.43 / 457.96 / 349.25 |
| Qwen3-8B-NVFP4-cortecs, `IMP_DETERMINISTIC=1` | 283.81 / 278.26 / 283.81 | 281.32 / 275.86 / 320.00 | 286.03 / 531.12 / 363.12 |
| Qwen3-8B-FP8 | 172.86 / 170.89 / 172.04 | 171.47 / 169.87 / 197.84 | 211.22 / 329.47 / 255.74 |
| vLLM, Qwen3-8B-FP8 | | | 230.84 / 320.00 / 231.05 |

- DSpark acceptance: NVFP4 3.29-3.32 tok/verify at 5.79-5.80 ms/verify; FP8 3.42-3.43 at 9.97-10.02 ms; vLLM 548 of 1410 draft tokens over 235 drafts.
- Drafter host wall per draft (`[dspark] 64 drafts`): propose 8.8-11.9 ms with `attention_cublas_prefill` (sync `cudaMemcpy` of the GQA pointer arrays per call), 3.25-3.81 ms with `src/compute/dspark_attention.cu` (split-K, no host sync); post-verify append 0.29-0.45 ms.
- Block row r predicts position pos + r + 1, anchor row included: 7 drafts, 8-row verify. The z-lab DFlash convention (drafts from rows 1..) accepted 0 %.
- Greedy identity (`MtpGreedyIdentityTest.DSparkDoesNotChangeGreedyTokens`, deterministic): first divergence margins 0.686 / 0.394 nats (one unreadable), envelope 3.27; mutant with the feature tap writing back into the residual: 2667 drafted, 0 accepted, red.
- Prose on NVFP4 (non-deterministic) loses 7.7 % vs nospec: propose 3.5 ms is 60 % of a 5.8 ms verify. Next levers: target's NVFP4 LM head for the drafter (FP16 lm_head over 8 rows), graph-captured propose (device-side kv_len).

---

## 2026-10-18 · captured verify cost per chunk width, small-M route for captured verify (ROADMAP row 49)

Protocol: `imp-cli --bench --bench-pp 512 --max-tokens 128 --bench-reps 3..5 --set speculative.capture=true`; chunk width forced by token recycling (`ngram=false token_recycling=true recycle_min_streak=0`, rows = width x (1 + depth)); `tools/analysis/verify_width_cost.sh`. Decode step: Qwen3-14B NVFP4 5.888 ms, Q6_K 5.831 ms.

| ms/verify, batched GEMV -> small-M | 3 rows | 4 rows | 8 rows | 16 rows |
|---|---:|---:|---:|---:|
| Qwen3-14B NVFP4 | 8.81 -> 8.22 | 9.74 -> 8.34 | 12.03 -> 8.67 | 13.21 -> 9.72 |
| Qwen3-14B Q6_K | 8.87 -> 8.04 | 9.88 -> 8.48 | 17.67 -> 11.14 | 30.15 -> 11.99 |

- Batch 5's 11.87 ms per 2-token verify (2.0x decode) was eager: `imp-cli --bench` turns `speculative.capture` off unless set. Captured: 8.47 ms. nsys on the eager run: wall 860.3 ms, kernel union 466.4 ms.
- Small-M on eager verify loses: 10.93 -> 15.02 ms/verify, so `speculative.verify_smallm_captured` routes only captured verify steps, decided per step so warmup and fidelity forwards match the graph. With a per-stream rule (`cudaStreamIsCapturing`) `SpecCaptureFidelityTest.CachedGraphMatchesEagerForward` failed: argmax mismatch, max |dlogit| up to 2.0.
- Same image, default n-gram: NVFP4 8.59 / 8.53 -> 7.73 / 7.75 ms/verify, tg 226.32 / 228.66 -> 249.27 tok/s (default 251.10); Q6_K 16 rows 31.47 -> 12.17 ms (tok/verify 2.00 -> 1.95). Eager verify 13.06 vs 12.14 ms: same path, run-to-run spread. Qwen3.8-27B-NVFP4 MTP 70.82 / 70.74 -> 70.60 / 70.52 tok/s; Q6_K `--gpu-layers 0` 197.52 -> 197.49 ms/verify.
- The small-M route quantizes activations to FP4 (W4A4, as batched decode at 2..32 streams already does); greedy acceptance stays lossless against the verify logits.
- Found beside it (B-36): Qwen3-14B Q6_K pp2..pp32 run 39.0-40.7 ms vs 5.83 ms decode, the dense GGUF prompt path dequantizes every weight per chunk.

---

## 2026-10-18 · Q8_0 K128 prefill kernel: three levers refuted (ROADMAP row 65)

Protocol: Qwen3-8B Q8_0, `tools/roofline/inventory/ncu_cell.sh q8-8b pp512 mmq_imma_q8k128` (clocks unlocked, 2.17 GHz under ncu), gate-up launch M=512 N=12288 K=4096 = grid 96 x 4 = 384 tiles on 170 SMs; one image per arm, `test-quant --gtest_filter='MmqQ8Imma.*'` green on every arm (bit identity included).

| Arm | gate-up us | Counters |
|---|---:|---|
| base: BM=128, 256 threads, I2FP | 215.8 | tensor 31.5 % elapsed (busiest SM 41.8 %), issue 0.46 per cycle, stalls per issue wait 0.86, math_pipe_throttle 0.52, L2 46.6 %, 155 regs |
| 512 threads (16 warps, 93 regs) | 219.7 | tensor 41.0 % of active cycles, aluheavy 27.3 %, fma 28.0 %, issue 0.50, math_pipe_throttle 1.70, barrier 1.22 |
| IMMA C = 0x4B400000, FADD instead of I2FP (exact, 256 FADD for 256 I2FP) | 216.9 | vs the 512-thread arm: aluheavy 27.3 -> 3.7 %, fma 28.0 -> 38.0 %, issue 0.45 |
| last 11 column tiles as BM=32 (340 BM=128 tiles = 2 waves + 176 BM=32 CTAs) | 165.0 + 56.4 | full waves 82 us each vs 72 us average before |

- SASS per BM=128 k-step: 64 IMMA, 256 I2FP + 256 FMUL + 256 FFMA, 80 LDS + 80 HADD2, 24 LDSM: about 19.6 instructions per IMMA (123.3M for the launch), 16 issue slots per IMMA at the INT8 rate.
- `fma.rn.f32x2` compiles to two FFMA on sm_120a: no packed FP32 epilogue.
- Verdict: the kernel is latency-bound at 2 warps per scheduler and shares L2 / clock at full occupancy; none of the three moves the launch. Code reverted; reopen with a larger tile class.

---

## 2026-10-18 · best-first tree drafter for token recycling, opt-in (ROADMAP row 119.5)

Protocol: Qwen3-14B Q6_K, `--gpu-layers 0`, `IMP_DETERMINISTIC=1`, `imp-cli --prompt ... --max-tokens 160 --temperature 0`, `speculative.recycle_width` / `recycle_depth` / `recycle_tree` per arm. Tree = `TokenRecycleTable::draft_tree`: the `width` lowest-cost paths, hop cost log2(rate(0) / rate(r)) from slot hit rates learned on every verify row's argmax (`observe_rank`).

| tok/s | w8 d3 root-only (default) | w8 d3 tree | w8 d7 tree |
|---|---:|---:|---:|
| prose (three paragraphs) | 7.17 | 7.36 | 6.74 |
| code (rewrite `merge`) | 9.87 | 10.23 | 10.43 |
| list (ten Moon facts) | 7.66 | 7.40 | 7.93 |
| sum | 24.70 | 24.99 | 25.10 |

- Fixed rank-sum prior (no learning), same prompts, non-deterministic: code w4 d7 9.16 -> 10.13, prose w8 d7 6.97 -> 6.48 tok/s.
- Without `IMP_DETERMINISTIC` the root-only arm alone moved 1.76 -> 1.62 tok/verify between two runs (prose w8 d7).
- Lossless: `imp-server --gpu-layers 0`, `recycle_tree=true recycle_depth=7` (log `auto -> on, width 8`, 21 verifies) vs speculation off: 1193 bytes identical.
- Verdict: +1.2 % (d3) / +1.6 % (d7) summed, per prompt -6 % .. +6 %: opt-in, default unchanged. ms/verify 196.6 (32 rows) vs 204.1 (64 rows): compute does not limit, so the shared-prefix mask (119.6) buys nothing; the limit is the successor table's candidates.

---

## 2026-10-18 · multi-candidate verify gets 64 rows under `--gpu-layers`, offload width 4 -> 8 (ROADMAP row 119.4)

Protocol: Qwen3-14B Q6_K, `--gpu-layers 0`, `imp-cli --prompt ... --max-tokens 160 --temperature 0`, `speculative.recycle_width` / `recycle_depth` set per arm. Row budget width x (1 + depth): 17 resident, 64 under offload (`recycle_mc_shape`, `src/runtime/offload_spec_defaults.h`). The 119.2 width-8 arm (6.09 / 8.43) ran at depth 1 under the 17-row cap.

| width, depth (rows) | prose tok/s | prose tok/verify | code tok/s | code tok/verify |
|---|---:|---:|---:|---:|
| 4, 3 (16, old default) | 6.12 | 1.38 | 8.90 | 2.22 |
| 8, 3 (32, new default) | 7.22 | 1.79 | 9.80 | 2.43 |
| 8, 7 (64) | 7.22 | 1.84 | 9.93 | 2.65 |
| 4, 7 (32) | 6.41 | 1.52 | 9.15 | 2.40 |
| 4, 15 (64) | 6.19 | 1.48 | 9.45 | 2.53 |

ms per verify: 193.50 (4, 3) to 210.37 (4, 15).

---

## 2026-10-18 · token recycling on by default under `--gpu-layers` (ROADMAP row 119.2)

Protocol: Qwen3-14B Q6_K, `--gpu-layers 0`, `imp-cli --prompt ... --max-tokens 160 --temperature 0`.

| `speculative.recycle_width` (recycling on) | prose tok/s | code-rewrite tok/s |
|---|---:|---:|
| recycling off (old default) | 5.30 | 6.85 |
| 1 | 5.27 | 7.09 |
| 4 (new default under offload) | 6.13 | 8.87 |
| 8 | 6.09 | 8.43 |

Lossless: `imp-server --gpu-layers 0`, `attention.sparse_topk_tokens=0` in both arms, two greedy chats: default (19 verifies) vs speculation off, 1193 bytes identical. Side effect: recycling refuses the sparse key min/max pool, so sparse decode stays off under offload unless recycling is set off.

---

## 2026-10-18 · n-gram speculation keeps drafting under `--gpu-layers` (ROADMAP row 119.3)

Protocol: Qwen3-14B Q6_K, `--gpu-layers 0`, `imp-cli --prompt ... --max-tokens 200 --temperature 0`. One streamed forward: tg 188.6 ms per token, pp 4 / 16 / 64 = 189.70 / 193.53 / 189.71 ms (`--gpu-layers 20`: 97.1 ms, 116.93 / 109.40 / 111.76 ms). A verify costs one pass, so both give-up rules (64 misses, acceptance < 15 %) are off under offload.

| prompt | before | after |
|---|---:|---:|
| rewrite a Python function | 5.30 tok/s, 0 verifies (gave up after 64 misses) | 6.83 tok/s, 5 verifies, 10.00 tok/verify |
| three paragraphs prose | 5.28 tok/s | 5.29 tok/s |

---

## 2026-10-18 · radix-select top-k sampling kernels (BACKLOG B-25)

Protocol: `imp-cli` under `nsys --cuda-graph-trace=node`, Qwen3-4B-Instruct-2507 Q8_0, temperature 0.8, top-k 40, top-p 0.95, 256 calls each.

| kernel | before (legacy) | after (radix) |
|---|---:|---:|
| `topk_partial_kernel` | 31.22 us | 8.19 us |
| `topk_finalize_kernel` | 35.55 us | 10.57 us |
| per decode step | 66.77 us | 18.76 us |

Same candidates and order as legacy (`TopkRadixSampler.*`: 588 configs x 12 seeds byte-compared, scratch and tokens; a tie-break mutant fails it). Stack 1056 B -> 0. Legacy kernels stay for vocab > 262144 or top-k > 128.

---

## 2026-10-18 · FFN prefill graph cache reuses evicted execs via cudaGraphExecUpdate (BACKLOG B-24, C-029)

Protocol: `imp-server` under `nsys -t cuda`, Qwen3-4B-Instruct-2507 Q8_0, `server.prefix_cache=false`, 40 serial chats with prompts of 308..2931 tokens, `max_tokens` 2; `nsys stats --report cuda_api_sum` over the whole run (startup included: 35 instantiates, 84 ms on an idle run).

| | cudaGraphInstantiate | cudaGraphExecUpdate | cudaGraphExecDestroy | 40-request wall |
|---|---:|---:|---:|---:|
| before (b33e6114 tree) | 396 calls, 315.9 ms | 40, 4.7 ms | 396, 16.6 ms | 2864 ms |
| after | 324 calls, 262.2 ms | 112, 2.2 ms | 324, 15.5 ms | 2766 ms |

72 captures served by an update (-53.7 ms instantiate); wall is one run per arm, not a gated figure. Test: `FfnGraphCacheGpu.EvictedExecIsUpdatedForTheNextBucket`.

---

## 2026-10-18 · topk sampling kernels measured (BACKLOG B-25, C-031), no change

Protocol: `imp-cli` under `nsys --cuda-graph-trace=node`, Qwen3-4B-Instruct-2507 Q8_0, temperature 0.8, top-k 40, top-p 0.95, 256 tokens. `topk_finalize_kernel` 256 calls, 35.5 us mean (1.2 % of GPU time); `topk_partial_kernel` 256 calls, 32.1 us mean (1.1 %). The 1056 B frame is the dynamically indexed `local_vals[SAMPLE_MAX_TOP_K]` / `local_idxs` (not spills); each of 16384 threads holds about 9 logits of 151936.

---

## 2026-09-07 · KV block size as an operator key; the pool probes its own residency (AUDIT_ARCH_2026 B-5/B-6/B-7)

Build: `make dev` (`build-dev/`, `imp:toolchain`), branch `mem/kv-block-size-residency` on 79e4cb1f.

**Residency probe** (`KVCache::probe_residency()`, `device_copy_bandwidth_gbps()`): one timed
pass of device-to-device copies spanning up to 512 MiB of the pool, GB/s counting read plus
write, after a 300 ms warm-up of the same set. `KVCacheTest.ResidencyProbeSeparatesDeviceFromHostResidentMemory`,
two runs:

| memory | copied | GB/s |
|---|---:|---:|
| 256 MiB KV pool (2 layers x 2048 blocks, F16, 8 heads x 128) | 128 MiB | 1287 / 1288 |
| mapped pinned host memory (`cudaHostAllocMapped`, PCIe) | 32 MiB | 139 / 130 |
| Qwen3.8-27B-NVFP4-vllm KV pool at load (`imp-cli`, the shipped path) | 512 MiB | 1554 |

Two readings that were NOT residency, recorded so the routine is not "simplified" back into them:

| variant | GB/s | why |
|---|---:|---|
| one untimed copy, then best of 3 over a 32 MiB slice | 4681 | the slice sits in the 96 MB L2 after the first pass |
| single pass, no warm-up, 128 MiB spanning the pool | 280 | floor clocks on an idle card (benchmark-cuda STOP #3) |

Threshold `kKvPoolSpillGbps` = 500: between the host reading and the resident one with room for a
partial spill; a WARN and a gauge, not a refusal (one driver, one card).

**Block size 16 vs 32, end to end.** `tools/analysis/kv_block_size_ab.sh 16 32` on `imp:test`
(this branch, auto rule still 32 for `n_kv_heads <= 4`): one binary, `--set kv_cache.block_size`,
`--bench --bench-pp <ctx> --bench-reps 3 --max-tokens 128 --set speculative.ngram=false`, 3
alternating rounds, median tg128 tok/s, "pairs" = rounds in which 32 was at least as fast.

| model (KV heads, old auto) | ctx | bs=16 | bs=32 | delta | pairs 32>=16 |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B-Q8_0 (8, auto 16) | 2048 | 270.47 | 265.60 | -1.80 % | 1/3 |
| | 8192 | 238.16 | 236.03 | -0.89 % | 0/3 |
| | 32768 | 172.92 | 172.90 | -0.01 % | 1/3 |
| Qwen3.8-27B-NVFP4-vllm (2, auto 32) | 2048 | 93.07 | 89.05 | -4.32 % | 0/3 |
| | 8192 | 89.01 | 87.67 | -1.51 % | 1/3 |
| | 32768 | 85.99 | 84.70 | -1.50 % | 0/3 |

Verdict: 32 never wins, and the model class the 2026-03-23 rule raised to 32 is where it loses
most. **Auto is 16 for every model from this commit**; the key stays for the next class.
The old rule's justification ("improves coalescing for GQA models with few KV heads") was never
measured; the decode kernels take the block size at runtime and the split-K count, not the block,
is what they parallelise over.

**Kernel-level sweep, `imp-bench decode-attn` (build-dev, FP16 paged decode, batch 1, 20 warmup /
50 timed).** The instrument B-5 asked for, recorded with its limits: the isolated kernel at 4k
sits in the 96 MB L2 (benchmark-cuda STOP #10), shapes cool to floor clocks between runs (the
97 GB/s and 150 GB/s cells are that, STOP #3), and Qwen3.8 decodes NVFP4 KV, not this kernel. It
explains the old rule (fewer KV heads, longer context: 32 walks a shorter table) without
overturning the e2e verdict above.

| shape | ctx | bs=16 us | bs=32 us | bs=64 us |
|---|---:|---:|---:|---:|
| MHA-32h nkv=32 | 4096 / 32768 / 131072 | 47.9 / 336.2 / 2625.2 | 47.6 / 332.9 / 2598.3 | 47.8 / 332.2 / 1536.4 |
| GQA-32q/8kv | 4096 / 32768 / 131072 | 25.6 / 111.7 / 758.6 | 38.4 / 96.7 / 711.9 | 26.8 / 95.8 / 694.1 |
| GQA-32q/4kv | 4096 / 32768 / 131072 | 86.3 / 113.4 / 448.0 | 21.5 / 99.4 / 372.5 | 26.3 / 112.8 / 375.0 |
| GQA-28q/4kv | 4096 / 32768 / 131072 | 25.0 / 113.2 / 401.5 | 22.9 / 112.2 / 403.3 | 56.0 / 116.8 / 404.7 |

## 2026-07-29 · A7 step 9b — the library reserve makes `--vram-budget` bind; peak-VRAM gate

Build: `make build` defaults · Qwen3-8B-Q8_0 · gate protocol.

**Budget adherence.** `own_peak` is this process's allocations since engine
init; the CUDA primary context (1680 MiB here) is listed separately because a
budget cannot cover memory that predates the baseline snapshot.

| `--vram-budget` | peak_used before | peak_used after |
|---:|---:|---:|
| off | 22590 | 22590 |
| 20000 | 22590 | 22590 |
| 16000 | **22584** (flag did nothing) | **19468** |
| 12000 | 15532 | **10740**, and the load now refuses |

**Decode is unaffected**, verified against a rebuilt parent in the same window
rather than against an older number:

| | tg128 | pp512 |
|---|---:|---:|
| parent (stashed, rebuilt) | 286.56 / 285.32 / 286.63 | 12584 / 12561 / 12490 |
| with 9b | 286.21 / 286.12 / 286.35 / 286.48 | 12524 / 12686 / 12660 / 12649 |

Clocks sampled during the run: 2902 MHz SM / 13801 MHz mem / 500 W.

Worth recording: an intermediate reading of **272–276 tok/s** appeared right
after a docker build and did not reproduce — four clean trials landed at 286.3.
Had I trusted it I would have reverted a correct change. Same lesson as G10,
different trigger (build load rather than a stale binary).

**Peak-VRAM gate.** `own_peak` measures **byte-identical across repeat runs**
(20716 MiB), which makes it a far better gate signal than any throughput
number, and being a delta from the install baseline it is immune to the 1.6 GB
run-to-run swing in absolute free VRAM. Pinned in `tests/perf_baseline.json`
(`metrics.memory_mb.own_peak_mb`) against the existing `vram_increase_pct: 10`
threshold — a field the file has carried since it was written and that nothing
read. Mutation-checked: pin at 18000 → `FAIL ... +15.46%`.

test-core 633/633, test-kv 57/57, test-quant 197/197, Degeneration +
EngineRelaunch 7/7. AUDIT B37–B39, G20.

---

## 2026-07-29 · Pre-size the speculative verify scratch — criterion 3 reads zero

Build: `make build` (default options) · same protocol · 3 trials.

| | tg128 | pp512 |
|---|---:|---:|
| baseline pin | 287.19 | 12406.87 |
| with the prewarm | **288.17 / 288.29 / 288.17** | **12632 / 12577 / 12653** |

+0.35% decode, +1.7% prefill — i.e. free.

Interposed run (`imp:interpose`, separate image), 15 requests, dense:

```
[alloc-interpose] steady state clean: 0 cudaMalloc, 0 cudaMallocAsync,
                  0 pinned-host allocations while serving
```

Sites resolved with `addr2line` rather than guessed, which corrected the
attribution in the entry below: the 64 MiB pair is
`GraphExecutor::ensure_chunk_capture_scratch` and the two unknowns are
`greedy_argmax_all` — so all nine belonged to the speculative verify path.

VRAM: the prewarm claims the chunk-capture scratch (2 × 64 MiB at ctx 32768)
at init instead of at first verify, and only when `speculative.capture` is on.
With capture off it costs nothing (`ctx_cap=-1` in the bench config). The
**#1103 regression check matters here**, because the prewarm competes with the
weight caches earlier than before — gpt-oss-20b-mxfp4 at `max_batch 8 / ctx
32768` still reports the sidecar and the NVFP4 cache accepted, decode
**416.18 tok/s**, prefill 18603.

Speculation verified live after the change: `[spec-capture] enabled
(ctx_cap=32768)` at init, `[spec] scratch prewarmed: chunk_cap=65
table_cap=2576`, `verify chunk graph cached` during serving.

test-core 633/633, test-kv 57/57, test-quant 197/197, test-compute 196/196,
DegenerationTest 5/5, spec/draft e2e 2/2. AUDIT B35.

---

## 2026-07-29 · T2 slot pool for the conditional graph loop — 238 → 9 allocations, decode +0.4%

Build: `make build` (default options) · Qwen3-8B-Q8_0 · same protocol as the
entry below · 3 trials.

| | tg128 | pp512 |
|---|---:|---:|
| baseline pin | 287.19 | 12406.87 |
| main (`cbe3d2b3`) | 284.99 | 12520 |
| with the slot pool | **288.14 / 288.67 / 288.07** | **12621 / 12578 / 12656** |

+0.4% decode against the pin, +1.7% prefill. Not claimed as a speedup — it is
within the day-to-day band, and the change removes ~17 driver round-trips per
burst, not per step. The point is that it costs nothing.

Criterion 3, measured with `-DIMP_ALLOC_INTERPOSE=ON` in a **separate image**
(`imp:interpose`, so the default image cannot become the perf baseline — G16),
15 requests through `imp-server` on the dense config:

```
before: 238 device allocations while serving
after:    9 device + 3 pinned, every one at "1 call"
```

The nine that remain are first-touch growth, not per-request traffic: five lazy
`ensure_spec_buffers_` buffers with three pinned twins, two 64 MiB
`chunk_eager_k_/v_` growth steps, and two unidentified sites (3 KiB, 580 KiB).

Pool cost on this config: 289 KiB device + 17 KiB pinned host for 4 slots.

Verification: `test-core` 633/633 (12 new `GraphSlotPool` tests, both mutation
probes caught — dropping the `stop_ids` advance in `carve_` fails the overlap
test, and a `release_` that never returns the slot fails three), `test-kv`
57/57, `ChunkedPrefill` 7/7, and `DegenerationTest` **5/5 with a model that
actually exists** — `SecondRequestNotCorrupt` is the one that exercises slot
reuse across bursts. AUDIT B33/B34.

---

## 2026-07-29 · Branch-vs-main gate measurement — the −3.5% was an instrumented binary

Build: `make build` (default options) · Qwen3-8B-Q8_0 · `--bench --bench-pp 512
--bench-reps 5 --max-tokens 128 --temperature 0 --prefill-chunk-size 0 --set
speculative.ngram=false` · 3 trials each, clocks verified during the run
(2917 MHz SM / 14001 MHz mem).

| build | tg128 | vs pin 287.19 | pp512 | vs pin 12406.87 |
|---|---:|---:|---:|---:|
| `main` (7d8d1366) | 284.99 / 285.44 / 284.83 | −0.7% | 12603 / 12520 / 12472 | +1.0% |
| this branch, HEAD | 286.75 / 286.50 / 286.28 | **−0.24%** | 12634 / 12526 / 12550 | **+1.2%** |

Both inside the 3% decode / 5% prefill gate; the branch is marginally *above*
`main` on decode.

The number that started this: the pre-push hook's `verify-fast` reported
**277.04 tok/s (−3.53%)** and four re-measurements reproduced it to within 0.3%
on healthy clocks. Bisecting the branch against `main` put every intermediate
commit at 286.4–286.8, including HEAD — i.e. the tree that "regressed" measured
clean the moment it was rebuilt. `verify-fast` does not rebuild, and the image
it inherited was the one built with `-DIMP_ALLOC_INTERPOSE=ON` for the
criterion-3 measurement: every `cudaMallocAsync`/`cudaFreeAsync` on the decode
path was passing through the `--wrap` shim and its `dladdr` lookup. That is the
cost of the instrumentation, measured by accident, and it is a fair answer to
"what does the interposer cost" — ~3% on decode, which is why it is off by
default. Recorded as AUDIT G16.

---

## 2026-07-29 · Build the weight caches before the KV pool — gpt-oss-20b 25 → 355 tok/s

`init_kv_cache` sized the KV pool from an ESTIMATE of the weight-cache demand
and allocated it first. On gpt-oss-20b-mxfp4 at server defaults the estimate
was ~1.6 GiB low, the caches took the difference out of the reserve, and the
card ended at **exactly 0 MiB free**.

**The three-point sweep that identified it** (fixed `--max-batch 8`, only
`runtime.max_seq_len` varied — so batch-scaled compute is held constant):

| max_seq_len | KV | free VRAM | 200 tokens |
|---:|---:|---:|---:|
| 131072 (auto) | 19 023 MiB | **0 MiB** | **7.85 s** |
| 32768 | 12 288 MiB | 1082 MiB | 0.58 s |
| 8192 | 3072 MiB | 10 737 MiB | 0.54 s |

Not batch-scaled compute — the card at 0 free, i.e. the WSL2/WDDM spill into
host memory that `VRAMAllocator`'s docstring names as the reason it exists.
1 GiB of headroom is enough to restore full speed.

**The fix**: the caches, whose demand is bounded by the model, are built
first; the KV pool — the elastic tier — then takes the *measured* residual
minus the allocator headroom. It can only shrink the pool relative to the
budget's projection, never grow it, so it cannot overcommit.

| gpt-oss-20b, `--max-batch 8`, auto context | before | after |
|---|---:|---:|
| 200 tokens | 7.85 s | **0.56 s** |
| effective decode | ~25 tok/s | **~355 tok/s** |
| KV pool | 25 364 blk / 19 023 MiB | 16 238 blk / 12 178 MiB |
| KV capacity | 405 824 tok | 259 808 tok |
| free VRAM | **0 MiB** | **1629 MiB** |

The clamp is silent where it is not needed: on all three A1.3 reference
configs it does not fire, and they end with 2710 / 5304 / 2600 MiB free.

**Perf gate, 3 trials, quiet host** (2917 MHz SM / 14001 MHz mem): pp512
median **12 408.00**, tg128 median **287.57** — against the pinned baseline of
12 406.87 / 287.19, i.e. +0.01% / +0.13%. On the pin.

`test-kv` 57/57, `test-core` 668/668, full `test-e2e` 114 passed with only the
pre-existing `MtpForwardTest` failure (AUDIT B5, unrelated and unchanged).

---

## 2026-07-29 · Size the T2 arena from exact demand — restores prefill graph capture on gpt-oss-20b

The engine arena acquires its Region when it is OPENED, so its capacity is
what reserves those bytes against everything that allocates later. It was a
64 MiB constant. `exec/workspace_sizes.{h,cpp}` now computes the exact demand
of the two migrated tenants from the model shape and config, and the arena
opens at that size.

**Verified functional repair.** gpt-oss-20b-mxfp4 at server defaults:

| | before | after |
|---|---|---|
| `nvfp4_dequant` (31.64 MiB) | `rejecting ... (0 MiB free, need 1630 MiB headroom)` | allocated from the arena |
| prefill graph capture | **disabled** — "M>1 fallback runs eager" | **enabled** — "graph-safe M>1 fallback; covers dense=2400, moe=72, cutlass=2304 cache entries" |
| arena demand | (constant 64 MiB) | mmvq 36.0 + nvfp4_dequant 31.6 → 76.1 MiB |

A 31 MiB workspace was failing on a 32 GiB card because the pre-dequant cache
build expands into free VRAM and got there first. Tier ownership is the fix:
the bytes are the arena's before anything else can take them.

**Latency: no improvement attributable to this change, stated plainly.**
120 tokens takes 4.72–5.30 s (median 4.86, 5 requests) against a 7.10–7.81 s
baseline — but an intermediate build with the rejection *still present*
already measured 4.87–5.30 s, so that delta is run-to-run variance on this
pathological config, not this commit. The dominant defect is untouched:
`03_kv_cache` still consumes every remaining byte (KV 25 380 blocks /
19 035 MiB / 406 080 tokens on a `--max-batch 8` server) and the card still
ends at 0.0 MiB free. That is the ordering problem (A7 6.4/6.5), still open.

**Sizing gotcha the measurement caught.** The first attempt computed 22.5 MiB
where 31.64 was needed: the demand runs BEFORE the weight upload, and gpt-oss'
experts arrive as `expert_gate_up_packed_blocks` — a 4D U8 slot the upload
consumes — so a tensor scan cannot see the real dequant target. It is one
expert's FUSED gate_up, `2*expert_d_ff x d_model`, which the config carries.
Deriving it from the config makes the reservation independent of when it runs.

`test-kv` 57/57, `test-core` 668/668, 20/20 across Degeneration +
PrefixCacheE2E + ChunkedPrefill + LlmCompressorE2E.

---

## 2026-07-29 · Own the MoE SfAtom slabs — a real leak, not the B5 one

`pre_dequant_phase3_moe.cu` allocated one SfAtom slab per (layer, projection)
on the native NVFP4 MoE path and never stored the base pointer, while handing
out its slices as `sf_borrowed=true` — which is exactly the flag that tells
teardown to skip them. Both that site and its gpt-oss twin now register in
`WeightCaches::owned_sf_slabs` and are freed through `VRAMAllocator`.

The twin previously registered in `Model::gpu_allocations_`, which is freed
with `cudaFreeAsync` (#834) although the allocation is a plain `cudaMalloc` —
so the obvious fix would have propagated an API mismatch. Fixed in the same
commit.

**Does not close AUDIT B5.** The full `test-e2e` run still fails
`MtpForwardTest` at a byte-identical `9.12 GiB free`, so the ~15 GiB of
cross-teardown retention has another source. Recorded rather than assumed.

Verified: `test-kv` 57/57, `test-core` 668/668, `DegenerationTest` 5/5,
`LlmCompressorE2E` 2/2 run (2 skipped for absent models) — the native-NVFP4
path this touches — and Qwen3-Coder-30B-A3B generates coherent prose.
Teardown ordering checked: `executor_` (engine.h:330) is destroyed before
`vram_alloc_` (engine.h:299), so the free path's allocator is still alive.

---

## 2026-07-29 · Gate the grouped-3x NVFP4 prewarm on MoE — −512 MiB resident on dense/vision

`gemm_grouped_3x_nvfp4_prewarm()` ran before any model-type check, gated only
on `cutlass_grouped_3x_nvfp4_available()` — an sm_120 *capability* query. It
reserves 1 MiB staging + 512 MiB CUTLASS workspace so the lazy
`ensure_workspace()` inside the grouped NVFP4 GEMM can never fire under stream
capture. Every entry point into that GEMM is in `exec/executor_forward_moe*.cu`,
so a model without experts cannot reach it and was paying for a path it never
takes.

Measured, `01_prewarm_gemm` checkpoint:

| config | before | after |
|---|---:|---:|
| dense Qwen3-4B Q8_0 | 740 MiB | **228 MiB** |
| MoE Qwen3-Coder-30B-A3B NVFP4 | 740 MiB | 740 MiB (unchanged) |

The 512 MiB delta is exactly `ensure_workspace(512 MiB)`. (The 740 baseline is
A1.4's 676 plus step 4a's 64 MiB arena, so this also closes the last of that
checkpoint's unattributed bytes: 512 + 1 + 64 cuBLASLt + 32 bench scratch + 64
arena + ~67 cuBLAS handle internals.)

Correctness: `test-kv` 57/57, `test-core` 668/668, and 18/18 across
`DegenerationTest` + `PrefixCacheE2ETest` + `ChunkedPrefillTest` with
`IMP_TEST_MODEL` set. The MoE path — the one that still takes the prewarm —
generates coherent code at 384 tok/s on Qwen3-Coder-30B.

Perf, 3 trials on the same noisy host as the entries below: pp512 median
12035.65, tg128 median **277.21** — indistinguishable from the parent's 277.84
measured in the same window. No mechanism by which removing an unused
allocation could cost decode; measured to confirm.

---

## 2026-07-29 · Memory architecture A7 step 4a (engine-persistent arena) — init-only, in band

The T2 arena is now opened by `Engine::init` (64 MiB, provisional) and the
MMVQ GEMV scratch is its first tenant. Init-path only; no hot-path code
changed. Measured in the same noisy window as step 3.3/3.4: pp512 11574.97,
tg128 274.42 — inside the 272-277 band the host was showing all evening, and
there is no mechanism by which moving a fixed scratch buffer from a
`cudaMalloc` to an arena slab could cost decode.

Two measurements that mattered more than the throughput:

- **Bench config** (`max_tokens=896`): prewarm takes 23.62 MiB from the arena,
  high-water 23.62 of 64 MiB, no fallback, no hot-path grow.
- **Server config** (`max_tokens=4096`): the same formula wants **108 MiB**.
  The arena cannot supply it, the tenant falls back to a direct allocation
  with a WARN, and the model generates correctly. Without that fallback this
  would have been a broken GGUF server path — the reason D13 exists.

`test-kv` 57/57, `test-core` 668/668.

---

## 2026-07-29 · Memory architecture A7 step 3.3/3.4 (sequences own their blocks) — no regression detected

`KVCacheManager::seq_blocks_` now stores `BlockRef` per positional slot
instead of `int`. `block_table()` still returns `const vector<int>&`, derived
and rebuilt lazily on mutation — so there is one O(table) rebuild per appended
block (once per `block_size` decode steps), which is the only thing here that
could plausibly cost anything.

Back-to-back A/B against a rebuilt parent, 3 trials each:

| arm | pp512 (median) | tg128 (median) |
|---|---:|---:|
| parent (step 3.2) | 11646.31 | 272.48 |
| change (step 3.3/3.4) | 11924.59 | 276.27 |

Medians favour the change (+2.4% prefill, +1.4% decode), which is not a real
speedup — **the host was noisy** (the operator was streaming on the same GPU):
within-arm spread reached 6% (change arm tg128 276.28/276.27/260.41, parent
269.14/272.48/272.93). The supportable claim is **no regression detected**;
nothing finer than that is measurable in this window, and the absolute level
(~272-276 vs the 285.69 measured on a quiet host earlier the same day) is host
state, not code. Re-measure on a quiet host before pinning anything.

Correctness: `test-kv` 57/57, `test-core` 668/668, and with `IMP_TEST_MODEL`
set the e2e set 18/18 — `PrefixCacheE2ETest` 4/4 (token-identity),
`DegenerationTest` 5/5, `ChunkedPrefillTest` 7/7, plus
`KVCacheManagerTest.PersistedCacheFingerprintGate`, which covers the
save/load path whose `LoadEntry` now carries an owning reference.

---

## 2026-07-29 · Memory architecture A7 step 3.2 (prefix cache owns its blocks) — neutral

The cached LRU now holds its own `BlockRef` per entry; `free_sequence()`
transfers the sequence's reference to it instead of skipping the free and
letting the block survive at refcount 1. Same aggregate pool state, real
ownership.

The changed paths are NOT reachable from `imp-cli --bench` (`use_prefix_caching`
is 0 unless `--prefix-caching` is passed), so the expectation was exact
neutrality. Measured anyway, and the first reading looked like a −2.8% decode
regression with < 0.04% variance across three trials — stable enough to be
believable.

It was host state. Back-to-back A/B (stash the change, rebuild the parent,
bench both in the same window):

| arm | pp512 (median) | tg128 (median) |
|---|---:|---:|
| step 3.1 (parent), measured 40 min earlier | 12396.02 | 285.69 |
| **step 3.1 (parent), measured now** | **12056.40** | **277.84** |
| **step 3.2 (change), measured now** | **12088.58** | **277.60** |

Change effect: **−0.09% decode, +0.27% prefill** — noise. The 40-minute-old
comparison would have reported −2.8% and sent me hunting a regression that did
not exist. The depression was the operator streaming on the same GPU, which
`nvidia-smi` does not attribute (same class as #526 / #1018).

Correctness on the 3.2 build: `test-kv` 57/57, `test-core` 668/668
(`KVCacheManagerTest` 48/48 incl. `LeakUnderSustainedChurn`), `PrefixEquivTest`
10/10, `DegenerationTest` 5/5, and — with `IMP_TEST_MODEL` set, without which
they silently skip — `PrefixCacheE2ETest` **4/4**, including
`FreshVsPrefixHitTokenEqual` and `PrefixCacheMatchesNoCacheBaseline`, the two
that assert token-identity between a cache hit and a fresh run.

---

## 2026-07-28 · Memory architecture A7 step 3.1 (KV block ids → BlockPool) — decode neutral

`KVCache`'s block free list and per-block refcounts move into `BlockPool`
(id-space-only mode; the memory stays in `KVCache` because the layout is
layer-major — see MEMORY_ARCHITECTURE D10). This one IS on the hot path:
`BlockPool::acquire()` takes a mutex where the raw free list did not. Blocks
are appended once per `block_size` decode steps, so the expectation was
"unmeasurable"; measured to confirm rather than assumed.

Same harness/settings as below, 3 trials — pp512 12339.10 / 12466.85 /
12396.02, tg128 286.11 / 285.66 / 285.69. Medians **12396.02 / 285.69**, i.e.
−0.09% prefill / −0.52% decode vs the 2026-07-26 pin, and slightly *above* the
steps 0-2a measurement (12354.01 / 284.29). The lock costs nothing measurable.

Correctness: `test-kv` 57/57, `test-core` 668/668, and the KV-sensitive e2e
subset (degeneration + continuous batching + prefix-cache + chunked prefill)
14/14 — all with `--gpus all`.

**Pre-existing failure found and cleared, not caused here:**
`MtpForwardTest.DraftStepProducesValidToken` fails in the full `test-e2e`
binary (passes in isolation). A baseline build from the pre-step-3 commit
fails identically with a byte-identical `9.12 GiB free` — engine teardown does
not return ~15 GiB before the next test allocates. AUDIT B5; belongs to step 6.

---

## 2026-07-28 · Memory architecture A7 step 2b (shadow plan) — init-only, neutral

`plan_memory()` now runs next to `compute_vram_budget()` in
`Engine::init_kv_cache` and logs the comparison. Computed, never applied: one
`IMP_LOG_INFO` on the init path, no hot-path code. Same harness/settings as the
entry below, 2 trials: pp512 12438.95 / 12375.17, tg128 284.92 / 284.73 —
indistinguishable from the steps 0-2a numbers (12354.01 / 284.29). 614 CPU
tests green.

**What it found** (dense server default, both sides fed the same demand
figures): the live pass hands KV **4096 blocks / 4608 MiB**, the plan takes
**2048 / 2304 MiB**. `vram_budget.cpp:457` sets
`target_blocks = needed_blocks * 2`, so half the pool is unreachable by any
request the server accepts. Harmless on this config (14 GiB free either way),
not harmless where the surplus is drawn from the headroom the pre-dequant
caches compete for — which is #1100 and #1103. Details in
docs/MEMORY_ARCHITECTURE.md B1.

---

## 2026-07-28 · Memory architecture A7 steps 0-2a — hot path untouched, decode/prefill neutral

Three additive commits (Backend + phase guard + I1 gate; arena/block pool/
scratch stack/stable spans; `plan_memory()`), plus the deletion of the dead
`src/core/allocator.{h,cpp}`. **Nothing in the engine calls any of it yet** —
verified: no file outside `src/memory/` includes `backend.h`, `arena.h`,
`block_pool.h`, `scratch_stack.h`, `span.h` or `plan.h`. The only linked-in
change to an existing path is that `imp` no longer compiles two unreferenced
TUs.

Gate-matched harness (Qwen3-8B-Q8_0, `--bench-pp 512 --bench-reps 5
--max-tokens 128 --prefill-chunk-size 0 --set speculative.ngram=false`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, 3 trials, GPU idle before the run, healthy
under load at 2917 MHz SM / 14001 MHz mem):

| metric | baseline (`tests/perf_baseline.json`, pinned 2026-07-26) | now (median of 3) | Δ |
|---|---:|---:|---:|
| pp512 | 12406.87 | 12354.01 | −0.43% |
| tg128 | 287.19 | 284.29 | −1.01% |

Trials — pp512: 12311.00 / 12354.01 / 12405.93 · tg128: 284.29 / 284.13 /
285.07. Both inside the CI gate (5% prefill / 3% decode). The decode −1.01%
is at this box's noise floor rather than a regression: the commits add no
call sites to the forward pass, and this host has documented intra-minute
decode volatility (#999) and whole-day 8-15% depression (#526). Baseline not
re-pinned — nothing intentionally moved perf.

CPU lane: 608 tests green (`test-core`, no GPU). Gates: `File size` OK,
new `Alloc sites` gate OK at 78 files / 713 sites (down from 79 / 717).

---

## 2026-07-17 · CUDA-graph RAII owners (WI-3) — decode neutral

`CudaGraph`/`CudaGraphExec` move-only owners in core/cuda_raii.h; adopted by
CudaGraphCapture, CudaGraphConditionalRunner, SpecVerifyGraph and the
spec-capture locals — every manual `cudaGraphDestroy`/`cudaGraphExecDestroy`
+ null-out pair replaced by reset()/move, throw paths structurally safe.
Semantics preserved 1:1 (exec-update fast path, drop_graph_keep_exec,
mem-trim-on-reset). Validation: GPU suite 0 fail, capture/green-ctx tests
11/11, DegenerationTest 5/5, verify-fast OK. Decode (same harness as
baseline, 5 trials, spec-OFF Coder-30B): tg256 402.59 -> 402.92 (+0.08%,
noise). Note: the "Engine teardown: cleared a leaked CUDA error (graph
update constraint)" WARN in the Degeneration battery is PRE-EXISTING
(reproduced on unmodified main, same day) — the ExecUpdate->reinstantiate
fallback has always left the sticky error for the teardown net; candidate
one-line follow-up: clear it at the fallback site.

## 2026-07-17 · Post-launch error checks (399 sites) + KV prefix-hash double-free fix — decode neutral

Hardening WI-1/WI-2 (branch hardening/launch-checks-and-kv-churn, baseline
[`docs/archive/DISPATCH_BASELINE_2026_07_17.md`](https://github.com/kekzl/imp/blob/5b5b64862fa5e9ad3295e15b5a570d521cccffbf/docs/archive/DISPATCH_BASELINE_2026_07_17.md)):
`IMP_CUDA_CHECK_LAUNCH()` (cudaPeekAtLastError — logs at the launch site, does
NOT clear, downstream propagation unchanged) after 399 previously-unchecked
kernel launches in 82 .cu files, plus the KVCacheManager stale-prefix-hash
double-free fix (below). Perf gate, same harness as the Phase-0 baseline
(median of 5 isolated trials, spec-OFF, healthy clocks sampled 2902/13801):

```
docker run --rm --gpus all -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -v $HOME/models:/models imp:test \
  imp-cli --model /models/Qwen3-Coder-30B-A3B-Instruct-FP4 --bench --bench-pp 512 --bench-reps 10 \
  --set speculative.ngram=false
```

| Metric | Baseline (same day) | After | Δ |
|---|---|---|---|
| tg256 @pp512 (graphs ON) | 402.59 | 402.90 | **+0.08% (noise)** |
| pp512 | 19,739 | 20,304 | within restart variance |

No-graphs decode (informational, no before-arm — debug path only): 118.8/126.7/122.1
tok/s over 3 trials; theoretical check overhead <0.1 ms on an 8.4 ms wall step.

**KV double-free root cause** (found by the new `LeakUnderSustainedChurn` test —
free-count exceeded pool size, 34>32): `rollback()` and
`rollback_partial_allocation()` freed hash-REGISTERED blocks to ref 0 without
erasing `block_hash_to_id_`/`block_id_to_hash_`; a later same-prefix
`allocate_blocks_with_prefix` hit the stale entry, took the "actively
referenced — share it" branch and `inc_ref`'d a block sitting in the free
list → the next free pushed it into the free list a second time. Production
trigger: KV-pool pressure during prefix-cache allocation (scheduler
`prefill_allocate_kv_blocks_` → partial-rollback → client retries same
prefix) = silent cross-request KV corruption. Fix:
`free_block_dropping_stale_hash()` in both rollback paths (erase hash entries
when the free drops ref to 0; shared blocks keep their entry) + a loud WARN
guard in the reuse path that treats a ref==0 non-cached hash hit as a miss.
Validation: 45/45 KVCacheManager tests (incl. 200-cycle churn), PrefixCacheE2E
4/4 with Qwen3-4B Q8_0, full GPU suite 0 failures.

## 2026-07-07 · Token-tiled FP8 split-K decode attention (hd=128) — long-ctx decode +51%

`paged_attention_splitk_fp8_pipeline_kernel` was the top GPU-time consumer at
long ctx (70% of decode wall @16k, PERF_LOG 06-18) and latency-bound at ~10%
DRAM: the inner loop commits V[t]+K[t+1] in one cp.async group, so every token
serially waits a global->smem round trip. Replaced (hd=128, block_size % 16 == 0,
knob `attention.fp8_tile`) by a token-tiled kernel: bulk cp.async of whole
16-token KV chunks (double-buffered per warp), 16 parallel QK dots, one
tile-wise online-softmax step, plus a wave-quantization-aware split count (the
tile kernel is smem-capped at 1 block/SM; the shared heuristic left a ~2.07-wave
grid with a near-idle third wave).

ncu @16k, Qwen3-Coder-30B-A3B-FP4 (FP8 KV), deterministic kernel time x30:
99.98 us -> 69.3 us (tiling) -> **51.5 us (-48.5%)** with wave-aware splits;
DRAM 9.6 -> 18.9%, long-scoreboard stall 4.7 -> 1.9.

e2e decode (graphs ON, 3 trials x 3 reps, clocks healthy 2932/13801):

| ctx | pipeline | tile | delta |
|---|---|---|---|
| 512 | 342.2 | 395.3 | +15.5% |
| 4096 | 267.2 | 339.6 | +27.1% |
| 16384 | 157.1 | 237.4 | **+51.1%** |

(The 06-18 "split-K knob = 0.00 e2e" refutation measured split-count changes on
the old latency-bound kernel; the kernel itself was on the critical path after
all — halving its time moves short-ctx decode too.)

Verified: test-attention + test-kv green (SplitKConsistency covers the new
kernel), degen_suite 22/0 vs the live server, needle recall @14.3k tokens PASS,
stderr clean. Remaining headroom: kernel is L2-bound at ~19% DRAM; GQA batching
(one block computes all 8 q-heads per kv-head, /8 L2 traffic) is the next lever.

---

## 2026-06-24 · CORRECTION — the "concurrency cliff" was a harness artifact

The Phase-7 baseline below (c=16 TTFT 1443 ms, c=64 17376 ms) and the
"concurrency-prefill cliff" it spawned were **wrong** — they measured the Python
*client*, not the server. The threaded harness parsed N concurrent SSE streams in
Python threads; at 16+ streams the GIL serializes the per-token JSON parsing, so
the reported TTFT/ITL was the client's parsing throughput. Re-measured by driving
each request with a separate **`curl` OS process** (true parallelism, no shared
interpreter; TTFT = curl `time_total` for a `max_tokens=1` request = prefill + one
decode = time to first content token):

| concurrency | TTFT p50 (TRUE, curl) | old threaded harness | inflation |
|---|---|---|---|
| 1  |   37 ms |   225 ms | 6× |
| 4  |   98 ms |   261 ms | 2.7× |
| 16 |  237 ms |  1443 ms | 6× |
| 64 |  905 ms | 17376 ms | **19×** |

Prompt cache cold→warm (max_tokens=1): **207.7 → 28.9 ms = 7.2×** (the threaded
harness's 1.67× was also GIL-depressed). Single-stream ITL is **~4.6 ms**, not the
36 ms the threaded harness reported — even c=1 was client-bound.

**Conclusion:** imp's server concurrency is GOOD — c=16 TTFT ~237 ms, c=64 ~905 ms
on one RTX 5090 with a shared cached prefix. There is NO cliff. The earlier
"prefill serialization / eager-dispatch" root-cause stands as a *modest, optional*
lever (c=64's ~900 ms is ~64 cache-hit prefills at ~8 ms each + a decode step —
batching the prefills could shave it) but it is NOT urgent and NOT a defect. The
flagship optimization is **deprioritized**. The harness (`tools/agent_bench.py`)
was rewritten to use curl-process concurrency; the numbers above are the real
baseline. ITL still grows with concurrency (c=1 4.6 ms → c=64 ~594 ms) — that is
the normal batched-decode latency↔throughput trade, working as intended.

Lesson: never measure server concurrency with a GIL-bound single-process client.

---

## 2026-06-24 · Concurrency cliff — profiled root cause (corrects earlier note)

**Method:** env-gated per-step instrumentation (`IMP_PROFILE_STEPS`, reverted —
not committed) logging prefill/decode batch size + wall (with a stream sync, so
absolute ms are inflated; ratios/cadence are the signal). Qwen3-4B-2507-Q8_0,
16 concurrent requests sharing a warm ~3367-tok cached prefix, max_tokens=40.

**Measured cadence (one c=16 burst):**
- Prefill: a few requests prefill individually (~70–167 ms each, first is cold)
  as they arrive staggered, then a batch of 14 prefills in ONE step at
  **28.9 ms/req** — i.e. **batched prefill is ~3× cheaper per request than
  single prefills** (same-cycle arrivals amortize the per-step setup).
- Decode steady state: **batch-15 decode ≈ 200 ms/step** vs batch-1 ≈ 130 ms
  (sync-inflated; harness-real ≈ 188 ms vs 36 ms). So 15× the sequences for
  ~1.5× (sync) / ~5× (real) the step time → **decode batches POSITIVELY**
  (≈3× aggregate token throughput at c=15). The high *per-sequence* ITL under
  load is the normal latency↔throughput trade of batching, not a bug.

**Corrected diagnosis:** the earlier entry's "decode is the cliff" intuition was
wrong, and "all prefills serialize" was only half right. Decode scales fine. The
real reducible cost is the **per-request prefill fixed overhead**: a cache-hit
prefill of ~12 uncached tokens still costs ~30–70 ms of GPU time (should be a few
ms), which only amortizes when many requests land in the same scheduler cycle.
Staggered real-agent arrivals each pay it → TTFT grows under concurrency.

**Next lever (focused follow-up):** nsys a single cache-hit prefill (no profiling
sync) to attribute the 30–70 ms — suspects: prefill runs eager (no CUDA-graph
capture, `executor_workspace_buffers.cu:923` notes graph capture disabled when
the largest NVFP4 weight exceeds the 512 MiB workspace cap), per-prefill
workspace `ensure_*`, green-context reconfig, metadata upload. Reducing it (or a
graph-captured cache-hit prefill fast path) directly lowers TTFT under load
without touching decode or the −2% single-stream gate. Deep but well-scoped.

---

## 2026-06-24 · Phase 5b — deterministic mode validation (existing feature)

**Feature:** opt-in ordered MoE reduction via `--set runtime.deterministic=true`
(or `IMP_DETERMINISTIC=1`) — already implemented (`moe_routing.cu` deterministic
kernels, wired through `deterministic_gemm`). No code change; this is a validation.

**Protocol:** Qwen3-30B-A3B-NVFP4-Modelopt (MoE), greedy (temp=0, seed=1),
max_tokens=220, same prompt, server single-stream (batch-1), md5 of response.

| mode | result |
|---|---|
| OFF | warmup run + steady runs diverge in length/hash (run1 965 vs runs2-5 1000) |
| **ON** | warmup differs (cold), **runs 1-5 bit-identical** (md5 d25564…, len 980) |

**Reading:** deterministic mode delivers ≥5-run bit-identical steady-state output
(Phase-5b acceptance met). Caveat: the FIRST request after model load is not
reproducible even with the flag ON (cold cuBLAS-algo / graph-capture / workspace
warmup) — discard one warmup turn for bit-exact reproduction. Per-request
determinism is a **non-goal**: MoE kernel selection is global per launch, so
det + non-det requests can't co-batch under continuous batching. Throughput cost
is in the single-block deterministic permute (cheap at decode/batch-1, severe at
large-batch prefill per the code comments) — keep it opt-in, server-flag only.

---

## 2026-06-24 · Phase 7 — agent benchmark harness baseline

**Build:** `feat/agentic-server-hardening` @ Phase 6 (commit 27b08582), CUDA 13.3, `imp:test`.
**Tool:** `tools/agent_bench.py` (stdlib; streaming SSE, threaded concurrency).
**Server:** `imp-server --model Qwen3-4B-Instruct-2507-Q8_0.gguf` (defaults: prefix_cache ON,
max_batch_size auto→29, KV 8803 blocks / 140848 tokens, max-concurrent 64). Single RTX 5090.
**Protocol:** static prefix ~3367 tok (cache_prompt pinned) + short dynamic suffix, max_tokens=64,
2 warmup turns discarded, n = max(4×concurrency, 8) streamed requests per level.

### Prompt-cache TTFT (single stream)
| | TTFT |
|---|---|
| cold (fresh prefix, cached=0) | 370.8 ms |
| warm (cached=4528/4541) | 221.8 ms |
| **speedup** | **1.67×** (streaming, 3367-tok prefix) |

Non-stream control probe at 4541-tok prefix: cold 0.406 s (cached=0) → warm 0.068 s
(cached=4528) = **6.0×**. Cache sharing verified under 8-way concurrency: every concurrent
request reports `cached=4512/4524` (shared, not recomputed).

### TTFT / ITL under concurrency (ms)
| concurrency | TTFT p50 | p90 | p99 | ITL p50 | ITL p99 |
|---|---|---|---|---|---|
| 1  |   225.3 |   230.5 |   234.2 |  36.3 |  36.8 |
| 4  |   261.3 |   270.1 |   270.6 |  24.1 |  39.9 |
| 16 |  1443.1 |  1455.1 |  1458.2 | 188.2 | 190.6 |
| 64 | 17375.9 | 32301.4 | 32726.6 | 289.1 | 293.7 |

### Reading
- **Real streaming confirmed:** TTFT (225 ms) ≪ E2E — first token bounded by prefill, not full
  generation. (Phase-1 streaming was already CLOSED per the scout audit.)
- **Prompt caching is the headline agentic win:** 1.67–6× lower TTFT for a shared static prefix,
  shared correctly across concurrent requests.
- **Concurrency frontier (open optimization target):** TTFT is excellent at c≤4 (225→261 ms) but
  degrades sharply at c≥16 (1.4 s) and c=64 (17 s p50), even though the shared prefix is cached
  and KV/batch capacity are not exhausted (16 < batch 29, KV fits). The cost is in prefill
  admission/scheduling under concurrency, not KV or cache. This is the #1 lever for "fastest
  agentic server under load" — flagged for a dedicated continuous-batching/prefill-pipelining
  investigation. Not a regression (no prior agent baseline existed); this entry IS the baseline.

  **Root cause (diagnosed):** `Engine::step()` runs *all* prefills in the batch sequentially
  (`step_prefill` loops `step_prefill_one` per request, `engine_scheduler.cpp:367-368`) and only
  *then* runs one decode step (`engine_scheduler.cpp:75-85`). Decode produces the first token, so
  every concurrent request's first token waits for the **entire** prefill batch to finish. With
  16 cache-hit requests the prefill work per request is tiny (~12 uncached tokens) but each is a
  separate non-graph forward with ~90 ms fixed overhead → 16×90 ms ≈ the observed 1443 ms (note
  p50≈p90≈p99: they all unblock together). Two candidate fixes, both non-trivial: (a) ragged
  *batched* prefill — one forward over the whole prefill batch (proper fix, deep: ragged attention
  + chunked-prefill + graph interplay); (b) interleave decode between prefills / cap prefills per
  step (cheaper, latency-fairness trade). A per-step prefill-*count* cap would not touch single-
  stream pp/tg (batch size 1), so the −2% throughput gate is not at risk — but the win is bounded
  by the per-prefill fixed overhead, so (a) is the real lever. Deferred to a profiling-led effort.

### Gate status
- Decode/prefill throughput: untouched by Phases N1/5a/6 (host-side + KV-persist only) — no
  hot-path kernel change, `−2%` throughput gate not at risk.
- TTFT p50 @ c≤4 is bounded by prefill, not E2E (Phase-1 acceptance).
- Warm-cache TTFT < cold-cache TTFT by a clear margin (Phase-2 acceptance).

---

## 2026-06-24 · Soundness & hardening audit (audit/soundness-hardening)

Model: Qwen3-Coder-30B-A3B NVFP4, CUDA 13.3, `imp-cli --bench`, 7 reps/run, 2 cold
restarts. Decode tg256 is the gate signal (prefill pp512 carries the ±2.6× cuBLAS
restart variance). GPU verified free + warm-clocked. Full ledger: AUDIT.md (pass 2),
docs/archive/AUDIT_REPORT.md.

### Phase-0 baseline → post-fix (all soundness fixes)
| shape | baseline | post-fix | gate (3% band) |
|---|---|---|---|
| tg256 @ pp512  | 341.6 | 342.2 | ≥ 331.4 ✓ |
| tg256 @ pp2048 | 322.0 | 321.7 | ≥ 312.4 ✓ |
| tg256 @ pp4096 | 266.4 | 266.2 | ≥ 258.4 ✓ |

Decode gate **HELD** at every step. Build GREEN · GPU suite 0 failures (1266 tests).

### F-A2 bounded decode-burst (tg256 @ pp512, non-deterministic mode)
| runtime.decode_burst | tok/s |
|---|---|
| 128 (new default) | 341.1 |
| 256 | 342.5 |
| 0 (unbounded, legacy) | 342.1 |

Bounding the non-streaming decode loop for cancel-responsiveness costs ~0
(`burst_rearm` makes relaunch nearly free). Determinism gate: in `deterministic`
mode the loop stays unbounded → greedy byte-identical across fresh processes (the
unbounded fully-on-device loop is the only greedy-reproducible decode path).

---

## 2026-06-25 — NVFP4-MoE decode occupancy/BW campaign → PHASE-1 STOP (ground truth stale, re-anchored)

**Commit:** `aa05c518` (main, post #784 gemv split + #785 CI). **Model:** `/models/Qwen3-30B-A3B-NVFP4-Modelopt`, cell `nvfp4-moe | tg256`. **Decision: do NOT edit — the §0 dispatch ground truth is stale; the named in-scope targets are not on this model's decode hot path.** Per dispatch §1.2 (>20% deviation ⇒ STOP & re-anchor) and §4 anti-cheat (no forced micro-opts, no out-of-scope kernel touches).

### Method
Clean Release build (sm_120a). GPU free, warm (mem 13801 MHz, SM ~2775). Re-roofline of the one cell via `tools/roofline/roofline measure --models nvfp4-moe --shapes tg256` (run `aa05c518_20260625_020221`, ncu full kernel-replay). Warm tg256 baseline: **328.7 tok/s** (7 reps), pp512 26.1k tok/s.

### Fresh ncu (refutes §0)
| kernel (decode hot) | time% | GB/s (% of 1792) | occ% |
|---|--:|--:|--:|
| `paged_attention_splitk_fp8_pipeline_kernel<128>` | 17.9 | 16 (1%) | **29** |
| `paged_attention_reduce_kernel` | 4.1 | 36 | 8 |
| `gemv_nvfp4_moe_gate_up_mr<8>` | 13.2 | 893 (50%) | 82 |
| `gemv_nvfp4_multirow_fp32<8>` | 12.3 | 1357 (76%) | 71 |
| `gemv_nvfp4_moe_swiglu_mr<8>` | 12.3 | 480 (27%) | 85 |
| `gemv_nvfp4_residual` | 6.9 | 578 | 42 |
| `gemv_nvfp4_qkv_fused` | 6.0 | 732 | 47 |

### Why the §0 limiters are refuted
- **P1 (attn_decode 12% occ, `num_splits` too conservative) — REFUTED.** No nvfp4 attention kernel is launched at all for this model. Since the KV-fp8 auto-default for Qwen3 MoE, decode attention runs through `paged_attention_splitk_fp8_pipeline_kernel` (attention_paged_**fp8**.cu, OUT of the dispatch's editable scope) at **29% occ** with split-K already active (the reduce kernel is present). Editing `attention_paged_nvfp4.cu` / `compute_splitk_splits` cannot move this cell — that path is dead code here. (Grid math for the nvfp4 path would have given `num_splits=11` ⇒ 352 CTAs anyway; the 12% figure was a 1-block/SM register-bound reading of a kernel that no longer runs.)
- **P2 (gemv_nvfp4 37% peak, not saturating, occupancy headroom) — REFUTED.** The gemv kernels run at **71–85% occ** and **480–1357 GB/s (27–76% peak)**; `multirow_fp32` already hits 76% of peak BW. There is no occupancy headroom and no single "663 GB/s @ 65% occ" kernel. The #784 split + prior multirow work moved this well past the §0 snapshot.

### Remaining real lever (out of named scope — needs a re-scope decision)
The least-saturated hot kernel is `gemv_nvfp4_moe_swiglu_mr` (12.3% time, **85% occ but only 27% peak BW** → compute/latency-bound, not occupancy- or BW-starved) in `src/quant/nvfp4_gemv_moe.cu`. The attention path, if pursued, is `attention_paged_fp8.cu`. Both are outside the dispatch's stated editable scope (`attention_paged_nvfp4.cu`, `gemv_nvfp4_kpar`). No edit made; awaiting a re-scoped dispatch.

Roofline history: `tools/roofline/history/runs/aa05c518_20260625_020221.json`.

### Re-scope → H1 (nvfp4_gemv_moe.cu swiglu_mr): REFUTED, reverted

Owner re-scoped to the least-saturated hot kernel, `gemv_nvfp4_moe_swiglu_mr_kernel`
(12.3% of decode kernel-time, 85% occ, only 27% peak BW — the down-projection GEMV
with SwiGLU fused on the input).

**ncu limiter (confirmed before edit):** latency-bound, neither saturated (Compute
47% / DRAM 30%); highest-utilized pipe by executed instructions = **XU 43%** (the
`expf`/division in `silu(gate)*up`), top stall = short-scoreboard (~37%, SFU/smem
latency). Root cause: `silu(gate[k])*up[k]` is recomputed once **per output row**
(NR=8 warps/block each recompute the same activation).

**H1 (bit-exact):** compute `act[k]=silu(gate[k])*up[k]` once per block into shared
memory, all NR warps read it. Same float expression + FMA order ⇒ byte-identical.

**Gates:** determinism byte-identical (post greedy token-seq == pre, self-deterministic);
test-quant 187/187, test-moe-gdn 106/106. Correctness perfect.

**Perf — REFUTED.** ncu kernel duration pre **12.8–13.1 µs → post 14.1–14.4 µs (≈ +10%
SLOWER)**: Compute dropped (47%→36%, redundant exp removed) but Memory rose (34%→44%,
smem round-trip) and the `__syncthreads` barrier **serializes the fill phase, exposing
latency that 85% occupancy already hid** across warps. e2e tg256 (imp:preedit vs post,
3 cold restarts × 7 reps, warm 2917 MHz / 14001 MHz): pre median **328.9** / post
**327.8** = **−0.34% (noise)**.

**Why e2e didn't move (structural):** a +10% kernel-time change on a "12.3%" kernel
produced only −0.34% e2e — i.e. swiglu_mr largely **overlaps under the async CUDA-graph
decode loop (off critical path)**; the ncu time-share overstates its wall-clock weight
(same lesson as the spec-decode split-K finding). Combined with P2 (gemv already
71–85% occ, multirow at 76% peak BW), **no single in-scope MoE-FFN kernel lever moves
nvfp4-moe|tg256 ≥6%** — the cell is at/near its structural decode ceiling at batch 1.
Change reverted; the high-occupancy per-row recompute is the better design here.

**Decision:** STOP with a documented negative result (dispatch §5). Theoretical
remaining lever (low prior given the overlap evidence): `gemv_nvfp4_moe_gate_up_mr`
at 50% peak BW — but the swiglu A/B shows kernel-time changes in this FFN don't
propagate to tg256, so it is unlikely to clear the gate without a structural (cross-
kernel / graph-level) change, which is out of this dispatch's scope.

### nsys re-measure + H2 (unfuse swiglu decode): SHIPPED +2.6%

The H1 e2e A/B (kernel +10% slower → only −0.34% e2e) had suggested swiglu_mr was
off the critical path. **nsys (`cuda_gpu_kern_sum`, --no-cuda-graphs) refutes that** —
true decode wall-clock shares (no ncu-replay distortion):

| Time% | kernel |
|------:|--------|
| 18.1 | gemv_nvfp4_moe_gate_up_mr |
| 17.0 | paged_attention_splitk_fp8_pipeline |
| **15.5** | gemv_nvfp4_moe_swiglu_mr |
| 8.5 | gemv_nvfp4_qkv_fused · 8.0 residual · 5.1 topk_gating · … |

swiglu_mr is genuinely **15.5% of decode wall-clock and on the critical path** — H1
failed specifically because the `__syncthreads` barrier cost more than the dedup
saved, NOT because the kernel is cheap. Also confirmed `--use_fast_math` is ON, so
`expf` already lowers to `__expf` (single MUFU) — the per-exp cost is already minimal;
only the **rows×-redundant** silu is removable.

**H2 (shipped):** remove the redundancy without an in-kernel barrier by computing the
activation once globally. The gpt-oss and GGUF/mmvq MoE paths already do exactly this
(`apply_expert_activation(gate,up→act_buf)` once + a plain `gemv_nvfp4_moe_decode`).
Switched the Qwen3 NVFP4 MoE decode path (`run_moe_decode_fast`) to the same shape,
turning the XU-bound fused swiglu-down kernel into a bandwidth-bound plain MoE GEMV.
Reuses existing tested kernels; only the dispatch wiring changed.

**Result (Qwen3-30B-A3B-NVFP4, warm 2902/13801, 3 cold restarts × 7 reps):**
tg256 **330.45 → 338.99 median = +2.58%**; tg128 +2.0% (generalizes, not shape-special).
Gates: greedy decode **byte-identical** to baseline (fp16 activation rounding absorbed
by the 4-bit NVFP4 down weight) + self-deterministic; test-quant 187/187, test-moe-gdn
106/106; prefill pp2048 within the 5% gate (separate path); nvfp4-dense tg256 neutral.

Below the dispatch's ≥6% primary target, but a real low-variance decode win on a hero
model — shipped per the "small percents matter" directive. The fused
`gemv_nvfp4_moe_swiglu_*` kernels are now dead on the NVFP4 MoE path (left in place;
removable in a hygiene follow-up). Remaining bigger levers (gate_up_mr 18.1%,
attention-fp8 17.0%) need their own campaigns.

### Follow-up: gate_up_mr lever assessed = structural ceiling; dead swiglu kernels removed

After the swiglu-unfuse shipped, profiled the next-largest decode kernel
`gemv_nvfp4_moe_gate_up_mr` (18.1% wall-clock). ncu: DRAM 60% (1.05 TB/s),
Compute 28%, L1-hit 87%, **82% short-scoreboard stall on global loads** →
load-latency-bound. Cross-kernel comparison of the same `warp_k_loop` family:

| kernel | DRAM% | sectors/req | bytes/sector |
|--------|------:|------------:|-------------:|
| gemv_nvfp4_moe_decode | 40 | 8.1 | 54.7 |
| gemv_nvfp4_moe_gate_up_mr | 60 | 16.3 | 55.9 |
| gemv_nvfp4_multirow (big-K) | 89 | 18.3 | 56.2 |

sectors/req + bytes/sector are **family-inherent** (~55% is the NVFP4 packing, not a
gate_up coalescing bug). The DRAM% spread is **shape-driven**: large-K GEMVs saturate
BW (89%), the small per-expert-K (768) MoE GEMVs are latency-bound at batch 1 — the
known **batch-1 MoE wall** (re-confirmed; the 2-mb/lane MLP variant was already
measured neutral). No viable ≥2% in-scope lever; not pursued (anti-cheat: no forced
rewrite against a structural wall). Remaining big lever (attention-fp8, 17%) is a
separate kernel/campaign.

Hygiene: removed the now-dead `gemv_nvfp4_moe_swiglu_{decode,mr,decode_kernel}` +
launcher + PDL registration (the decode path uses apply_expert_activation + plain
gemv_nvfp4_moe_decode since the unfuse). Shared header helpers
(`dot_micro_block_swiglu`, `gemv_nvfp4_row_swiglu`) kept — still used by the dense /
mxfp4 SwiGLU paths.

#pragma once

// Draft-tree verify chunk of the block drafter (speculative.dspark_tree). stage, linearize and commit are
// no-ops on a linear chunk.

#include "runtime/spec/spec_verify_driver.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace imp {

class KVCache;
struct Request;

// With a block drafter loaded: its chain or tree replaces the matcher's draft in st.nd, except for a copied
// stretch on a dense model (ngram_turn.h); the drafter then only keeps its context fed.
// in_batch: other requests wait for this verify. On a dense model the block drafter then drafts only jointly
// (joint_verify.h): alone in a batch of 8 it cost Muse-Glimmer-1.5-30B 600 -> 490 tok/s.
void block_draft(SpecVerifyDriver::Step& st, Request& req, SpecDecoder& spec, const EngineServices& svc,
                 bool in_batch);

// The request may verify a tree, greedy or sampled: no penalties, constraints, logprobs or forced tokens.
[[nodiscard]] bool draft_tree_request_ok(const Request& req);

// Tree rows: RoPE position = depth, KV slot = chunk row, attended rows = ancestors. A pad row attends itself.
void stage_tree(int32_t* h_stage, int cap, const SpecVerifyDriver::Chunk& ch, const DraftTree& tree);

// The verified path of a tree chunk becomes a linear chunk: argmax rows and draft tokens in path order.
void linearize_tree(SpecVerifyDriver::Step& st, int32_t* h_argmax);

// KV rows of the accepted path to slots p0 + j, before a finish can hand the blocks to the prefix cache.
// swa_table: the window layers' blocks (kv_cache.swa_sizing), else null. Throws when the cache refuses the
// move: the rows left behind belong to other branches.
void commit_tree_path(KVCache& kv, const std::vector<int>& block_table, const std::vector<int>* swa_table,
                      const SpecVerifyDriver::Step& st, cudaStream_t stream);

}  // namespace imp

#pragma once

// The two splices of encoder rows into the LM hidden state, at placeholder positions only.
// Replace (vision_encoder.cu): the initial embedding of every image / audio placeholder.
// DeepStack: extra visual features added into the LM hidden state after its first few
// layers, at image-token positions only. Taps come from vision blocks 5/11/17 but inject at
// LM layers 0/1/2 (two different index spaces). It is an ADD onto the existing hidden state
// (already holding the initial image embedding), not a replace.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace imp {

// hidden[p,:] = vision_emb[emb_offset+k,:] for the k-th position in THIS call whose token is
// vision_token_id or vision_token_id2 (-1 = one id). Rows are in prompt order across both ids
// (Gemma-4 pictures and audio in one request, B-176). Defined in vision/vision_encoder.cu; must
// agree with launch_add_vision_embeddings on k.
void launch_replace_vision_embeddings(half* hidden, const int32_t* token_ids, const half* vision_emb,
                                      int vision_token_id, int vision_token_id2, int n_tokens, int d_model,
                                      int n_vision_tokens, int emb_offset, cudaStream_t stream);

// hidden[p,:] += embeddings[emb_offset+k,:] for the k-th token in THIS call with id
// vision_token_id or vision_token_id2 (-1 = one id; k counts both, as the replace above).
// n_vision_tokens bounds emb_offset+k, so extra placeholders beyond what
// the encoder produced are left untouched. emb_offset = image tokens already consumed:
// under chunked prefill a later chunk's k-th placeholder is not the image's k-th, so without
// the offset a straddling run gets the FIRST embeddings again in the second chunk (wrong
// picture, not a crash).
void launch_add_vision_embeddings(half* hidden, const int32_t* token_ids, const half* embeddings,
                                  int vision_token_id, int vision_token_id2, int n_tokens, int d_model,
                                  int n_vision_tokens, int emb_offset, cudaStream_t stream);

}  // namespace imp

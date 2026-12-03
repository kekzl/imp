<!--
layer: L2
audience: kernel-devs
verified: 2026-12-01
commit: c4c3a607
-->

# Gemma-4 vision (gemma4v) encoder — implementation spec

Reverse-engineered from llama.cpp master (`tools/mtmd/models/gemma4v.cpp`, `clip.cpp`, `mtmd-image.cpp`).

- imp implements both: the gemma3 SigLIP path and gemma4v, a structurally different encoder (`VisionEncoder::encode_impl_gemma4v`, `src/vision/vision_encoder.cu`).

## GGUF facts (ggml-org/gemma-4-26B-A4B-it-GGUF mmproj)
- `clip.vision.projector_type = gemma4v`, projection_dim=2816, hidden=1152,
  block_count=27, head_count=16 (d_head=72), ffn=4304, eps=1e-6.
- image_size=224, patch_size=16, image_mean=[0,0,0], image_std=[1,1,1].
- Tensors: `mm.input_projection.weight` ne=[1152,2816] **[in,out] standard orient**,
  `v.patch_embd.weight` [16,16,3,1152] (NO bias), `v.position_embd.weight` ne=[1152,10240,2]
  (two axial tables: [:,:,0]=x/col, [:,:,1]=y/row), `v.std_bias` [1152], `v.std_scale` [1152].
- ABSENT vs gemma3: no `mm.soft_emb_norm`, no `v.post_ln`, no `v.patch_embd.bias`.
- n_merge = 3 (pool kernel), align = patch_size*n_merge = 48.

## Forward pass (exact)
```
# preprocess (host): variable aspect ratio, single image, no tiling
align=48; min_pixels=252*48²=580608; max_pixels=280*48²=645120
(w_bar,h_bar)=calc_size_preserved_ratio(W,H,align,min,max)  # both multiples of 48
img = bilinear_resize(orig,w_bar,h_bar); img/=255 (RGB)     # mean0/std1
n_px=w_bar/16; n_py=h_bar/16  (multiples of 3); n_patches=n_px*n_py

# graph
inp_raw = inp_raw*2 - 1                                       # → [-1,1]
inp = conv2d(patch_embd 16x16 s16, inp_raw) → [1152, n_patches]   # NO bias
pos_x[i]=i%n_px; pos_y[i]=i/n_px
inp += get_rows(pos_embd[:,:,0], pos_x) + get_rows(pos_embd[:,:,1], pos_y)
kq_scale=1.0; rope_theta=100
for il in 0..26:                          # RMSNorm blocks (NOT LayerNorm)
    h = rms_norm(x)*ln1_w
    Q=h·q_w; K=h·k_w; V=h·v_w                  # no bias; 16 heads, d_head=72
    Q = rms_norm(Q)*q_norm_w; K = rms_norm(K)*k_norm_w   # per head, [head_dim] weights
    Q = concat(rope_neox(Q[:36],pos_x,θ100), rope_neox(Q[36:],pos_y,θ100))   # axial 2D RoPE
    K = concat(rope_neox(K[:36],pos_x,θ100), rope_neox(K[36:],pos_y,θ100))
    V = rms_norm(V)                            # gemma4v-only V-norm, no weight
    A = softmax(KᵀQ * kq_scale=1.0)·V          # no mask (bidirectional)
    x = x + rms_norm(A·o_w)*attn_post_norm_w   # no bias; sandwich post-norm before the add
    h2 = rms_norm(x)*ln2_w
    x = x + rms_norm(down(gelu_tanh(h2·gate_w) * (h2·up_w)))*ffn_post_norm_w   # GeGLU, no biases
# NO post_ln
# pooler
g = avg_pool2d([n_px,n_py,1152], k=3, stride=3) → [1152, (n_px/3)*(n_py/3)]
g = g * sqrt(1152)
g = (g - std_bias) * std_scale                 # per-channel affine
# embedder
g = rms_norm(g)                                # no weight
out = mm_input_proj_w · g                      # [1152→2816], plain mul_mat, no bias
# → [2816, n_tokens], n_tokens≈252..280
```

## Risks / ambiguities (verify on hardware)
1. **kq_scale=1.0** — relies on HF checkpoint pre-scaling Q. If wrong, logits off ~8.5×.
2. d_head=72 (1152/16), RoPE half-dim=36.
3. ffn_op = gelu_pytorch_tanh (gemma) — confirm.
4. `Gemma4ClippableLinear` clamp only if per-weight min/max scalars present (this GGUF: none → plain).
5. Token count is DYNAMIC (252–280), not a fixed mm_tokens_per_image.

Source: llama.cpp master `tools/mtmd/models/gemma4v.cpp` + `clip.cpp`.

## SafeTensors source (`src/vision/gemma4v_vision_load.cpp`)

HF `Gemma4VisionModel` + `Gemma4MultimodalEmbedder` (transformers 5.22.1) on the same encoder; `vision_config.model_type` `gemma4_vision`, family `Gemma4` in `src/vision/vision_family.cpp`.

| checkpoint tensor | slot | note |
|---|---|---|
| `model.vision_tower.patch_embedder.input_proj.weight` [1152, 768] | `patch_embd_w` | HF patch order (row, col, channel), re-laid out at load to the kernel's (channel, row, col) |
| `model.vision_tower.patch_embedder.position_embedding_table` [2, 10240, 1152] | `position_embd` | [0] = x (column), [1] = y (row) |
| `model.vision_tower.encoder.layers.N.{input_layernorm, pre_feedforward_layernorm}` | `ln1_w`, `ln2_w` | |
| `...self_attn.{q,k,v,o}_proj.linear.weight`, `q_norm`, `k_norm` | `wq wk wv wo q_norm k_norm` | HF attention `scaling = 1.0` (risk 1 holds) |
| `...{post_attention, post_feedforward}_layernorm.weight` | `attn_post_norm`, `ffn_post_norm` | |
| `...mlp.{gate,up,down}_proj.linear.weight` | `ffn_gate_w ffn_up_w ffn_down_w` | |
| `model.vision_tower.std_bias`, `std_scale` | `std_bias std_scale` | `standardize: true` |
| `model.embed_vision.embedding_projection.weight` [2816, 1152] | `mm_proj_w` | |

- `use_clipped_linears` (E2B / E4B towers): `...{q,k,v,o,gate,up,down}_proj.{input,output}_{min,max}` scalars in `VisionLayerWeights::clip`; the encoder clamps each linear's FP16 input into a scratch copy and its output in place (FP32 for o / down), as HF `Gemma4ClippableLinear`. E4B: worst-row cosine vs HF fp32 0.41-0.66 without them, 0.99999 with them.
- Refused at config parse: `attention_bias`, GQA in the tower, `head_dim * heads != hidden_size`, a non-tanh GELU, `rms_norm_eps` other than 1e-6.
- Image geometry from `processor_config.json` `image_processor`: one square of floor(sqrt(`max_soft_tokens`)) pooled cells a side, 280 -> 768 px, 48 x 48 patches, 256 tokens; HF's `get_aspect_ratio_preserving_size` picks the same for a square input. A non-square picture is resized to the square (HF keeps its aspect, up to 280 tokens).
- Pixels: HF rescale 1/255, `do_normalize` false, tower `2 * (x - 0.5)`: folded into mean 0.5, std 0.5.
- Precision (both sources): residual stream, patch embedding, o_proj / down_proj outputs, pooling and the tail in FP32; GEMM operands, q/k/v, GeGLU and attention scores FP16. All-FP16 gave a worst-row cosine of 0.9949 on a 768 px scene vs HF fp32 (activations reach 2766, `std_bias` up to 53760); now 0.9992-0.9997 on four scenes, 0.9859 on a cat photo, where FP16 pixels alone cost 0.9924 (HF emulation). HF's own BF16 tower: 0.845-0.980.

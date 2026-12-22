"""DSpark / DFlash drafter reference forward (z-lab/dflash DFlashDraftModel, markov_rank 0), FP32 math.

Usage (torch + safetensors, e.g. the vllm/vllm-openai image):
  python3 -I tools/analysis/dspark_reference.py <drafter dir> <target dir> <out.json> [ctx_rows=24]

Inputs are deterministic so the C++ test rebuilds them: ctx feature [i][j] = 2 sin(0.37 i + 0.011 j) rounded
to BF16, block = [target token 785, mask x (block_size - 1)], positions ctx 0..C-1, block C..C+block_size-1.
Writes the draft argmax ids (target lm_head; DSpark block row r predicts position C + r + 1, the anchor row
included: on real Qwen3-8B features all 7 rows match the greedy continuation; DFlash, architectures
DFlashDraftModel, drafts from rows 1.. with embed / lm_head from the target dir), the final-norm hidden of every
block row (first 16 dims + L2 norm), and the same
argmax ids when the context arrives in two parts (C/2, then the rest) through the draft KV cache.
"""
import glob
import json
import math
import sys

import torch
from safetensors import safe_open


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def load(path, names=None):
    """Tensors as FP32; an NVFP4 weight (U8 [n, k / 2], low nibble = even column) decoded with its two scales."""
    out = {}
    with safe_open(path, "pt") as f:
        keys = set(f.keys())
        for k in keys:
            if k.endswith(("weight_scale", "weight_scale_2")) or (names is not None and k not in names):
                continue
            t = f.get_tensor(k)
            if t.dtype == torch.uint8 and k + "_scale" in keys:
                v = E2M1[torch.stack([t & 15, t >> 4], -1).flatten(1).long()]
                s = f.get_tensor(k + "_scale").float() * f.get_tensor(k + "_scale_2").float()
                t = v * s.repeat_interleave(16, 1)
            out[k] = t.float()
    return out


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, theta, hd):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    ang = pos[:, None].double() * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1).float()[:, None, :]
    sin = torch.cat([ang.sin(), ang.sin()], -1).float()[:, None, :]
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Draft:
    def __init__(self, ddir, cfg):
        self.w = load(f"{ddir}/model.safetensors")
        self.c = cfg
        self.cache = [None] * cfg["num_hidden_layers"]  # per layer (K, V) of ctx rows, roped, k-normed

    def ctx(self, feat, pos):
        """Append context rows: K/V of hidden_norm(fc(feat)) at every layer."""
        c, w = self.c, self.w
        hd, nkv = c["head_dim"], c["num_key_value_heads"]
        t = rms(feat @ w["fc.weight"].T, w["hidden_norm.weight"], c["rms_norm_eps"])
        for li in range(c["num_hidden_layers"]):
            p = f"layers.{li}.self_attn."
            k = (t @ w[p + "k_proj.weight"].T).view(-1, nkv, hd)
            k = rope(rms(k, w[p + "k_norm.weight"], c["rms_norm_eps"]), pos, c["rope_parameters"]["rope_theta"], hd)
            v = (t @ w[p + "v_proj.weight"].T).view(-1, nkv, hd)
            old = self.cache[li]
            self.cache[li] = (k, v) if old is None else (torch.cat([old[0], k]), torch.cat([old[1], v]))

    def block(self, emb, pos):
        """Non-causal block forward over cached ctx + block K/V; returns final-norm hidden [B, d]."""
        c, w = self.c, self.w
        hd, nh, nkv, eps = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"], c["rms_norm_eps"]
        theta = c["rope_parameters"]["rope_theta"]
        h = emb
        for li in range(c["num_hidden_layers"]):
            p = f"layers.{li}."
            x = rms(h, w[p + "input_layernorm.weight"], eps)
            q = (x @ w[p + "self_attn.q_proj.weight"].T).view(-1, nh, hd)
            q = rope(rms(q, w[p + "self_attn.q_norm.weight"], eps), pos, theta, hd)
            k = (x @ w[p + "self_attn.k_proj.weight"].T).view(-1, nkv, hd)
            k = rope(rms(k, w[p + "self_attn.k_norm.weight"], eps), pos, theta, hd)
            v = (x @ w[p + "self_attn.v_proj.weight"].T).view(-1, nkv, hd)
            kc, vc = self.cache[li]
            kk, vv = torch.cat([kc, k]), torch.cat([vc, v])
            g = nh // nkv
            kk, vv = kk.repeat_interleave(g, 1), vv.repeat_interleave(g, 1)
            s = torch.einsum("qhd,khd->hqk", q, kk) / math.sqrt(hd)
            a = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(-1, nh * hd)
            h = h + a @ w[p + "self_attn.o_proj.weight"].T
            x = rms(h, w[p + "post_attention_layernorm.weight"], eps)
            gate = x @ w[p + "mlp.gate_proj.weight"].T
            up = x @ w[p + "mlp.up_proj.weight"].T
            h = h + (torch.nn.functional.silu(gate) * up) @ w[p + "mlp.down_proj.weight"].T
        return rms(h, w["norm.weight"], eps)

    def conv(self, x, coef, base, side):
        """DFlash2 grouped dynamic 2-tap causal conv over block rows; coef [B, 2 sides, 2 taps, G]."""
        g = self.c["conv_group_size"]
        k0 = base[side, 0] + coef[:, side, 0].repeat_interleave(g, -1)
        k1 = base[side, 1] + coef[:, side, 1].repeat_interleave(g, -1)
        prev = torch.cat([torch.zeros_like(x[:1]), x[:-1]])
        return k0 * x + k1 * prev

    def block2(self, emb, pos):
        """DFlash2: block (causal unless is_causal is false) over the last sliding_window - 1 ctx rows; conv_out(f(conv_in(norm(h))))."""
        c, w = self.c, self.w
        hd, nh, nkv, eps = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"], c["rms_norm_eps"]
        theta, b = c["rope_parameters"]["rope_theta"], emb.shape[0]
        win = c["sliding_window"] - 1 if c.get("use_sliding_window") else None
        h = emb
        for li in range(c["num_hidden_layers"]):
            p = f"layers.{li}."
            x = rms(h, w[p + "input_layernorm.weight"], eps)
            ca = (x @ w[p + "attention_conv.kernel_projection.weight"].T).view(b, 2, 2, -1)
            u = self.conv(x, ca, w[p + "attention_conv.base_kernel"], 0)
            q = (u @ w[p + "self_attn.q_proj.weight"].T).view(-1, nh, hd)
            q = rope(rms(q, w[p + "self_attn.q_norm.weight"], eps), pos, theta, hd)
            k = (u @ w[p + "self_attn.k_proj.weight"].T).view(-1, nkv, hd)
            k = rope(rms(k, w[p + "self_attn.k_norm.weight"], eps), pos, theta, hd)
            v = (u @ w[p + "self_attn.v_proj.weight"].T).view(-1, nkv, hd)
            kc, vc = self.cache[li]
            if win is not None:
                kc, vc = kc[-win:], vc[-win:]
            n_ctx = kc.shape[0]
            g = nh // nkv
            kk, vv = torch.cat([kc, k]).repeat_interleave(g, 1), torch.cat([vc, v]).repeat_interleave(g, 1)
            s = torch.einsum("qhd,khd->hqk", q, kk) / math.sqrt(hd)
            if c.get("is_causal", True):
                keys = torch.arange(n_ctx + b)[None, :]
                s = s.masked_fill((keys > n_ctx + torch.arange(b)[:, None])[None], float("-inf"))
            a = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(-1, nh * hd)
            h = h + self.conv(a @ w[p + "self_attn.o_proj.weight"].T, ca, w[p + "attention_conv.base_kernel"], 1)
            x = rms(h, w[p + "post_attention_layernorm.weight"], eps)
            cm = (x @ w[p + "mlp_conv.kernel_projection.weight"].T).view(b, 2, 2, -1)
            u = self.conv(x, cm, w[p + "mlp_conv.base_kernel"], 0)
            m = (torch.nn.functional.silu(u @ w[p + "mlp.gate_proj.weight"].T) * (u @ w[p + "mlp.up_proj.weight"].T))
            h = h + self.conv(m @ w[p + "mlp.down_proj.weight"].T, cm, w[p + "mlp_conv.base_kernel"], 1)
        return rms(h, w["norm.weight"], eps)

    def select(self, hid, logits, anchor):
        """DFlash2 greedy chain walk over the top-16 logits of rows 1..: ids for rows 1.. ."""
        w, prev, out = self.w, anchor, []
        hp = hid @ w["candidate_selector.hidden_projection.weight"].T
        for e in range(1, hid.shape[0]):
            vals, cand = logits[e].topk(self.c["selector_top_k"])
            a = w["candidate_selector.predecessor_codebook"][prev]
            score = vals + ((a * hp[e])[None, :] * w["candidate_selector.successor_codebook"][cand]).sum(-1)
            prev = int(cand[score.argmax()])
            out.append(prev)
        return torch.tensor(out)


def target_head(ddir, tdir):
    """embed_tokens / lm_head: the drafter's own (DSpark, == target's), else the target's shards (DFlash)."""
    tw = load(f"{ddir}/model.safetensors", {"embed_tokens.weight", "lm_head.weight"})
    if len(tw) == 2:
        return tw
    names = {"model.embed_tokens.weight": "embed_tokens.weight", "lm_head.weight": "lm_head.weight",
             "model.language_model.embed_tokens.weight": "embed_tokens.weight"}
    for f in sorted(glob.glob(f"{tdir}/*.safetensors")):
        for k, v in load(f, set(names)).items():
            tw[names[k]] = v
    return tw


def main():
    ddir, tdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    n_ctx = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    cfg = json.load(open(f"{ddir}/config.json"))
    arch = cfg.get("architectures", [""])[0]
    dflash2 = arch == "DFlash2DraftModel"  # conv, selector
    dflash = arch == "DFlashDraftModel" or dflash2  # rows 1.. draft, dflash_config
    cfg.update(cfg.get("dflash_config", {}))
    cfg.setdefault("rope_parameters", {"rope_theta": cfg.get("rope_theta", 1e6)})
    row0 = 1 if dflash else 0
    tw = target_head(ddir, tdir)
    d_model, n_feat = cfg["hidden_size"], len(cfg["target_layer_ids"])
    i = torch.arange(n_ctx, dtype=torch.float32)[:, None]
    j = torch.arange(n_feat * d_model, dtype=torch.float32)[None, :]
    feat = (2.0 * torch.sin(0.37 * i + 0.011 * j)).bfloat16().float()
    block_ids = torch.tensor([785] + [cfg["mask_token_id"]] * (cfg["block_size"] - 1))
    emb = tw["embed_tokens.weight"][block_ids]
    pos_ctx = torch.arange(n_ctx)
    pos_blk = torch.arange(n_ctx, n_ctx + cfg["block_size"])

    def run(parts):
        d = Draft(ddir, cfg)
        start = 0
        for n in parts:
            d.ctx(feat[start:start + n], pos_ctx[start:start + n])
            start += n
        if dflash2:
            hid = d.block2(emb, pos_blk)
            return hid, d.select(hid, hid @ tw["lm_head.weight"].T, 785)
        hid = d.block(emb, pos_blk)
        ids = (hid @ tw["lm_head.weight"].T).argmax(-1)  # DSpark row r -> C + r + 1, DFlash row r >= 1 -> C + r
        return hid, ids[row0:]

    hid, ids = run([n_ctx])
    _, ids2 = run([n_ctx // 2, n_ctx - n_ctx // 2])
    json.dump({"ctx_rows": n_ctx, "block_ids": block_ids.tolist(), "draft_ids": ids.tolist(),
               "draft_ids_two_parts": ids2.tolist(),
               "hidden_head16": hid[:, :16].tolist(), "hidden_l2": hid.norm(dim=-1).tolist()},
              open(out, "w"), indent=1)
    print("draft ids", ids.tolist(), "two parts", ids2.tolist())


if __name__ == "__main__":
    main()

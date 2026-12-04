// Qwen4Exp config.json keys that restate what the tensors or layer_types already carry: the PLE
// n-gram table, the QSA indexer, the MTP layer and the full-attention period. Read here so a
// checkpoint whose declaration disagrees fails at load (model/qwen4_declared.cpp checks the
// tensors) instead of running a layout imp derived from somewhere else.

#include "core/logging.h"
#include "model/hf_config_hooks.h"
#include "model/json_util.h"
#include "model/model_config.h"

#include <string>

namespace imp {

namespace {

// HF Qwen3-Next rule: layer i is full attention iff (i + 1) % full_attention_interval == 0.
bool apply_full_attention_interval(const JValue& eff, ModelConfig& cfg) {
    int interval = 0;
    jobj_opt_int(eff, "full_attention_interval", interval);
    if (interval <= 0 || cfg.n_layers <= 0)
        return true;
    if (cfg.n_kv_heads_per_layer.empty()) {
        for (int i = 0; i < cfg.n_layers; i++)
            cfg.n_kv_heads_per_layer.push_back((i + 1) % interval == 0 ? cfg.n_kv_heads : 0);
        IMP_LOG_INFO("  layer pattern from full_attention_interval=%d (no layer_types)", interval);
        return true;
    }
    for (size_t i = 0; i < cfg.n_kv_heads_per_layer.size(); i++) {
        const bool full = cfg.n_kv_heads_per_layer[i] != 0;
        if (full != ((i + 1) % static_cast<size_t>(interval) == 0)) {
            IMP_LOG_ERROR("config.json: layer_types[%zu] = %s contradicts full_attention_interval=%d", i,
                          full ? "full_attention" : "linear_attention", interval);
            return false;
        }
    }
    return true;
}

// mtp {num_hidden_layers, layer_types, mtp_use_hidden_state_from_layer, hybrid, rope_theta}: imp
// runs one full-attention layer on the target's last hc stream (mtp_forward_qwen4exp.cu), the
// layout 21/21 vLLM-equal answers were measured on. Anything else refuses the head, not the model.
void parse_mtp(const JValue& eff, ModelConfig& cfg) {
    std::string& why = cfg.q4.mtp_refusal;
    int n = 1, n_inner = 1;
    jobj_opt_int(eff, "mtp_num_hidden_layers", n);
    const JValue* mtp = jobj_find(eff, "mtp");
    if (mtp && mtp->type == JType::OBJECT) {
        jobj_opt_int(*mtp, "num_hidden_layers", n_inner);
        jobj_opt_float(*mtp, "rope_theta", cfg.q4.mtp_rope_theta);
        const JValue* lt = jobj_find(*mtp, "layer_types");
        if (lt && lt->type == JType::ARRAY)
            for (const JValue& t : lt->arr)
                if (t.str_val != "full_attention")
                    why = "mtp.layer_types holds '" + t.str_val + "'";
        const JValue* from = jobj_find(*mtp, "mtp_use_hidden_state_from_layer");
        if (from && from->type != JType::NUL)
            why = "mtp.mtp_use_hidden_state_from_layer is set (imp feeds the last layer's stream)";
        const JValue* hybrid = jobj_find(*mtp, "hybrid");
        if (hybrid && hybrid->type == JType::NUMBER && hybrid->num_val == 0.0)
            why = "mtp.hybrid=false (imp's head was validated on hybrid=true only)";
    }
    if (n_inner != 1)
        n = n_inner;
    if (n != 1)
        why = "mtp_num_hidden_layers=" + std::to_string(n) + " (imp runs one MTP layer)";
    const JValue* dedicated = jobj_find(eff, "mtp_use_dedicated_embeddings");
    if (dedicated && dedicated->type == JType::NUMBER && dedicated->num_val != 0.0)
        why = "mtp_use_dedicated_embeddings=true (imp embeds drafts with the target's table)";
}

}  // namespace

bool parse_qwen4_declared(const JValue& eff, ModelConfig& cfg) {
    if (!apply_full_attention_interval(eff, cfg))
        return false;
    jobj_opt_int(eff, "indexer_n_heads", cfg.qsa_n_heads);
    jobj_opt_int(eff, "indexer_head_dim", cfg.qsa_head_dim);
    jobj_opt_int(eff, "indexer_kv_heads", cfg.qsa_kv_heads);

    auto& q = cfg.q4;
    jobj_opt_int(eff, "ngram_size", q.ngram_size);
    jobj_opt_int(eff, "heads_per_ngram", q.heads_per_ngram);
    jobj_opt_int(eff, "split_ngram_parts", q.split_ngram_parts);
    jobj_opt_int(eff, "ple_conv_kernel_size", q.ple_conv_kernel);
    jobj_opt_int(eff, "ple_embed_dim", q.ple_embed_dim);
    jobj_opt_int(eff, "ngram_vocab_size_base", q.ngram_vocab_base);
    jobj_opt_int(eff, "make_ngram_vocab_size_divisible_by", q.ngram_rows_multiple);
    const JValue* ids = jobj_find(eff, "ple_layer_ids");
    if (ids && ids->type == JType::ARRAY) {
        // ple_layer_ids holds layer_idx + 1 (Flash-Next: [2] for the tensors under layers.1).
        if (ids->arr.size() > 1 || (ids->arr.size() == 1 && ids->arr[0].as_int() < 1)) {
            IMP_LOG_ERROR("config.json: ple_layer_ids must name one layer >= 1 (imp runs one PLE layer)");
            return false;
        }
        if (ids->arr.size() == 1)
            q.ple_layer = static_cast<int>(ids->arr[0].as_int()) - 1;
    }
    if (cfg.hc_count > 0)
        parse_mtp(eff, cfg);
    return true;
}

}  // namespace imp

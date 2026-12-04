#include "model/qwen4_declared.h"

#include "core/logging.h"
#include "model/model.h"
#include "model/mtp_head.h"
#include "model/ngram_table.h"

namespace imp {

std::vector<std::string> qwen4_ple_mismatches(const ModelConfig& cfg, int ple_layer, const NGramTable* table,
                                              int conv_kernel) {
    const auto& q = cfg.q4;
    std::vector<std::string> bad;
    auto want = [&](const char* key, int64_t declared, int64_t actual) {
        if (declared > 0 && declared != actual)
            bad.push_back(std::string(key) + "=" + std::to_string(declared) + ", checkpoint has " +
                          std::to_string(actual));
    };
    if (q.ple_layer >= 0 && q.ple_layer != ple_layer)
        bad.push_back("ple_layer_ids=[" + std::to_string(q.ple_layer + 1) + "] (layer " +
                      std::to_string(q.ple_layer) + "), PLE tensors at layer " + std::to_string(ple_layer));
    if (table == nullptr)
        return bad;
    want("ngram_size", q.ngram_size, table->ngram_size());
    want("heads_per_ngram", q.heads_per_ngram, table->n_heads() / table->context_len());
    want("split_ngram_parts", q.split_ngram_parts, table->n_shards());
    want("ple_embed_dim", q.ple_embed_dim, table->embed_dim());
    want("ple_conv_kernel_size", q.ple_conv_kernel, conv_kernel);
    if (q.ngram_rows_multiple > 0 && table->total_rows() % q.ngram_rows_multiple != 0)
        bad.push_back("make_ngram_vocab_size_divisible_by=" + std::to_string(q.ngram_rows_multiple) +
                      ", table rows " + std::to_string(table->total_rows()));
    for (int h = 0; h < table->n_heads() && q.ngram_vocab_base > 0; h++)
        if (table->head_vocab(h) < q.ngram_vocab_base) {
            bad.push_back("ngram_vocab_size_base=" + std::to_string(q.ngram_vocab_base) + ", head " +
                          std::to_string(h) + " vocab " + std::to_string(table->head_vocab(h)));
            break;
        }
    return bad;
}

bool check_qwen4_declared(Model& model) {
    const ModelConfig& cfg = model.config();
    if (!cfg.q4.mtp_refusal.empty() && model.mtp_ && model.mtp_->loaded) {
        IMP_LOG_ERROR("MTP head refused: config.json declares %s; spec-decode off",
                      cfg.q4.mtp_refusal.c_str());
        model.mtp_.reset();
    }
    int ple_layer = -1, conv_kernel = 0;
    const int64_t channels = static_cast<int64_t>(cfg.hc_count) * cfg.d_model;
    for (int i = 0; i < model.n_layers(); i++) {
        const TransformerLayer& L = model.layer(i);
        if (L.ple_key_proj.data == nullptr)
            continue;
        ple_layer = i;
        conv_kernel = channels > 0 ? static_cast<int>(L.ple_conv1d.numel() / channels) : 0;
    }
    const auto bad = qwen4_ple_mismatches(cfg, ple_layer, model.ngram_table(), conv_kernel);
    for (const auto& b : bad)
        IMP_LOG_ERROR("config.json PLE declaration vs checkpoint: %s", b.c_str());
    if (!bad.empty())
        IMP_LOG_ERROR("refusing to load: the PLE kernels would run a layout the config does not describe");
    return bad.empty();
}

}  // namespace imp

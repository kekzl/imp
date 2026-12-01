#pragma once

// Context window /v1/models advertises for a model that is not loaded: runtime.max_seq_len when
// set, else the checkpoint's declared window capped at the loader's auto ceiling for its family
// (auto_max_seq_len_cap: 262144 for the long-context families, kAutoMaxSeqLenCap otherwise). An
// upper bound: the load may size lower to fit VRAM, and the loaded entry then reports that value.

#include <string>

namespace imp_server {

struct DeclaredContext {
    int tokens = 0;    // max_position_embeddings, 0 = unknown
    int arch_cap = 0;  // auto_max_seq_len_cap of the config's architecture, 0 = kAutoMaxSeqLenCap
};

// configured > 0 wins; else min(declared, arch_cap or kAutoMaxSeqLenCap); 0 = unknown (field omitted).
int advertised_context_tokens(int declared, int configured, int arch_cap = 0);

// From a SafeTensors dir's HF config.json (text_config included; architectures[0] as the loader maps
// it, model_type when architectures is absent), cached per path and config.json mtime. {0, 0} for a
// GGUF file or an unreadable config.
DeclaredContext declared_context(const std::string& model_path);

}  // namespace imp_server

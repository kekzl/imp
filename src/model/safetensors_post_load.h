#pragma once

// load_safetensors' steps after the weight map and quant checks (safetensors_post_load.cpp).
// Internal to the SafeTensors loader; not part of the loader API (model/safetensors_loader.h).

#include <string>

namespace imp {

class Model;
class Tokenizer;

// tokenizer_config.json flags onto a loaded tokenizer: add_bos/eos, prefix space, default system
// prompt, BOS/EOS strings, Qwen4Tokenizer plain message data, pretokenize_regex cross-check.
void apply_tokenizer_flags(Tokenizer& tok, const std::string& model_dir);

// In order: LM head tie, chat template, tokenizer (tiktoken.model, tokenizer.json or tokenizer.model)
// and its tokenizer_config.json flags, vocab_size fallback, generation_config.json,
// special_tokens_map.json cross-check, config-vs-tensor warnings, the gpt-oss bias/rescale pass.
// False (logged) when the gpt-oss pass fails.
[[nodiscard]] bool finish_safetensors_load(Model& model, const std::string& model_dir);

}  // namespace imp

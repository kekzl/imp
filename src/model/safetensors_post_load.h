#pragma once

// load_safetensors' steps after the weight map and quant checks (safetensors_post_load.cpp).
// Internal to the SafeTensors loader; not part of the loader API (model/safetensors_loader.h).

#include <string>

namespace imp {

class Model;

// In order: LM head tie, chat template, tokenizer (tiktoken.model, tokenizer.json or tokenizer.model)
// and its tokenizer_config.json flags, vocab_size fallback, generation_config.json,
// special_tokens_map.json cross-check, config-vs-tensor warnings, the gpt-oss bias/rescale pass.
// False (logged) when the gpt-oss pass fails.
[[nodiscard]] bool finish_safetensors_load(Model& model, const std::string& model_dir);

}  // namespace imp

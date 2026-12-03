#pragma once

// File-local helpers/tables shared by gguf_loader.cpp, gguf_parse.cpp, gguf_tensor_assign.cpp.
// Not part of the public loader API (model/gguf_loader.h); do not include outside gguf_* TUs.

#include "model/gguf_loader.h"
#include "model/model.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <span>
#include <unordered_map>

namespace imp {

// ---- Binary reader over mmap'd memory ----

class BinaryReader {
public:
    explicit BinaryReader(std::span<const uint8_t> data) : data_(data.data()), size_(data.size()), pos_(0) {}

    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }
    const uint8_t* ptr() const { return data_ + pos_; }
    [[nodiscard]] bool failed() const { return failed_; }
    void fail() { failed_ = true; }

    // Bounds check for an n-byte read at the current cursor. Guards against
    // pos_ + n overflowing on attacker-controlled u64 lengths (a wrapped sum
    // would otherwise compare <= size_ and admit an out-of-bounds read).
    [[nodiscard]] bool check(size_t n) const { return n <= size_ - pos_; }

    void skip(size_t n) {
        if (!check(n)) {
            failed_ = true;
            return;
        }
        pos_ += n;
    }

    void align(size_t alignment) {
        size_t rem = pos_ % alignment;
        if (rem != 0) {
            size_t pad = alignment - rem;
            if (!check(pad)) {
                failed_ = true;
                return;
            }
            pos_ += pad;
        }
    }

    template <typename T>
    T read() {
        if (!check(sizeof(T))) {
            failed_ = true;
            return T{};
        }
        T val;
        std::memcpy(&val, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    uint8_t read_u8() { return read<uint8_t>(); }
    int8_t read_i8() { return read<int8_t>(); }
    uint16_t read_u16() { return read<uint16_t>(); }
    int16_t read_i16() { return read<int16_t>(); }
    uint32_t read_u32() { return read<uint32_t>(); }
    int32_t read_i32() { return read<int32_t>(); }
    uint64_t read_u64() { return read<uint64_t>(); }
    int64_t read_i64() { return read<int64_t>(); }
    float read_f32() { return read<float>(); }
    double read_f64() { return read<double>(); }

    std::string read_string() {
        uint64_t len = read_u64();
        // A length past EOF (incl. an absurd 2^60 value) is a hard parse error, not a recoverable
        // empty string: returning "" would desync the cursor and let the caller parse garbage.
        if (failed_ || len > remaining()) {
            failed_ = true;
            return "";
        }
        std::string s(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return s;
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_;
    bool failed_ = false;
};

// ---- GGUF metadata value (variant-like) ----

struct GGUFValue {
    GGUFValueType type = GGUFValueType::UINT32;
    uint64_t uint_val = 0;
    int64_t int_val = 0;
    double float_val = 0.0;
    std::string str_val;
    std::vector<std::string> str_array;
    std::vector<float> float_array;
    std::vector<int32_t> int_array;
};

// ---- Shared parsing / assignment helpers (defined in gguf_parse.cpp /
//      gguf_tensor_assign.cpp; consumed by load_gguf in gguf_loader.cpp) ----

GGUFValue read_gguf_value(BinaryReader& r, GGUFValueType type);
uint64_t val_uint(const GGUFValue& v);
double val_float(const GGUFValue& v);

void parse_tensor_infos(BinaryReader& reader, uint64_t tensor_count,
                        std::vector<GGUFTensorInfo>& out);

[[nodiscard]] bool gguf_tensor_in_bounds(const GGUFTensorInfo& info);

[[nodiscard]] bool assign_tensor(Model& model, const std::string& name, const Tensor& tensor, GgufWireType gtype);

// Top-level rope_freqs.weight: Gemma-4 -> per-layer effective freqs; else (llama3) divisors into
// cfg.rope_short_factor/rope_long_factor, freq[i] = theta^(-2i/rd) / rope_freqs[i] (#2520).
void apply_gguf_rope_freq_factors(Model& model);

// Decoder layers = block_count minus the MTP (nextn) blocks appended after the stack;
// a nextn of 0 or >= block_count leaves block_count (#2687 follow-up).
[[nodiscard]] constexpr uint64_t gguf_decoder_layers(uint64_t block_count, uint64_t nextn) {
    return (nextn > 0 && nextn < block_count) ? block_count - nextn : block_count;
}

// The MtpHead (Qwen layout) key of a tensor of the first nextn block blk.{nextn_layer}.* (Unsloth UD
// Qwen3.8: eh_proj, enorm, hnorm, shared_head_norm plus one decoder layer); "" for any other name.
std::string gguf_nextn_mtp_name(const std::string& name, int nextn_layer);

// The first nextn block of a GGUF, collected under MtpHead keys; the file mmap backs the tensors.
struct GgufNextnHead {
    std::unordered_map<std::string, Tensor> tensors;
    size_t bytes = 0;  // its FP16 device size, the MTP upload pre-check input
};

// assign_tensor, else a nextn tensor into `head`; false = neither (a skipped tensor).
[[nodiscard]] bool assign_or_collect_tensor(Model& model, GgufNextnHead& head, const std::string& name,
                                            const Tensor& tensor, GgufWireType gtype);

// Model::mtp_ (host views) from the collected nextn tensors; no-op when none were collected.
void finish_nextn_head(Model& model, GgufNextnHead& head, const std::string& path);

// add_bos default for a gpt2 GGUF without tokenizer.ggml.add_bos_token: true for llama3/llama-bpe.
[[nodiscard]] bool gguf_default_add_bos(const std::string& pre);

// cfg from metadata (gguf_config.cpp): arch (throws for an arch GGUF cannot serve), dims, RoPE, SWA,
// MoE, SSM, then apply_arch_defaults and the config log. False (logged) when block_count fails validation.
[[nodiscard]] bool gguf_read_config(ModelConfig& cfg,
                                    const std::unordered_map<std::string, GGUFValue>& metadata);

// Tokenizer from tokenizer.ggml.* (gguf_tokenizer.cpp); null (logged) when BOS/EOS is outside the vocab.
[[nodiscard]] std::unique_ptr<Tokenizer> gguf_load_tokenizer(
    const std::unordered_map<std::string, GGUFValue>& metadata);

// The reportable family of a tensor name: its first path segment with digit runs
// collapsed to N, so a whole dropped subtree is one log line rather than one per
// tensor. Exposed for the CPU lane.
std::string gguf_name_family(const std::string& name);

}  // namespace imp

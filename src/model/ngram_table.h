#pragma once
// Qwen4Exp PLE n-gram table: the F8_E4M3 embedding shards stay host-mapped in their SafeTensors
// files (Flash-Next 51 GiB in 1 file, Qwen4-35B-A3B 20.5 GB in 6; page tables pre-mapped when the
// table fits half the free host RAM, start_populate_), the I64 hash
// buffers come from the main shards.
// hash() reproduces Qwen4ExpTextNGramEmbedding.forward, gather() the embedding lookup.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace imp {

class PinnedBuffer;
struct PleNGramDevice;

// Pure hash, testable without a checkpoint. `ctx` holds ngram_size-1 tokens before tokens[0]
// (EOS-filled at a sequence start); a shift never crosses an EOS. ids_out is [n, n_heads].
struct NGramHashParams {
    const int64_t* multipliers;  // [ngram_size]
    const int64_t* offsets;      // [n_heads]
    const int64_t* vocab_sizes;  // [n_heads]
    int ngram_size;
    int n_heads;  // (ngram_size - 1) * heads_per_ngram
    int eos_token_id;
};
void ngram_hash(const NGramHashParams& p, const int32_t* ctx, const int32_t* tokens, int n, int64_t* ids_out);

// Context of the token at position pos0: ctx[i] = seq[pos0 - ctx_len + i], eos before
// position 0, where seq = in[0, n_in) then out[0, n_out). False (ctx eos-filled) when a
// needed position lies past the history.
[[nodiscard]] inline bool ngram_context_at(const int32_t* in, int n_in, const int32_t* out, int n_out, int pos0,
                             int ctx_len, int32_t eos, int32_t* ctx) {
    bool ok = true;
    for (int i = 0; i < ctx_len; i++) {
        const int p = pos0 - ctx_len + i;
        if (p < 0)
            ctx[i] = eos;
        else if (p < n_in && in != nullptr)
            ctx[i] = in[p];
        else if (p - n_in < n_out && out != nullptr && p >= n_in)
            ctx[i] = out[p - n_in];
        else {
            ctx[i] = eos;
            ok = false;
        }
    }
    return ok;
}

// One gather element: E4M3 byte * table scale -> FP16 bits, subnormal ties to even, 0xFF -> -NaN.
uint16_t ngram_fp8_to_half(uint8_t q, float scale);

class NGramTable {
public:
    ~NGramTable();
    NGramTable(const NGramTable&) = delete;
    NGramTable& operator=(const NGramTable&) = delete;

    // Resolves every `.layers.<layer>.ple.ple_embedding.*` tensor through the sharded index.
    // Null on any shortfall: without its table the model cannot be served.
    static std::unique_ptr<NGramTable> open(const std::string& model_dir, int layer, int eos_token_id);

    int n_heads() const { return n_heads_; }
    int head_dim() const { return head_dim_; }
    int embed_dim() const { return n_heads_ * head_dim_; }
    int ngram_size() const { return ngram_size_; }
    int context_len() const { return ngram_size_ - 1; }
    int64_t total_rows() const { return total_rows_; }
    float scale() const { return scale_; }
    int n_shards() const { return static_cast<int>(shards_.size()); }
    int64_t head_vocab(int h) const { return vocab_sizes_[static_cast<size_t>(h)]; }

    void hash(const int32_t* ctx, const int32_t* tokens, int n, int64_t* ids_out) const;
    // out [n, embed_dim] FP16 bits = F8 row * scale. Prefetches every row (MADV_WILLNEED) first.
    void gather(const int64_t* ids, int n, uint16_t* out) const;
    // out [n, embed_dim] raw E4M3 bytes (convert with ngram_fp8_to_half per byte, or its 256-entry
    // table on the device); out-of-range rows zeroed. No per-row madvise (60624 rows: 12-15 ms warm);
    // >= 8192 rows split over up to 16 threads so cold pages fault in parallel.
    void gather_raw(const int64_t* ids, int n, uint8_t* out) const;
    // True when the background page-table populate is wanted: the table fits half the free host RAM.
    [[nodiscard]] static bool populate_fits(size_t table_bytes, size_t mem_available_bytes) {
        return mem_available_bytes > 0 && table_bytes <= mem_available_bytes / 2;
    }
    // Batched decode gathers on the device (ple_ngram_gather_device), which lets the decode pipeline
    // chain steps: a background thread fills a mapped pinned copy of every row when it fits half the
    // free host RAM (populate_fits). False = not started (no room, unsupported shape, already started).
    [[nodiscard]] bool start_device_copy();
    // The copy as a kernel argument, null until it is complete. Host gathers read the copy then too.
    [[nodiscard]] const PleNGramDevice* device_table() const;
    // The copy thread ended: device_table() is the copy, or null for good (failed or not started).
    [[nodiscard]] bool device_copy_settled() const { return dev_settled_.load(std::memory_order_acquire); }

private:
    NGramTable() = default;
    struct Shard {
        int64_t row_start;
        int64_t rows;
        const uint8_t* data;
    };
    struct Mapping {
        void* base;
        size_t size;
    };
    std::vector<Mapping> maps_;  // one per file holding shards
    std::vector<Shard> shards_;
    int64_t total_rows_ = 0;
    std::vector<int64_t> multipliers_, offsets_, vocab_sizes_;
    float scale_ = 1.0f;
    int n_heads_ = 0;
    int head_dim_ = 0;
    int ngram_size_ = 0;
    int eos_ = -1;
    mutable int64_t n_out_of_range_ = 0;
    // Maps every shard page (MADV_POPULATE_READ) after open; the destructor joins it before munmap.
    std::jthread populate_;
    void start_populate_();
    // start_device_copy: the pinned copy, its kernel argument, the host view of the copy. Written by
    // dev_copy_ before dev_ready_ is released; the destructor joins dev_copy_ first.
    std::unique_ptr<PinnedBuffer> dev_pin_;
    std::unique_ptr<PleNGramDevice> dev_;
    std::atomic<const uint8_t*> host_rows_{nullptr};
    std::atomic<bool> dev_ready_{false};
    std::atomic<bool> dev_settled_{false};  // set after dev_ready_ on every exit but a stop
    std::jthread dev_copy_;
};

}  // namespace imp

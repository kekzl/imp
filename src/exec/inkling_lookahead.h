#pragma once
// Decode lookahead of one Inkling slot (InklingForward::enable_lookahead): the draft's hooks, the feature
// planes the draft reads, the stored multi-row call with the conv inputs behind it, the draft's pay-off
// and the step counters.

#include "exec/inkling_slab_layout.h"
#include "memory/snapshot_piece.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace imp {

// Draft model of the decode lookahead (exec/inkling_draft.h in the engine, a stub in tests).
struct InklingSpecHooks {
    // Feature rows of the positions [pos0, pos0 + n): fp32 planes [n_features][cap][hidden], the
    // residual stream at the tapped applications and the normed final state. Rows of a lookahead
    // call arrive before they are confirmed; a later call at the same position replaces them.
    std::function<void(const float* feat, int cap, int n, int pos0, cudaStream_t s)> on_rows;
    // Up to kGraphRows - 1 tokens expected after anchor (the token at pos, d_emb its embedding row,
    // device fp16 [hidden]); returns their count, 0 = no lookahead for this step.
    std::function<int(int32_t anchor, const half* d_emb, int pos, int32_t* out, cudaStream_t s)> propose;
    // The sequence goes on from position keep (0 = a new one): rows from there on are void. May be empty.
    std::function<void(int keep)> restart;
    // Cross-slot snapshot (B-111 S4, InklingSnapLayout draft part at entry offset off): the draft's rows of
    // the window before pos as pieces, and back from an entry as a sequence that goes on at pos. May be
    // empty.
    std::function<bool(int pos, size_t off, std::vector<SnapshotPiece>& out, cudaStream_t s)> save;
    std::function<bool(int pos, const std::byte* entry, size_t off, cudaStream_t s)> load;
};

// Lookahead steps, draft rows run, draft rows confirmed since init.
struct InklingSpecStats {
    long steps = 0, drafted = 0, accepted = 0;
    long confirmed[kInklingGraphRows] = {};  // steps that ended with this many draft rows confirmed
    long paused = 0;                         // one-row steps taken while the draft was paused
    long proposals = 0;                      // draft calls
    double propose_ms = 0.0;                 // their wall time (each ends in a stream synchronize)
};

class InklingLookahead {
public:
    static constexpr int kRows = kInklingGraphRows;  // rows of the largest call = anchor + drafts
    // Device planes: features [taps][seg][hidden] and the conv state before the stored call, scratch
    // of one conv state, conv inputs of a call's sites, its states [kRows][hidden] and draft ids.
    struct Planes {
        float *feat = nullptr, *conv_pre = nullptr, *conv_tmp = nullptr, *conv_log = nullptr;
        half* look_h = nullptr;
        int32_t* ids = nullptr;
    };
    // Shapes: n_apps conv states of conv_floats in all, kd = n_kv_heads * head_dim, seg rows per plane.
    struct Dims {
        int n_apps = 0, kd = 0, hidden = 0, seg = 0;
        size_t conv_floats = 0;
    };
    // Conv inputs a call of 2..kRows rows logs at one application's sites.
    struct ConvLog {
        float *k = nullptr, *v = nullptr, *attn = nullptr, *mlp = nullptr;
    };

    // enable_lookahead: the planes, then the draft once they all exist; taps: visit indices whose input
    // stream is a feature plane (the last entry stands for the normed final state); embed: the token
    // embedding table [vocab, hidden] the draft rows are read from.
    void place(const Planes& p, const Dims& d);
    void bind(InklingSpecHooks hooks, std::vector<int> taps, const half* embed);

    [[nodiscard]] bool on() const { return static_cast<bool>(hooks_.propose); }
    [[nodiscard]] const InklingSpecHooks& hooks() const { return hooks_; }
    [[nodiscard]] const std::vector<int>& taps() const { return taps_; }
    [[nodiscard]] float* feat() const { return feat_; }
    [[nodiscard]] InklingSpecStats stats() const { return stats_; }
    // The last run(): its row in the stored lookahead call (0 = the call itself ran), -1 = no stored call.
    [[nodiscard]] int row() const { return row_; }
    // That call's states [rows][hidden] (what the final norm reads) and its row count.
    [[nodiscard]] const half* states(int& rows) const {
        rows = n_;
        return look_h_;
    }

    // Row j >= 1 of the stored call stands at pos with token tok; 0 = none. serve: row j into h, confirmed.
    [[nodiscard]] int stored(int pos, int32_t tok) const;
    void serve(int j, half* h, cudaStream_t s);
    // The conv state after row `row` of the stored call, in the scratch plane.
    [[nodiscard]] const float* row_state(int row, cudaStream_t s);
    // The draft's pay-off at a step not served from a stored row; room: a call of kRows rows fits, ask:
    // the step drafts when due. True = it drafts.
    [[nodiscard]] bool due(bool room, bool ask);
    // The draft call, timed.
    [[nodiscard]] int propose(int32_t anchor, const half* d_emb, int pos, int32_t* out, cudaStream_t s);
    // n > 0 drafts: their embeddings into rows 1..n of dst (fp16, through fp32 tmp), conv (the state
    // before the call) kept.
    void stage(const int32_t* drafts, int n, float* tmp, half* dst, const float* conv, cudaStream_t s);
    // After a call of 1 + n rows at pos: its states rows stored when it held drafts, the counters.
    void store(int pos, int32_t tok, const int32_t* drafts, int n, const half* rows, cudaStream_t s);
    // The conv state at pos holds draft rows past the last confirmed one: that row's state into dst.
    [[nodiscard]] bool confirmed(int pos, float* dst, cudaStream_t s) const;
    // The conv state conv at pos becomes the confirmed one; the stored call ends.
    void settle(int pos, float* conv, cudaStream_t s);
    // The stored call ends: drop (the draft policy starts over too), cut (seek), unserve (a run() begins).
    void drop();
    void cut() { pos0_ = row_ = -1; }
    void unserve() { row_ = -1; }
    void restart(int keep) const;
    [[nodiscard]] ConvLog log_at(size_t app, int T, bool seq) const;
    // Visit `visit` starts a feature plane; tap: the stream h [T, hidden] into each such plane.
    [[nodiscard]] bool taps_visit(int visit) const;
    void tap(int visit, const float* h, int T, cudaStream_t s);
    // The plane of the normed final state, null without lookahead planes.
    [[nodiscard]] float* final_plane() const;

private:
    void conv_at(int row, float* dst, cudaStream_t s) const;

    InklingSpecHooks hooks_;
    std::vector<int> taps_;
    const half* embed_ = nullptr;
    Dims d_;
    float *feat_ = nullptr, *conv_pre_ = nullptr, *conv_log_ = nullptr, *conv_tmp_ = nullptr;
    half* look_h_ = nullptr;
    int32_t* d_ids_ = nullptr;
    int pos0_ = -1, n_ = 0, hits_ = 0, row_ = -1;
    int32_t tok_[kRows] = {};
    // Pay-off of the draft: running means of confirmed and drafted rows per drafting step, steps since
    // the draft was (re)started, and the plain steps left while it is paused.
    float mean_hits_ = 0.0f, mean_rows_ = 0.0f;
    int tried_ = 0, pause_ = 0;
    bool drafted_ = false;  // the last step asked the draft
    InklingSpecStats stats_;
};

}  // namespace imp

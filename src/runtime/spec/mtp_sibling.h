#pragma once

// speculative.mtp_sibling (roadmap row 128): the bound verify of a lone greedy MTP request forwards a second
// T-row group [t0, alt, pads] beside its chain, alt = the head's rank-2 token at draft 1 (mtp_alt_probe.h).
// Group 1 wins when draft 1 is rejected and the target's token there is alt: 2 tokens instead of 1. Probe:
// +0.132 tokens per verify at 2.747 on Qwen3.8-27B-NVFP4 greedy thinking (#3499).
// Nobody writes the live slot L in the forward: group 0 snapshots into the borrowed spare S0, group 1 commits
// and snapshots into the borrowed spare S1; group 1's rows write K/V into private copies of the tail blocks.

#include "runtime/spec_accept.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace imp {

// What a step knows before it stages the sibling group.
struct MtpSiblingAsk {
    bool on = false;  // speculative.mtp_sibling
    bool solo = false;
    int n = 0;  // requests in the bound verify
    bool greedy = false;
    bool from_mtp = false;
    int n_draft = 0;
    int32_t alt = -1;          // rank-2 head token at draft 1 of exactly this chain, -1 = no record
    int depth = 0;             // drafts per group this step
    bool factor_rows = false;  // the alt row leaves as group 1's level-0 factor row + conv tap
    bool penalties = false;    // the device penalty history holds group 0's drafts behind the tokens
    int spares = 0;            // reserved spare slots (cap_seq): the request's own + S0 + S1
};

// nullptr = stage the sibling group; else why the step stays a group of one.
// depth >= 2: the conv commit writes snap_slots after out_slots (ssm_conv1d_prefill_f32_silu_grouped), so a
// shared S1 holds the 1-row window and the alt state has to come from a factor row.
[[nodiscard]] constexpr const char* mtp_sibling_refusal(const MtpSiblingAsk& a) {
    if (!a.on)
        return "off";
    if (!a.solo || a.n != 1)
        return "not_solo";
    if (!a.greedy)
        return "sampled";
    if (!a.from_mtp || a.n_draft < 1)
        return "no_mtp_draft";
    if (a.alt < 0)
        return "no_alt";
    if (!a.factor_rows || a.depth < 2)
        return "no_factor_rows";
    if (a.penalties)
        return "penalties";
    return a.spares >= 3 ? nullptr : "spare_slots";
}

// The sibling's accept outcome: the accept loop's tally, whether group 1 supplies the tokens (won), the
// first hidden row of the emitted tokens (the MTP feed) and group 0's own matched drafts (probe, streak).
struct MtpSiblingAccept {
    SpecAccept acc;
    bool won = false;
    int row0 = 0;
    int matched0 = 0;
};

// Accept loop of a staged group pair (T rows each, argmax row-major, group 0 first). alt < 0 = not staged:
// group 0 alone. Group 1 takes the loop iff group 0 row 0 (the target at draft 1) is alt: targets = that
// token, then group 1 row 1 (the token after alt). won = alt joined the accepted prefix (stop, think edge
// and think budget as for a draft); otherwise the emitted alt is the bonus, as group 0's loop emits it.
template <class Emit>
MtpSiblingAccept mtp_sibling_accept_rows(const int32_t* argmax, int T, const int32_t* draft, int n_draft,
                                         int32_t alt, bool stop_at_think_edge, const bool& in_think,
                                         int think_left, const Emit& emit) {
    MtpSiblingAccept r;
    const auto any = [](int) { return true; };
    if (alt < 0 || argmax[0] != alt) {
        r.acc = spec_accept_rows(argmax, draft, n_draft, n_draft + 1, stop_at_think_edge, in_think,
                                 think_left, emit, any);
        r.matched0 = r.acc.matched;
        return r;
    }
    const int32_t target[2] = {argmax[0], argmax[T + 1]};
    r.acc = spec_accept_rows(target, &alt, 1, 2, stop_at_think_edge, in_think, think_left, emit, any);
    r.won = r.acc.matched == 1;
    r.row0 = r.won ? T : 0;
    return r;
}

// Recurrent slots of a staged step: the request's live L and spare P, the borrowed S0 (group 0's state after
// t0) and S1 (group 1's scratch commit). After the step the request holds `live` and `spare`, the two `ret`
// slots go back to the free spares, and group fold_group's first fold_rows factor rows + taps fold into
// fold_dst (0 rows = none). adopt = false: the request finished, its slots are already released.
struct MtpSiblingSlots {
    int live = -1, spare = -1, s0 = -1, s1 = -1;
};
struct MtpSiblingSlotPlan {
    bool adopt = false;
    int live = -1, spare = -1;
    int ret[2] = {-1, -1};
    int fold_dst = -1, fold_group = 0, fold_rows = 0;
};
[[nodiscard]] constexpr MtpSiblingSlotPlan mtp_sibling_slot_plan(const MtpSiblingSlots& s, bool won,
                                                                 int matched, int depth, bool done) {
    MtpSiblingSlotPlan p;
    if (done) {
        p.ret[0] = s.s0;
        p.ret[1] = s.s1;
        return p;
    }
    p.adopt = true;
    if (!won && matched >= depth) {  // every draft: P holds all T rows of group 0
        p.live = s.spare;
        p.spare = s.live;
        p.ret[0] = s.s0;
        p.ret[1] = s.s1;
        return p;
    }
    p.live = s.s0;
    p.spare = s.spare;
    p.ret[0] = s.live;
    p.ret[1] = s.s1;
    p.fold_dst = s.s0;
    p.fold_group = won ? 1 : 0;
    p.fold_rows = won ? 1 : (matched >= 1 ? matched : 0);
    return p;
}

// Group 1's private KV: block indices [bp, bp + n_priv) of its rows (positions p0 .. p0 + T - 1, pads
// included) alias appended blocks [priv_base, ..); the first is seeded with the canonical block's rows below
// p0 (seed = p0 is not block-aligned). A win copies n_back blocks (through position p0 + 1) back.
struct MtpSiblingKv {
    int bp = 0, n_priv = 0, priv_base = 0, n_back = 0;
    bool seed = false;
};
[[nodiscard]] constexpr MtpSiblingKv mtp_sibling_kv(int p0, int T, int kv_bs, int blocks_needed) {
    MtpSiblingKv k;
    k.bp = p0 / kv_bs;
    k.n_priv = ((p0 + T - 1) / kv_bs) - k.bp + 1;
    k.priv_base = blocks_needed;
    k.n_back = ((p0 + 1) / kv_bs) - k.bp + 1;
    k.seed = p0 % kv_bs != 0;
    return k;
}
// Group 1's T row tables (row stride table_cap, staged from the request's table) point at the private blocks.
inline void mtp_sibling_alias_tables(int32_t* group1_tab, int table_cap, int T, const MtpSiblingKv& k,
                                     const int* block_table) {
    for (int j = 0; j < T; ++j)
        for (int t = 0; t < k.n_priv; ++t)
            group1_tab[(static_cast<size_t>(j) * table_cap) + k.bp + t] = block_table[k.priv_base + t];
}

// One bound verify step's sibling state (SpecVerifyDriver::Batch).
struct MtpSiblingStep {
    bool counted = false;  // a greedy MTP verify with a draft: the population MtpSiblingStats counts
    bool staged = false;
    bool won = false;
    int32_t alt = -1;
    int s0 = -1, s1 = -1;
    int matched0 = 0;
    MtpSiblingKv kv;
};

// [mtp-sibling] counters: solo greedy MTP verifies, how many staged the sibling, its wins (one more token
// each), the forward + argmax wall of staged vs unstaged solo steps.
struct MtpSiblingStats {
    long long solo = 0, staged = 0, hits = 0, no_alt = 0, emitted = 0;
    double fwd_staged_ms = 0.0, fwd_plain_ms = 0.0;
    long long logged_at = 0;
    bool slots_refused = false;  // the two spare slots failed to commit once: off for the engine's lifetime
};
inline constexpr int kMtpSiblingLogEvery = 256;

inline std::string mtp_sibling_line(const MtpSiblingStats& s) {
    const auto per = [](double v, long long n) { return n > 0 ? v / static_cast<double>(n) : 0.0; };
    const long long plain = s.solo - s.staged;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "[mtp-sibling] solo=%lld staged=%lld hits=%lld no_alt=%lld hits/staged=%.3f "
                  "emitted/staged=%.3f forward+argmax staged %.2f ms, unstaged %.2f ms",
                  s.solo, s.staged, s.hits, s.no_alt, per(static_cast<double>(s.hits), s.staged),
                  per(static_cast<double>(s.emitted), s.staged), per(s.fwd_staged_ms, s.staged),
                  per(s.fwd_plain_ms, plain));
    return buf;
}

}  // namespace imp

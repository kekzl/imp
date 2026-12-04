// spec_sibling.cpp: speculative.mtp_sibling (roadmap row 128), the bound verify's second row group for a
// lone greedy MTP request (runtime/spec/mtp_sibling.h). The step itself is spec_driver_batched.cpp; this
// file decides, borrows the two spare slots and settles them, the KV copy-back and the stats line.

#include "runtime/spec/spec_verify_driver.h"

#include "core/config/speculative.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/ssm_state.h"
#include "runtime/config.h"
#include "runtime/engine_internal.h"
#include "runtime/request.h"
#include "runtime/spec/spec_decoder.h"

#include <algorithm>

namespace imp {

void SpecVerifyDriver::sibling_decide_(Batch& b) {
    b.sib = MtpSiblingStep{};
    if (!svc_.rc.speculative->mtp_sibling || b.n != 1 || !b.solo)
        return;
    Request& req = *b.reqs[0];
    const BatchVerifyState& bv = spec_.verifier().bv();
    MtpSiblingStats& st = spec_.mtp().sibling_stats();
    const bool greedy = engine_internal::greedy_request(req);
    const bool from_mtp = b.from_mtp[0] != 0;
    const int nd = b.n_draft[0];
    const int32_t alt = greedy && from_mtp && nd >= 1
                            ? spec_.mtp().sibling_alt(req, {b.draft.data(), static_cast<size_t>(nd)})
                            : -1;
    const char* why = mtp_sibling_refusal({.on = !st.slots_refused,
                                           .solo = b.solo,
                                           .n = b.n,
                                           .greedy = greedy,
                                           .from_mtp = from_mtp,
                                           .n_draft = nd,
                                           .alt = alt,
                                           .depth = b.depth,
                                           .factor_rows = bv.factor_row,
                                           .penalties = req.repetition_penalty != 1.0f ||
                                                        req.frequency_penalty != 0.0f ||
                                                        req.presence_penalty != 0.0f,
                                           .spares = bv.cap_seq});
    // The population the probe scores: greedy MTP verifies with a draft.
    b.sib.counted = greedy && from_mtp && nd >= 1;
    if (b.sib.counted) {
        ++st.solo;
        st.no_alt += alt < 0 ? 1 : 0;
    }
    // Stable reasons once each; a missing record flips per step and is counted instead.
    static const char* last_logged = nullptr;
    if (why != nullptr && alt >= 0 && why != last_logged) {
        last_logged = why;
        IMP_LOG_INFO("mtp-sibling: no sibling group: '%s'", why);
    }
    b.sib.staged = why == nullptr;
    b.sib.alt = alt;
}

bool SpecVerifyDriver::sibling_borrow_(Batch& b, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    SSMState* ssm = svc_.ssm_state.get();
    if (ssm == nullptr || svc_.kv_cache == nullptr || bv.free.size() < 2)
        return false;
    const int s0 = bv.free.back();
    bv.free.pop_back();
    const int s1 = bv.free.back();
    bv.free.pop_back();
    if (!ssm->ensure_slot(s0) || !ssm->ensure_slot(s1)) {
        bv.free.push_back(s1);
        bv.free.push_back(s0);
        MtpSiblingStats& st = spec_.mtp().sibling_stats();
        st.slots_refused = true;  // a refused commit warns per try: off for the engine's lifetime
        IMP_LOG_WARN("mtp-sibling: the two spare recurrent slots do not commit, sibling off");
        return false;
    }
    b.sib.s0 = s0;
    b.sib.s1 = s1;
    // Group 1's first private block starts as a copy of the canonical tail (rows below p0).
    if (b.sib.kv.seed) {
        const auto& bt = svc_.kv_manager->block_table(b.reqs[0]->id);
        const int src = bt[static_cast<size_t>(b.sib.kv.bp)];
        const int dst = bt[static_cast<size_t>(b.sib.kv.priv_base)];
        svc_.kv_cache->copy_blocks_device(&src, &dst, 1, stream);
    }
    return true;
}

void SpecVerifyDriver::sibling_return_(Batch& b) {
    BatchVerifyState& bv = spec_.verifier().bv();
    for (int* s : {&b.sib.s1, &b.sib.s0}) {
        if (*s >= 0)
            bv.free.push_back(*s);
        *s = -1;
    }
    b.sib.staged = false;
}

void SpecVerifyDriver::sibling_settle_(Batch& b, bool done, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    MtpSiblingStep& s = b.sib;
    const int id = b.reqs[0]->id;
    if (s.won && !done) {
        // alt's K/V (position p0 + 1, every attention layer) into the request's own blocks; the rollback
        // after this frees the private copies, which another stream must not reuse before the copy ran.
        const auto& bt = svc_.kv_manager->block_table(id);
        int srcs[KVCache::kCopyMaxPairs];
        int dsts[KVCache::kCopyMaxPairs];
        const int n = std::min(s.kv.n_back, KVCache::kCopyMaxPairs);
        for (int t = 0; t < n; ++t) {
            srcs[t] = bt[static_cast<size_t>(s.kv.priv_base) + t];
            dsts[t] = bt[static_cast<size_t>(s.kv.bp) + t];
        }
        svc_.kv_cache->copy_blocks_device(srcs, dsts, n, stream);
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    }
    const MtpSiblingSlotPlan p =
        mtp_sibling_slot_plan({.live = b.live[0], .spare = b.spare[0], .s0 = s.s0, .s1 = s.s1}, s.won,
                              b.acc.matched, b.depth, done);
    if (p.adopt)
        adopt_slot_(id, b.live[0], p.live, p.spare);
    bv.free.push_back(p.ret[0]);
    bv.free.push_back(p.ret[1]);
    s.s0 = s.s1 = -1;
    if (p.fold_rows > 0) {
        b.fold_dst[static_cast<size_t>(p.fold_group)] = p.fold_dst;
        b.fold_of[static_cast<size_t>(p.fold_group)] = p.fold_rows;
    }
}

void SpecVerifyDriver::sibling_count_(const Batch& b, double fwd_ms) {
    if (!b.sib.counted)
        return;
    MtpSiblingStats& st = spec_.mtp().sibling_stats();
    if (b.sib.staged) {
        ++st.staged;
        st.hits += b.sib.won ? 1 : 0;
        st.emitted += b.emit_total;
        st.fwd_staged_ms += fwd_ms;
        static LogOnce first;
        if (first.first())
            IMP_LOG_INFO("mtp-sibling: first sibling verify, %d rows, won=%d, emitted=%lld", 2 * b.rows,
                         static_cast<int>(b.sib.won), b.emit_total);
    } else {
        st.fwd_plain_ms += fwd_ms;
    }
    if (st.solo - st.logged_at >= kMtpSiblingLogEvery) {
        st.logged_at = st.solo;
        IMP_LOG_INFO("%s", mtp_sibling_line(st).c_str());
    }
}

}  // namespace imp

// spec_stats.cpp: what speculation counted, and per which drafter.
//
// The counters exist because a speculative-decoding test passes whether or
// not a single token was drafted (#1321): the n-gram matcher only fires on
// repetitive context, so ordinary prompts log drafted=0 while the test
// compares the non-speculative path against itself. The per-source split
// exists one level down for the same reason: the matcher, prompt prediction,
// token recycling and the trained MTP head all fill the SAME verify chunk,
// so an aggregate acceptance rate says nothing about the head that costs
// 0.79 GiB of VRAM.
//
// Exported as imp_spec_mtp_* / imp_spec_ngram_* on /metrics (docs/API.md).

#include "core/logging.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/config.h"

namespace imp {

// One verify step's tally, aggregate and per source. Split out of
// step_spec_verify_ (file-size allowlist ceiling, not an exemption: counting
// isn't what makes it long). `from_mtp` reflects what step_spec_verify_
// actually used to fill the chunk, not what was configured.
void SpecDecoder::record(bool from_mtp, long long drafted, long long accepted, long long emitted,
                         double wall_ms, bool sampled) noexcept {
    stats_.verify_steps++;
    stats_.drafted += drafted;
    stats_.accepted += accepted;
    stats_.emitted += emitted;
    stats_.verify_wall_ms += wall_ms;
    stats_.sampled += sampled ? 1 : 0;
    SpecSourceStats& src = from_mtp ? stats_.mtp : stats_.other;
    src.verify_steps++;
    src.drafted += drafted;
    src.accepted += accepted;
    src.emitted += emitted;
    src.verify_wall_ms += wall_ms;
}

void SpecDecoder::log_stats() const {
    if (stats_.verify_steps + stats_.miss_steps == 0)
        return;
    IMP_LOG_INFO(
        "[spec-ngram] verify_steps=%lld miss_steps=%lld drafted=%lld accepted=%lld "
        "(%.1f%%) emitted=%lld (%.2f tok/verify, %.2f ms/verify) sampled=%lld",
        stats_.verify_steps, stats_.miss_steps, stats_.drafted, stats_.accepted,
        stats_.drafted ? 100.0 * stats_.accepted / stats_.drafted : 0.0, stats_.emitted,
        stats_.verify_steps ? static_cast<double>(stats_.emitted) / stats_.verify_steps : 0.0,
        stats_.verify_steps ? stats_.verify_wall_ms / stats_.verify_steps : 0.0, stats_.sampled);
    // Per source, so a run with the documented MTP pair (mtp_k=2,
    // ngram=false) can be told from one the matcher carried. Same series as
    // /metrics imp_spec_mtp_* / imp_spec_ngram_*.
    if (stats_.mtp.verify_steps + stats_.other.verify_steps > 0) {
        auto pct = [](long long acc, long long dr) { return dr ? 100.0 * acc / dr : 0.0; };
        auto per = [](long long v, long long steps) { return steps ? static_cast<double>(v) / steps : 0.0; };
        IMP_LOG_INFO(
            "[spec-ngram] by source: mtp verifies=%lld drafted=%lld accepted=%lld (%.1f%%) "
            "emitted=%lld (%.2f tok/verify) | ngram verifies=%lld drafted=%lld "
            "accepted=%lld (%.1f%%) emitted=%lld (%.2f tok/verify)",
            stats_.mtp.verify_steps, stats_.mtp.drafted, stats_.mtp.accepted,
            pct(stats_.mtp.accepted, stats_.mtp.drafted), stats_.mtp.emitted,
            per(stats_.mtp.emitted, stats_.mtp.verify_steps), stats_.other.verify_steps, stats_.other.drafted,
            stats_.other.accepted, pct(stats_.other.accepted, stats_.other.drafted), stats_.other.emitted,
            per(stats_.other.emitted, stats_.other.verify_steps));
    }
}

}  // namespace imp

#pragma once

// Gated residual (Qwen4Exp, B-182 H-1): hc_read_ leaves the block input in residual_ and norm_out (the
// blocks skip their r = h save and identity pre-norm copy), and the block then owes one hc_write: hc_write_,
// the MoE tail (moe_post_fused) or the next hc_read's norm kernel. Paid twice adds the block output twice
// into the hc streams, never paid drops it; read() and write() return false on either.

namespace imp {

class HcWriteLedger {
public:
    // Forward start, and after the final mixer read: no block follows, nothing is owed.
    void clear() { owed_ = false; }
    // hc_read_ once its norm kernel has (paid_here) or has not run the previous block's write.
    [[nodiscard]] bool read(bool paid_here) {
        const bool ok = paid_here == owed_;
        owed_ = true;
        return ok;
    }
    // hc_write_, or the MoE tail that folded it in.
    [[nodiscard]] bool write() {
        const bool ok = owed_;
        owed_ = false;
        return ok;
    }
    // A write is owed = residual_ and norm_out still hold this block's input.
    [[nodiscard]] bool holds_input() const { return owed_; }

private:
    bool owed_ = false;
};

}  // namespace imp

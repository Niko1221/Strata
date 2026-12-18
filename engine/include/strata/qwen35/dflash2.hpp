#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::qwen35 {

inline bool is_eos(int t) { return t == 248044 || t == 248046; }

// Only a contiguous prefix can advance the target GDN state and the draft ring.
inline int accepted_prefix(const int32_t* picks, const std::vector<int32_t>& drafts, bool stop_at_eos) {
    int a = 0;
    while (a < (int) drafts.size() && picks[a] == drafts[(size_t) a]) {
        // The caller emits picks[a] next. Leave EOS unprocessed, just
        // like the last token in an ordinary GEN request.
        if (stop_at_eos && is_eos(picks[a])) break;
        ++a;
    }
    return a;
}

// The only supported pack here is incoai/Qwen3.6-35B-A3B-DFlash2. In
// particular Qwen4 has the same hidden width but reads different layers.
inline bool df2_compatible(int64_t width, int64_t layers, int64_t vocab, int draft_width,
                           int64_t draft_vocab, int mask, const std::vector<int>& taps) {
    return width == 2048 && layers == 40 && vocab == 248320 && draft_width == width &&
           draft_vocab == vocab && mask == 248077 && taps == std::vector<int>{1, 6, 11, 16, 22, 27, 32, 37};
}

struct DflashOptions {
    std::string mode, pack, spec = "8", confidence = "0";
    int drafts = 0;
    double threshold = 0;

    std::string validate(int mtp, int batch, bool batch_mtp, bool vision, int peer) {
        if (mode != "dflash2") {
            if (!pack.empty()) return "--draft-model needs --draft dflash2";
            if (!mode.empty() && mode != "mtp") return "--draft takes mtp or dflash2";
            return {};
        }
        if (pack.empty()) return "--draft dflash2 needs --draft-model PACK";
        if (mtp || batch_mtp) return "DFlash2 needs --mtp 0 and no --batch-mtp";
        if (batch > 1 || vision || peer >= 0) return "DFlash2 needs one session, text only and one GPU";
        if (spec.size() != 1 || spec[0] < '2' || spec[0] > '8') return "DFlash2 needs --spec 2..8 (including the anchor)";
        char* end = nullptr;
        threshold = std::strtod(confidence.c_str(), &end);
        if (end == confidence.c_str() || *end || !std::isfinite(threshold) || threshold < 0 || threshold > 1)
            return "--draft-conf takes a probability from 0 to 1";
        drafts = (spec[0] - '0') - 1;
        return {};
    }

    // The anchor was emitted. Reserve one remaining output for the last
    // target pick: plain decode emits it without advancing the session.
    // Feeding it here changes prefix reuse and hybrid expert rebalancing.
    int limit(int64_t remaining, int64_t cells, int until_rebalance) const {
        return (int) std::max<int64_t>(0, std::min<int64_t>({drafts, remaining - 1, cells - 1, until_rebalance - 1}));
    }
    int prefix(const float* probs, int cap) const {
        if (threshold == 0) return cap;
        double joint = 1;
        int n = 0;
        while (n < cap && (joint *= probs[n]) >= threshold) ++n;
        return n;
    }
};

}  // namespace strata::qwen35

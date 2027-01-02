#pragma once
// STRATA_SELECT_TWO_PASS: the request, read once, and the line a set switch prints where the two-pass scorer cannot
// run.  The scorer runs only in the CUDA prompt path's chunked walk, on a card where qsa_block_scores_tc runs its
// tensor-core kernel (sm_80+, STRATA_QSA_WARP not set).  Elsewhere (HIP, Metal, SYCL, an older card or the warp
// scorer, the layer-major prompt path) the selection runs as without the switch; that was silent, so the switch read
// as active.  Header-only, so the rule and the line are tested without a GPU (qsa_two_pass_status_test).
#include <atomic>
#include <cstdio>

namespace strata::kernels::two_pass {

// The switch's own parse: exactly "1" is on (as the two-pass scorer read it before).
inline bool requested_from(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// STRATA_SELECT_F16_EXACT parse: "1" (v1 exact FP16 two-pass), "2" (v2 fused 4-kernel exact FP16 + band top-k),
// "3" (v2 exact FP16 scorer + stock qsa_block_topk ablation); unset or any other string is 0 (off).
inline int f16_exact_mode_from(const char* v) {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    if (v[0] == '3') return 3;
    return 0;
}

class RequestStatus {
public:
    explicit RequestStatus(const char* flag, const char* name = "STRATA_SELECT_TWO_PASS", bool multi_mode = false)
        : mode_(multi_mode ? f16_exact_mode_from(flag) : (requested_from(flag) ? 1 : 0)), name_(name) {}

    bool requested() const { return mode_ > 0; }
    int mode() const { return mode_; }

    // `not_here` null: this path can run the scorer, so the result is the request (whether a call takes it still
    // depends on the call: its size, geometry and scratch).  Otherwise the path cannot run it: false, and the first
    // such query prints one line naming the path.  A supported query never uses up that line.
    bool on(const char* not_here, FILE* log = stderr) {
        if (mode_ <= 0) return false;
        if (not_here == nullptr) return true;
        if (!warned_.exchange(true)) {
            std::fprintf(log, "strata: %s=%d is not used on %s: the two-pass scorer runs only in "
                              "the CUDA prompt path's tensor-core selection (sm_80+); the selection is unchanged\n",
                         name_, mode_, not_here);
            std::fflush(log);
        }
        return false;
    }

private:
    const int mode_;
    const char* const name_;
    std::atomic<bool> warned_{false};
};

}  // namespace strata::kernels::two_pass

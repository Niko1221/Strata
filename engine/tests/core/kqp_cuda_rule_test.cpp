// KQP-TAKE: the checks below are assert()s; keep them on in Release (NDEBUG) CTest builds too.
#ifdef NDEBUG
#undef NDEBUG
#endif
// Host unit test of the STRATA_KQP_CUDA switch resolver and per-card capability gate (strata/core/kqp_cuda.hpp).
#include "strata/core/kqp_cuda.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using strata::core::kKqpCudaGiB;
    using strata::core::kqp_cuda_card_props_ok;
    using strata::core::kqp_cuda_resolve;

    // Default OFF when unset or empty
    {
        auto r = kqp_cuda_resolve(nullptr, nullptr, nullptr);
        assert(r.mode == 0 && !r.explicit_req);
        r = kqp_cuda_resolve("", "", "");
        assert(r.mode == 0 && !r.explicit_req);
    }
    // FAST alone (without STRATA_KQP_CUDA=1) stays OFF
    {
        auto r = kqp_cuda_resolve(nullptr, nullptr, "1");
        assert(r.mode == 0 && !r.explicit_req);
    }
    // STRATA_KQP_CUDA=0 forces OFF even if _EXACT=1 or _FAST=1
    {
        auto r = kqp_cuda_resolve("0", "1", "1");
        assert(r.mode == 0 && r.explicit_req);
        r = kqp_cuda_resolve("false", "1", "1");
        assert(r.mode == 0 && r.explicit_req);
    }
    // STRATA_KQP_CUDA=1 defaults to exact mode (1)
    {
        auto r = kqp_cuda_resolve("1", nullptr, nullptr);
        assert(r.mode == 1 && r.explicit_req);
    }
    // STRATA_KQP_CUDA_EXACT=1 enables exact mode on its own and overrides _FAST=1
    {
        auto r = kqp_cuda_resolve(nullptr, "1", nullptr);
        assert(r.mode == 1 && r.explicit_req);
        r = kqp_cuda_resolve("1", "1", "1");
        assert(r.mode == 1 && r.explicit_req);
    }
    // STRATA_KQP_CUDA=1 + STRATA_KQP_CUDA_FAST=1 (with _EXACT unset or 0) enables fast mode (2)
    {
        auto r = kqp_cuda_resolve("1", nullptr, "1");
        assert(r.mode == 2 && r.explicit_req);
        r = kqp_cuda_resolve("1", "0", "1");
        assert(r.mode == 2 && r.explicit_req);
    }

    // Supported real discrete CUDA cards: RTX 3090 (sm_86), RTX 4090 (sm_89), RTX 5090 (sm_120)
    assert(kqp_cuda_card_props_ok(8, 6, 0, 24ULL * kKqpCudaGiB, 82, 101376));   // RTX 3090
    assert(kqp_cuda_card_props_ok(8, 9, 0, 24ULL * kKqpCudaGiB, 128, 101376));  // RTX 4090
    assert(kqp_cuda_card_props_ok(12, 0, 0, 32ULL * kKqpCudaGiB, 170, 101376)); // RTX 5090
    assert(kqp_cuda_card_props_ok(8, 6, 0, 8ULL * kKqpCudaGiB, 28, 98304));     // min supported sm_86

    // Unsupported architectures refused cleanly
    assert(!kqp_cuda_card_props_ok(7, 5, 0, 24ULL * kKqpCudaGiB, 72, 65536));   // Turing sm_75
    assert(!kqp_cuda_card_props_ok(8, 0, 0, 80ULL * kKqpCudaGiB, 108, 166912)); // A100 sm_80
    assert(!kqp_cuda_card_props_ok(9, 0, 0, 80ULL * kKqpCudaGiB, 132, 232448)); // H100 sm_90
    assert(!kqp_cuda_card_props_ok(12, 1, 0, 128ULL * kKqpCudaGiB, 48, 101376));// GB10 sm_121

    // Integrated / low-SM / low-VRAM / low-SMEM refused cleanly
    assert(!kqp_cuda_card_props_ok(8, 6, 1, 24ULL * kKqpCudaGiB, 82, 101376));  // integrated
    assert(!kqp_cuda_card_props_ok(8, 6, 0, 24ULL * kKqpCudaGiB, 20, 101376));  // too few SMs
    assert(!kqp_cuda_card_props_ok(8, 6, 0, 6ULL * kKqpCudaGiB, 82, 101376));   // <7 GiB VRAM
    assert(!kqp_cuda_card_props_ok(8, 9, 0, 24ULL * kKqpCudaGiB, 128, 65536));  // <96 KiB opt-in SMEM

    std::printf("kqp_cuda_rule_test: ok\n");
    return 0;
}

// src/prefill/rp_absent.cpp - see include/strata/prefill/rp_moe.hpp.  An engine built without llama.cpp's MMQ prompt
// kernels (-DSTRATA_MMQ=OFF) has no repacked GEMM either (the graft's rp/ stack rides on MMQ's gather and planning
// infrastructure, as strata_cuda_pf_own keeps mmq_absent.cpp for the MMQ half); this file answers the rp half of the
// interface for it.  Every query says "no repacked GEMM", so the prompt path never plans an rp product; the calls that
// would launch one cannot be reached from there and stop the process with a plain message instead of leaving garbage
// in a buffer.
#include "strata/prefill/rp_moe.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::prefill::rp {
namespace {
[[noreturn]] void absent(const char* what) {
    std::fprintf(stderr, "strata: internal error: %s was called, but this engine was built without the repacked GEMM (STRATA_MMQ=OFF)\n", what);
    std::fflush(stderr);
    std::abort();
}
}  // namespace

bool built() { return false; }
bool enabled() { return false; }
bool dense_enabled() { return false; }
bool sized() { return false; }
bool supported(int, int64_t, int64_t) { return false; }
bool dense_supported(int, int64_t, int64_t) { return false; }
void repack(int, const void*, size_t, void*, size_t, int64_t, int64_t, int, void*) { absent("rp::repack"); }
size_t matrix_bytes(int, int64_t, int64_t) { absent("rp::matrix_bytes"); }
void repack_iq4nl(const void*, size_t, void*, size_t, int64_t, int64_t, int, void*) { absent("rp::repack_iq4nl"); }
void repack_iq4nl_rows(const void*, void*, int64_t, int64_t, int64_t, int64_t, void*) { absent("rp::repack_iq4nl_rows"); }
void gather_group_iq4nl(const mmq::GatherGroup&, size_t, size_t, int64_t, int64_t, void*, size_t, void*, size_t, void*) {
    absent("rp::gather_group_iq4nl");
}
void gather_group_gu(const mmq::GatherGroup&, int, size_t, int64_t, int64_t, void*, size_t, void*) {
    absent("rp::gather_group_gu");
}
void gather_group(const mmq::GatherGroup&, int, size_t, size_t, int64_t, int64_t, void*, size_t, void*, size_t, void*) {
    absent("rp::gather_group");
}

// (a Context is made only where an rp product is planned; with no repacked GEMM none is, so it is never run)
Context::~Context() {}
void Context::run(const mmq::Product&, void*) { absent("rp::Context::run"); }

}  // namespace strata::prefill::rp

// src/q4lite/q4_kv_elastic.cu - see q4_kv_elastic.hpp.
#include "q4_kv_elastic.hpp"

#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::q4lite {

struct KvElastic::Impl {
    std::vector<std::unique_ptr<core::VmmRange>> ranges;
    uint64_t full = 0, per_cell = 0, gran = 0;
    int64_t init_chunks = 0, mapped = 0, total_chunks = 0;
    int64_t chunks_for(int64_t cells) const {
        const uint64_t b = static_cast<uint64_t>(std::max<int64_t>(cells, 0)) * per_cell;
        return std::min<int64_t>(total_chunks, static_cast<int64_t>((b + gran - 1) / gran));
    }
};

KvElastic::KvElastic() : p_(new Impl) {}
KvElastic::~KvElastic() { release(); delete p_; }

void KvElastic::release() {
    if (!p_) return;
    cudaDeviceSynchronize();
    p_->ranges.clear();      // VmmRange::release frees every chunk it still holds
    p_->mapped = 0;
}

bool KvElastic::init(int n_pools, uint64_t full_bytes, uint64_t bytes_per_cell, int64_t init_cells, std::string& err) {
    release();
    Impl& I = *p_;
    if (!core::vmm_available()) { err = "elastic KV needs the driver's virtual memory API: not available"; return false; }
    I.gran = core::vmm_granularity();
    I.full = full_bytes;
    I.per_cell = bytes_per_cell;
    I.total_chunks = static_cast<int64_t>((full_bytes + I.gran - 1) / I.gran);
    for (int i = 0; i < n_pools; ++i) {
        auto r = std::make_unique<core::VmmRange>();
        if (!r->reserve(static_cast<uint64_t>(I.total_chunks) * I.gran)) { err = "could not reserve a KV address range"; I.ranges.clear(); return false; }
        I.ranges.push_back(std::move(r));
    }
    I.init_chunks = std::max<int64_t>(1, I.chunks_for(init_cells));
    if (!ensure(init_cells, err)) return false;
    return true;
}

uint8_t* KvElastic::pool(int i) const { return p_->ranges[static_cast<size_t>(i)]->base(); }
int64_t KvElastic::cells_mapped() const { return p_->per_cell ? static_cast<int64_t>(static_cast<uint64_t>(p_->mapped) * p_->gran / p_->per_cell) : 0; }
uint64_t KvElastic::mapped_bytes() const { return static_cast<uint64_t>(p_->mapped) * p_->gran * p_->ranges.size(); }
uint64_t KvElastic::full_bytes_total() const { return static_cast<uint64_t>(p_->total_chunks) * p_->gran * p_->ranges.size(); }

bool KvElastic::ensure(int64_t cells, std::string& err) {
    Impl& I = *p_;
    const int64_t need = I.chunks_for(cells);
    if (need <= I.mapped) return true;
    const int64_t delta = need - I.mapped;
    const int64_t n_pools = static_cast<int64_t>(I.ranges.size());
    std::vector<unsigned long long> h;
    h.reserve(static_cast<size_t>(delta * n_pools));
    if (src_) {
        if (!src_->take(delta * n_pools, h)) { err = "the KV cannot grow to " + std::to_string(cells) + " cells: no expert chunk left to give (the card is too small for this context)"; return false; }
    } else {
        for (int64_t i = 0; i < delta * n_pools; ++i) {
            const unsigned long long c = core::vmm_chunk_new();
            if (!c) { for (auto x : h) core::vmm_chunk_free(x); err = "the KV cannot grow to " + std::to_string(cells) + " cells: out of device memory"; return false; }
            h.push_back(c);
        }
    }
    size_t k = 0;
    for (int64_t p = 0; p < n_pools; ++p) {
        if (!I.ranges[static_cast<size_t>(p)]->map_range(I.mapped, need, [&] { return k < h.size() ? h[k++] : 0ull; })) {
            err = "the KV could not map its chunks";
            return false;
        }
    }
    I.mapped = need;
    {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("the card reports ") + cudaGetErrorString(se) + " after the KV mapped its chunks"; return false; }
    }
    if (src_) std::fprintf(stderr, "q4lite elastic: KV grows to %lld cells (%lld chunks per pool, %lld chunks taken from the experts)\n", static_cast<long long>(cells), static_cast<long long>(need), static_cast<long long>(delta * n_pools));
    return true;
}

void KvElastic::shrink_to_initial() {
    Impl& I = *p_;
    if (I.mapped <= I.init_chunks) return;
    cudaDeviceSynchronize();
    std::vector<unsigned long long> back;
    for (auto& r : I.ranges)
        for (int64_t i = I.mapped - 1; i >= I.init_chunks; --i) {
            const unsigned long long h = r->unmap(i);
            if (h) back.push_back(h);
        }
    I.mapped = I.init_chunks;
    if (src_) src_->give(back);
    else for (auto h : back) core::vmm_chunk_free(h);
}

std::string KvElastic::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "kv: %lld of %lld chunks per pool mapped (%.2f of %.2f GiB), %d pools", static_cast<long long>(p_->mapped), static_cast<long long>(p_->total_chunks),
                  mapped_bytes() / 1073741824.0, full_bytes_total() / 1073741824.0, static_cast<int>(p_->ranges.size()));
    return b;
}

}  // namespace strata::q4lite

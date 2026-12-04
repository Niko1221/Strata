// src/q4lite/q4_kv_elastic.cu - see q4_kv_elastic.hpp.
#include "q4_kv_elastic.hpp"

#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

namespace strata::q4lite {

struct KvElastic::Impl {
    struct P {
        core::VmmRange range;
        uint64_t per_cell = 0, full = 0;
        int64_t total_chunks = 0, mapped = 0, init_chunks = 0;
        int64_t chunks_for(int64_t cells, uint64_t gran) const {
            const uint64_t b = static_cast<uint64_t>(std::max<int64_t>(cells, 0)) * per_cell;
            return std::min<int64_t>(total_chunks, static_cast<int64_t>((b + gran - 1) / gran));
        }
    };
    std::vector<std::unique_ptr<P>> pools;
    uint64_t gran = 0;
    std::unordered_set<unsigned long long> drv;   // handles that came from the driver (not from the expert tier): freed, not given back
};

KvElastic::KvElastic() : p_(new Impl) {}
KvElastic::~KvElastic() { release(); delete p_; }

void KvElastic::release() {
    if (!p_) return;
    cudaDeviceSynchronize();
    p_->pools.clear();      // VmmRange::release frees every chunk it still holds
}

bool KvElastic::init(const std::vector<Pool>& pools, int64_t init_cells, std::string& err) {
    release();
    Impl& I = *p_;
    if (!core::vmm_available()) { err = "elastic KV needs the driver's virtual memory API: not available"; return false; }
    I.gran = core::vmm_granularity();
    for (const Pool& sp : pools) {
        auto q = std::make_unique<Impl::P>();
        q->per_cell = sp.per_cell;
        q->full = sp.full;
        q->total_chunks = static_cast<int64_t>((sp.full + I.gran - 1) / I.gran);
        if (!q->range.reserve(static_cast<uint64_t>(q->total_chunks) * I.gran)) { err = "could not reserve a KV address range"; I.pools.clear(); return false; }
        q->init_chunks = std::max<int64_t>(1, q->chunks_for(init_cells, I.gran));
        I.pools.push_back(std::move(q));
    }
    return ensure(init_cells, err);
}

uint8_t* KvElastic::pool(int i) const { return p_->pools[static_cast<size_t>(i)]->range.base(); }

int64_t KvElastic::cells_mapped() const {
    int64_t m = INT64_MAX;
    for (const auto& q : p_->pools) m = std::min<int64_t>(m, q->per_cell ? static_cast<int64_t>(static_cast<uint64_t>(q->mapped) * p_->gran / q->per_cell) : INT64_MAX);
    return m == INT64_MAX ? 0 : m;
}
uint64_t KvElastic::mapped_bytes() const {
    uint64_t n = 0;
    for (const auto& q : p_->pools) n += static_cast<uint64_t>(q->mapped) * p_->gran;
    return n;
}
uint64_t KvElastic::full_bytes_total() const {
    uint64_t n = 0;
    for (const auto& q : p_->pools) n += static_cast<uint64_t>(q->total_chunks) * p_->gran;
    return n;
}

bool KvElastic::ensure(int64_t cells, std::string& err) {
    Impl& I = *p_;
    int64_t total_delta = 0;
    for (const auto& q : I.pools) total_delta += std::max<int64_t>(0, q->chunks_for(cells, I.gran) - q->mapped);
    if (total_delta == 0) return true;
    std::vector<unsigned long long> h;
    h.reserve(static_cast<size_t>(total_delta));
    bool from_driver = false;
    if (src_ && drv_floor_ > 0) {   // driver first: free card memory beyond the floor
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        if (static_cast<uint64_t>(fb) > drv_floor_ + static_cast<uint64_t>(total_delta) * I.gran) {
            for (int64_t i = 0; i < total_delta; ++i) {
                const unsigned long long c = core::vmm_chunk_new();
                if (!c) break;
                h.push_back(c);
            }
            if (static_cast<int64_t>(h.size()) == total_delta) { from_driver = true; for (auto x : h) I.drv.insert(x); }
            else { for (auto x : h) core::vmm_chunk_free(x); h.clear(); }
        }
    }
    if (from_driver) {
        // nothing to take from the experts
    } else if (src_) {
        if (!src_->take(total_delta, h)) { err = "the KV cannot grow to " + std::to_string(cells) + " cells: no expert chunk left to give (the card is too small for this context)"; return false; }
    } else {
        for (int64_t i = 0; i < total_delta; ++i) {
            const unsigned long long c = core::vmm_chunk_new();
            if (!c) { for (auto x : h) core::vmm_chunk_free(x); err = "the KV cannot grow to " + std::to_string(cells) + " cells: out of device memory"; return false; }
            h.push_back(c);
        }
    }
    size_t k = 0;
    for (auto& q : I.pools) {
        const int64_t need = q->chunks_for(cells, I.gran);
        if (need <= q->mapped) continue;
        if (!q->range.map_range(q->mapped, need, [&] { return k < h.size() ? h[k++] : 0ull; })) { err = "the KV could not map its chunks"; return false; }
        q->mapped = need;
    }
    {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("the card reports ") + cudaGetErrorString(se) + " after the KV mapped its chunks"; return false; }
    }
    if (src_) std::fprintf(stderr, "q4lite elastic: KV grows to %lld cells (%lld chunks taken from the experts)\n", static_cast<long long>(cells), static_cast<long long>(total_delta));
    return true;
}

void KvElastic::shrink_to_initial() {
    Impl& I = *p_;
    bool any = false;
    for (const auto& q : I.pools) any = any || q->mapped > q->init_chunks;
    if (!any) return;
    cudaDeviceSynchronize();
    std::vector<unsigned long long> back;
    for (auto& q : I.pools) {
        for (int64_t i = q->mapped - 1; i >= q->init_chunks; --i) {
            const unsigned long long h = q->range.unmap(i);
            if (h) back.push_back(h);
        }
        q->mapped = std::min(q->mapped, q->init_chunks);
    }
    std::vector<unsigned long long> to_tier;
    for (auto h : back) {
        if (!src_ || I.drv.erase(h)) core::vmm_chunk_free(h);   // from the driver: freed; from the tier: given back
        else to_tier.push_back(h);
    }
    if (src_ && !to_tier.empty()) src_->give(to_tier);
}

std::string KvElastic::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "kv: %.2f of %.2f GiB mapped under %d pools (virtual, grows with the context)", mapped_bytes() / 1073741824.0, full_bytes_total() / 1073741824.0, static_cast<int>(p_->pools.size()));
    return b;
}

}  // namespace strata::q4lite

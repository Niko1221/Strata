// src/q4lite/q4_kv_elastic.cu - see q4_kv_elastic.hpp.
#include "q4_kv_elastic.hpp"
#include "q4_halo.hpp"

#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::q4lite {

namespace {
constexpr uint64_t kDriverKeepBytes = 1ull << 30;   // free card memory the KV growth leaves alone (graphs, scratch, driver)
}

struct KvElastic::Impl {
    struct P {
        core::VmmRange range;
        uint64_t per_cell = 0, full = 0, extra = 0;
        int64_t total_chunks = 0, mapped = 0, init_chunks = 0;
        int64_t chunks_for(int64_t cells, uint64_t gran) const {
            const uint64_t b = static_cast<uint64_t>(std::max<int64_t>(cells, 0)) * per_cell + extra;
            return std::min<int64_t>(total_chunks, static_cast<int64_t>((b + gran - 1) / gran));
        }
    };
    std::vector<std::unique_ptr<P>> pools;
    uint64_t gran = 0;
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
        q->extra = sp.extra;
        q->total_chunks = static_cast<int64_t>((sp.full + sp.extra + I.gran - 1) / I.gran);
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
    int64_t total_delta = 0, from_driver = 0;
    for (const auto& q : I.pools) total_delta += std::max<int64_t>(0, q->chunks_for(cells, I.gran) - q->mapped);
    if (total_delta == 0) return true;
    std::vector<unsigned long long> h;
    h.reserve(static_cast<size_t>(total_delta));
    if (src_) {
        // free card memory first (a big card holds every expert and still has room: Compact at 1M context needs 11.5 GiB of KV, its experts are 8.2 GiB), keeping 1 GiB for what the
        // run allocates later; only the rest comes out of the expert prefix (the cards with less than that spare behave exactly as before)
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > kDriverKeepBytes) {
            const int64_t can = static_cast<int64_t>((fr - kDriverKeepBytes) / I.gran);
            for (int64_t i = 0, n = std::min<int64_t>(total_delta, can); i < n; ++i) {
                const unsigned long long c = core::vmm_chunk_new();
                if (!c) break;
                h.push_back(c);
            }
        }
        from_driver = static_cast<int64_t>(h.size());
        const int64_t rest = total_delta - from_driver;
        if (rest > 0 && !src_->take(rest, h)) {
            for (auto x : h) core::vmm_chunk_free(x);
            err = "the KV cannot grow to " + std::to_string(cells) + " cells: no expert chunk left to give (the card is too small for this context)";
            return false;
        }
    } else {
        for (int64_t i = 0; i < total_delta; ++i) {
            unsigned long long c = core::vmm_chunk_new();
            if (!c && on_short_) {   // the card is full: the hook may give the room of the packed S8 copies back, once
                std::function<bool()> f;
                f.swap(on_short_);
                if (f()) c = core::vmm_chunk_new();
            }
            if (!c) { for (auto x : h) core::vmm_chunk_free(x); err = "the KV cannot grow to " + std::to_string(cells) + " cells: out of device memory"; return false; }
            h.push_back(c);
        }
    }
    size_t k = 0;
    for (auto& q : I.pools) {
        const int64_t need = q->chunks_for(cells, I.gran);
        if (need <= q->mapped) continue;
        const int64_t old_mapped = q->mapped;
        if (!q->range.map_range(old_mapped, need, [&] { return k < h.size() ? h[k++] : 0ull; })) {
            for (size_t j = k; j < h.size(); ++j) core::vmm_chunk_free(h[j]);   // the chunks not handed to a range yet
            err = "the KV could not map its chunks";
            return false;
        }
        q->mapped = need;
        if (q->extra > 0 && need > old_mapped) {
            cudaMemset(q->range.base() + static_cast<size_t>(old_mapped) * I.gran, 0, static_cast<size_t>(need - old_mapped) * I.gran);
        }
    }
    {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("the card reports ") + cudaGetErrorString(se) + " after the KV mapped its chunks"; return false; }
    }
    if (src_) std::fprintf(stderr, "q4lite elastic: KV grows to %lld cells (%lld chunks from free card memory, %lld taken from the experts)\n", static_cast<long long>(cells), static_cast<long long>(from_driver),
                           static_cast<long long>(total_delta - from_driver));
    return true;
}

void KvElastic::shrink_to_initial() {
    Impl& I = *p_;
#if defined(STRATA_USE_HIP)
    // STRATA_HALO_Q4: never call hipMemUnmap on Strix Halo (#7884 WDDM remap fault), regardless of src_.
    if (halo_q4_on()) return;
    // HIP, #7884: when a context ends the grown KV chunks used to go back to the expert range (src_->give: hipMemMap of the chunk under the experts again).  On the ROCm 7.13 runtime of the hip-rx6000 and hip-rx9070 packages
    // (also 7.10 and 7.12 on gfx103x) the first device operation after that remap faults (illegal memory access, the next request dies).  The chunks now STAY mapped as KV: nothing is handed back and nothing is
    // remapped under the experts, the next growth reuses them, and the experts the KV took stay in pinned RAM (bounded by the largest context used, not by the number of requests).
    // STRATA_Q4_ELASTIC_KEEP=0 restores the hand-back (a runtime without the fault).
    if (src_) {
        static const bool keep = [] { const char* e = std::getenv("STRATA_Q4_ELASTIC_KEEP"); return !(e != nullptr && e[0] == '0'); }();
        if (keep) return;
    }
#endif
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
    if (src_) src_->give(back);
    else for (auto h : back) core::vmm_chunk_free(h);
}

std::string KvElastic::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "kv: %.2f of %.2f GiB mapped under %d pools (virtual, grows with the context)", mapped_bytes() / 1073741824.0, full_bytes_total() / 1073741824.0, static_cast<int>(p_->pools.size()));
    return b;
}

}  // namespace strata::q4lite

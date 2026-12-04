// src/q4lite/q4_elastic.cu - see q4_elastic.hpp.
#include "q4_elastic.hpp"

#include "strata/core/vmm.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace strata::q4lite {

namespace {
std::string cu_msg(cudaError_t e, const char* what) { return std::string(what) + ": " + cudaGetErrorString(e); }
constexpr size_t kStage = 64ull << 20;
}  // namespace

struct ElasticExperts::Impl {
    GpuModel* m = nullptr;
    core::VmmRange range;
    uint8_t* arena = nullptr;                  // pinned copy of Section 4 behind the card prefix (and the bytes of experts that left the card)
    const uint8_t** d_tab = nullptr;           // device table [layer * n_exp + expert] -> slab address (model.d_slab_ptrs)
    std::vector<const uint8_t*> h_tab;
    std::vector<uint64_t> off, end;            // per expert key: byte offset in the pool, offset + slab bytes
    std::vector<uint64_t> starts;              // the slab offsets, ascending (pool order)
    // the start of the slab that contains byte pos (pos itself when it is a slab boundary): a chunk boundary can cut a slab, and the part below it moves with it
    uint64_t slab_floor(uint64_t pos) const {
        auto it = std::upper_bound(starts.begin(), starts.end(), pos);
        return it == starts.begin() ? pos : *(it - 1);
    }
    uint64_t total = 0;
    int64_t n_exp_total = 0;
    bool quiet = false;

    uint64_t prefix_bytes(int64_t mapped, uint64_t G) const { return std::min<uint64_t>(total, static_cast<uint64_t>(mapped) * G); }

    // writes the table from the current prefix and uploads it
    bool publish(uint64_t prefix, std::string& err) {
        const uint8_t* vbase = range.base();
        for (int64_t k = 0; k < n_exp_total; ++k) h_tab[static_cast<size_t>(k)] = end[static_cast<size_t>(k)] <= prefix ? vbase + off[static_cast<size_t>(k)] : arena + off[static_cast<size_t>(k)];
        cudaError_t e = cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cu_msg(e, "slab table upload"); return false; }
        int nv = 0;
        uint64_t bv = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const bool in = end[static_cast<size_t>(k)] <= prefix;
            m->expert_in_vram[static_cast<size_t>(k)] = in ? 1 : 0;
            if (in) { ++nv; bv += m->experts[static_cast<size_t>(k)].body_bytes; }
        }
        m->experts_vram = nv;
        m->experts_host = static_cast<int>(n_exp_total) - nv;
        m->expert_vram_bytes = bv;
        m->expert_host_bytes = total - bv;
        return true;
    }
    int64_t resident_count(uint64_t prefix) const {
        int64_t n = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) n += end[static_cast<size_t>(k)] <= prefix ? 1 : 0;
        return n;
    }
};

ElasticExperts::ElasticExperts() : p_(new Impl) {}
ElasticExperts::~ElasticExperts() { release(); delete p_; }

void ElasticExperts::release() {
    if (!p_) return;
    cudaDeviceSynchronize();
    p_->range.release();
    if (p_->arena) { cudaFreeHost(p_->arena); p_->arena = nullptr; }
    if (p_->d_tab) { cudaFree(p_->d_tab); p_->d_tab = nullptr; }
    if (p_->m) { p_->m->d_slab_ptrs = nullptr; p_->m->d_sec4 = nullptr; p_->m = nullptr; }
    mapped_ = total_chunks_ = 0;
}

bool ElasticExperts::init(const Q4File& f, GpuModel& model, const ElasticOptions& opt, std::string& err) {
    release();
    Impl& I = *p_;
    I.m = &model;
    I.quiet = opt.quiet;
    if (!core::vmm_available()) { err = "elastic experts need the driver's virtual memory API (cuMemCreate / cuMemMap): not available on this card or driver"; return false; }
    gran_ = core::vmm_granularity();
    const auto t0 = std::chrono::steady_clock::now();
    const Q4Cfg& cfg = model.cfg;
    I.total = f.section_bytes(4);
    const uint64_t base = f.section_offset(4);
    std::string d_err;
    if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return false; }

    // ---- descriptors and slab spans (the same fields GpuModel::load fills in Mode A)
    const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
    I.n_exp_total = static_cast<int64_t>(n);
    model.experts.assign(n, ExpertDesc{});
    model.expert_in_vram.assign(n, 0);
    I.off.assign(n, 0);
    I.end.assign(n, 0);
    I.h_tab.assign(n, nullptr);
    std::vector<uint64_t> file_off(n);
    for (int il = 0; il < cfg.n_layers; ++il)
        for (int eid = 0; eid < cfg.n_exp; ++eid) {
            const auto& en = f.expert(il, eid);
            ExpertDesc d;
            d.off = en.body_offset;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(en.dn_offset);
            d.body_bytes = static_cast<int>(en.body_bytes);
            const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
            model.experts[k] = d;
            file_off[k] = en.body_offset;
            model.min_code = std::min({model.min_code, d.gu_code, d.dn_code});
            model.has_code[d.gu_code & 15] = model.has_code[d.dn_code & 15] = true;
        }
    // ---- the pool layout: the slabs packed in HOT ORDER (opt.order, hottest first; id order when empty), the same offsets in the card range and in the pinned
    // arena, so the experts on the card are always a prefix of the pool and a chunk taken from its tail moves the coldest ones
    {
        std::vector<uint32_t> order = opt.order;
        if (order.size() != n) { order.resize(n); std::iota(order.begin(), order.end(), 0u); }
        uint64_t at = 0;
        I.starts.clear();
        for (uint32_t k : order) {
            I.starts.push_back(at);
            I.off[k] = at;
            at += model.experts[k].body_bytes;
            I.end[k] = at;
        }
        if (at != I.total) { err = "expert bytes do not add up to Section 4"; return false; }
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&model.d_experts), n * sizeof(ExpertDesc));
    if (e == cudaSuccess) e = cudaMemcpy(model.d_experts, model.experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&I.d_tab), n * sizeof(void*));
    if (e != cudaSuccess) { err = cu_msg(e, "expert tables"); return false; }
    model.expert_bytes = I.total;

    // ---- the range and the card prefix
    total_chunks_ = static_cast<int64_t>((I.total + gran_ - 1) / gran_);
    if (!I.range.reserve(static_cast<uint64_t>(total_chunks_) * gran_)) { err = "could not reserve the expert address range"; return false; }
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
    uint64_t avail = freeb > opt.floor_bytes ? freeb - opt.floor_bytes : 0;
    if (opt.vram_cap_bytes) avail = std::min<uint64_t>(avail, opt.vram_cap_bytes);
    const int64_t want = std::min<int64_t>(total_chunks_, static_cast<int64_t>(avail / gran_));
    if (want > 0) I.range.map_range(0, want, [] { return 0ull; });
    mapped_ = 0;
    while (mapped_ < total_chunks_ && I.range.mapped(mapped_)) ++mapped_;
    const uint64_t P = I.prefix_bytes(mapped_, gran_);

    // ---- the pinned copy behind the prefix, then one sequential read of Section 4
    e = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(I.total));
    if (e != cudaSuccess) {
        I.arena = nullptr;
        (void) cudaGetLastError();
        if (mapped_ >= total_chunks_) {      // everything fits on the card: the host copy is made when the first KV chunk asks (take)
            err.clear();
        } else {
            err = cu_msg(e, ("pinned RAM for the experts the card does not hold (" + std::to_string(I.total >> 20) + " MiB)").c_str()) +
                  " (the SSD tier for a RAM that cannot hold them is not wired yet)";
            return false;
        }
    }
    void* stage = nullptr;
    e = cudaMallocHost(&stage, kStage);
    if (e != cudaSuccess) { err = cu_msg(e, "stage buffer"); return false; }
    {   // Section 4 is read in file order, in windows of up to 64 MiB; each slab goes to its place in the pool (card prefix) or the arena
        std::vector<uint32_t> by_file(n);
        std::iota(by_file.begin(), by_file.end(), 0u);
        std::sort(by_file.begin(), by_file.end(), [&](uint32_t a, uint32_t b) { return file_off[a] < file_off[b]; });
        uint8_t* st = static_cast<uint8_t*>(stage);
        size_t i = 0;
        while (i < n) {
            const uint64_t w0 = file_off[by_file[i]];
            size_t j = i;
            uint64_t w1 = w0;
            while (j < n && file_off[by_file[j]] == w1 && w1 + model.experts[by_file[j]].body_bytes - w0 <= kStage) { w1 += model.experts[by_file[j]].body_bytes; ++j; }
            if (j == i) { err = "slab larger than the staging window"; cudaFreeHost(stage); return false; }
            if (!f.reader().read_at(base + w0, st, static_cast<size_t>(w1 - w0), err)) { cudaFreeHost(stage); return false; }
            for (size_t a = i; a < j; ++a) {
                const uint32_t k = by_file[a];
                const uint8_t* src = st + (file_off[k] - w0);
                const size_t nb = static_cast<size_t>(model.experts[k].body_bytes);
                if (I.end[k] <= P) {
                    e = cudaMemcpy(I.range.base() + I.off[k], src, nb, cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) { err = cu_msg(e, "expert upload"); cudaFreeHost(stage); return false; }
                } else {
                    std::memcpy(I.arena + I.off[k], src, nb);
                }
            }
            i = j;
        }
    }
    cudaFreeHost(stage);
    if (!I.publish(P, err)) return false;
    model.d_slab_ptrs = I.d_tab;
    model.d_sec4 = I.range.base();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opt.quiet)
        std::printf("q4lite tier: %lld of %lld MiB of experts on the card (%.1f %% of the experts), the rest in pinned RAM; floor %llu MiB, %.1f s\n", static_cast<long long>(P >> 20),
                    static_cast<long long>(I.total >> 20), 100.0 * resident_fraction(), static_cast<unsigned long long>(opt.floor_bytes >> 20), s);
    return true;
}

double ElasticExperts::resident_fraction() const {
    if (!p_ || p_->n_exp_total == 0) return 0.0;
    return static_cast<double>(p_->resident_count(p_->prefix_bytes(mapped_, gran_))) / static_cast<double>(p_->n_exp_total);
}

// the coldest chunks of the card prefix leave: their experts are copied to the pinned arena first, the table points there, then the chunks are unmapped
bool ElasticExperts::take(int64_t n, std::vector<unsigned long long>& out) {
    Impl& I = *p_;
    if (n <= 0) return true;
    if (n > mapped_) return false;
    {
        const cudaError_t se = cudaDeviceSynchronize();             // nothing may read the chunks that go
        if (se != cudaSuccess) { std::fprintf(stderr, "q4lite elastic: the card reports %s before the KV takes its chunks\n", cudaGetErrorString(se)); return false; }
    }
    const int64_t new_mapped = mapped_ - n;
    uint64_t lo = I.prefix_bytes(new_mapped, gran_);
    const uint64_t hi = I.prefix_bytes(mapped_, gran_);
    if (!I.arena) {                      // everything was on the card: the host copy is made now, of the whole prefix (one device-to-host pass)
        if (cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(I.total)) != cudaSuccess) { I.arena = nullptr; (void) cudaGetLastError(); return false; }
        lo = 0;
    }
    lo = I.slab_floor(lo);               // a slab cut by the chunk boundary goes whole
    // a slab cut by the TOP of the card prefix is on the host already (its card part was never written): only whole slabs below it are copied
    const uint64_t hi_copy = hi >= I.total ? I.total : I.slab_floor(hi);
    if (hi_copy > lo) {
        cudaError_t e = cudaMemcpy(I.arena + lo, I.range.base() + lo, static_cast<size_t>(hi_copy - lo), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return false;
    }
    lo = I.prefix_bytes(new_mapped, gran_);
    std::string err;
    if (!I.publish(lo, err)) return false;
    for (int64_t i = mapped_ - 1; i >= new_mapped; --i) {
        const unsigned long long h = I.range.unmap(i);
        if (h) out.push_back(h);
    }
    mapped_ = new_mapped;
    evicted_ += static_cast<uint64_t>(n);
    return true;
}

// chunks come back (the context ended): the hottest experts of the host copy return to the card
void ElasticExperts::give(const std::vector<unsigned long long>& chunks) {
    Impl& I = *p_;
    cudaDeviceSynchronize();
    size_t used = 0;
    while (used < chunks.size() && mapped_ < total_chunks_ && I.arena) {
        const unsigned long long h = chunks[used];
        if (!I.range.map_range(mapped_, mapped_ + 1, [h] { return h; })) break;
        const uint64_t chunk_lo = static_cast<uint64_t>(mapped_) * gran_, hi = std::min<uint64_t>(I.total, chunk_lo + gran_);
        const uint64_t lo = I.slab_floor(chunk_lo);   // the part of a slab cut by the boundary that lies in the chunk below was never written to the card
        if (hi > lo && cudaMemcpy(I.range.base() + lo, I.arena + lo, static_cast<size_t>(hi - lo), cudaMemcpyHostToDevice) != cudaSuccess) {
            I.range.unmap(mapped_);
            break;
        }
        ++mapped_;
        ++used;
        ++promoted_;
    }
    for (size_t i = used; i < chunks.size(); ++i) core::vmm_chunk_free(chunks[i]);
    std::string err;
    I.publish(I.prefix_bytes(mapped_, gran_), err);
}

std::string ElasticExperts::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "tier: %lld of %lld chunks of experts on the card (%.1f %% of the experts), %llu chunks given to the KV, %llu taken back", static_cast<long long>(mapped_),
                  static_cast<long long>(total_chunks_), 100.0 * resident_fraction(), static_cast<unsigned long long>(evicted_), static_cast<unsigned long long>(promoted_));
    return b;
}

}  // namespace strata::q4lite

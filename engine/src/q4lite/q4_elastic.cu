// src/q4lite/q4_elastic.cu - see q4_elastic.hpp.
#include "q4_elastic.hpp"

#include "strata/core/vmm.hpp"
#include "strata/platform/direct_file.hpp"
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
    uint8_t* arena = nullptr;                  // pinned copy of the pool bytes [arena_lo, arena_hi): behind the card prefix (and the bytes of experts that left the card)
    uint64_t arena_lo = 0, arena_hi = 0;
    uint8_t* ap(uint64_t o) const { return arena + (o - arena_lo); }
    const uint8_t** d_tab = nullptr;           // device table [layer * n_exp + expert] -> slab address (model.d_slab_ptrs)
    const uint8_t** h_tab = nullptr;           // its pinned host mirror
    // ---- the SSD tier: experts beyond the RAM budget stay in the file; a pinned ring holds the ones the current layers selected
    std::vector<uint8_t> is_ssd;
    std::vector<uint8_t> absent;               // q4dev layer split: another stage's experts (no slot, no table entry)
    int64_t n_present = 0;
    int n_ssd = 0, n_exp = 0;
    std::vector<uint64_t> file_off;            // per key: offset in Section 4 of the file
    uint64_t file_base = 0;
    platform::DirectFile df;
    uint32_t align = 4096;
    uint8_t* ring = nullptr;
    size_t stride = 0;
    int slots = 0, hand = 0;
    std::vector<int32_t> slot_owner, slot_of;
    std::vector<uint64_t> slot_stamp;
    uint64_t tick = 0;
    int* ridx_host = nullptr;
    size_t ridx_cap = 0;
    uint64_t st_reads = 0, st_bytes = 0, st_hits = 0, st_calls = 0;
    double st_wait_s = 0;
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
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const size_t z = static_cast<size_t>(k);
            if (!absent.empty() && absent[z]) { h_tab[z] = nullptr; continue; }
            if (end[z] <= prefix) h_tab[z] = vbase + off[z];
            else if (!is_ssd.empty() && is_ssd[z]) h_tab[z] = slot_of[z] >= 0 ? ring + static_cast<size_t>(slot_of[z]) * stride : nullptr;
            else h_tab[z] = ap(off[z]);
        }
        cudaError_t e = cudaMemcpy(d_tab, h_tab, static_cast<size_t>(n_exp_total) * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cu_msg(e, "slab table upload"); return false; }
        int nv = 0;
        uint64_t bv = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const bool in = (absent.empty() || !absent[static_cast<size_t>(k)]) && end[static_cast<size_t>(k)] <= prefix;
            m->expert_in_vram[static_cast<size_t>(k)] = in ? 1 : 0;
            if (in) { ++nv; bv += m->experts[static_cast<size_t>(k)].body_bytes; }
        }
        m->experts_vram = nv;
        m->experts_host = static_cast<int>(n_present) - nv;
        m->expert_vram_bytes = bv;
        m->expert_host_bytes = total - bv;
        return true;
    }
    int64_t resident_count(uint64_t prefix) const {
        int64_t n = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) n += ((absent.empty() || !absent[static_cast<size_t>(k)]) && end[static_cast<size_t>(k)] <= prefix) ? 1 : 0;
        return n;
    }
};

ElasticExperts::ElasticExperts() : p_(new Impl) {}
ElasticExperts::~ElasticExperts() { release(); delete p_; }

void ElasticExperts::release() {
    if (!p_) return;
    if (p_->n_ssd && p_->st_calls && !p_->quiet) std::printf("%s\n", report().c_str());   // what the SSD tier did over the run
    cudaDeviceSynchronize();
    p_->range.release();
    if (p_->arena) { cudaFreeHost(p_->arena); p_->arena = nullptr; }
    if (p_->ring) { cudaFreeHost(p_->ring); p_->ring = nullptr; }
    if (p_->h_tab) { cudaFreeHost(const_cast<uint8_t**>(p_->h_tab)); p_->h_tab = nullptr; }
    if (p_->ridx_host) { cudaFreeHost(p_->ridx_host); p_->ridx_host = nullptr; p_->ridx_cap = 0; }
    p_->df.close();
    if (p_->m) p_->m->stager = nullptr;
    if (p_->d_tab) { cudaFree(p_->d_tab); p_->d_tab = nullptr; }
    if (p_->m) { p_->m->h_slab_ptrs = nullptr; p_->m->d_slab_ptrs = nullptr; p_->m->d_sec4 = nullptr; p_->m = nullptr; }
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
    I.n_exp = cfg.n_exp;
    I.file_base = base;
    if (cudaMallocHost(reinterpret_cast<void**>(const_cast<uint8_t***>(&I.h_tab)), n * sizeof(void*)) != cudaSuccess) { err = "pinned slab table"; return false; }
    for (size_t z = 0; z < n; ++z) I.h_tab[z] = nullptr;
    I.slot_of.assign(n, -1);
    I.is_ssd.assign(n, 0);
    std::vector<uint64_t>& file_off = I.file_off;
    file_off.assign(n, 0);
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
        {   // q4dev layer split: this tier holds the experts of [layer_begin, layer_end) only
            const int lb = opt.layer_begin, le = opt.layer_end < 0 ? cfg.n_layers : opt.layer_end;
            I.absent.assign(n, 0);
            I.n_present = 0;
            uint64_t tot = 0;
            for (size_t k = 0; k < n; ++k) {
                const int il = static_cast<int>(k / static_cast<size_t>(cfg.n_exp));
                if (il < lb || il >= le) I.absent[k] = 1;
                else { ++I.n_present; tot += model.experts[k].body_bytes; }
            }
            std::vector<uint32_t> keep;
            keep.reserve(static_cast<size_t>(I.n_present));
            for (uint32_t k : order) if (!I.absent[k]) keep.push_back(k);
            order.swap(keep);
            I.total = tot;
        }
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

    // ---- which experts live where: the card prefix [0, P), pinned RAM [P, R) within the budget, the drive beyond R (the coldest ones)
    uint64_t R = I.total;
    I.arena_lo = 0;
    if (opt.ram_budget_bytes) {
        uint64_t lo_raw = P > opt.kv_reserve_bytes ? P - opt.kv_reserve_bytes : 0;   // the experts the KV can evict from the prefix need a home in RAM
        I.arena_lo = I.slab_floor(lo_raw);
        const uint64_t home = P - I.arena_lo;
        const uint64_t room = opt.ram_budget_bytes > home ? opt.ram_budget_bytes - home : 0;
        uint64_t want_R = std::min<uint64_t>(I.total, P + room);
        if (want_R < I.total) {   // some experts stay on the drive: the pinned ring (default 1024 slots, measured: 256 slots read 2.4 GiB and decoded 40.5 tok/s, 2048 read 0.9 GiB and decoded 48.1) comes out of the same budget
            uint64_t max_body0 = 0;
            for (size_t z = 0; z < n; ++z) max_body0 = std::max<uint64_t>(max_body0, model.experts[z].body_bytes);
            const uint64_t ring_bytes = static_cast<uint64_t>(std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024)) * ((max_body0 + 4095) / 4096 * 4096);
            want_R = std::min<uint64_t>(I.total, P + (room > ring_bytes ? room - ring_bytes : 0));
        }
        if (want_R < I.total) {   // the last whole slab that ends within the budget
            R = P;
            for (size_t z = 0; z < n; ++z) if (!I.absent[z] && I.end[z] <= want_R && I.end[z] > R) R = I.end[z];
            for (size_t z = 0; z < n; ++z) if (!I.absent[z] && I.end[z] > R && I.end[z] > P) { I.is_ssd[z] = 1; ++I.n_ssd; }
        }
    }
    I.arena_hi = R;
    // ---- the pinned copy behind the prefix, then one sequential read of Section 4 (the drive's experts are left in the file)
    e = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(R - I.arena_lo));
    if (e != cudaSuccess) {
        I.arena = nullptr;
        (void) cudaGetLastError();
        if (mapped_ >= total_chunks_) {      // everything fits on the card: the host copy is made when the first KV chunk asks (take)
            err.clear();
        } else {
            err = cu_msg(e, ("pinned RAM for the experts the card does not hold (" + std::to_string((R - I.arena_lo) >> 20) + " MiB)").c_str()) + " (lower --ram-budget-mib: the rest stays on the drive)";
            return false;
        }
    }
    if (I.n_ssd) {
        if (!I.df.open(opt.path, err)) { err = "the SSD tier cannot open " + opt.path + ": " + err; return false; }
        I.align = std::max<uint32_t>(4096, I.df.sector_alignment());
        uint64_t max_body = 0;
        for (size_t z = 0; z < n; ++z) max_body = std::max<uint64_t>(max_body, model.experts[z].body_bytes);
        I.stride = static_cast<size_t>((max_body + I.align - 1) / I.align * I.align);
        I.slots = std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024);   // a layer selects at most n_exp distinct experts; more slots keep the experts of earlier tokens
        I.slot_owner.assign(static_cast<size_t>(I.slots), -1);
        I.slot_stamp.assign(static_cast<size_t>(I.slots), 0);
        if (cudaMallocHost(reinterpret_cast<void**>(&I.ring), I.stride * static_cast<size_t>(I.slots)) != cudaSuccess) { I.ring = nullptr; (void) cudaGetLastError(); err = "pinned ring for the SSD tier"; return false; }
        if (reinterpret_cast<uintptr_t>(I.ring) % I.align != 0) { err = "the pinned ring is not sector aligned"; return false; }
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
            if (I.is_ssd[by_file[i]] || I.absent[by_file[i]]) { ++i; continue; }
            const uint64_t w0 = file_off[by_file[i]];
            size_t j = i;
            uint64_t w1 = w0;
            while (j < n && !I.is_ssd[by_file[j]] && !I.absent[by_file[j]] && file_off[by_file[j]] == w1 && w1 + model.experts[by_file[j]].body_bytes - w0 <= kStage) { w1 += model.experts[by_file[j]].body_bytes; ++j; }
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
                    std::memcpy(I.ap(I.off[k]), src, nb);
                }
            }
            i = j;
        }
    }
    cudaFreeHost(stage);
    if (!I.publish(P, err)) return false;
    model.d_slab_ptrs = I.d_tab;
    model.h_slab_ptrs = I.h_tab;
    model.d_sec4 = I.range.base();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opt.quiet && I.n_ssd)
        std::printf("q4lite tier: %d experts (%.1f %%) stay in the model file (RAM budget %llu MiB): read through a pinned ring of %d slots when a layer selects them\n", I.n_ssd, 100.0 * I.n_ssd / static_cast<double>(n), static_cast<unsigned long long>(opt.ram_budget_bytes >> 20), I.slots);
    if (I.n_ssd) model.stager = this;
    if (!opt.quiet)
        std::printf("q4lite tier: %lld of %lld MiB of experts on the card (%.1f %% of the experts), the rest in pinned RAM; floor %llu MiB, %.1f s\n", static_cast<long long>(P >> 20),
                    static_cast<long long>(I.total >> 20), 100.0 * resident_fraction(), static_cast<unsigned long long>(opt.floor_bytes >> 20), s);
    return true;
}

double ElasticExperts::resident_fraction() const {
    if (!p_ || p_->n_exp_total == 0) return 0.0;
    return static_cast<double>(p_->resident_count(p_->prefix_bytes(mapped_, gran_))) / static_cast<double>(std::max<int64_t>(1, p_->n_present));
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
        I.arena_lo = 0;
        I.arena_hi = I.total;
        lo = 0;
    }
    lo = I.slab_floor(lo);               // a slab cut by the chunk boundary goes whole
    if (lo < I.arena_lo) return false;   // the pinned home of the card prefix (--ram-budget-mib) is used up
    // a slab cut by the TOP of the card prefix is on the host already (its card part was never written): only whole slabs below it are copied
    const uint64_t hi_copy = hi >= I.total ? I.total : I.slab_floor(hi);
    if (hi_copy > lo) {
        cudaError_t e = cudaMemcpy(I.ap(lo), I.range.base() + lo, static_cast<size_t>(hi_copy - lo), cudaMemcpyDeviceToHost);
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
        const uint64_t hi_c = std::min<uint64_t>(hi, I.arena_hi);   // the part beyond the RAM budget (the drive's experts) is not promoted
        if (lo < I.arena_lo || hi_c <= lo) { I.range.unmap(mapped_); break; }
        if (cudaMemcpy(I.range.base() + lo, I.ap(lo), static_cast<size_t>(hi_c - lo), cudaMemcpyHostToDevice) != cudaSuccess) {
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

int64_t ElasticExperts::fill_to_floor(uint64_t floor_bytes) {
    Impl& I = *p_;
    if (!I.arena || mapped_ >= total_chunks_) return 0;   // every expert is on the card already
    if (cudaDeviceSynchronize() != cudaSuccess) return 0;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr <= floor_bytes + gran_) return 0;
    const int64_t want = std::min<int64_t>(static_cast<int64_t>((fr - floor_bytes) / gran_), total_chunks_ - mapped_);
    std::vector<unsigned long long> h;
    h.reserve(static_cast<size_t>(want));
    for (int64_t i = 0; i < want; ++i) {
        const unsigned long long c = core::vmm_chunk_new();
        if (!c) break;
        h.push_back(c);
    }
    const int64_t before = mapped_;
    give(h);   // maps them at the end of the card prefix and copies the experts in from the pinned arena (the rest are freed)
    if (mapped_ >= total_chunks_ && I.arena && I.n_ssd == 0) {   // q4dev: all on the card: the pinned copy goes (take() makes a new one if the KV ever needs chunks)
        cudaFreeHost(I.arena);
        I.arena = nullptr;
        I.arena_lo = I.arena_hi = 0;
    }
    return mapped_ - before;
}

bool ElasticExperts::has_ssd() const { return p_ && p_->n_ssd > 0; }

bool ElasticExperts::stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) {
    Impl& I = *p_;
    if (I.n_ssd == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (static_cast<size_t>(n_pairs) > I.ridx_cap) {
        if (I.ridx_host) cudaFreeHost(I.ridx_host);
        I.ridx_cap = static_cast<size_t>(std::max(n_pairs, 4096));
        if (cudaMallocHost(reinterpret_cast<void**>(&I.ridx_host), I.ridx_cap * sizeof(int)) != cudaSuccess) { I.ridx_host = nullptr; I.ridx_cap = 0; err = "pinned routing buffer"; return false; }
    }
    cudaError_t e = cudaMemcpyAsync(I.ridx_host, d_ridx, static_cast<size_t>(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) { err = cu_msg(e, "SSD tier: routing read-back"); return false; }
    const int E = I.n_exp;
    ++I.tick;
    ++I.st_calls;
    std::vector<uint8_t> seen(static_cast<size_t>(E), 0);
    std::vector<uint32_t> miss;
    for (int i = 0; i < n_pairs; ++i) {
        const int ex = I.ridx_host[i];
        if (ex < 0 || ex >= E || seen[static_cast<size_t>(ex)]) continue;
        seen[static_cast<size_t>(ex)] = 1;
        const uint32_t k = static_cast<uint32_t>(il) * static_cast<uint32_t>(E) + static_cast<uint32_t>(ex);
        if (!I.is_ssd[k]) continue;
        if (I.slot_of[k] >= 0) { I.slot_stamp[static_cast<size_t>(I.slot_of[k])] = I.tick; ++I.st_hits; }
        else miss.push_back(k);
    }
    if (miss.empty()) return true;
    std::vector<uint32_t> changed;
    for (uint32_t k : miss) {
        int slot = -1;
        for (int t = 0; t < I.slots; ++t) {
            const int c = (I.hand + t) % I.slots;
            if (I.slot_stamp[static_cast<size_t>(c)] != I.tick) { slot = c; break; }
        }
        if (slot < 0) { err = "SSD tier: more experts selected by one layer than ring slots"; return false; }
        I.hand = (slot + 1) % I.slots;
        const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
        if (old >= 0) { I.slot_of[static_cast<size_t>(old)] = -1; I.h_tab[static_cast<size_t>(old)] = nullptr; changed.push_back(static_cast<uint32_t>(old)); }
        I.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
        I.slot_of[k] = slot;
        I.slot_stamp[static_cast<size_t>(slot)] = I.tick;
        uint8_t* dst = I.ring + static_cast<size_t>(slot) * I.stride;
        I.h_tab[k] = dst;
        changed.push_back(k);
        const uint64_t len = (static_cast<uint64_t>(I.m->experts[k].body_bytes) + I.align - 1) / I.align * I.align;
        std::string serr;
        if (!I.df.submit(I.file_base + I.file_off[k], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(slot), serr)) { err = "SSD tier: " + serr; return false; }
        ++I.st_reads;
        I.st_bytes += len;
    }
    // every read of the layer in flight at once; wait for all of them
    size_t done = 0;
    std::vector<platform::Completion> comp(64);
    while (done < miss.size()) {
        const int r = I.df.wait(comp.data(), static_cast<int>(comp.size()), 20000);
        if (r <= 0) { err = "SSD tier: a read did not complete within 20 s"; return false; }
        for (int i = 0; i < r; ++i) {
            if (comp[static_cast<size_t>(i)].tag == platform::DirectFile::WAKE_TAG) continue;
            const int slot = static_cast<int>(comp[static_cast<size_t>(i)].tag);
            const int32_t owner = I.slot_owner[static_cast<size_t>(slot)];
            if (!comp[static_cast<size_t>(i)].ok || owner < 0 || comp[static_cast<size_t>(i)].bytes < static_cast<uint32_t>(I.m->experts[static_cast<size_t>(owner)].body_bytes)) { err = "SSD tier: a read of an expert failed or was short"; return false; }
            ++done;
        }
    }
    for (uint32_t k : changed) {
        e = cudaMemcpyAsync(I.d_tab + k, I.h_tab + k, sizeof(void*), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) { err = cu_msg(e, "SSD tier: table update"); return false; }
    }
    I.st_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

std::string ElasticExperts::report() const {
    char b[400];
    int n = std::snprintf(b, sizeof b, "tier: %lld of %lld chunks of experts on the card (%.1f %% of the experts), %llu chunks given to the KV, %llu taken back", static_cast<long long>(mapped_),
                          static_cast<long long>(total_chunks_), 100.0 * resident_fraction(), static_cast<unsigned long long>(evicted_), static_cast<unsigned long long>(promoted_));
    if (p_ && p_->n_ssd && n > 0 && n < static_cast<int>(sizeof b))
        std::snprintf(b + n, sizeof b - static_cast<size_t>(n), "; SSD tier: %llu layer calls, %llu ring hits, %llu reads (%.2f GiB), %.2f s waiting", static_cast<unsigned long long>(p_->st_calls),
                      static_cast<unsigned long long>(p_->st_hits), static_cast<unsigned long long>(p_->st_reads), p_->st_bytes / 1073741824.0, p_->st_wait_s);
    return b;
}

}  // namespace strata::q4lite

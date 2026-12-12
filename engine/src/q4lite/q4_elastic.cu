// src/q4lite/q4_elastic.cu - see q4_elastic.hpp.
#include "q4_elastic.hpp"
#include "q4_bw.hpp"
#include "q4_halo.hpp"
#include "q4_specmoeoff.hpp"

#include "strata/core/vmm.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <map>
#include <numeric>

namespace strata::q4lite {

__global__ void count_route_kernel(const int* ridx, int n_pairs, int base, int n_exp, float* cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const int e = ridx[i];
    if (e >= 0 && e < n_exp) atomicAdd(cnt + base + e, 1.0f);
}

void elastic_count_route(const int* ridx, int n_pairs, int il, int n_exp, float* d_cnt, cudaStream_t s) {
    count_route_kernel<<<(n_pairs + 127) / 128, 128, 0, s>>>(ridx, n_pairs, il * n_exp, n_exp, d_cnt);
}

namespace {
std::string cu_msg(cudaError_t e, const char* what) { return std::string(what) + ": " + cudaGetErrorString(e); }
constexpr size_t kStage = 64ull << 20;
}  // namespace

namespace {
constexpr float kDecayShort = 0.97857206f;      // 2^(-1/32) per token
constexpr float kDecayLong = 0.99996534f;       // 2^(-1/20000) per token
constexpr uint32_t kUsageMagic = 0x53553451u;   // "Q4US"

// the profile: magic, version 1, n, total expert bytes, tokens behind it, then n floats (the long-term decayed picks)
bool usage_load(const std::string& path, size_t n, uint64_t total, std::vector<float>& lt, float& tokens) {
    if (path.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[3];
    uint64_t tb = 0;
    float tk = 0;
    bool ok = std::fread(hdr, sizeof hdr, 1, f) == 1 && hdr[0] == kUsageMagic && hdr[1] == 1 && hdr[2] == n && std::fread(&tb, 8, 1, f) == 1 && tb == total && std::fread(&tk, 4, 1, f) == 1;
    if (ok) {
        lt.resize(n);
        ok = std::fread(lt.data(), 4, n, f) == n;
    }
    std::fclose(f);
    if (ok) tokens = tk;
    return ok;
}

bool usage_save(const std::string& path, const std::vector<float>& lt, uint64_t total, float tokens) {
    if (path.empty()) return false;
    const size_t slash = path.find_last_of("/\\");
    if (slash != std::string::npos) {
        std::error_code ec;
        std::filesystem::create_directories(path.substr(0, slash), ec);
    }
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {kUsageMagic, 1u, static_cast<uint32_t>(lt.size())};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(&total, 8, 1, f) == 1 && std::fwrite(&tokens, 4, 1, f) == 1 && std::fwrite(lt.data(), 4, lt.size(), f) == lt.size();
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) { std::remove(tmp.c_str()); return false; }
    std::remove(path.c_str());
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}
}  // namespace

struct ElasticExperts::Impl {
    GpuModel* m = nullptr;
    core::VmmRange range;
    uint8_t* arena = nullptr;                  // pinned copy of the pool bytes [arena_lo, arena_hi): behind the card prefix (and the bytes of experts that left the card)
    uint8_t* arena_dev = nullptr;              // STRATA_HALO_Q4: zero-copy coherent GTT device pointer for `arena` (nullptr -> use `arena`)
    bool halo_uma = false;                     // STRATA_HALO_Q4: coherent GTT overflow slabs + swaps_per_round = 0
    uint64_t arena_lo = 0, arena_hi = 0;
    uint8_t* arena2 = nullptr;             // pinned block of the RAM tier above the hole (null: no split)
    uint8_t* ap(uint64_t o) const { if (hole_hi > 0) { if (o >= hole_hi) return arena2 + (o - hole_hi); if (o >= hole_lo) return nullptr; } return arena + (o - arena_lo); }   // E4b: off (hole_hi == 0) the flag-off mapping, byte-identical.  Tripwire: no staged byte lives in the host tier, so an offset INSIDE the hole is a logic bug, never a mapping (callers treat null as an error)
    // Blackwell B7 fix: incremental host-pinned complement slabs (avoids 23.3 GiB all-at-once cudaMallocHost on take())
    struct EvictSeg { uint64_t lo = 0, hi = 0; uint8_t* ptr = nullptr; };
    std::vector<EvictSeg> evict_segs;
    uint8_t* evict_ptr_for(uint64_t o, uint64_t e) const {
        for (const auto& sg : evict_segs) if (o >= sg.lo && e <= sg.hi) return sg.ptr + (o - sg.lo);
        return nullptr;
    }
    const uint8_t* ap_dev(uint64_t o) const { if (hole_hi > 0) { if (o >= hole_hi) return arena2 + (o - hole_hi); if (o >= hole_lo) return nullptr; } return (arena_dev ? arena_dev : arena) + (o - arena_lo); }   // E4b: off (hole_hi == 0) the flag-off mapping, byte-identical.  Same tripwire as ap(): a hole-range offset maps to no host home (the published table null-skips it, which is also the fail-safe reading)
    const uint8_t** d_tab = nullptr;           // device table [layer * n_exp + expert] -> slab address (model.d_slab_ptrs)
    const uint8_t** h_tab = nullptr;           // its pinned host mirror
    // ---- the SSD tier: experts beyond the RAM budget stay in the file; a pinned ring holds the ones the current layers selected
    std::vector<uint8_t> is_ssd;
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
    std::vector<uint8_t> slot_verified;    // the bytes a slot holds are known-complete (a finished DirectFile read, or a helper-card copy a drain has confirmed): 0 right after a helper copy is queued, 1 once its delivery is proven — the provenance a failed drain uses to tell "verified hit row, keep" from "suspect row, refeed or drop"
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
    // ---- the runtime usage tracking
    std::vector<float> score;                  // decayed picks (half-life 32 tokens): what the swaps decide on
    std::vector<float> longterm;               // decayed picks (half-life about 20000 tokens): the per-user profile
    std::vector<float> h_delta;                // the picks since the last tick (read from the device)
    float lt_tokens = 0.0f;                    // tokens behind `longterm` (decayed the same way)
    uint8_t* swap_stage = nullptr;             // pinned, one slab
    int swaps_per_round = 0;
    int prev_n = 0, calls_since = 0;
    double tokens_pending = 0, tokens_seen = 0;
    uint64_t rounds = 0, swaps = 0, picks = 0, picks_card = 0, picks_card_first = 0, picks_first = 0, picks_last = 0, picks_card_last = 0;
    uint64_t kv_reserve = 0;
    std::string usage_path;
    bool track_on = false;
    // ---- SpecMoEOff++ (STRATA_Q4_ASYNC_ELASTIC): non-blocking async tick() state machine on promo_stream
    static constexpr int kMaxAsyncSwaps = 8;
    enum class AsyncState { Idle, UsageInFlight, DemoteCopy, PromoteCopy, FinalizeA };
    struct AsyncSwapPair { uint32_t A = 0, B = 0; size_t sz = 0; uint64_t offA = 0, offB = 0; };
    AsyncState async_st = AsyncState::Idle;
    bool async_inited = false;
    bool async_failed = false;
    cudaStream_t promo_stream = nullptr;
    cudaEvent_t ev_usage_ready = nullptr, ev_promo_done = nullptr, ev_s_rerouted = nullptr;
    float* h_delta_pinned = nullptr;
    uint8_t* async_stage = nullptr;
    size_t async_stage_stride = 0;
    const uint8_t** h_null_pinned = nullptr;   // pinned single nullptr for async d_vram_slab_ptrs clear
    std::vector<AsyncSwapPair> active_swaps;
    double async_tokens_pending = 0.0;

    void drain_async() {
        if (async_st == AsyncState::Idle) return;
        if (promo_stream) cudaStreamSynchronize(promo_stream);
        cudaDeviceSynchronize();
        if (async_st == AsyncState::DemoteCopy || async_st == AsyncState::PromoteCopy) {
            // Complete pending swaps safely on quiet GPU
            for (size_t i = 0; i < active_swaps.size(); ++i) {
                const auto& sw = active_swaps[i];
                if (async_st == AsyncState::DemoteCopy) {
                    cudaMemcpy(range.base() + sw.offA, ap(sw.offB), sw.sz, cudaMemcpyHostToDevice);
                }
                std::memcpy(ap(sw.offB), async_stage + i * async_stage_stride, sw.sz);
                std::swap(off[sw.A], off[sw.B]);
                std::swap(end[sw.A], end[sw.B]);
            }
            swaps += static_cast<uint64_t>(active_swaps.size());
        } else if (async_st == AsyncState::FinalizeA) {
            for (size_t i = 0; i < active_swaps.size(); ++i) {
                const auto& sw = active_swaps[i];
                std::memcpy(ap(sw.offB), async_stage + i * async_stage_stride, sw.sz);
                std::swap(off[sw.A], off[sw.B]);
                std::swap(end[sw.A], end[sw.B]);
            }
            swaps += static_cast<uint64_t>(active_swaps.size());
        }
        active_swaps.clear();
        async_st = AsyncState::Idle;
    }
    // ---- E4a expert helper card (the tier's fourth home; off by default — every member below is then inert).  Fixed key map:
    // helper_off[z] = offset of key z's staged copy inside the helper card's block (kNotStaged when not staged).  Expert bytes are immutable,
    // so the map never changes after staging: a tick() swap moves an expert's runtime HOME between the card prefix and the pinned arena, and a
    // staged copy is never a swap candidate (candidates are picked from off / end / arena_hi — a helper allocation is neither the card range
    // nor the arena).  publish() writes the helper card's table from this map alongside the runtime table; the runtime table (h_tab / d_tab)
    // gets byte-identical values to the flag-off run, and no helper-card address ever enters h_tab, d_tab or the rdna23 tables.
    static constexpr uint64_t kNotStaged = ~0ull;
    int helper_dev = -1;                       // the helper card ordinal (ElasticOptions::helper_device), -1: off
    uint8_t* helper_pool = nullptr;            // the helper card's VRAM block (allocated while the helper card is current)
    uint8_t** h_helper_tab = nullptr;          // pinned host mirror of the helper card's table
    const uint8_t** d_helper_tab = nullptr;    // the helper card's device table [n]: helper-side address of the staged slab, or nullptr
    std::vector<uint64_t> helper_off;          // per key: offset inside helper_pool, kNotStaged when not staged
    uint64_t helper_bytes = 0;
    int helper_n = 0;
    // ---- E4b helper dispatch (the launch on the helper card, off by default — every member below is then inert and the single-block arena and
    // today's stage() run byte-identically).  When staging is on AND the pinned split + row ring could be built, the staged experts' AUTHORITATIVE
    // copy is the helper card's block: the pinned arena is split into [arena_lo, hole_lo) and [hole_hi, arena_hi) and the staged pool range
    // [hole_lo, hole_hi) is released from pinned RAM (the RAM relief).  Their runtime home is a pinned row of the shared ring (the SSD tier's
    // machinery: the same slots, stride and LRU), and stage() returns the layer's selected staged experts into those rows with D2H copies on the
    // helper card's own stream — DMA helper-VRAM -> pinned row -> primary-card kernel read is the only motion a staged expert's bytes take
    // (the RemoteExperts begin/finish discipline; the primary card never dereferences a helper-card pointer, and the helper card runs no kernels).
    // A staged expert that fails its helper read re-homes mid-run: its row is read from the model file through the SSD tier's DirectFile path.
    uint64_t hole_lo = 0, hole_hi = 0;     // the staged pool range released from pinned RAM (hole_hi == 0: no split — the E4a replica mode)
    cudaStream_t s_helper = nullptr;       // the helper card's stream: staging uploads and row returns, never a kernel
    bool helper_dma_broken = false;        // fail-soft: after a failed helper-card read the staged rows read through the model file instead
    bool helper_pending = false;           // row copies (refills or warms) are queued on the helper stream and not yet drained by a stage() call
    uint64_t row_refills = 0, row_hits = 0, row_warms = 0;   // the staged rows this run refilled / found in place / warmed ahead of use (report only)

    uint64_t prefix_bytes(int64_t mapped, uint64_t G) const { return std::min<uint64_t>(total, static_cast<uint64_t>(mapped) * G); }

    // writes the table from the current prefix and uploads it
    bool publish(uint64_t prefix, std::string& err) {
        const uint8_t* vbase = range.base();
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const size_t z = static_cast<size_t>(k);
            if (hole_hi > 0 && helper_off[z] != kNotStaged) h_tab[z] = slot_of[z] >= 0 && ring ? ring + static_cast<size_t>(slot_of[z]) * stride : nullptr;   // E4b: a staged expert's home is its pinned row (null until stage() fills one); never the card, never the helper card
            else if (end[z] <= prefix) h_tab[z] = vbase + off[z];
            else if (!is_ssd.empty() && is_ssd[z]) h_tab[z] = slot_of[z] >= 0 ? ring + static_cast<size_t>(slot_of[z]) * stride : nullptr;
            else if (uint8_t* ep = evict_ptr_for(off[z], end[z])) h_tab[z] = ep;
            else h_tab[z] = ap_dev(off[z]);
        }
        cudaError_t e = cudaMemcpy(d_tab, h_tab, static_cast<size_t>(n_exp_total) * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cu_msg(e, "slab table upload"); return false; }
        int nv = 0;
        uint64_t bv = 0;
        m->rdna23_host_slabs.resize(static_cast<size_t>(n_exp_total));
        m->rdna23_vram_slabs.resize(static_cast<size_t>(n_exp_total));
        for (int64_t k = 0; k < n_exp_total; ++k) {
            const size_t z = static_cast<size_t>(k);
            const bool in = end[z] <= prefix;
            m->expert_in_vram[z] = in ? 1 : 0;
            m->rdna23_vram_slabs[z] = in ? h_tab[z] : nullptr;
            m->rdna23_host_slabs[z] = in ? nullptr : h_tab[z];
            if (in) { ++nv; bv += m->experts[z].body_bytes; }
        }
        m->experts_vram = nv;
        m->experts_host = static_cast<int>(n_exp_total) - nv;
        m->expert_vram_bytes = bv;
        m->expert_host_bytes = total - bv;
        if (!m->sync_rdna23_slab_split(err)) return false;
        // E4a dual published tables: when helper-card staging is on, its table is published from the fixed staged map right here (the mechanism a
        // later re-home of the staged set builds on).  Off (default): this block never runs and publish() is the flag-off function.  The upload
        // runs while the helper card is current and restores the previous context; a failed upload ends staging fail-soft — the runtime tables
        // published above are already the normal ones, so the run keeps its today's homes.
        if (helper_dev >= 0 && d_helper_tab) {
            for (int64_t k = 0; k < n_exp_total; ++k)
                h_helper_tab[static_cast<size_t>(k)] =
                    helper_off[static_cast<size_t>(k)] != kNotStaged ? helper_pool + helper_off[static_cast<size_t>(k)] : nullptr;
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(helper_dev);
            cudaError_t he = cudaMemcpy(d_helper_tab, h_helper_tab, static_cast<size_t>(n_exp_total) * sizeof(void*), cudaMemcpyHostToDevice);
            if (he != cudaSuccess) {
                std::fprintf(stderr, "q4lite tier: helper card %d: slab table upload failed (%s): the staged copies are dropped, every expert keeps its home\n",
                             helper_dev, cudaGetErrorString(he));
                (void) cudaGetLastError();
                cudaFree(const_cast<uint8_t**>(d_helper_tab));
                cudaFreeHost(h_helper_tab);
                cudaFree(helper_pool);
                d_helper_tab = nullptr; h_helper_tab = nullptr; helper_pool = nullptr;
                if (hole_hi == 0) {   // E4a replica mode: nothing was removed from the RAM tier, staging just ends
                    helper_off.assign(static_cast<size_t>(n_exp_total), kNotStaged);
                    helper_n = 0; helper_bytes = 0;
                    helper_dev = -1;
                } else {   // E4b holed mode: the staged bytes are only on the helper card, whose table just failed — the pinned rows stay, fed from the model file (the fail-soft home), and the pinned runtime tables published above already carry them
                    helper_dma_broken = true;
                }
                cudaSetDevice(prev);
                m->d_helper_slab_ptrs = nullptr;
                m->helper_device = -1;
                m->experts_helper = 0;
                m->expert_helper_bytes = 0;
                m->expert_helper_home.clear();
            } else {
                cudaSetDevice(prev);
            }
        }
        return true;
    }
    int64_t resident_count(uint64_t prefix) const {
        int64_t n = 0;
        for (int64_t k = 0; k < n_exp_total; ++k) {
            if (hole_hi > 0 && helper_off[static_cast<size_t>(k)] != kNotStaged) continue;   // E4b: a staged expert never lives on the card (its off sits in the released pool range)
            n += end[static_cast<size_t>(k)] <= prefix ? 1 : 0;
        }
        return n;
    }
};

ElasticExperts::ElasticExperts() : p_(new Impl) {}
ElasticExperts::~ElasticExperts() { release(); delete p_; }

void ElasticExperts::release() {
    if (!p_) return;
    if (p_->track_on && p_->rounds && !p_->quiet) {
        std::printf("usage tracking: %llu rounds, %llu swaps, %.1f %% of the routed experts were on the card (first round %.1f %%, now %.1f %%)\n", static_cast<unsigned long long>(p_->rounds), static_cast<unsigned long long>(p_->swaps),
                    p_->picks ? 100.0 * static_cast<double>(p_->picks_card) / static_cast<double>(p_->picks) : 0.0, p_->picks_first ? 100.0 * static_cast<double>(p_->picks_card_first) / static_cast<double>(p_->picks_first) : 0.0, p_->picks_last ? 100.0 * static_cast<double>(p_->picks_card_last) / static_cast<double>(p_->picks_last) : 0.0);
    }
    if (p_->track_on && p_->tokens_seen >= 256 && !p_->usage_path.empty()) usage_save(p_->usage_path, p_->longterm, p_->total, p_->lt_tokens);
    if (!p_->n_ssd && p_->arena_hi && !p_->quiet) std::printf("drive reads of experts: 0 (every expert was in VRAM or pinned RAM)\n");
    if (p_->n_ssd && p_->st_calls && !p_->quiet) std::printf("%s\n", report().c_str());   // what the SSD tier did over the run
    p_->drain_async();
    if (p_->promo_stream) { cudaStreamDestroy(p_->promo_stream); p_->promo_stream = nullptr; }
    if (p_->ev_usage_ready) { cudaEventDestroy(p_->ev_usage_ready); p_->ev_usage_ready = nullptr; }
    if (p_->ev_promo_done) { cudaEventDestroy(p_->ev_promo_done); p_->ev_promo_done = nullptr; }
    if (p_->ev_s_rerouted) { cudaEventDestroy(p_->ev_s_rerouted); p_->ev_s_rerouted = nullptr; }
    if (p_->h_delta_pinned) { cudaFreeHost(p_->h_delta_pinned); p_->h_delta_pinned = nullptr; }
    if (p_->async_stage) { cudaFreeHost(p_->async_stage); p_->async_stage = nullptr; }
    if (p_->h_null_pinned) { cudaFreeHost(const_cast<uint8_t**>(p_->h_null_pinned)); p_->h_null_pinned = nullptr; }
    p_->async_inited = p_->async_failed = false;
    p_->async_stage_stride = 0;
    if (p_->hole_hi > p_->hole_lo && p_->st_calls && !p_->quiet) std::printf("expert helper rows: %llu refilled from card %d, %llu found in place, %llu warmed ahead of use\n",
        static_cast<unsigned long long>(p_->row_refills), p_->helper_dev, static_cast<unsigned long long>(p_->row_hits), static_cast<unsigned long long>(p_->row_warms));
    if (p_->s_helper) {   // E4b: drain the helper card's queue (a speculative warm can still be in flight) before the pinned ring it writes into is freed
        int prev = 0;
        cudaGetDevice(&prev);
        if (p_->helper_dev >= 0) cudaSetDevice(p_->helper_dev);
        cudaStreamSynchronize(p_->s_helper);
        cudaSetDevice(prev);
    }
    cudaDeviceSynchronize();
    p_->range.release();
    for (auto& sg : p_->evict_segs) if (sg.ptr) cudaFreeHost(sg.ptr);
    p_->evict_segs.clear();
    if (p_->arena) { cudaFreeHost(p_->arena); p_->arena = nullptr; }
    p_->arena_dev = nullptr;
    p_->halo_uma = false;
    if (p_->ring) { cudaFreeHost(p_->ring); p_->ring = nullptr; }
    if (p_->h_tab) { cudaFreeHost(const_cast<uint8_t**>(p_->h_tab)); p_->h_tab = nullptr; }
    if (p_->ridx_host) { cudaFreeHost(p_->ridx_host); p_->ridx_host = nullptr; p_->ridx_cap = 0; }
    p_->df.close();
    if (p_->m) { p_->m->stager = nullptr; p_->m->tracker = nullptr; }
    if (p_->swap_stage) { cudaFreeHost(p_->swap_stage); p_->swap_stage = nullptr; }
    if (p_->m && p_->m->d_usage) { cudaFree(p_->m->d_usage); p_->m->d_usage = nullptr; }
    if (p_->d_tab) { cudaFree(p_->d_tab); p_->d_tab = nullptr; }
    // E4a helper card allocations live in the helper card's context: free them while that card is current (guarded — off: nothing exists).
    if (p_->helper_pool || p_->d_helper_tab) {
        int prev = 0;
        cudaGetDevice(&prev);
        if (p_->helper_dev >= 0) cudaSetDevice(p_->helper_dev);
        if (p_->d_helper_tab) cudaFree(const_cast<uint8_t**>(p_->d_helper_tab));
        if (p_->helper_pool) cudaFree(p_->helper_pool);
        cudaSetDevice(prev);
        p_->d_helper_tab = nullptr;
        p_->helper_pool = nullptr;
        p_->helper_off.clear();
        p_->helper_n = 0;
        p_->helper_bytes = 0;
        p_->helper_dev = -1;
        if (p_->m) { p_->m->d_helper_slab_ptrs = nullptr; p_->m->helper_device = -1; p_->m->experts_helper = 0; p_->m->expert_helper_bytes = 0; p_->m->expert_helper_home.clear(); }
    }
    if (p_->h_helper_tab) { cudaFreeHost(p_->h_helper_tab); p_->h_helper_tab = nullptr; }
    // E4b dispatch state (guarded — off: nothing of this exists).  The helper stream belongs to the helper card's context: destroy it there.
    if (p_->s_helper) {
        int prev = 0;
        cudaGetDevice(&prev);
        if (p_->helper_dev >= 0) cudaSetDevice(p_->helper_dev);
        cudaStreamDestroy(p_->s_helper);
        cudaSetDevice(prev);
        p_->s_helper = nullptr;
    }
    if (p_->arena2) { cudaFreeHost(p_->arena2); p_->arena2 = nullptr; }
    p_->hole_lo = p_->hole_hi = 0;
    p_->helper_dma_broken = false;
    p_->row_refills = p_->row_hits = p_->row_warms = 0;
    if (p_->m) { p_->m->d_slab_ptrs = nullptr; p_->m->d_sec4 = nullptr; p_->m = nullptr; }
    mapped_ = total_chunks_ = 0;
}

bool ElasticExperts::init(const Q4File& f, GpuModel& model, const ElasticOptions& opt, std::string& err) {
    release();
    Impl& I = *p_;
    I.m = &model;
    I.quiet = opt.quiet;
    I.halo_uma = halo_q4_on();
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
        // a per-user profile from an earlier run: the experts that run really used go first (the placement starts warm); the others keep the file's STRP order
        std::vector<float> lt;
        float lt_tokens = 0;
        if (opt.swaps_per_round > 0 && usage_load(opt.usage_path, n, I.total, lt, lt_tokens) && lt_tokens >= 256.0f) {
            std::vector<uint32_t> rankpos(n);
            for (size_t i = 0; i < n; ++i) rankpos[order[i]] = static_cast<uint32_t>(i);
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const float va = lt[a] >= 2.0f ? lt[a] : 0.0f, vb = lt[b] >= 2.0f ? lt[b] : 0.0f;
                if (va != vb) return va > vb;
                return rankpos[a] < rankpos[b];
            });
            I.longterm = lt;
            I.lt_tokens = lt_tokens;
            if (!opt.quiet) std::printf("q4lite tier: the placement starts from the usage profile %s (%.0f tokens)\n", opt.usage_path.c_str(), lt_tokens);
        }
        // a floor of card residents per slab size class: the swaps pair slabs of the same size, so a class with nothing on the card (Balanced: the 1.39 MB class, the coldest by hit per byte) could never swap.
        // The prefix that will be on the card is estimated from the free memory; the hottest members of a class that is short of the floor take the place of the coldest entries at the end of the prefix.
        {
            size_t fr = 0, tb = 0;
            cudaMemGetInfo(&fr, &tb);
            uint64_t av = fr > opt.floor_bytes ? fr - opt.floor_bytes : 0;
            if (opt.vram_cap_bytes) av = std::min<uint64_t>(av, opt.vram_cap_bytes);
            const uint64_t chunks = std::min<uint64_t>((I.total + gran_ - 1) / gran_, av / gran_);
            const uint64_t pest = std::min<uint64_t>(I.total, chunks * gran_);
            const size_t floor_n = static_cast<size_t>(std::max(1, cfg.n_layers));   // one per layer
            std::map<uint32_t, size_t> in_prefix, in_all;
            size_t cut = 0;
            uint64_t acc = 0;
            for (size_t i = 0; i < order.size(); ++i) {
                const uint32_t sz = static_cast<uint32_t>(model.experts[order[i]].body_bytes);
                ++in_all[sz];
                if (cut == i && acc + sz <= pest) { acc += sz; cut = i + 1; ++in_prefix[sz]; }
            }
            if (cut > 0 && cut < order.size()) {
                std::vector<uint32_t> prefix(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(cut)), rest(order.begin() + static_cast<std::ptrdiff_t>(cut), order.end());
                bool changed = false;
                for (const auto& c : in_all) {
                    const uint32_t sz = c.first;
                    const size_t want = std::min(floor_n, c.second);
                    size_t have = in_prefix[sz];
                    while (have < want) {
                        auto it = std::find_if(rest.begin(), rest.end(), [&](uint32_t k) { return static_cast<uint32_t>(model.experts[k].body_bytes) == sz; });
                        if (it == rest.end()) break;
                        const uint32_t k = *it;
                        rest.erase(it);
                        uint64_t freed = 0;
                        std::vector<uint32_t> out;
                        while (freed < sz) {   // the coldest entries of other classes that stay above their own floor make room
                            int found = -1;
                            for (size_t j = prefix.size(); j-- > 0;) {
                                const uint32_t sj = static_cast<uint32_t>(model.experts[prefix[j]].body_bytes);
                                if (sj != sz && in_prefix[sj] > std::min(floor_n, in_all[sj])) { found = static_cast<int>(j); break; }
                            }
                            if (found < 0) break;
                            const uint32_t sj = static_cast<uint32_t>(model.experts[prefix[static_cast<size_t>(found)]].body_bytes);
                            freed += sj;
                            --in_prefix[sj];
                            out.push_back(prefix[static_cast<size_t>(found)]);
                            prefix.erase(prefix.begin() + found);
                        }
                        if (freed < sz) { rest.insert(rest.begin(), k); rest.insert(rest.begin(), out.rbegin(), out.rend()); changed = true; break; }
                        prefix.push_back(k);
                        ++in_prefix[sz];
                        ++have;
                        rest.insert(rest.begin(), out.rbegin(), out.rend());
                        changed = true;
                    }
                }
                if (changed) {
                    order = prefix;
                    order.insert(order.end(), rest.begin(), rest.end());
                    if (!opt.quiet) std::printf("q4lite tier: the placement keeps at least %zu experts of every slab size on the card so the swaps can pair them\n", floor_n);
                }
            }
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
    // (a plain comparison, not std::min<int64_t>: on Windows HIP clang's cuda_wrappers/algorithm min<long long> and MSVC's have the same mangled name)
    const int64_t fit_chunks = static_cast<int64_t>(avail / gran_);
    const int64_t want = fit_chunks < total_chunks_ ? fit_chunks : total_chunks_;
    if (want > 0) I.range.map_range(0, want, [] { return 0ull; });
    mapped_ = 0;
    while (mapped_ < total_chunks_ && I.range.mapped(mapped_)) ++mapped_;
    const uint64_t P = I.prefix_bytes(mapped_, gran_);

    // ---- which experts live where: the card prefix [0, P), pinned RAM [P, R) within the budget, the drive beyond R (the coldest ones).  Pinning fails soft (the owner's rule: RAM before the drive, but never
    // a crash): when the driver cannot pin the RAM tier (or the ring) the budget shrinks and the coldest experts of the RAM tier go to the drive instead.
    uint64_t budget = opt.ram_budget_bytes;
    uint64_t max_body0 = 0;
    for (size_t z = 0; z < n; ++z) max_body0 = std::max<uint64_t>(max_body0, model.experts[z].body_bytes);
    const uint64_t slab_align = (max_body0 + 4095) / 4096 * 4096;
    // ---- E4b (guarded): the pool-order walk of the keys (only when the helper card flag is set; off: this block runs no statement).
    std::vector<uint32_t> pool_order;
    if (opt.helper_device >= 0 && opt.helper_budget_bytes > 0) {
        pool_order.resize(n);
        std::iota(pool_order.begin(), pool_order.end(), 0u);
        std::sort(pool_order.begin(), pool_order.end(), [&](uint32_t a, uint32_t b) { return I.off[a] < I.off[b]; });
    }
    uint64_t R = I.total;
    bool helper_card_broken = false;   // E4b (IMPORTANT 3 fix): once the helper card's dispatch setup has failed once, every later attempt pins the flag-off layout (no split) — the shrink loop below decides the tier, exactly as it would without the flag
    for (int attempt = 0;; ++attempt) {
        R = I.total;
        I.arena_lo = 0;
        I.n_ssd = 0;
        std::fill(I.is_ssd.begin(), I.is_ssd.end(), 0);
        if (budget) {
            uint64_t lo_raw = P > opt.kv_reserve_bytes ? P - opt.kv_reserve_bytes : 0;   // the experts the KV can evict from the prefix need a home in RAM
            I.arena_lo = I.slab_floor(lo_raw);
            const uint64_t home = P - I.arena_lo;
            const uint64_t room = budget > home ? budget - home : 0;
            uint64_t want_R = std::min<uint64_t>(I.total, P + room);
            if (want_R < I.total) {   // some experts stay on the drive: the pinned ring (default 1024 slots, measured: 256 slots read 2.4 GiB and decoded 40.5 tok/s, 2048 read 0.9 GiB and decoded 48.1) comes out of the same budget
                const uint64_t ring_bytes = static_cast<uint64_t>(std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024)) * slab_align;
                want_R = std::min<uint64_t>(I.total, P + (room > ring_bytes ? room - ring_bytes : 0));
            }
            if (want_R < I.total) {   // the last whole slab that ends within the budget
                R = P;
                for (size_t z = 0; z < n; ++z) if (I.end[z] <= want_R && I.end[z] > R) R = I.end[z];
                for (size_t z = 0; z < n; ++z) if (I.end[z] > R && I.end[z] > P) { I.is_ssd[z] = 1; ++I.n_ssd; }
            }
        }
        I.arena_hi = R;
        // the pinned copy behind the prefix (the drive's experts are left in the file), and the ring of the SSD tier
        bool ok = true;
        const char* what = "";
        I.arena_dev = nullptr;
        // ---- E4b (guarded): the staged map this R implies, as a hot-order contiguous pool range [hs_start, hs_end) of the RAM tier region.
        // When it is workable the arena is pinned as two blocks around it (flag-off runs the single-block allocation below, byte-identical).
        // The shared pin ring becomes the pinned rows the staged experts return into; a released range too small to leave room for rows
        // (or a STRATA_HALO_Q4 machine, whose arena is one coherent GTT block) keeps the E4a replica mode instead.
        uint64_t hs_start = 0, hs_end = 0;
        int hs_n = 0;
        if (!pool_order.empty() && !I.halo_uma && mapped_ < total_chunks_ && !helper_card_broken) {
            uint64_t acc = 0;
            for (uint32_t z : pool_order) {
                if (I.off[z] < P || I.off[z] >= I.arena_hi) continue;   // the RAM tier experts only (the pool tiles contiguously, so [P, arena_hi) holds whole slabs)
                const uint64_t b = static_cast<uint64_t>(model.experts[z].body_bytes);
                if (acc + b > opt.helper_budget_bytes) break;
                if (hs_n == 0) hs_start = I.off[z];
                acc += b;
                hs_end = I.end[z];
                ++hs_n;
            }
            const uint64_t min_rows = static_cast<uint64_t>(std::max(64, cfg.n_exp));   // the rows must still hold everything one layer can select
            if (hs_end > hs_start && (hs_end - hs_start) / 2 < min_rows * slab_align) hs_end = 0;   // rows would not fit under the released bytes: replica mode
        }
        const bool holed = hs_end > hs_start;
        I.hole_lo = holed ? hs_start : 0;
        I.hole_hi = holed ? hs_end : 0;
        const uint64_t pin_req = holed ? (hs_start - I.arena_lo) + (R - hs_end) : R - I.arena_lo;
        if (opt.test_pin_limit_bytes && pin_req > opt.test_pin_limit_bytes) {
            e = cudaErrorMemoryAllocation;
        } else if (I.halo_uma) {
#if defined(STRATA_USE_HIP)
            unsigned int flags = hipHostMallocPortable | hipHostMallocMapped;
#ifdef hipHostMallocCoherent
            flags |= hipHostMallocCoherent;
#endif
            void* hp = nullptr;
            e = hipHostMalloc(&hp, static_cast<size_t>(R - I.arena_lo), flags);
            if (e == cudaSuccess) {
                I.arena = static_cast<uint8_t*>(hp);
                void* dp = nullptr;
                e = cudaHostGetDevicePointer(&dp, hp, 0);
                if (e == cudaSuccess) I.arena_dev = static_cast<uint8_t*>(dp);
                else { cudaFreeHost(I.arena); I.arena = nullptr; }
            }
#else
            e = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(R - I.arena_lo));
#endif
        } else if (holed) {   // E4b: two pinned blocks around the released staged range (ap()/ap_dev() map the pool through them)
            e = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(hs_start - I.arena_lo));
            if (e == cudaSuccess) e = cudaMallocHost(reinterpret_cast<void**>(&I.arena2), static_cast<size_t>(R - hs_end));
            if (e != cudaSuccess) {
                if (I.arena2) { cudaFreeHost(I.arena2); I.arena2 = nullptr; }
                if (I.arena) { cudaFreeHost(I.arena); I.arena = nullptr; }
            }
        } else {
            e = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(R - I.arena_lo));
        }
        if (e != cudaSuccess) { I.arena = nullptr; I.arena_dev = nullptr; (void) cudaGetLastError(); ok = false; what = "the RAM tier"; }
        if (ok && (I.n_ssd || holed)) {
            I.align = 4096;
            I.stride = static_cast<size_t>(slab_align);
            I.slots = std::max<int>(cfg.n_exp, opt.ring_slots > 0 ? opt.ring_slots : 1024);   // a layer selects at most n_exp distinct experts; more slots keep the experts of earlier tokens
            if (!I.n_ssd && holed) {   // E4b rows: the ring stays strictly smaller than the pinned bytes it replaces (at most half of them)
                const int cap_slots = static_cast<int>(((hs_end - hs_start) / 2) / slab_align);
                if (cap_slots < I.slots) I.slots = cap_slots;
            }
            if ((opt.test_pin_limit_bytes && I.stride * static_cast<size_t>(I.slots) > opt.test_pin_limit_bytes) || cudaMallocHost(reinterpret_cast<void**>(&I.ring), I.stride * static_cast<size_t>(I.slots)) != cudaSuccess) { I.ring = nullptr; (void) cudaGetLastError(); ok = false; what = I.n_ssd ? "the ring of the SSD tier" : "the pinned rows of the expert helper"; }
        }
        if (ok && holed) {   // E4b (guarded): the helper card's block and its stream are built BEFORE the attempt is accepted — the staged slabs the load pass will
            // stream straight onto the card are exactly the pinned copies the split releases, so nothing may load before the hold exists.
            // IMPORTANT 3 fix: a failed card setup is not a hard error and not a single blind re-pin either — the split is undone while no weights have loaded,
            // the card is remembered broken, and this attempt exits through the very same shrink-and-retry path a failed pin uses: the next attempts pin the
            // flag-off layout (no hole, every expert with its full pinned home), with the driver's own fragmentation relief.
            const int hd = opt.helper_device;
            const uint64_t pool_bytes = hs_end - hs_start;
            int prev = 0;
            cudaGetDevice(&prev);
            bool hok = cudaSetDevice(hd) == cudaSuccess;
            if (hok) hok = cudaMalloc(reinterpret_cast<void**>(&I.helper_pool), static_cast<size_t>(pool_bytes)) == cudaSuccess;
            if (hok) hok = cudaStreamCreateWithFlags(&I.s_helper, cudaStreamNonBlocking) == cudaSuccess;
            const cudaError_t hwhy = hok ? cudaSuccess : cudaGetLastError();
            cudaSetDevice(prev);
            if (hok) {
                I.helper_dev = hd;
                I.helper_bytes = pool_bytes;
                I.helper_n = 0;
                I.helper_off.assign(n, Impl::kNotStaged);   // the fixed key map: staged keys -> their offset inside helper_pool (bytes immutable, so it never changes)
                uint64_t acc = 0;
                for (uint32_t z : pool_order) {
                    if (I.off[z] < hs_start || I.off[z] >= hs_end) continue;
                    I.helper_off[z] = acc;
                    acc += model.experts[z].body_bytes;
                    ++I.helper_n;
                }
            } else {
                std::fprintf(stderr, "strata-q4-lite: expert helper card %d: the dispatch setup failed (%s): the split is abandoned, the tier retries the flag-off layout and every expert keeps its full pinned home\n",
                             hd, cudaGetErrorString(hwhy));
                (void) cudaGetLastError();
                if (I.s_helper) { if (cudaSetDevice(hd) == cudaSuccess) { cudaStreamDestroy(I.s_helper); cudaSetDevice(prev); } I.s_helper = nullptr; }
                if (I.helper_pool) { if (cudaSetDevice(hd) == cudaSuccess) { cudaFree(I.helper_pool); cudaSetDevice(prev); } I.helper_pool = nullptr; }
                if (I.arena2) { cudaFreeHost(I.arena2); I.arena2 = nullptr; }
                if (I.arena) { cudaFreeHost(I.arena); I.arena = nullptr; I.arena_dev = nullptr; }
                if (I.ring) { cudaFreeHost(I.ring); I.ring = nullptr; }   // MINOR 7: the rows ring was allocated for this split; a retried flag-off attempt allocates its own ring only when the SSD tier needs one
                helper_card_broken = true;
                ok = false;
                what = "the expert helper card";
            }
        }
        if (ok) break;
        if (I.arena) { cudaFreeHost(I.arena); I.arena = nullptr; I.arena_dev = nullptr; }
        if (I.arena2) { cudaFreeHost(I.arena2); I.arena2 = nullptr; }
        I.hole_lo = I.hole_hi = 0;   // E4b: a failed attempt re-homes nothing
        if (mapped_ >= total_chunks_ && !I.n_ssd) break;   // everything fits on the card: the host copy is made when the first KV chunk asks (take)
        const uint64_t held = (holed ? (hs_start - I.arena_lo) + (R - hs_end) : R - I.arena_lo)
                            + static_cast<uint64_t>((I.n_ssd || holed) ? I.stride * static_cast<size_t>(I.slots) : 0);
        if (attempt >= 14 || held < (256ull << 20)) {
            err = std::string("the driver could not pin RAM for ") + what + " (" + std::to_string(held >> 20) + " MiB); lower --ram-budget-mib or raise --ram-reserve-mib";
            return false;
        }
        budget = held - std::max<uint64_t>(held / 6, 512ull << 20);   // 15 % smaller, at least 512 MiB: the coldest experts of the RAM tier go to the drive
        std::fprintf(stderr, "q4lite tier: pinning %llu MiB of RAM failed for %s: the RAM tier shrinks to %llu MiB and the coldest experts stay on the drive\n", static_cast<unsigned long long>(held >> 20), what, static_cast<unsigned long long>(budget >> 20));
    }
    if (mapped_ >= total_chunks_ && !I.arena) err.clear();
    I.kv_reserve = opt.kv_reserve_bytes;
    if (!opt.quiet) {   // the slab size classes: the swaps pair slabs of the same size, so a class with nothing on the card cannot swap
        std::map<uint32_t, std::pair<int, int>> cls;
        for (size_t z = 0; z < n; ++z) { auto& c = cls[static_cast<uint32_t>(model.experts[z].body_bytes)]; ++c.first; if (I.end[z] <= P) ++c.second; }
        std::printf("q4lite tier: slab size classes (bytes: on the card / all):");
        for (const auto& c : cls) std::printf(" %u: %d / %d;", c.first, c.second.second, c.second.first);
        std::printf("\n");
    }
    if (I.n_ssd || (I.hole_hi > I.hole_lo)) {
        if (!I.df.open(opt.path, err)) { err = I.n_ssd ? "the SSD tier cannot open " + opt.path + ": " + err : "the expert helper tier cannot open " + opt.path + ": " + err; return false; }
        I.align = std::max<uint32_t>(4096, I.df.sector_alignment());
        if (I.stride % I.align != 0) { err = "the ring stride is not a multiple of the drive's sector size"; return false; }
        if (reinterpret_cast<uintptr_t>(I.ring) % I.align != 0) { err = "the pinned ring is not sector aligned"; return false; }
        I.slot_owner.assign(static_cast<size_t>(I.slots), -1);
        I.slot_stamp.assign(static_cast<size_t>(I.slots), 0);
        I.slot_verified.assign(static_cast<size_t>(I.slots), 0);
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
        std::vector<uint32_t> hs_win;   // E4b: staged keys of the current window (off: never filled, the block below never runs)
        while (i < n) {
            if (I.is_ssd[by_file[i]]) { ++i; continue; }
            const uint64_t w0 = file_off[by_file[i]];
            size_t j = i;
            uint64_t w1 = w0;
            while (j < n && !I.is_ssd[by_file[j]] && file_off[by_file[j]] == w1 && w1 + model.experts[by_file[j]].body_bytes - w0 <= kStage) { w1 += model.experts[by_file[j]].body_bytes; ++j; }
            if (j == i) { err = "slab larger than the staging window"; cudaFreeHost(stage); return false; }
            if (!f.reader().read_at(base + w0, st, static_cast<size_t>(w1 - w0), err)) { cudaFreeHost(stage); return false; }
            for (size_t a = i; a < j; ++a) {
                const uint32_t k = by_file[a];
                const uint8_t* src = st + (file_off[k] - w0);
                const size_t nb = static_cast<size_t>(model.experts[k].body_bytes);
                if (I.end[k] <= P) {
                    e = cudaMemcpy(I.range.base() + I.off[k], src, nb, cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) { err = cu_msg(e, "expert upload"); cudaFreeHost(stage); return false; }
                } else if (I.hole_hi > I.hole_lo && I.helper_off[k] != Impl::kNotStaged) {
                    hs_win.push_back(k);   // E4b: its authoritative copy is the helper card — queued on its stream below (the pinned window is a legal H2D source)
                } else {
                    uint8_t* dst = I.ap(I.off[k]);
                    if (!dst) { err = "the RAM tier mapping refused an offset inside the staged range (a staged key reached the host copy path)"; cudaFreeHost(stage); return false; }   // ap()'s tripwire, made explicit here: a null source would crash the memcpy
                    std::memcpy(dst, src, nb);
                }
            }
            if (!hs_win.empty()) {
                int prev = 0;
                cudaGetDevice(&prev);
                cudaSetDevice(I.helper_dev);
                cudaError_t en = cudaSuccess;   // MINOR 8: every enqueue's status is collected, not just the last window entry's
                for (uint32_t k : hs_win) {
                    const cudaError_t ce = cudaMemcpyAsync(I.helper_pool + I.helper_off[k], st + (file_off[k] - w0), static_cast<size_t>(model.experts[k].body_bytes), cudaMemcpyHostToDevice, I.s_helper);
                    if (ce != cudaSuccess && en == cudaSuccess) en = ce;
                }
                const cudaError_t de = cudaStreamSynchronize(I.s_helper);   // CRITICAL 1 (reviewer option A, per-window drain): `st` is the ONE shared pinned staging window, and the next
                // iteration's read_at overwrites it.  s_helper runs on the helper card and is asynchronous with everything on this thread — the upload of THIS window must complete
                // before the window buffer is reused, or the next window's file read lands while the previous window's up-to-64 MiB DMA still reads st and the staged bytes are silently wrong.
                // (Double-buffering st would avoid the wait; a drained 64 MiB H2D costs a low-millisecond each window at load only, and one buffer keeps the load's memory exactly as the flag-off load's.)
                cudaSetDevice(prev);
                hs_win.clear();
                if (en != cudaSuccess) { err = cu_msg(en, "expert helper staging"); cudaFreeHost(stage); return false; }
                if (de != cudaSuccess) { err = cu_msg(de, "expert helper staging"); cudaFreeHost(stage); return false; }
            }
            i = j;
        }
    }
    if (I.s_helper) {
        cudaError_t hse = cudaStreamSynchronize(I.s_helper);   // redundant safety net after the per-window drains (reviewer minor 6 noted, kept): the staged copies must be on the helper card before its table is published
        if (hse != cudaSuccess) { err = cu_msg(hse, "expert helper staging"); cudaFreeHost(stage); return false; }
    }
    cudaFreeHost(stage);
    // ---- E4a expert helper card (off by default): stage the overflow experts of the RAM tier as ADDITIONAL copies on the helper card, hottest
    // first (the pool is hot-ordered, so the RAM tier region [P, arena_hi) walked by pool offset is already hot-first), whole slabs, capped by
    // the budget.  Nothing about the primary tier moves: P, the arena, the ring and the runtime tables are the ones the flag-off run got.  The
    // block allocates on the helper card only, is fail-soft (any failure leaves staging off and the run at today's homes), and restores the
    // previous device context before it returns — the primary card's arithmetic is untouched.
    if (I.hole_hi > I.hole_lo) {
        // E4b holed mode: the staged bytes were written onto the helper card by the load pass itself (their pinned copies are exactly what the
        // split removed).  Publish the helper card's table (the E4a dual-table machinery — its upload happens in publish()), mirror the
        // accounting, and report the split.  Table allocation failing is fail-soft: the dispatch never dereferences the helper table, so only
        // the second table is dropped and the row-return mechanism keeps running.
        cudaError_t he = cudaMallocHost(reinterpret_cast<void**>(&I.h_helper_tab), n * sizeof(void*));
        if (he == cudaSuccess) he = cudaMalloc(reinterpret_cast<void**>(&I.d_helper_tab), n * sizeof(void*));
        if (he != cudaSuccess) {
            std::fprintf(stderr, "strata-q4-lite: expert helper card %d: the helper table could not be allocated (%s): the rows keep working, the second table is off\n",
                         I.helper_dev, cudaGetErrorString(he));
            (void) cudaGetLastError();
            if (I.d_helper_tab) cudaFree(const_cast<uint8_t**>(I.d_helper_tab));
            if (I.h_helper_tab) cudaFreeHost(I.h_helper_tab);
            I.d_helper_tab = nullptr; I.h_helper_tab = nullptr;
        }
        model.helper_device = I.helper_dev;
        model.d_helper_slab_ptrs = I.d_helper_tab;   // published by publish(); in the dispatch mode no primary-card kernel ever reads it (the rows are the runtime home)
        model.experts_helper = I.helper_n;
        model.expert_helper_bytes = I.helper_bytes;
        model.expert_helper_home.assign(n, 0);
        for (size_t z = 0; z < n; ++z) if (I.helper_off[z] != Impl::kNotStaged) model.expert_helper_home[z] = 1;
        std::printf("expert helper: %d overflow experts (%.2f GiB) staged on card %d (budget %.2f GiB)\n",
                    I.helper_n, static_cast<double>(I.helper_bytes) / 1073741824.0, I.helper_dev,
                    static_cast<double>(opt.helper_budget_bytes) / 1073741824.0);
        if (!opt.quiet)
            std::printf("q4lite tier: expert helper dispatch on: the pinned arena releases %.2f GiB (pool %lld..%lld); rows ring %d slots x %zu MiB = %.2f GiB fed from card %d; the card prefix stays capped at %lld MiB\n",
                        static_cast<double>(I.helper_bytes) / 1073741824.0, static_cast<long long>(I.hole_lo >> 20), static_cast<long long>(I.hole_hi >> 20),
                        I.slots, I.stride >> 20, static_cast<double>(I.ring ? I.stride * static_cast<size_t>(I.slots) : 0) / 1073741824.0,
                        I.helper_dev, static_cast<long long>(I.hole_lo >> 20));
    } else if (opt.helper_device >= 0 && opt.helper_budget_bytes > 0 && !helper_card_broken) {
        I.helper_dev = opt.helper_device;
        int prev = 0;
        cudaGetDevice(&prev);
        size_t hfr0 = 0, htot = 0;
        if (cudaSetDevice(I.helper_dev) == cudaSuccess && cudaMemGetInfo(&hfr0, &htot) == cudaSuccess) {
            std::vector<uint32_t> by_pool(n);
            std::iota(by_pool.begin(), by_pool.end(), 0u);
            std::sort(by_pool.begin(), by_pool.end(), [&](uint32_t a, uint32_t b) { return I.off[a] < I.off[b]; });
            I.helper_off.assign(n, Impl::kNotStaged);
            uint64_t acc = 0;
            int cnt = 0;
            for (uint32_t z : by_pool) {
                if (I.off[z] < P || I.off[z] >= I.arena_hi) continue;   // on the card, or on the drive: not a RAM-tier expert
                const uint64_t b = static_cast<uint64_t>(model.experts[z].body_bytes);
                if (acc + b > opt.helper_budget_bytes) break;
                I.helper_off[z] = acc;
                acc += b;
                ++cnt;
            }
            cudaError_t he = cudaSuccess;
            if (cnt == 0) {
                std::fprintf(stderr, "strata-q4-lite: expert helper card %d: nothing to stage (RAM tier %lld MiB, budget %llu MiB)\n",
                             I.helper_dev, static_cast<long long>((I.arena_hi > P ? I.arena_hi - P : 0) >> 20),
                             static_cast<unsigned long long>(opt.helper_budget_bytes >> 20));
            } else {
                he = cudaMalloc(reinterpret_cast<void**>(&I.helper_pool), static_cast<size_t>(acc));
                for (uint32_t z : by_pool) {
                    if (he != cudaSuccess || I.helper_off[z] == Impl::kNotStaged) continue;
                    he = cudaMemcpy(I.helper_pool + I.helper_off[z], I.ap(I.off[z]), static_cast<size_t>(model.experts[z].body_bytes), cudaMemcpyHostToDevice);
                }
                if (he == cudaSuccess) he = cudaMallocHost(reinterpret_cast<void**>(&I.h_helper_tab), n * sizeof(void*));
                if (he == cudaSuccess) he = cudaMalloc(reinterpret_cast<void**>(&I.d_helper_tab), n * sizeof(void*));
                if (he != cudaSuccess) {   // fail-soft: staging ends, every expert keeps its home
                    std::fprintf(stderr, "strata-q4-lite: expert helper card %d: staging %llu MiB failed (%s): the overflow experts keep their homes\n",
                                 I.helper_dev, static_cast<unsigned long long>(acc >> 20), cudaGetErrorString(he));
                    (void) cudaGetLastError();
                    if (I.d_helper_tab) cudaFree(const_cast<uint8_t**>(I.d_helper_tab));
                    if (I.h_helper_tab) cudaFreeHost(I.h_helper_tab);
                    if (I.helper_pool) cudaFree(I.helper_pool);
                    I.d_helper_tab = nullptr; I.h_helper_tab = nullptr; I.helper_pool = nullptr;
                    I.helper_off.assign(n, Impl::kNotStaged);
                    I.helper_n = 0; I.helper_bytes = 0;
                    I.helper_dev = -1;
                } else {
                    I.helper_n = cnt;
                    I.helper_bytes = acc;
                    model.helper_device = I.helper_dev;
                    model.experts_helper = cnt;
                    model.expert_helper_bytes = acc;
                    model.expert_helper_home.assign(n, 0);
                    for (size_t z = 0; z < n; ++z) if (I.helper_off[z] != Impl::kNotStaged) model.expert_helper_home[z] = 1;
                    size_t hfr1 = 0;
                    const bool r1 = cudaMemGetInfo(&hfr1, &htot) == cudaSuccess;   // the read is reported only when it worked
                    if (r1) std::printf("expert helper: %d overflow experts (%.2f GiB) staged on card %d (budget %.2f GiB); card %d free %.2f GiB -> %.2f GiB\n",
                                        cnt, static_cast<double>(acc) / 1073741824.0, I.helper_dev,
                                        static_cast<double>(opt.helper_budget_bytes) / 1073741824.0,
                                        I.helper_dev, static_cast<double>(hfr0) / 1073741824.0, static_cast<double>(hfr1) / 1073741824.0);
                    else std::printf("expert helper: %d overflow experts (%.2f GiB) staged on card %d (budget %.2f GiB)\n",
                                     cnt, static_cast<double>(acc) / 1073741824.0, I.helper_dev,
                                     static_cast<double>(opt.helper_budget_bytes) / 1073741824.0);
                }
            }
            cudaSetDevice(prev);
        } else {
            std::fprintf(stderr, "strata-q4-lite: expert helper card %d: cudaSetDevice / cudaMemGetInfo failed: the overflow experts keep their homes\n", I.helper_dev);
            (void) cudaGetLastError();
            I.helper_dev = -1;
            cudaSetDevice(prev);
        }
    }
    if (!I.publish(P, err)) return false;
    model.d_slab_ptrs = I.d_tab;
    model.d_sec4 = I.range.base();
    if (I.d_helper_tab) model.d_helper_slab_ptrs = I.d_helper_tab;   // E4a: only when staging is on (off: the member stays the default nullptr)
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opt.quiet && I.n_ssd)
        std::printf("q4lite tier: %d experts (%.1f %%) stay in the model file (RAM budget %llu MiB): read through a pinned ring of %d slots when a layer selects them\n", I.n_ssd, 100.0 * I.n_ssd / static_cast<double>(n), static_cast<unsigned long long>(opt.ram_budget_bytes >> 20), I.slots);
    if (I.n_ssd || I.hole_hi > I.hole_lo) model.stager = this;   // E4b: the holed mode takes the same per-layer stage() hook (the SSD tier's machinery now also returns the staged experts' pinned rows)
    if (!I.halo_uma && opt.swaps_per_round > 0 && I.arena) {   // the usage tracking: only where there is a RAM tier to swap with (the host copy exists; disabled on Strix Halo UMA where carve-out and GTT share LPDDR5X)
        I.swaps_per_round = opt.swaps_per_round;
        I.usage_path = opt.usage_path;
        I.score.assign(n, 0.0f);
        if (I.longterm.size() != n) { I.longterm.assign(n, 0.0f); I.lt_tokens = 0.0f; }
        I.h_delta.assign(n, 0.0f);
        const bool ok = cudaMalloc(reinterpret_cast<void**>(&model.d_usage), n * sizeof(float)) == cudaSuccess && cudaMemset(model.d_usage, 0, n * sizeof(float)) == cudaSuccess &&
                        cudaMallocHost(reinterpret_cast<void**>(&I.swap_stage), slab_align) == cudaSuccess;
        if (ok) { I.track_on = true; model.tracker = this; }
        else { (void) cudaGetLastError(); std::fprintf(stderr, "q4lite tier: the usage tracking could not allocate its buffers: off\n"); }
    }
    else if (!opt.quiet) std::printf("q4lite tier: every expert is in VRAM or pinned RAM, nothing is read from the drive (RAM budget %llu MiB)\n", static_cast<unsigned long long>(opt.ram_budget_bytes >> 20));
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
    I.drain_async();
    {
        const cudaError_t se = cudaDeviceSynchronize();             // nothing may read the chunks that go
        if (se != cudaSuccess) { std::fprintf(stderr, "q4lite elastic: the card reports %s before the KV takes its chunks\n", cudaGetErrorString(se)); return false; }
    }
    const int64_t new_mapped = mapped_ - n;
    uint64_t lo = I.prefix_bytes(new_mapped, gran_);
    const uint64_t hi = I.prefix_bytes(mapped_, gran_);
    if (!I.arena && bw::elastic_on()) {
        // Blackwell B7 fix: allocate ONLY the newly evicted slab range on host (0 duplicate bytes, no 23.3 GiB host-pin bomb!)
        const uint64_t seg_lo = I.slab_floor(lo);
        const uint64_t seg_hi = hi >= I.total ? I.total : I.slab_floor(hi);
        if (seg_hi > seg_lo) {
            uint8_t* seg_ptr = nullptr;
            if (cudaMallocHost(reinterpret_cast<void**>(&seg_ptr), static_cast<size_t>(seg_hi - seg_lo)) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            if (cudaMemcpy(seg_ptr, I.range.base() + seg_lo, static_cast<size_t>(seg_hi - seg_lo), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaFreeHost(seg_ptr);
                return false;
            }
            I.evict_segs.push_back(Impl::EvictSeg{seg_lo, seg_hi, seg_ptr});
        }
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
    if (!I.arena) {                      // everything was on the card: the host copy is made now, of the whole prefix (one device-to-host pass)
        I.arena_dev = nullptr;
        cudaError_t ae = cudaSuccess;
        if (I.halo_uma) {
#if defined(STRATA_USE_HIP)
            unsigned int flags = hipHostMallocPortable | hipHostMallocMapped;
#ifdef hipHostMallocCoherent
            flags |= hipHostMallocCoherent;
#endif
            void* hp = nullptr;
            ae = hipHostMalloc(&hp, static_cast<size_t>(I.total), flags);
            if (ae == cudaSuccess) {
                I.arena = static_cast<uint8_t*>(hp);
                void* dp = nullptr;
                ae = cudaHostGetDevicePointer(&dp, hp, 0);
                if (ae == cudaSuccess) I.arena_dev = static_cast<uint8_t*>(dp);
                else { cudaFreeHost(I.arena); I.arena = nullptr; }
            }
#else
            ae = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(I.total));
#endif
        } else {
            ae = cudaMallocHost(reinterpret_cast<void**>(&I.arena), static_cast<size_t>(I.total));
        }
        if (ae != cudaSuccess) { I.arena = nullptr; I.arena_dev = nullptr; (void) cudaGetLastError(); return false; }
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
    I.drain_async();
    cudaDeviceSynchronize();
    size_t used = 0;
    while (used < chunks.size() && mapped_ < total_chunks_ && (I.arena || !I.evict_segs.empty())) {
        const unsigned long long h = chunks[used];
        if (I.hole_hi > I.hole_lo && static_cast<uint64_t>(mapped_) * gran_ >= I.hole_lo) break;   // E4b: chunks at or above the released staged range are never promoted; the regrown prefix stops at the edge of the staged region (the staged keys keep their pinned rows)
        if (!I.range.map_range(mapped_, mapped_ + 1, [h] { return h; })) break;
        const uint64_t chunk_lo = static_cast<uint64_t>(mapped_) * gran_, hi = std::min<uint64_t>(I.total, chunk_lo + gran_);
        const uint64_t lo = I.slab_floor(chunk_lo);   // the part of a slab cut by the boundary that lies in the chunk below was never written to the card
        if (!I.arena) {
            // Restore bytes from incremental evicted host segments (Blackwell B7 fix)
            bool ok = true;
            for (const auto& sg : I.evict_segs) {
                const uint64_t ov_lo = std::max(lo, sg.lo);
                const uint64_t ov_hi = std::min(hi, sg.hi);
                if (ov_hi > ov_lo) {
                    if (cudaMemcpy(I.range.base() + ov_lo, sg.ptr + (ov_lo - sg.lo), static_cast<size_t>(ov_hi - ov_lo), cudaMemcpyHostToDevice) != cudaSuccess) { ok = false; break; }
                }
            }
            if (!ok) { I.range.unmap(mapped_); break; }
            ++mapped_;
            ++used;
            ++promoted_;
            continue;
        }
        const uint64_t hi_c = I.hole_hi > I.hole_lo ? std::min<uint64_t>(hi, std::min<uint64_t>(I.arena_hi, I.hole_lo)) : std::min<uint64_t>(hi, I.arena_hi);   // the part beyond the RAM budget (the drive's experts) is not promoted; E4b: neither is anything at or above the staged region
        if (lo < I.arena_lo || hi_c <= lo) { I.range.unmap(mapped_); break; }
        if (cudaMemcpy(I.range.base() + lo, I.ap(lo), static_cast<size_t>(hi_c - lo), cudaMemcpyHostToDevice) != cudaSuccess) {
            I.range.unmap(mapped_);
            break;
        }
        ++mapped_;
        ++used;
        ++promoted_;
    }
    if (!I.arena && !I.evict_segs.empty()) {
        const uint64_t new_prefix = I.prefix_bytes(mapped_, gran_);
        // Free any incremental host segment now completely back on the card
        for (size_t i = 0; i < I.evict_segs.size();) {
            if (I.evict_segs[i].hi <= new_prefix) {
                if (I.evict_segs[i].ptr) cudaFreeHost(I.evict_segs[i].ptr);
                I.evict_segs.erase(I.evict_segs.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }
    for (size_t i = used; i < chunks.size(); ++i) core::vmm_chunk_free(chunks[i]);
    std::string err;
    I.publish(I.prefix_bytes(mapped_, gran_), err);
}


// ExpertTracker: every few dozen forward() calls the stream is synchronised, the routed-expert counts are read and cleared, the decayed scores updated, and hot experts of the RAM tier are swapped
// with cold experts of the card prefix (same slab size, so the slots stay as they are).  The expert on the card goes to the RAM tier's slot first (device to host), then the hot one is copied in.
bool ElasticExperts::tick(int n_tokens, cudaStream_t s, std::string& err) {
    Impl& I = *p_;
    if (!I.track_on) return true;
    I.tokens_pending += I.prev_n;
    I.prev_n = n_tokens;
    ++I.calls_since;

    // ---- SpecMoEOff++ (STRATA_Q4_ASYNC_ELASTIC=1): non-blocking 4-stage async promotion state machine on promo_stream ----
    // Zero cudaStreamSynchronize on compute stream `s`; 100% race-free two-step demote/promote!
    if (specmoeoff::async_elastic_on() && !I.async_failed) {
        const size_t n = static_cast<size_t>(I.n_exp_total);
        if (!I.async_inited) {
            I.async_inited = true;
            uint64_t max_b = 0;
            for (size_t z = 0; z < n; ++z) max_b = std::max<uint64_t>(max_b, static_cast<uint64_t>(I.m->experts[z].body_bytes));
            const size_t st_stride = static_cast<size_t>((max_b + 4095ull) & ~4095ull);
            bool aok = cudaStreamCreateWithFlags(&I.promo_stream, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaEventCreateWithFlags(&I.ev_usage_ready, cudaEventDisableTiming) == cudaSuccess &&
                       cudaEventCreateWithFlags(&I.ev_promo_done, cudaEventDisableTiming) == cudaSuccess &&
                       cudaEventCreateWithFlags(&I.ev_s_rerouted, cudaEventDisableTiming) == cudaSuccess &&
                       cudaMallocHost(reinterpret_cast<void**>(&I.h_delta_pinned), n * sizeof(float)) == cudaSuccess &&
                       cudaMallocHost(reinterpret_cast<void**>(&I.async_stage), static_cast<size_t>(Impl::kMaxAsyncSwaps) * st_stride) == cudaSuccess &&
                       cudaMallocHost(reinterpret_cast<void**>(const_cast<uint8_t***>(&I.h_null_pinned)), sizeof(void*)) == cudaSuccess;
            if (aok) {
                I.async_stage_stride = st_stride;
                *I.h_null_pinned = nullptr;
            } else {
                (void)cudaGetLastError();
                if (I.promo_stream) { cudaStreamDestroy(I.promo_stream); I.promo_stream = nullptr; }
                if (I.ev_usage_ready) { cudaEventDestroy(I.ev_usage_ready); I.ev_usage_ready = nullptr; }
                if (I.ev_promo_done) { cudaEventDestroy(I.ev_promo_done); I.ev_promo_done = nullptr; }
                if (I.ev_s_rerouted) { cudaEventDestroy(I.ev_s_rerouted); I.ev_s_rerouted = nullptr; }
                if (I.h_delta_pinned) { cudaFreeHost(I.h_delta_pinned); I.h_delta_pinned = nullptr; }
                if (I.async_stage) { cudaFreeHost(I.async_stage); I.async_stage = nullptr; }
                if (I.h_null_pinned) { cudaFreeHost(const_cast<uint8_t**>(I.h_null_pinned)); I.h_null_pinned = nullptr; }
                I.async_failed = true;
            }
        }
        if (!I.async_failed) {
            const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
            const uint8_t** d_vram_tab = const_cast<const uint8_t**>(I.m->d_vram_slab_ptrs);

            if (I.async_st == Impl::AsyncState::UsageInFlight) {
                if (cudaEventQuery(I.ev_promo_done) == cudaErrorNotReady) return true;
                const float tk = static_cast<float>(I.async_tokens_pending);
                const float ds = std::pow(kDecayShort, tk), dl = std::pow(kDecayLong, tk);
                double picks = 0, on_card = 0;
                for (size_t k = 0; k < n; ++k) {
                    const float d = I.h_delta_pinned[k];
                    I.score[k] = I.score[k] * ds + d;
                    I.longterm[k] = I.longterm[k] * dl + d;
                    picks += d;
                    if (I.end[k] <= prefix) on_card += d;
                }
                I.lt_tokens = I.lt_tokens * dl + tk;
                I.tokens_seen += I.async_tokens_pending;
                I.picks += static_cast<uint64_t>(picks);
                I.picks_card += static_cast<uint64_t>(on_card);
                I.picks_last = static_cast<uint64_t>(picks);
                I.picks_card_last = static_cast<uint64_t>(on_card);
                if (I.rounds == 0) { I.picks_first = static_cast<uint64_t>(picks); I.picks_card_first = static_cast<uint64_t>(on_card); }
                ++I.rounds;
                I.async_tokens_pending = 0.0;

                if (I.swaps_per_round <= 0 || I.tokens_seen < 16) {
                    I.async_st = Impl::AsyncState::Idle;
                    return true;
                }
                const uint64_t eff_kv_res = bw::elastic_on() ? std::min<uint64_t>(I.kv_reserve, prefix / 4) : I.kv_reserve;
                const uint64_t cardlim = prefix > eff_kv_res ? prefix - eff_kv_res : 0;
                std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> cls;
                for (size_t k = 0; k < n; ++k) {
                    if (!I.is_ssd.empty() && I.is_ssd[k]) continue;
                    const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
                    if (I.end[k] <= cardlim) cls[sz].first.push_back(static_cast<uint32_t>(k));
                    else if (I.off[k] >= prefix && I.end[k] <= I.arena_hi) cls[sz].second.push_back(static_cast<uint32_t>(k));
                }
                I.active_swaps.clear();
                const int max_batch = I.swaps_per_round < Impl::kMaxAsyncSwaps ? I.swaps_per_round : Impl::kMaxAsyncSwaps;
                for (auto& kv : cls) {
                    auto& card = kv.second.first;
                    auto& host = kv.second.second;
                    std::sort(card.begin(), card.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
                    std::sort(host.begin(), host.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
                    for (size_t i = 0; i < card.size() && i < host.size() && static_cast<int>(I.active_swaps.size()) < max_batch; ++i) {
                        const uint32_t A = card[i], B = host[i];
                        if (!(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.5f + 0.5f)) break;
                        const size_t sz = static_cast<size_t>(kv.first);
                        const size_t idx = I.active_swaps.size();
                        cudaError_t e = cudaMemcpyAsync(I.async_stage + idx * I.async_stage_stride, I.range.base() + I.off[A], sz, cudaMemcpyDeviceToHost, I.promo_stream);
                        if (e != cudaSuccess) { err = cu_msg(e, "async elastic demote D2H"); return false; }
                        I.active_swaps.push_back(Impl::AsyncSwapPair{A, B, sz, I.off[A], I.off[B]});
                    }
                }
                if (I.active_swaps.empty()) {
                    I.async_st = Impl::AsyncState::Idle;
                    return true;
                }
                cudaEventRecord(I.ev_promo_done, I.promo_stream);
                I.async_st = Impl::AsyncState::DemoteCopy;
                return true;
            }

            if (I.async_st == Impl::AsyncState::DemoteCopy) {
                if (cudaEventQuery(I.ev_promo_done) == cudaErrorNotReady) return true;
                // Reroute cold A -> pinned async_stage[i] on compute stream `s`, then copy hot B -> VRAM[offA] on promo_stream!
                for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                    const auto& sw = I.active_swaps[i];
                    uint8_t* stage_ptr = I.async_stage + i * I.async_stage_stride;
                    I.h_tab[sw.A] = stage_ptr;
                    I.m->expert_in_vram[sw.A] = 0;
                    if (sw.A < I.m->rdna23_vram_slabs.size()) I.m->rdna23_vram_slabs[sw.A] = nullptr;
                    if (sw.A < I.m->rdna23_host_slabs.size()) I.m->rdna23_host_slabs[sw.A] = stage_ptr;
                    cudaMemcpyAsync(I.d_tab + sw.A, I.h_tab + sw.A, sizeof(void*), cudaMemcpyHostToDevice, s);
                    if (d_vram_tab) cudaMemcpyAsync(d_vram_tab + sw.A, I.h_null_pinned, sizeof(void*), cudaMemcpyHostToDevice, s);
                }
                cudaEventRecord(I.ev_s_rerouted, s);
                cudaStreamWaitEvent(I.promo_stream, I.ev_s_rerouted, 0);
                for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                    const auto& sw = I.active_swaps[i];
                    cudaError_t e = cudaMemcpyAsync(I.range.base() + sw.offA, I.ap(sw.offB), sw.sz, cudaMemcpyHostToDevice, I.promo_stream);
                    if (e != cudaSuccess) { err = cu_msg(e, "async elastic promote H2D"); return false; }
                }
                cudaEventRecord(I.ev_promo_done, I.promo_stream);
                I.async_st = Impl::AsyncState::PromoteCopy;
                return true;
            }

            if (I.async_st == Impl::AsyncState::PromoteCopy) {
                if (cudaEventQuery(I.ev_promo_done) == cudaErrorNotReady) return true;
                // Point hot B -> VRAM[offA] on compute stream `s`
                for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                    const auto& sw = I.active_swaps[i];
                    const uint8_t* vptr = I.range.base() + sw.offA;
                    I.h_tab[sw.B] = vptr;
                    I.m->expert_in_vram[sw.B] = 1;
                    if (sw.B < I.m->rdna23_vram_slabs.size()) I.m->rdna23_vram_slabs[sw.B] = vptr;
                    if (sw.B < I.m->rdna23_host_slabs.size()) I.m->rdna23_host_slabs[sw.B] = nullptr;
                    cudaMemcpyAsync(I.d_tab + sw.B, I.h_tab + sw.B, sizeof(void*), cudaMemcpyHostToDevice, s);
                    if (d_vram_tab) cudaMemcpyAsync(d_vram_tab + sw.B, I.h_tab + sw.B, sizeof(void*), cudaMemcpyHostToDevice, s);
                }
                cudaEventRecord(I.ev_s_rerouted, s);
                I.async_st = Impl::AsyncState::FinalizeA;
                return true;
            }

            if (I.async_st == Impl::AsyncState::FinalizeA) {
                if (cudaEventQuery(I.ev_s_rerouted) == cudaErrorNotReady) return true;
                // Now `s` reads B from VRAM; safely copy A's bytes from async_stage into B's old RAM slot and finalize tables!
                for (size_t i = 0; i < I.active_swaps.size(); ++i) {
                    const auto& sw = I.active_swaps[i];
                    std::memcpy(I.ap(sw.offB), I.async_stage + i * I.async_stage_stride, sw.sz);
                    std::swap(I.off[sw.A], I.off[sw.B]);
                    std::swap(I.end[sw.A], I.end[sw.B]);
                    const uint8_t* hptr = I.ap_dev(I.off[sw.A]);
                    I.h_tab[sw.A] = hptr;
                    if (sw.A < I.m->rdna23_host_slabs.size()) I.m->rdna23_host_slabs[sw.A] = I.ap(I.off[sw.A]);
                    cudaMemcpyAsync(I.d_tab + sw.A, I.h_tab + sw.A, sizeof(void*), cudaMemcpyHostToDevice, s);
                }
                I.swaps += static_cast<uint64_t>(I.active_swaps.size());
                I.active_swaps.clear();
                I.async_st = Impl::AsyncState::Idle;
                return true;
            }

            // State == Idle: kick off async usage D2H + clear every 32 calls / 256 tokens without stalling `s`!
            if (I.calls_since < 32 && I.tokens_pending < 256) return true;
            cudaEventRecord(I.ev_usage_ready, s);
            cudaStreamWaitEvent(I.promo_stream, I.ev_usage_ready, 0);
            cudaError_t e = cudaMemcpyAsync(I.h_delta_pinned, I.m->d_usage, n * sizeof(float), cudaMemcpyDeviceToHost, I.promo_stream);
            if (e == cudaSuccess) e = cudaMemsetAsync(I.m->d_usage, 0, n * sizeof(float), I.promo_stream);
            if (e != cudaSuccess) { err = cu_msg(e, "async usage tracking"); return false; }
            cudaEventRecord(I.ev_promo_done, I.promo_stream);
            I.async_tokens_pending = I.tokens_pending;
            I.tokens_pending = 0;
            I.calls_since = 0;
            I.async_st = Impl::AsyncState::UsageInFlight;
            return true;
        }
    }

    if (I.calls_since < 32 && I.tokens_pending < 256) return true;
    const size_t n = static_cast<size_t>(I.n_exp_total);
    cudaError_t e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaMemcpy(I.h_delta.data(), I.m->d_usage, n * sizeof(float), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemset(I.m->d_usage, 0, n * sizeof(float));
    if (e != cudaSuccess) { err = cu_msg(e, "usage tracking"); return false; }
    const float tk = static_cast<float>(I.tokens_pending);
    const float ds = std::pow(kDecayShort, tk), dl = std::pow(kDecayLong, tk);
    const uint64_t prefix = I.prefix_bytes(mapped_, gran_);
    double picks = 0, on_card = 0;
    for (size_t k = 0; k < n; ++k) {
        const float d = I.h_delta[k];
        I.score[k] = I.score[k] * ds + d;
        I.longterm[k] = I.longterm[k] * dl + d;
        picks += d;
        if (I.end[k] <= prefix) on_card += d;
    }
    I.lt_tokens = I.lt_tokens * dl + tk;
    I.tokens_seen += I.tokens_pending;
    I.picks += static_cast<uint64_t>(picks);
    I.picks_card += static_cast<uint64_t>(on_card);
    I.picks_last = static_cast<uint64_t>(picks);
    I.picks_card_last = static_cast<uint64_t>(on_card);
    if (I.rounds == 0) { I.picks_first = static_cast<uint64_t>(picks); I.picks_card_first = static_cast<uint64_t>(on_card); }
    ++I.rounds;
    I.tokens_pending = 0;
    I.calls_since = 0;
    if (I.swaps_per_round <= 0 || I.tokens_seen < 16) return true;

    // candidates by slab size: card experts of the prefix (not the tail the KV may still take), RAM-tier experts of the pinned copy
    const uint64_t eff_kv_res = bw::elastic_on() ? std::min<uint64_t>(I.kv_reserve, prefix / 4) : I.kv_reserve;
    const uint64_t cardlim = prefix > eff_kv_res ? prefix - eff_kv_res : 0;
    std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> cls;   // size -> (card, host)
    for (size_t k = 0; k < n; ++k) {
        if (!I.is_ssd.empty() && I.is_ssd[k]) continue;
        if (I.hole_hi > I.hole_lo && I.helper_off[k] != Impl::kNotStaged) continue;   // E4b: staged experts stay on the helper card (their pool range is not the arena, their bytes are not in the swap machinery); publish() rewrites their rows from the fixed map
        const uint32_t sz = static_cast<uint32_t>(I.m->experts[k].body_bytes);
        if (I.end[k] <= cardlim) cls[sz].first.push_back(static_cast<uint32_t>(k));
        else if (I.off[k] >= prefix && I.end[k] <= I.arena_hi) cls[sz].second.push_back(static_cast<uint32_t>(k));
    }
    int done = 0;
    for (auto& kv : cls) {
        auto& card = kv.second.first;
        auto& host = kv.second.second;
        std::sort(card.begin(), card.end(), [&](uint32_t a, uint32_t b) { return I.score[a] < I.score[b]; });
        std::sort(host.begin(), host.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
        for (size_t i = 0; i < card.size() && i < host.size() && done < I.swaps_per_round; ++i) {
            const uint32_t A = card[i], B = host[i];
            if (!(I.score[B] >= 1.0f && I.score[B] > I.score[A] * 1.5f + 0.5f)) break;
            const size_t sz = static_cast<size_t>(kv.first);
            const uint8_t* hot_src = I.ap(I.off[B]);   // ap()'s tripwire guard: host swap candidates can never sit inside the staged range (staged keys are excluded from the candidate lists), so this only rejects a logic bug
            if (!hot_src) { err = "expert helper: a swap candidate sits inside the staged range"; return false; }
            std::memcpy(I.swap_stage, hot_src, sz);                                                    // the hot expert's bytes out of the RAM tier
            e = cudaMemcpy(I.ap(I.off[B]), I.range.base() + I.off[A], sz, cudaMemcpyDeviceToHost);             // the cold expert from the card into that slot
            if (e == cudaSuccess) e = cudaMemcpy(I.range.base() + I.off[A], I.swap_stage, sz, cudaMemcpyHostToDevice);   // the hot expert into the card slot
            if (e != cudaSuccess) { err = cu_msg(e, "expert swap"); return false; }
            std::swap(I.off[A], I.off[B]);
            std::swap(I.end[A], I.end[B]);
            ++done;
        }
    }
    if (done) {
        if (!I.publish(prefix, err)) return false;
        I.swaps += static_cast<uint64_t>(done);
    }
    return true;
}

bool ElasticExperts::has_ssd() const { return p_ && p_->n_ssd > 0; }

uint64_t ElasticExperts::pinned_bytes() const {
    if (!p_) return 0;
    const uint64_t arena_part = p_->arena ? (p_->hole_hi > p_->hole_lo ? (p_->hole_lo - p_->arena_lo) + (p_->arena_hi - p_->hole_hi) : p_->arena_hi - p_->arena_lo) : 0;   // E4b: holed mode counts the two blocks around the released staged range (off: the flag-off expression)
    return arena_part + (p_->ring ? static_cast<uint64_t>(p_->stride) * static_cast<size_t>(p_->slots) : 0);
}

bool ElasticExperts::stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) {
    Impl& I = *p_;
    if (I.n_ssd == 0 && I.hole_hi <= I.hole_lo) return true;   // E4b: holed mode makes this the per-layer row-return hook too (off: the flag-off early return)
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
        const bool hs = I.hole_hi > I.hole_lo && !I.is_ssd[k] && I.helper_off[k] != Impl::kNotStaged;   // E4b: a staged expert's home is a pinned row returned from the helper card
        if (!I.is_ssd[k] && !hs) continue;
        if (I.slot_of[k] >= 0) { I.slot_stamp[static_cast<size_t>(I.slot_of[k])] = I.tick; if (hs) ++I.row_hits; else ++I.st_hits; }
        else miss.push_back(k);
    }
    if (miss.empty() && I.hole_hi <= I.hole_lo) return true;
    std::vector<uint32_t> changed;
    uint32_t n_ssd_miss = 0, n_hs_file = 0;   // staged rows this call had to read through the drive (the broken-helper mode): they carry the helper name in errors
    for (uint32_t k : miss) {
        int slot = -1;
        for (int t = 0; t < I.slots; ++t) {
            const int c = (I.hand + t) % I.slots;
            if (I.slot_stamp[static_cast<size_t>(c)] != I.tick) { slot = c; break; }
        }
        if (slot < 0) { err = I.hole_hi > I.hole_lo ? "expert helper: more experts selected by one layer than ring slots" : "SSD tier: more experts selected by one layer than ring slots"; return false; }
        I.hand = (slot + 1) % I.slots;
        const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
        if (old >= 0) { I.slot_of[static_cast<size_t>(old)] = -1; I.h_tab[static_cast<size_t>(old)] = nullptr; changed.push_back(static_cast<uint32_t>(old)); }
        I.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
        I.slot_of[k] = slot;
        I.slot_stamp[static_cast<size_t>(slot)] = I.tick;
        I.slot_verified[static_cast<size_t>(slot)] = 0;   // the row is claimed; its bytes are not proven yet (a completed drive read or a drained helper copy proves them)
        uint8_t* dst = I.ring + static_cast<size_t>(slot) * I.stride;
        I.h_tab[k] = dst;
        changed.push_back(k);
        const bool hs = I.hole_hi > I.hole_lo && !I.is_ssd[k] && I.helper_off[k] != Impl::kNotStaged;
        if (hs && !I.helper_dma_broken && I.helper_pool) {   // E4b row return: DMA helper VRAM -> pinned row on the helper card's own stream (no kernel is ever launched there)
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(I.helper_dev);
            const cudaError_t he = cudaMemcpyAsync(dst, I.helper_pool + I.helper_off[k], static_cast<size_t>(I.m->experts[k].body_bytes), cudaMemcpyDeviceToHost, I.s_helper);
            cudaSetDevice(prev);
            if (he == cudaSuccess) { ++I.row_refills; I.helper_pending = true; continue; }   // provenance: the row keeps slot_verified == 0 until the finish drain below proves it
            std::fprintf(stderr, "q4lite tier: expert helper card %d: the row return could not be queued (%s): the staged rows fall back to reads through the model file\n",
                         I.helper_dev, cudaGetErrorString(he));
            (void) cudaGetLastError();
            I.helper_dma_broken = true;   // the keys already queued are checked by the sync below; from here on every staged row reads through the drive
        }
        const uint64_t len = (static_cast<uint64_t>(I.m->experts[k].body_bytes) + I.align - 1) / I.align * I.align;
        std::string serr;
        if (!I.df.submit(I.file_base + I.file_off[k], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(slot), serr)) { err = (hs ? "expert helper: " : "SSD tier: ") + serr; return false; }   // MINOR 5: a staged row read through the drive is named by its tier, not by the SSD tier
        ++I.st_reads;
        I.st_bytes += len;
        ++n_ssd_miss;
        if (hs) ++n_hs_file;
    }
    // every read of the layer in flight at once; wait for all of them
    const char* wpre = (n_hs_file > 0 && n_hs_file == n_ssd_miss) ? "expert helper" : "SSD tier";   // MINOR 5: the wait's messages follow the batch they are waiting for
    size_t done = 0;
    std::vector<platform::Completion> comp(64);
    while (done < n_ssd_miss) {
        const int r = I.df.wait(comp.data(), static_cast<int>(comp.size()), 20000);
        if (r <= 0) { err = std::string(wpre) + ": a read did not complete within 20 s"; return false; }
        for (int i = 0; i < r; ++i) {
            if (comp[static_cast<size_t>(i)].tag == platform::DirectFile::WAKE_TAG) continue;
            const int slot = static_cast<int>(comp[static_cast<size_t>(i)].tag);
            const int32_t owner = I.slot_owner[static_cast<size_t>(slot)];
            if (!comp[static_cast<size_t>(i)].ok || owner < 0 || comp[static_cast<size_t>(i)].bytes < static_cast<uint32_t>(I.m->experts[static_cast<size_t>(owner)].body_bytes)) { err = std::string(wpre) + ": a read of an expert failed or was short"; return false; }
            I.slot_verified[static_cast<size_t>(slot)] = 1;   // a completed drive read is a proven row
            ++done;
        }
    }
    if (I.hole_hi > I.hole_lo && I.helper_pending) {   // E4b finish: drain the helper card's row queue before the layer's kernels read the rows (host-side, the tier's existing staging-wait shape) — this also drains a speculative warm queued by the previous layer, whose rows this layer may consume as hits — and surface a failed copy here (the stage_err contract: an errored forward, never a crash)
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(I.helper_dev);
        const cudaError_t hre = cudaStreamSynchronize(I.s_helper);
        cudaSetDevice(prev);
        I.helper_pending = false;   // the queue is drained either way
        if (hre == cudaSuccess) {
            // IMPORTANT 2 (provenance, success side): every staged row whose helper copy this drain just confirmed becomes verified.  A later failed drain can then
            // tell a verified hit row (data already on the host — keep it) from a row whose copy died in the suspect stream (refeed or drop).
            for (size_t z = 0; z < static_cast<size_t>(I.n_exp_total); ++z)
                if (I.helper_off[z] != Impl::kNotStaged && I.slot_of[z] >= 0) I.slot_verified[static_cast<size_t>(I.slot_of[z])] = 1;
        } else {
            std::fprintf(stderr, "q4lite tier: expert helper card %d: a row return failed (%s): the staged rows fall back to reads through the model file\n",
                         I.helper_dev, cudaGetErrorString(hre));
            (void) cudaGetLastError();
            I.helper_dma_broken = true;
            // IMPORTANT 2 (provenance, failure side).  A row falls in exactly one class: VERIFIED (proven by an earlier completed read or drain) — its bytes are already
            // on the host and stay published, this layer's verified hits keep their rows and are never null-skipped by the MoE kernels; SUSPECT AND TOUCHED THIS LAYER
            // (stamp == tick: this call's helper refills, and hit rows whose pending warm died in the suspect stream) — re-read through the drive IN PLACE before the
            // layer's kernels run, so every routed expert still gets its bytes; SUSPECT AND NOT TOUCHED (an unproven warm row no live layer consumes) — dropped, refilled
            // on use.  Outputs are unchanged in every class.
            std::vector<uint32_t> refeed;
            for (size_t z = 0; z < static_cast<size_t>(I.n_exp_total); ++z) {
                if (I.helper_off[z] == Impl::kNotStaged || I.slot_of[z] < 0) continue;
                const int slot = static_cast<size_t>(I.slot_of[z]);
                if (I.slot_verified[slot]) continue;   // verified data already on the host: no suspect copy can spoil it — a queued row return only ever writes its own key's slab into the slot its key owns, and those bytes are immutable
                if (I.slot_stamp[slot] == I.tick) { refeed.push_back(static_cast<uint32_t>(z)); continue; }
                I.slot_owner[slot] = -1;
                I.slot_of[z] = -1;
                I.h_tab[z] = nullptr;
            }
            size_t rdone = 0, rsub = 0;
            std::vector<platform::Completion> rcomp(64);
            for (uint32_t k : refeed) {
                uint8_t* dst = I.ring + static_cast<size_t>(I.slot_of[k]) * I.stride;
                const uint64_t len = (static_cast<uint64_t>(I.m->experts[k].body_bytes) + I.align - 1) / I.align * I.align;
                std::string rerr;
                if (!I.df.submit(I.file_base + I.file_off[k], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(I.slot_of[k]), rerr)) { err = "expert helper: " + rerr; return false; }
                ++rsub;
            }
            while (rdone < rsub) {
                const int r = I.df.wait(rcomp.data(), static_cast<int>(rcomp.size()), 20000);
                if (r <= 0) { err = "expert helper: the fallback read of a staged row did not complete within 20 s"; return false; }
                for (int i = 0; i < r; ++i) {
                    if (rcomp[static_cast<size_t>(i)].tag == platform::DirectFile::WAKE_TAG) continue;
                    const int slot = static_cast<int>(rcomp[static_cast<size_t>(i)].tag);
                    const int32_t owner = I.slot_owner[static_cast<size_t>(slot)];
                    if (!rcomp[static_cast<size_t>(i)].ok || owner < 0 || rcomp[static_cast<size_t>(i)].bytes < static_cast<uint32_t>(I.m->experts[static_cast<size_t>(owner)].body_bytes)) { err = "expert helper: a fallback read of a staged row failed or was short"; return false; }
                    I.slot_verified[static_cast<size_t>(slot)] = 1;
                    ++rdone;
                }
            }
            e = cudaMemcpyAsync(const_cast<uint8_t**>(I.d_tab), I.h_tab, static_cast<size_t>(I.n_exp_total) * sizeof(void*), cudaMemcpyHostToDevice, s);   // one refresh publishes the refeeded rows, the kept rows and the dropped nulls together
            if (e != cudaSuccess) { err = cu_msg(e, "expert helper: table refresh after a broken row return"); return false; }
        }
    }
    // E4b pipelining (the begin for the next layer): warm the hottest staged experts of layer il + 1 into free rows on the helper card's stream,
    // queued after this layer's drained row returns; the finish sync above drains a pending warm at the next call, before its rows can be read.
    // Bytes are immutable and a slot holds exactly its key's slab, so a speculative fill is never wrong data; where a later layer routes to it, the fill already landed and the row is a hit.
    if (I.hole_hi > I.hole_lo && I.track_on && !I.helper_dma_broken && I.helper_pool && il + 1 < I.m->cfg.n_layers) {
        int warm = std::min(64, std::max(8, I.slots / 4));
        std::vector<uint32_t> hot;
        for (int eid = 0; eid < E; ++eid) {
            const uint32_t k = static_cast<uint32_t>(il + 1) * static_cast<uint32_t>(E) + static_cast<uint32_t>(eid);
            if (I.helper_off[k] == Impl::kNotStaged || I.slot_of[k] >= 0 || I.score[k] < 1.0f) continue;
            hot.push_back(k);
        }
        std::sort(hot.begin(), hot.end(), [&](uint32_t a, uint32_t b) { return I.score[a] > I.score[b]; });
        for (size_t h = 0; h < hot.size() && warm > 0; ++h) {
            const uint32_t k = hot[h];
            int slot = -1;
            for (int t = 0; t < I.slots; ++t) {
                const int c = (I.hand + t) % I.slots;
                if (I.slot_stamp[static_cast<size_t>(c)] != I.tick) { slot = c; break; }
            }
            if (slot < 0) break;
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(I.helper_dev);
            const cudaError_t he = cudaMemcpyAsync(I.ring + static_cast<size_t>(slot) * I.stride, I.helper_pool + I.helper_off[k], static_cast<size_t>(I.m->experts[k].body_bytes), cudaMemcpyDeviceToHost, I.s_helper);
            cudaSetDevice(prev);
            if (he != cudaSuccess) {   // the copy was not queued: the warm is abandoned.  The slot is poisoned (the failed call may have partially written it), so its old owner is dropped
                (void) cudaGetLastError();   // (refilled on use) and the key gains no row — an unproven row is never handed to a key
                const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
                if (old >= 0) { I.slot_of[static_cast<size_t>(old)] = -1; I.h_tab[static_cast<size_t>(old)] = nullptr; changed.push_back(static_cast<uint32_t>(old)); }
                I.slot_owner[static_cast<size_t>(slot)] = -1;
                I.slot_verified[static_cast<size_t>(slot)] = 0;
                break;
            }
            I.hand = (slot + 1) % I.slots;
            const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
            if (old >= 0) { I.slot_of[static_cast<size_t>(old)] = -1; I.h_tab[static_cast<size_t>(old)] = nullptr; changed.push_back(static_cast<uint32_t>(old)); }
            I.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
            I.slot_of[k] = slot;
            I.slot_stamp[static_cast<size_t>(slot)] = I.tick;
            I.slot_verified[static_cast<size_t>(slot)] = 0;   // the warm's bytes are proven when the next drain confirms them
            I.h_tab[k] = I.ring + static_cast<size_t>(slot) * I.stride;
            changed.push_back(k);
            ++I.row_warms;
            I.helper_pending = true;
            --warm;
        }
    }
    for (uint32_t k : changed) {
        if (I.m && k < I.m->rdna23_host_slabs.size()) I.m->rdna23_host_slabs[k] = I.h_tab[k];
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

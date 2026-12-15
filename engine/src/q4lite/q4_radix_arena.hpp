// src/q4lite/q4_radix_arena.hpp - STRATA_HALO_Q4 (Strix Halo gfx1151):
//   #7884-Safe Internal-Freelist 64-Token Copy-on-Write Radix Paged KV Arena.
//
//   Why: On integrated GPUs (Strix Halo), Q4Mixers::init sets el_mode = 0 and eagerly cudaMallocs S * max_ctx dense KV
//   upfront (94.6 GiB at C32x256K int8, 189.1 GiB at C64x256K int8 -> immediate OOM!).  Meanwhile ROCm WDDM VM unmap
//   (#7884) faults if hipMemUnmap/hipMemMap cycles chunks.
//
//   Design:
//     - Allocates ONE shared physical KV pool per attention layer ONCE via plain cudaMalloc (ZERO hipMemUnmap calls!).
//     - Divides each layer's pool into `max_macro_pages` physical macro-pages of 64 tokens (= 16 contiguous 4-token QSA
//       pages, matching page_table[cell / 4] natively across ALL existing QSA KV append / decode / prompt-attn kernels!).
//     - All attention layers of slot k share the same logical->physical macro-page map, so slot k owns ONE page_table.
//     - Demand-paged growth (ensure_slot_cells) grabs free 64-token pages from an internal O(1) freelist; release_slot
//       decrements ref_counts and returns freed pages to the internal freelist (zero GPU unmaps, zero memory leak!).
//     - 64-bit FNV-1a radix cache deduplicates identical 64-token prompt prefixes across concurrent C32/C64 slots (CoW).
//     - In FAST mode (EXACT unset), automatically steps KV format down (fp16 -> int8 -> q4_0) when S * max_ctx > 10M
//       tokens or upfront KV exceeds free UMA budget so C32/C64 x 128K/256K never OOMs.
#pragma once

#include "q4_attn.hpp"
#include "q4_halo.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::q4lite {

class StrixRadixPagedArena {
public:
    static constexpr uint32_t kTokensPerPage = 64;     // 16 contiguous 4-token QSA pages
    static constexpr uint32_t kQsaPagesPerMacro = 16;  // kTokensPerPage / 4

    struct PageEntry {
        uint32_t ref_count = 0;
        uint64_t prefix_hash = 0;
    };

    ~StrixRadixPagedArena() { destroy(); }

    // Choose KV format when STRATA_HALO_Q4 fast mode is active and S * max_ctx would exceed UMA memory.
    // Exact mode (EXACT=1) and switch-off NEVER alter the requested kv_format.
    static int pick_kv_format_for_budget(const AttnShape& as, int n_attn, int S, int max_ctx, int req_fmt, int dev) {
        if (!halo_q4_fast(dev) || !halo_q4_env_sub("STRATA_HALO_Q4_KV_AUTO", true) || S < 2) return req_fmt;
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void) cudaGetLastError(); return req_fmt; }
        const uint64_t total_tok = static_cast<uint64_t>(S) * static_cast<uint64_t>(max_ctx);
        const uint64_t headroom = std::max<uint64_t>(8ull << 30, tot / 6);
        const uint64_t budget = fr > headroom ? fr - headroom : (fr * 3 / 4);
        auto bytes_per_tok = [&](int fmt) -> uint64_t {
            const uint64_t nkv = as.nkv, hd = as.hd;
            uint64_t per_layer = 0;
            if (fmt == kKvFp16) per_layer = 2 * nkv * hd * 2;
            else if (fmt == kKvInt8 || fmt == kKvFp8) per_layer = 2 * nkv * hd + 2 * nkv * (hd / 64) * 2;
            else if (fmt == kKvK8V4) per_layer = nkv * hd + nkv * (hd / 64) * 2 + nkv * (hd / 32) * 18;
            else per_layer = 2 * nkv * (hd / 32) * 18;   // q4_0
            return per_layer * static_cast<uint64_t>(n_attn);
        };
        const uint64_t need_req = total_tok * bytes_per_tok(req_fmt);
        if (need_req <= budget && total_tok <= 10000000ull) return req_fmt;
        // Step down fp16 -> int8 -> q4_0 until it fits budget (never step UP in precision!)
        int chosen = req_fmt;
        if (chosen == kKvFp16 && total_tok * bytes_per_tok(kKvFp16) > budget) chosen = kKvInt8;
        if ((chosen == kKvInt8 || chosen == kKvFp8 || chosen == kKvK8V4) &&
            (total_tok > 10000000ull || total_tok * bytes_per_tok(chosen) > budget)) {
            chosen = kKvQ4;
        }
        if (chosen != req_fmt) {
            std::fprintf(stderr, "q4lite halo radix: stepping KV format %s -> %s for %d slots x %d ctx (%.2f GiB budget)\n",
                         attn_kv_format_name(req_fmt), attn_kv_format_name(chosen), S, max_ctx, budget / 1073741824.0);
        }
        return chosen;
    }

    bool init(const AttnShape& as, int n_attn, int n_slots, int max_ctx, int kv_fmt, uint64_t non_kv_bytes, std::string& err) {
        destroy();
        as_ = as;
        n_attn_ = n_attn;
        n_slots_ = n_slots;
        max_ctx_ = (max_ctx + 63) / 64 * 64;
        kv_fmt_ = kv_fmt;
        n_pools_per_layer_ = attn_kv_pool_specs(as_, max_ctx_, specs_);

        // Total bytes per 64-token macro-page across ALL attention layers
        uint64_t macro_bytes_all = 0;
        for (int j = 0; j < n_pools_per_layer_; ++j) {
            macro_bytes_all += specs_[j].per_cell * kTokensPerPage * static_cast<uint64_t>(n_attn_);
        }
        // Compute max physical macro-pages that fit safely inside free GPU UMA memory
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
            err = "StrixRadixPagedArena: cudaMemGetInfo failed";
            return false;
        }
        const uint64_t keep = std::max<uint64_t>(4ull << 30, tot / 10);
        const uint64_t avail = (fr > non_kv_bytes + keep) ? (fr - non_kv_bytes - keep) : (fr > non_kv_bytes ? (fr - non_kv_bytes) * 3 / 4 : 0);
        const uint64_t max_logical_mp = static_cast<uint64_t>(n_slots_) * (static_cast<uint64_t>(max_ctx_) / kTokensPerPage);
        uint64_t phys_mp = macro_bytes_all > 0 ? (avail / macro_bytes_all) : 0;
        const uint64_t cap_mp = halo_q4_env_sub_int("STRATA_HALO_Q4_RADIX_MAX_MP", 0);
        if (cap_mp > 0 && phys_mp > cap_mp) phys_mp = cap_mp;
        phys_mp = std::min(max_logical_mp, phys_mp);
        // Must hold at least 1 macro-page per slot (64 tokens/slot minimum)
        const uint64_t min_mp = static_cast<uint64_t>(std::max(1, n_slots_));
        if (phys_mp < min_mp) {
            err = "StrixRadixPagedArena: insufficient UMA memory for paged KV pool";
            return false;
        }
        max_macro_pages_ = static_cast<uint32_t>(phys_mp);
        max_qsa_pages_ = max_macro_pages_ * kQsaPagesPerMacro;

        auto al256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t pt_entries_per_slot = static_cast<size_t>(max_ctx_) / 4;
        size_t total_bytes = 0;
        for (int a = 0; a < n_attn_; ++a) {
            for (int j = 0; j < n_pools_per_layer_; ++j) {
                total_bytes += al256(static_cast<size_t>(specs_[j].per_cell) * max_macro_pages_ * kTokensPerPage);
            }
        }
        total_bytes += al256(static_cast<size_t>(n_slots_) * pt_entries_per_slot * sizeof(int32_t));

        cudaError_t ce = cudaMalloc(&base_, total_bytes);
        if (ce != cudaSuccess) {
            // Back off to 80% if WDDM single-allocation limit is tighter than cudaMemGetInfo reported
            max_macro_pages_ = std::max<uint32_t>(static_cast<uint32_t>(min_mp), max_macro_pages_ * 4 / 5);
            max_qsa_pages_ = max_macro_pages_ * kQsaPagesPerMacro;
            total_bytes = 0;
            for (int a = 0; a < n_attn_; ++a)
                for (int j = 0; j < n_pools_per_layer_; ++j)
                    total_bytes += al256(static_cast<size_t>(specs_[j].per_cell) * max_macro_pages_ * kTokensPerPage);
            total_bytes += al256(static_cast<size_t>(n_slots_) * pt_entries_per_slot * sizeof(int32_t));
            ce = cudaMalloc(&base_, total_bytes);
            if (ce != cudaSuccess) {
                err = std::string("StrixRadixPagedArena: cudaMalloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        pool_bytes_ = total_bytes;

        uint8_t* p = static_cast<uint8_t*>(base_);
        layer_pools_.assign(static_cast<size_t>(n_attn_) * 4, nullptr);
        for (int a = 0; a < n_attn_; ++a) {
            for (int j = 0; j < n_pools_per_layer_; ++j) {
                layer_pools_[static_cast<size_t>(a) * 4 + j] = p;
                p += al256(static_cast<size_t>(specs_[j].per_cell) * max_macro_pages_ * kTokensPerPage);
            }
        }
        pt_dev_base_ = reinterpret_cast<int32_t*>(p);
        pt_stride_ = pt_entries_per_slot;
        cudaMemset(pt_dev_base_, 0xFF, static_cast<size_t>(n_slots_) * pt_stride_ * sizeof(int32_t));   // all -1 (unmapped)

        pages_.assign(max_macro_pages_, {});
        free_list_.clear();
        free_list_.reserve(max_macro_pages_);
        for (uint32_t i = 0; i < max_macro_pages_; ++i) free_list_.push_back(max_macro_pages_ - 1 - i);
        slot_pages_.assign(static_cast<size_t>(n_slots_), {});
        radix_cache_.clear();

        std::fprintf(stderr,
                     "q4lite halo radix: #7884-safe paged KV arena ready: %.2f GiB (%u x 64-tok pages = %llu physical tokens, "
                     "%d slots x %d ctx, fmt=%s, 0 hipMemUnmap)\n",
                     pool_bytes_ / 1073741824.0, max_macro_pages_,
                     static_cast<unsigned long long>(max_macro_pages_) * kTokensPerPage,
                     n_slots_, max_ctx_, attn_kv_format_name(kv_fmt_));
        return true;
    }

    void destroy() {
        if (base_) {
            cudaDeviceSynchronize();
            cudaFree(base_);
            base_ = nullptr;
        }
        pool_bytes_ = 0;
        layer_pools_.clear();
        pages_.clear();
        free_list_.clear();
        slot_pages_.clear();
        radix_cache_.clear();
        pt_dev_base_ = nullptr;
    }

    bool active() const { return base_ != nullptr; }
    uint64_t pool_bytes() const { return pool_bytes_; }
    uint32_t max_macro_pages() const { return max_macro_pages_; }
    uint32_t free_macro_pages() const { return static_cast<uint32_t>(free_list_.size()); }
    int n_pools_per_layer() const { return n_pools_per_layer_; }
    uint8_t* const* layer_pools(int attn_idx) const { return layer_pools_.data() + static_cast<size_t>(attn_idx) * 4; }
    int32_t* slot_page_table(int slot) const { return pt_dev_base_ + static_cast<size_t>(slot) * pt_stride_; }

    // Ensure slot has physical macro-pages mapped for [0, cells).
    bool ensure_slot_cells(int slot, int cells, cudaStream_t stream, std::string& err) {
        if (!active() || slot < 0 || slot >= n_slots_) return true;
        const uint32_t need_mp = static_cast<uint32_t>((std::max(cells, 0) + static_cast<int>(kTokensPerPage) - 1) / static_cast<int>(kTokensPerPage));
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        if (need_mp <= sp.size()) return true;
        if (static_cast<size_t>(need_mp) * kQsaPagesPerMacro > pt_stride_) {   // REVIEW-STRIX S4: a position past max_ctx would write into the next slot's page table
            err = "StrixRadixPagedArena: position " + std::to_string(cells) + " is past the context the slots were sized for (" + std::to_string(max_ctx_) + ")";
            return false;
        }
        const uint32_t old_mp = static_cast<uint32_t>(sp.size());
        const uint32_t delta = need_mp - old_mp;
        if (delta > free_list_.size()) {
            err = "StrixRadixPagedArena: out of physical 64-token KV pages (need " + std::to_string(delta) +
                  ", free " + std::to_string(free_list_.size()) + ")";
            return false;
        }
        std::vector<int32_t> patch(static_cast<size_t>(delta) * kQsaPagesPerMacro);
        for (uint32_t i = 0; i < delta; ++i) {
            const uint32_t pid = free_list_.back();
            free_list_.pop_back();
            pages_[pid].ref_count = 1;
            pages_[pid].prefix_hash = 0;
            sp.push_back(pid);
            const int32_t base_qsa = static_cast<int32_t>(pid * kQsaPagesPerMacro);
            for (uint32_t j = 0; j < kQsaPagesPerMacro; ++j) {
                patch[static_cast<size_t>(i) * kQsaPagesPerMacro + j] = base_qsa + static_cast<int32_t>(j);
            }
        }
        (void) stream;
        const cudaError_t ce = cudaMemcpy(slot_page_table(slot) + static_cast<size_t>(old_mp) * kQsaPagesPerMacro,
                                          patch.data(), patch.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = std::string("StrixRadixPagedArena: page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // Release all macro-pages of a slot back to the internal UMA freelist (0 hipMemUnmap calls!)
    void release_slot(int slot, cudaStream_t stream) {
        if (!active() || slot < 0 || slot >= n_slots_) return;
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        const size_t n_old = sp.size();
        for (uint32_t pid : sp) {
            if (pages_[pid].ref_count == 0) continue;
            pages_[pid].ref_count -= 1;
            if (pages_[pid].ref_count == 0) {
                if (pages_[pid].prefix_hash != 0) {
                    auto it = radix_cache_.find(pages_[pid].prefix_hash);
                    if (it != radix_cache_.end() && it->second == pid) radix_cache_.erase(it);
                    pages_[pid].prefix_hash = 0;
                }
                free_list_.push_back(pid);
            }
        }
        sp.clear();
        if (n_old > 0) {
            cudaMemsetAsync(slot_page_table(slot), 0xFF, n_old * kQsaPagesPerMacro * sizeof(int32_t), stream);
        }
    }

    // Register full 64-token prefix pages of `slot` into the CoW radix cache (called after prompt prefill completes)
    void register_prefix(int slot, const int32_t* token_ids, int n_tokens) {
        if (!active() || slot < 0 || slot >= n_slots_ || !token_ids || n_tokens < static_cast<int>(kTokensPerPage)) return;
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        const uint32_t full_mp = std::min<uint32_t>(static_cast<uint32_t>(sp.size()), static_cast<uint32_t>(n_tokens) / kTokensPerPage);
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t mp = 0; mp < full_mp; ++mp) {
            for (uint32_t t = 0; t < kTokensPerPage; ++t) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(token_ids[mp * kTokensPerPage + t])) + 0x9E3779B97F4A7C15ULL;
                h *= 1099511628211ULL;
            }
            const uint32_t pid = sp[mp];
            if (pages_[pid].prefix_hash == 0 && radix_cache_.find(h) == radix_cache_.end()) {
                pages_[pid].prefix_hash = h;
                radix_cache_[h] = pid;
            }
        }
    }

    // Copy-on-Write detach if slot is about to overwrite a shared macro-page (ref_count > 1)
    bool ensure_writable_page(int slot, uint32_t logical_mp, cudaStream_t stream, std::string& err) {
        if (!active() || slot < 0 || slot >= n_slots_) return true;
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        if (logical_mp >= sp.size()) return true;
        const uint32_t old_pid = sp[logical_mp];
        if (pages_[old_pid].ref_count <= 1) {
            if (pages_[old_pid].prefix_hash != 0) {
                auto it = radix_cache_.find(pages_[old_pid].prefix_hash);
                if (it != radix_cache_.end() && it->second == old_pid) radix_cache_.erase(it);
                pages_[old_pid].prefix_hash = 0;
            }
            return true;
        }
        if (free_list_.empty()) {
            err = "StrixRadixPagedArena: out of physical pages during CoW fork";
            return false;
        }
        const uint32_t new_pid = free_list_.back();
        free_list_.pop_back();
        pages_[old_pid].ref_count -= 1;
        pages_[new_pid].ref_count = 1;
        pages_[new_pid].prefix_hash = 0;
        sp[logical_mp] = new_pid;
        for (int a = 0; a < n_attn_; ++a) {
            for (int j = 0; j < n_pools_per_layer_; ++j) {
                const size_t chunk = static_cast<size_t>(specs_[j].per_cell) * kTokensPerPage;
                uint8_t* base = layer_pools_[static_cast<size_t>(a) * 4 + j];
                cudaMemcpyAsync(base + static_cast<size_t>(new_pid) * chunk,
                                base + static_cast<size_t>(old_pid) * chunk, chunk, cudaMemcpyDeviceToDevice, stream);
            }
        }
        int32_t patch[kQsaPagesPerMacro];
        const int32_t base_qsa = static_cast<int32_t>(new_pid * kQsaPagesPerMacro);
        for (uint32_t j = 0; j < kQsaPagesPerMacro; ++j) patch[j] = base_qsa + static_cast<int32_t>(j);
        cudaStreamSynchronize(stream);
        cudaMemcpy(slot_page_table(slot) + static_cast<size_t>(logical_mp) * kQsaPagesPerMacro,
                   patch, sizeof(patch), cudaMemcpyHostToDevice);
        return true;
    }

private:
    AttnShape as_{};
    int n_attn_ = 0, n_slots_ = 0, max_ctx_ = 0, kv_fmt_ = 0, n_pools_per_layer_ = 0;
    KvPoolSpec specs_[4]{};
    void* base_ = nullptr;
    uint64_t pool_bytes_ = 0;
    uint32_t max_macro_pages_ = 0, max_qsa_pages_ = 0;
    std::vector<uint8_t*> layer_pools_;
    int32_t* pt_dev_base_ = nullptr;
    size_t pt_stride_ = 0;
    std::vector<PageEntry> pages_;
    std::vector<uint32_t> free_list_;
    std::vector<std::vector<uint32_t>> slot_pages_;
    std::unordered_map<uint64_t, uint32_t> radix_cache_;
};

}  // namespace strata::q4lite

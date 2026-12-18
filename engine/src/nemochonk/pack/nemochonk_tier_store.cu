// =============================================================================
// engine/src/nemochonk/nemochonk_tier_store.cu
//
// Adaptive Multi-Tier Expert Residency Store, Elastic 2 MiB VMM Pool,
// 1M-Token Pinned Host KV Ring, K=2 Router Lookahead + Non-Evicting Scratch,
// Peer GPU Duplicate Fallback, Page-Locked Parked Conversation Cache, and
// Atomic "STPROF31" Learned Profile Persistence for `strata-nemochonk`.
//
// Clean C++20 implementation compiling identically under g++ -x c++ -std=c++20,
// nvcc, and hipcc.
// =============================================================================

#include "strata/nemochonk/nemochonk_tier_store.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

namespace {

constexpr uintptr_t kSyntheticVramVirtualBase    = 0x10000000000ULL;
constexpr uintptr_t kSyntheticScratchVirtualBase = 0x20000000000ULL;
constexpr uintptr_t kSyntheticPeerVirtualBase    = 0x30000000000ULL;
constexpr uint64_t  kMaxSimulatedBackingBytes    = 128ull << 20;

void* alloc_page_locked_buffer(size_t bytes, size_t& out_alloc_sz, bool& out_locked) noexcept {
    out_alloc_sz = 0u;
    out_locked = false;
    if (bytes == 0u) return nullptr;

    const size_t aligned = static_cast<size_t>(align_up_u64(bytes, 4096ull));
#if defined(_WIN32)
    void* ptr = ::VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!ptr) return nullptr;
    out_alloc_sz = aligned;
    out_locked = (::VirtualLock(ptr, aligned) != FALSE);
    return ptr;
#else
    void* ptr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    out_alloc_sz = aligned;
    out_locked = (::mlock(ptr, aligned) == 0);
    return ptr;
#endif
}

void free_page_locked_buffer(void* ptr, size_t alloc_sz, bool locked) noexcept {
    if (!ptr || alloc_sz == 0u) return;
#if defined(_WIN32)
    if (locked) {
        (void) ::VirtualUnlock(ptr, alloc_sz);
    }
    (void) ::VirtualFree(ptr, 0u, MEM_RELEASE);
#else
    if (locked) {
        (void) ::munlock(ptr, alloc_sz);
    }
    (void) ::munmap(ptr, alloc_sz);
#endif
}

bool read_learned_profile_records(
    const std::string&                     path,
    uint32_t                               expected_layers,
    uint32_t                               expected_experts,
    std::vector<LearnedProfileRecordV31>&  out_records,
    LearnedProfileHeaderV31&               out_header,
    std::string&                           err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        err = "cannot open learned profile: " + path;
        return false;
    }

    LearnedProfileHeaderV31 hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || ifs.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
        err = "truncated learned profile header: " + path;
        return false;
    }
    if (std::memcmp(hdr.magic, kLearnedProfileMagic, sizeof(kLearnedProfileMagic)) != 0) {
        err = "invalid learned profile magic (expected STPROF31): " + path;
        return false;
    }
    if (hdr.version != kLearnedProfileVersion) {
        err = "unsupported learned profile version: " + std::to_string(hdr.version);
        return false;
    }
    if (expected_layers > 0u && hdr.n_moe_layers != expected_layers) {
        err = "learned profile n_moe_layers mismatch";
        return false;
    }
    if (expected_experts > 0u && hdr.n_experts != expected_experts) {
        err = "learned profile n_experts mismatch";
        return false;
    }

    const uint64_t expected_total = static_cast<uint64_t>(hdr.n_moe_layers) * hdr.n_experts;
    if (hdr.num_records != expected_total || hdr.num_records == 0ull) {
        err = "invalid learned profile record count";
        return false;
    }

    out_records.resize(static_cast<size_t>(hdr.num_records));
    const std::streamsize payload_bytes =
        static_cast<std::streamsize>(hdr.num_records * sizeof(LearnedProfileRecordV31));
    ifs.read(reinterpret_cast<char*>(out_records.data()), payload_bytes);
    if (!ifs || ifs.gcount() != payload_bytes) {
        err = "truncated learned profile payload: " + path;
        out_records.clear();
        return false;
    }

    for (const auto& rec : out_records) {
        if (rec.moe_slot >= hdr.n_moe_layers || rec.expert_id >= hdr.n_experts) {
            err = "out-of-bounds expert index in learned profile";
            out_records.clear();
            return false;
        }
    }

    out_header = hdr;
    return true;
}

std::string sanitize_conv_id_for_filename(std::string_view conv_id) {
    uint64_t fnv = 14695981039346656037ull;
    for (unsigned char ch : conv_id) {
        fnv ^= ch;
        fnv *= 1099511628211ull;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "conv_%016llx", static_cast<unsigned long long>(fnv));
    return std::string(buf);
}

} // namespace

uint64_t resolve_kv_pool_tokens(std::string_view flag, uint64_t max_context) noexcept {
    if (flag.empty()) return 0ull;
    std::string lower;
    lower.reserve(flag.size());
    for (char ch : flag) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "off" || lower == "0" || lower == "false" || lower == "no") {
        return 0ull;
    }
    if (lower == "full") {
        return max_context;
    }
    if (lower == "on" || lower == "true" || lower == "yes") {
        return std::min<uint64_t>(max_context, 32768ull);
    }
    char* end_ptr = nullptr;
    const unsigned long long parsed = std::strtoull(lower.c_str(), &end_ptr, 10);
    if (end_ptr == lower.c_str() || *end_ptr != '\0') return 0ull;
    return std::min<uint64_t>(static_cast<uint64_t>(parsed), max_context);
}

bool is_dynamic_tier_pool_enabled(const TierStoreOptions& opts) noexcept {
    if (is_uma_target(opts.target_arch)) {
        return false;
    }
    if (opts.tier_pool_mode == 1) return true;
    if (opts.tier_pool_mode == 0) return false;
    // -1 auto: 100% dynamic slot pool when discrete VRAM <= 32.5 GiB
    return opts.vram_budget_bytes > 0ull && opts.vram_budget_bytes <= kTierPoolAutoMaxDiscreteVramBytes;
}

AdaptiveExpertTierStore::~AdaptiveExpertTierStore() {
    reset();
}

void AdaptiveExpertTierStore::set_hooks(const TierDeviceHooks& hooks) noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    hooks_ = hooks;
}

void AdaptiveExpertTierStore::set_layer_weights(const std::vector<float>& weights) {
    std::lock_guard<std::mutex> lk(tier_mu_);
    opts_.layer_weights = weights;
    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        layer_weights_[l] = (l < weights.size() && std::isfinite(weights[l]) && weights[l] > 0.0f)
            ? weights[l] : 1.0f;
    }
}

void AdaptiveExpertTierStore::release_vram_backing_locked() noexcept {
    if (vram_va_from_hook_ && vram_virtual_base_ != 0u) {
        if (hooks_.vmm_unmap_granule) {
            for (uint64_t g = 0; g < mapped_vmm_granules_; ++g) {
                (void) hooks_.vmm_unmap_granule(
                    hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes);
            }
        }
        if (hooks_.vmm_release) {
            hooks_.vmm_release(hooks_.user_ctx, vram_virtual_base_, vram_virtual_span_bytes_);
        }
    }
    vram_virtual_base_ = 0u;
    vram_va_from_hook_ = false;
    vram_virtual_span_bytes_ = 0ull;
    total_vmm_granules_ = 0ull;
    mapped_vmm_granules_ = 0ull;
    live_main_slots_ = 0u;
    vram_slots_.clear();
    sim_vram_backing_.clear();

    scratch_virtual_base_ = 0u;
    scratch_slots_.clear();
    sim_scratch_backing_.clear();
    lookahead_inflight_bytes_ = 0ull;

    peer_virtual_base_ = 0u;
    peer_slots_.clear();
    sim_peer_backing_.clear();
}

void AdaptiveExpertTierStore::free_parked_entry_resources(ParkedConversationEntry& entry) noexcept {
    if (entry.in_ram && entry.locked_buf != nullptr) {
        free_page_locked_buffer(entry.locked_buf, entry.locked_alloc_sz, entry.page_locked);
        entry.locked_buf = nullptr;
        entry.locked_alloc_sz = 0u;
        entry.page_locked = false;
        entry.in_ram = false;
    }
    if (entry.spilled_to_disk && !entry.disk_spill_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(entry.disk_spill_path, ec);
        entry.disk_spill_path.clear();
        entry.spilled_to_disk = false;
    }
}

void AdaptiveExpertTierStore::reset() {
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        release_vram_backing_locked();
        initialized_ = false;
        section4_host_base_ = nullptr;
        n_moe_layers_ = 0u;
        n_experts_ = 0u;
        layer_weights_.clear();
        experts_.clear();
        last_selected_per_layer_.clear();
        uma_mode_ = false;
        dynamic_pool_active_ = false;
        vram_reserve_bytes_ = 0ull;
        kv_bytes_per_token_ = 0ull;
        kv_vram_floor_bytes_ = 0ull;
        kv_elastic_borrowed_bytes_ = 0ull;
        host_kv_ring_cap_bytes_ = 0ull;
        host_kv_ring_cap_tokens_ = 0ull;
        host_kv_ring_used_tokens_ = 0ull;
        prefill_roof_bytes_ = 0ull;
        prefill_workspace_bytes_ = 0ull;
        odirect_ring_cursor_ = 0u;
        scratch_lru_counter_ = 0ull;
        total_tokens_processed_ = 0ull;
        total_promotions_queued_ = 0ull;
        total_lookahead_shields_ = 0ull;
        total_lookahead_stages_ = 0ull;
    }
    {
        std::lock_guard<std::mutex> clk(conv_mu_);
        for (auto& kv : parked_convs_) {
            free_parked_entry_resources(kv.second);
        }
        parked_convs_.clear();
        conv_ram_used_bytes_ = 0ull;
        conv_disk_used_bytes_ = 0ull;
        conv_lru_counter_ = 0ull;
    }
}

bool AdaptiveExpertTierStore::init(
    const ModelConfig&                       model_cfg,
    const TierStoreOptions&                  opts,
    const std::vector<StrataExpertEntryV11>& expert_entries,
    const std::vector<StrpProfileRecord>&    strp_records,
    const uint8_t*                           section4_host_base,
    std::string&                             err) {
    return init(model_cfg, opts, expert_entries, strp_records, section4_host_base, "", err);
}

bool AdaptiveExpertTierStore::init(
    const ModelConfig&                       model_cfg,
    const TierStoreOptions&                  opts,
    const std::vector<StrataExpertEntryV11>& expert_entries,
    const std::vector<StrpProfileRecord>&    strp_records,
    const uint8_t*                           section4_host_base,
    const std::string&                       learned_profile_path,
    std::string&                             err) {
    reset();

    std::lock_guard<std::mutex> lk(tier_mu_);
    err.clear();

    if (model_cfg.n_moe_layers == 0u || model_cfg.n_experts == 0u) {
        err = "ModelConfig must specify non-zero n_moe_layers and n_experts";
        return false;
    }
    if (expert_entries.empty()) {
        err = "expert_entries cannot be empty";
        return false;
    }

    model_cfg_ = model_cfg;
    opts_ = opts;
    section4_host_base_ = section4_host_base;
    n_moe_layers_ = model_cfg.n_moe_layers;
    n_experts_ = model_cfg.n_experts;

    const size_t total_experts = static_cast<size_t>(n_moe_layers_) * n_experts_;
    experts_.assign(total_experts, ExpertState{});
    last_selected_per_layer_.assign(n_moe_layers_, 0u);
    layer_weights_.assign(n_moe_layers_, 1.0f);
    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        if (l < opts_.layer_weights.size() &&
            std::isfinite(opts_.layer_weights[l]) &&
            opts_.layer_weights[l] > 0.0f) {
            layer_weights_[l] = opts_.layer_weights[l];
        }
    }

    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            auto& st = experts_[static_cast<size_t>(l) * n_experts_ + e];
            st.moe_slot = l;
            st.expert_id = e;
        }
    }

    // Build Megatron physical layer ID (`lid`) -> `ShortcutMoE` ffn_slot map
    uint16_t max_lid = 0u;
    for (const auto& blk : model_cfg.blocks) {
        if (blk.lid > max_lid) max_lid = blk.lid;
    }
    std::vector<int32_t> lid_to_moe(static_cast<size_t>(max_lid) + 1u, -1);
    for (const auto& blk : model_cfg.blocks) {
        if (blk.ffn == FfnKind::ShortcutMoE && blk.ffn_slot >= 0) {
            lid_to_moe[blk.lid] = blk.ffn_slot;
        }
    }

    std::vector<uint8_t> populated(total_experts, 0u);
    uint32_t max_slab_bytes = 0u;
    for (size_t idx = 0; idx < expert_entries.size(); ++idx) {
        const auto& ent = expert_entries[idx];
        uint32_t moe_slot = 0u;
        bool slot_valid = false;
        if (ent.aux0 < lid_to_moe.size() && lid_to_moe[ent.aux0] >= 0) {
            moe_slot = static_cast<uint32_t>(lid_to_moe[ent.aux0]);
            slot_valid = (moe_slot < n_moe_layers_);
        } else if (ent.aux0 < n_moe_layers_) {
            moe_slot = ent.aux0;
            slot_valid = true;
        } else if (expert_entries.size() == total_experts) {
            moe_slot = static_cast<uint32_t>(idx / n_experts_);
            slot_valid = (moe_slot < n_moe_layers_);
        }
        if (!slot_valid || ent.expert_id >= n_experts_) {
            err = "expert_entry index out of model MoE topology bounds";
            return false;
        }
        const size_t gidx = static_cast<size_t>(moe_slot) * n_experts_ + ent.expert_id;
        auto& st = experts_[gidx];
        st.moe_slot = moe_slot;
        st.expert_id = ent.expert_id;
        st.body_offset = ent.body_offset;
        st.body_bytes = ent.body_bytes;
        const float p = ent.empirical_p_hit();
        st.strp_prior = (std::isfinite(p) && p > 0.0f) ? p : 0.0f;
        st.host_ptr = section4_host_base_ ? (section4_host_base_ + ent.body_offset) : nullptr;
        populated[gidx] = 1u;
        if (ent.body_bytes > max_slab_bytes) {
            max_slab_bytes = ent.body_bytes;
        }
    }

    // Apply Section-2 STRP profile records (takes precedence over raw entry aux1 when present)
    for (const auto& rec : strp_records) {
        if (rec.moe_slot >= n_moe_layers_ || rec.expert_id >= n_experts_) continue;
        const size_t gidx = static_cast<size_t>(rec.moe_slot) * n_experts_ + rec.expert_id;
        if (std::isfinite(rec.p_hit) && rec.p_hit >= 0.0f) {
            experts_[gidx].strp_prior = rec.p_hit;
        }
        if (experts_[gidx].body_bytes == 0u && rec.slab_bytes > 0u) {
            experts_[gidx].body_bytes = rec.slab_bytes;
            if (rec.slab_bytes > max_slab_bytes) max_slab_bytes = rec.slab_bytes;
        }
    }

    // Optionally apply persisted learned profile ("STPROF31")
    bool has_learned_profile = false;
    std::vector<LearnedProfileRecordV31> learned_recs;
    LearnedProfileHeaderV31 learned_hdr{};
    if (!learned_profile_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(learned_profile_path, ec)) {
            if (!read_learned_profile_records(
                    learned_profile_path, n_moe_layers_, n_experts_, learned_recs, learned_hdr, err)) {
                return false;
            }
            has_learned_profile = true;
            total_tokens_processed_ = learned_hdr.total_tokens_seen;
            for (const auto& rec : learned_recs) {
                const size_t gidx = static_cast<size_t>(rec.moe_slot) * n_experts_ + rec.expert_id;
                experts_[gidx].learned_rank = rec.rank_index;
                experts_[gidx].decayed_heat = std::isfinite(rec.decayed_heat) ? rec.decayed_heat : 0.0f;
                if (std::isfinite(rec.strp_prior) && rec.strp_prior >= 0.0f) {
                    experts_[gidx].strp_prior = rec.strp_prior;
                }
            }
        }
    }

    // Configure spill directory for parked conversations
    if (!opts_.conversation_spill_dir.empty()) {
        spill_dir_path_ = opts_.conversation_spill_dir;
    } else {
        std::error_code ec;
        std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
        if (ec || tmp.empty()) tmp = std::filesystem::path("/tmp");
        spill_dir_path_ = (tmp / "strata_nemochonk_spill").string();
    }

    // Hardware & KV budgeting
    uma_mode_ = is_uma_target(opts_.target_arch);
    dynamic_pool_active_ = is_dynamic_tier_pool_enabled(opts_);
    vram_reserve_bytes_ = compute_vram_reserve_bytes(opts_.target_arch, opts_.is_windows_wddm);

    const uint32_t dsa_layers = std::max<uint32_t>(1u, model_cfg_.n_dsa_layers);
    kv_bytes_per_token_ = static_cast<uint64_t>(dsa_layers) *
        dsa_layer_bytes_per_token(opts_.kv_format, model_cfg_.dsa_head_dim, model_cfg_.dsa_idx_dim);

    const uint64_t total_kv_floor_bytes = opts_.kv_floor_tokens * kv_bytes_per_token_;
    host_kv_ring_cap_bytes_ = opts_.kv_host_ring_bytes;
    host_kv_ring_cap_tokens_ = (kv_bytes_per_token_ > 0ull)
        ? (host_kv_ring_cap_bytes_ / kv_bytes_per_token_) : 0ull;

    if (host_kv_ring_cap_bytes_ > 0ull) {
        kv_vram_floor_bytes_ = (total_kv_floor_bytes > host_kv_ring_cap_bytes_)
            ? (total_kv_floor_bytes - host_kv_ring_cap_bytes_) : 0ull;
    } else {
        kv_vram_floor_bytes_ = total_kv_floor_bytes;
    }

    // Non-borrowing prefill workspace bounded strictly <= 45% host pinned roof
    const uint64_t pinned_total = opts_.host_pinned_total_bytes > 0ull
        ? opts_.host_pinned_total_bytes : opts_.ram_budget_bytes;
    prefill_roof_bytes_ = (pinned_total * kPrefillHostPinnedRoofPct) / 100ull;
    if (opts_.non_borrowing_prefill && prefill_roof_bytes_ > 0ull) {
        const uint64_t desired_ws = std::max<uint64_t>(
            kPageAlignBytes, static_cast<uint64_t>(std::max<uint32_t>(max_slab_bytes, kPageAlignBytes)) * 4ull);
        prefill_workspace_bytes_ = std::min(prefill_roof_bytes_, desired_ws);
    } else {
        prefill_workspace_bytes_ = 0ull;
    }

    // Build priority ordering across all experts
    std::vector<uint32_t> sorted_indices;
    sorted_indices.reserve(total_experts);
    for (size_t i = 0; i < total_experts; ++i) {
        if (populated[i]) {
            sorted_indices.push_back(static_cast<uint32_t>(i));
        }
    }

    if (has_learned_profile) {
        std::sort(sorted_indices.begin(), sorted_indices.end(), [&](uint32_t a, uint32_t b) {
            const auto& ea = experts_[a];
            const auto& eb = experts_[b];
            if (ea.learned_rank != eb.learned_rank) return ea.learned_rank < eb.learned_rank;
            if (ea.decayed_heat != eb.decayed_heat) return ea.decayed_heat > eb.decayed_heat;
            if (ea.strp_prior != eb.strp_prior) return ea.strp_prior > eb.strp_prior;
            return a < b;
        });
    } else {
        std::sort(sorted_indices.begin(), sorted_indices.end(), [&](uint32_t a, uint32_t b) {
            const auto& ea = experts_[a];
            const auto& eb = experts_[b];
            if (ea.strp_prior != eb.strp_prior) return ea.strp_prior > eb.strp_prior;
            return a < b;
        });
    }

    if (uma_mode_) {
        // Unified Memory Architecture (Strix Halo gfx1151, DGX Spark sm_121, Apple Metal, Xe3 UMA):
        // Map 100% of slabs directly as UmaZeroCopy with zero duplication.
        for (uint32_t gidx : sorted_indices) {
            auto& st = experts_[gidx];
            st.uma_slot = static_cast<int32_t>(gidx);
            st.vram_slot = -1;
            st.peer_slot = -1;
            st.in_ram = true;
            st.on_ssd = false;
            if (!has_learned_profile) {
                st.decayed_heat = 1.0f + 0.5f * std::clamp(st.strp_prior, 0.0f, 1.0f);
            }
        }
        initialized_ = true;
        return true;
    }

    if (!rebalance_from_ranks_locked(sorted_indices, err)) {
        return false;
    }

    if (!has_learned_profile) {
        for (uint32_t gidx : sorted_indices) {
            auto& st = experts_[gidx];
            if (st.vram_slot >= 0) {
                st.decayed_heat = 1.0f + 0.5f * std::clamp(st.strp_prior, 0.0f, 1.0f);
            }
        }
    }

    initialized_ = true;
    return true;
}

bool AdaptiveExpertTierStore::rebalance_from_ranks_locked(
    const std::vector<uint32_t>& sorted_global_indices, std::string& err) {
    release_vram_backing_locked();

    for (auto& st : experts_) {
        st.uma_slot = -1;
        st.vram_slot = -1;
        st.scratch_slot = -1;
        st.peer_slot = -1;
        st.in_ram = false;
        st.on_ssd = false;
    }

    // 1. Compute expert VRAM budget on GPU0 after optional hardware reserve & KV floor
    uint64_t avail_vram = opts_.vram_budget_bytes;
    if (opts_.vram_budget_is_total_device_vram) {
        avail_vram = (avail_vram > vram_reserve_bytes_) ? (avail_vram - vram_reserve_bytes_) : 0ull;
    }
    avail_vram = (avail_vram > kv_vram_floor_bytes_) ? (avail_vram - kv_vram_floor_bytes_) : 0ull;

    // 2. Pack hottest experts into GPU0 VRAM slots (hottest at low index, coldest at tail)
    uint64_t vram_used = 0ull;
    uint32_t max_slot_stride = kTensorAlignBytes;
    for (uint32_t gidx : sorted_global_indices) {
        const auto& st = experts_[gidx];
        const uint32_t stride = static_cast<uint32_t>(
            align_up_u64(std::max<uint32_t>(st.body_bytes, kTensorAlignBytes), kTensorAlignBytes));
        if (stride > max_slot_stride) max_slot_stride = stride;
        if (vram_used + stride <= avail_vram) {
            VramSlotState slot{};
            slot.capacity_bytes = stride;
            slot.byte_offset = vram_used;
            slot.byte_end = vram_used + stride;
            slot.resident_global_idx = static_cast<int32_t>(gidx);
            slot.mapped = true;
            const int32_t sidx = static_cast<int32_t>(vram_slots_.size());
            vram_slots_.push_back(slot);
            experts_[gidx].vram_slot = sidx;
            vram_used += stride;
        }
    }

    live_main_slots_ = static_cast<uint32_t>(vram_slots_.size());
    if (vram_used > 0ull) {
        vram_virtual_span_bytes_ = opts_.vram_elastic_vmm
            ? align_up_u64(vram_used, kVmmGranuleBytes)
            : align_up_u64(vram_used, kTensorAlignBytes);
        total_vmm_granules_ = opts_.vram_elastic_vmm
            ? (vram_virtual_span_bytes_ / kVmmGranuleBytes)
            : 0ull;
        mapped_vmm_granules_ = total_vmm_granules_;

        if (opts_.vram_elastic_vmm && hooks_.vmm_reserve) {
            uintptr_t va = 0u;
            if (!hooks_.vmm_reserve(hooks_.user_ctx, vram_virtual_span_bytes_, kVmmGranuleBytes, &va) || va == 0u) {
                err = "vmm_reserve hook failed for elastic VRAM expert pool";
                return false;
            }
            vram_virtual_base_ = va;
            vram_va_from_hook_ = true;
            if (hooks_.vmm_map_granule) {
                for (uint64_t g = 0; g < mapped_vmm_granules_; ++g) {
                    if (!hooks_.vmm_map_granule(
                            hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes)) {
                        err = "vmm_map_granule hook failed during init";
                        return false;
                    }
                }
            }
        } else if (section4_host_base_ != nullptr && vram_virtual_span_bytes_ <= kMaxSimulatedBackingBytes) {
            sim_vram_backing_.assign(static_cast<size_t>(vram_virtual_span_bytes_), 0u);
            vram_virtual_base_ = reinterpret_cast<uintptr_t>(sim_vram_backing_.data());
        } else {
            vram_virtual_base_ = kSyntheticVramVirtualBase;
        }

        for (size_t s = 0; s < vram_slots_.size(); ++s) {
            const int32_t gidx = vram_slots_[s].resident_global_idx;
            if (gidx >= 0) {
                copy_to_vram_slot_locked(static_cast<int32_t>(s), experts_[static_cast<size_t>(gidx)]);
            }
        }
    }

    // 3. Allocate non-evicting single-miss fetch_scratch_slots
    if (opts_.fetch_scratch_slots > 0u) {
        scratch_slots_.resize(opts_.fetch_scratch_slots);
        uint64_t sc_off = 0ull;
        for (uint32_t i = 0; i < opts_.fetch_scratch_slots; ++i) {
            scratch_slots_[i].capacity_bytes = max_slot_stride;
            scratch_slots_[i].byte_offset = sc_off;
            sc_off += max_slot_stride;
        }
        if (section4_host_base_ != nullptr && sc_off <= kMaxSimulatedBackingBytes) {
            sim_scratch_backing_.assign(static_cast<size_t>(sc_off), 0u);
            scratch_virtual_base_ = reinterpret_cast<uintptr_t>(sim_scratch_backing_.data());
        } else {
            scratch_virtual_base_ = kSyntheticScratchVirtualBase;
        }
    }

    // 4. Multi-GPU Peer VRAM (--peer-ampere / peer mode):
    //    Pass A: missing experts (not in GPU0 VRAM) in descending priority order.
    //    Pass B: coldest-first duplicate copies of GPU0's resident experts (highest tail slot first)
    //            so elastic KV eviction on GPU0 falls back instantaneously to GPU1.
    if (opts_.peer_card_enabled && opts_.peer_vram_bytes > 0ull) {
        uint64_t peer_used = 0ull;
        // Pass A: missing experts
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            if (st.vram_slot >= 0) continue;
            const uint32_t stride = static_cast<uint32_t>(
                align_up_u64(std::max<uint32_t>(st.body_bytes, kTensorAlignBytes), kTensorAlignBytes));
            if (peer_used + stride <= opts_.peer_vram_bytes) {
                PeerSlotState ps{};
                ps.capacity_bytes = stride;
                ps.byte_offset = peer_used;
                ps.resident_global_idx = static_cast<int32_t>(gidx);
                ps.is_duplicate_of_gpu0 = false;
                const int32_t pidx = static_cast<int32_t>(peer_slots_.size());
                peer_slots_.push_back(ps);
                st.peer_slot = pidx;
                peer_used += stride;
            }
        }
        // Pass B: coldest-first duplicate copies of GPU0's resident experts
        for (int32_t s = static_cast<int32_t>(vram_slots_.size()) - 1; s >= 0; --s) {
            const int32_t gidx = vram_slots_[static_cast<size_t>(s)].resident_global_idx;
            if (gidx < 0) continue;
            auto& st = experts_[static_cast<size_t>(gidx)];
            const uint32_t stride = static_cast<uint32_t>(
                align_up_u64(std::max<uint32_t>(st.body_bytes, kTensorAlignBytes), kTensorAlignBytes));
            if (peer_used + stride <= opts_.peer_vram_bytes) {
                PeerSlotState ps{};
                ps.capacity_bytes = stride;
                ps.byte_offset = peer_used;
                ps.resident_global_idx = gidx;
                ps.is_duplicate_of_gpu0 = true;
                const int32_t pidx = static_cast<int32_t>(peer_slots_.size());
                peer_slots_.push_back(ps);
                st.peer_slot = pidx;
                peer_used += stride;
            }
        }

        if (section4_host_base_ != nullptr && peer_used > 0ull && peer_used <= kMaxSimulatedBackingBytes) {
            sim_peer_backing_.assign(static_cast<size_t>(peer_used), 0u);
            peer_virtual_base_ = reinterpret_cast<uintptr_t>(sim_peer_backing_.data());
        } else if (peer_used > 0ull) {
            peer_virtual_base_ = kSyntheticPeerVirtualBase;
        }
        for (size_t p = 0; p < peer_slots_.size(); ++p) {
            const int32_t gidx = peer_slots_[p].resident_global_idx;
            if (gidx >= 0) {
                copy_to_peer_slot_locked(static_cast<int32_t>(p), experts_[static_cast<size_t>(gidx)]);
            }
        }
    }

    // 5. Place non-VRAM/non-peer complement into Pinned RAM vs SSD O_DIRECT
    if (opts_.ram_budget_bytes > 0ull) {
        uint64_t ram_used = 0ull;
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            const uint64_t sz = std::max<uint32_t>(st.body_bytes, kTensorAlignBytes);
            if (st.vram_slot >= 0 || st.peer_slot >= 0) {
                // Keep SSD fallback flag accurate if evicted later under strict RAM budget
                st.in_ram = false;
                st.on_ssd = true;
                continue;
            }
            if (ram_used + sz <= opts_.ram_budget_bytes) {
                st.in_ram = true;
                st.on_ssd = false;
                ram_used += sz;
            } else {
                st.in_ram = false;
                st.on_ssd = true;
            }
        }
        // If RAM budget still has spare headroom, allow GPU0 tail experts to stay backed in RAM too
        for (int32_t s = static_cast<int32_t>(vram_slots_.size()) - 1; s >= 0; --s) {
            const int32_t gidx = vram_slots_[static_cast<size_t>(s)].resident_global_idx;
            if (gidx < 0) continue;
            auto& st = experts_[static_cast<size_t>(gidx)];
            const uint64_t sz = std::max<uint32_t>(st.body_bytes, kTensorAlignBytes);
            if (ram_used + sz <= opts_.ram_budget_bytes) {
                st.in_ram = true;
                st.on_ssd = false;
                ram_used += sz;
            }
        }
    } else if (opts_.turbo_ssd) {
        // With ram_budget_bytes == 0 and turbo_ssd enabled, cold non-VRAM/non-peer misses reside on SSD
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            if (st.vram_slot >= 0 || st.peer_slot >= 0) {
                st.in_ram = (st.host_ptr != nullptr);
                st.on_ssd = !st.in_ram;
            } else {
                st.in_ram = false;
                st.on_ssd = true;
            }
        }
    } else {
        // Default: full host RAM arena available
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            st.in_ram = true;
            st.on_ssd = false;
        }
    }

    return true;
}

void AdaptiveExpertTierStore::copy_to_vram_slot_locked(int32_t slot_idx, const ExpertState& src) noexcept {
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= vram_slots_.size()) return;
    const auto& slot = vram_slots_[static_cast<size_t>(slot_idx)];
    if (!slot.mapped || src.body_bytes == 0u) return;

    uint8_t* dst = reinterpret_cast<uint8_t*>(vram_virtual_base_ + slot.byte_offset);
    if (hooks_.h2d_copy_async && src.host_ptr != nullptr) {
        (void) hooks_.h2d_copy_async(hooks_.user_ctx, dst, src.host_ptr, src.body_bytes);
    } else if (!sim_vram_backing_.empty() && src.host_ptr != nullptr) {
        if (slot.byte_offset + src.body_bytes <= sim_vram_backing_.size()) {
            std::memcpy(sim_vram_backing_.data() + slot.byte_offset, src.host_ptr, src.body_bytes);
        }
    }
}

void AdaptiveExpertTierStore::copy_to_scratch_slot_locked(int32_t scratch_idx, const ExpertState& src) noexcept {
    if (scratch_idx < 0 || static_cast<size_t>(scratch_idx) >= scratch_slots_.size()) return;
    const auto& slot = scratch_slots_[static_cast<size_t>(scratch_idx)];
    if (src.body_bytes == 0u) return;

    uint8_t* dst = reinterpret_cast<uint8_t*>(scratch_virtual_base_ + slot.byte_offset);
    if (hooks_.h2d_copy_async && src.host_ptr != nullptr) {
        (void) hooks_.h2d_copy_async(hooks_.user_ctx, dst, src.host_ptr, src.body_bytes);
    } else if (!sim_scratch_backing_.empty() && src.host_ptr != nullptr) {
        if (slot.byte_offset + src.body_bytes <= sim_scratch_backing_.size()) {
            std::memcpy(sim_scratch_backing_.data() + slot.byte_offset, src.host_ptr, src.body_bytes);
        }
    }
}

void AdaptiveExpertTierStore::copy_to_peer_slot_locked(int32_t peer_idx, const ExpertState& src) noexcept {
    if (peer_idx < 0 || static_cast<size_t>(peer_idx) >= peer_slots_.size()) return;
    const auto& slot = peer_slots_[static_cast<size_t>(peer_idx)];
    if (src.body_bytes == 0u) return;

    uint8_t* dst = reinterpret_cast<uint8_t*>(peer_virtual_base_ + slot.byte_offset);
    if (hooks_.h2d_peer_copy_async && src.host_ptr != nullptr) {
        (void) hooks_.h2d_peer_copy_async(hooks_.user_ctx, dst, src.host_ptr, src.body_bytes);
    } else if (!sim_peer_backing_.empty() && src.host_ptr != nullptr) {
        if (slot.byte_offset + src.body_bytes <= sim_peer_backing_.size()) {
            std::memcpy(sim_peer_backing_.data() + slot.byte_offset, src.host_ptr, src.body_bytes);
        }
    }
}

ExpertLocationKind AdaptiveExpertTierStore::resolve_effective_location_locked(const ExpertState& e) const noexcept {
    if (uma_mode_ && e.uma_slot >= 0) {
        return ExpertLocationKind::UmaZeroCopy;
    }
    if (e.vram_slot >= 0 && static_cast<size_t>(e.vram_slot) < vram_slots_.size() &&
        vram_slots_[static_cast<size_t>(e.vram_slot)].mapped) {
        return ExpertLocationKind::VramResident;
    }
    if (e.scratch_slot >= 0 && static_cast<size_t>(e.scratch_slot) < scratch_slots_.size() &&
        scratch_slots_[static_cast<size_t>(e.scratch_slot)].ready) {
        return ExpertLocationKind::VramResident;
    }
    if (opts_.peer_card_enabled && e.peer_slot >= 0 &&
        static_cast<size_t>(e.peer_slot) < peer_slots_.size()) {
        return ExpertLocationKind::PeerCardResident;
    }
    if (e.in_ram) {
        return ExpertLocationKind::RamPinnedInPlace;
    }
    return ExpertLocationKind::SsdODirectRing;
}

const uint8_t* AdaptiveExpertTierStore::resolve_effective_ptr_locked(
    const ExpertState& e, ExpertLocationKind loc) const noexcept {
    switch (loc) {
        case ExpertLocationKind::UmaZeroCopy:
        case ExpertLocationKind::RamPinnedInPlace:
            return e.host_ptr;
        case ExpertLocationKind::VramResident:
            if (e.vram_slot >= 0 && static_cast<size_t>(e.vram_slot) < vram_slots_.size() &&
                vram_slots_[static_cast<size_t>(e.vram_slot)].mapped) {
                return reinterpret_cast<const uint8_t*>(
                    vram_virtual_base_ + vram_slots_[static_cast<size_t>(e.vram_slot)].byte_offset);
            }
            if (e.scratch_slot >= 0 && static_cast<size_t>(e.scratch_slot) < scratch_slots_.size() &&
                scratch_slots_[static_cast<size_t>(e.scratch_slot)].ready) {
                return reinterpret_cast<const uint8_t*>(
                    scratch_virtual_base_ + scratch_slots_[static_cast<size_t>(e.scratch_slot)].byte_offset);
            }
            return nullptr;
        case ExpertLocationKind::PeerCardResident:
            if (e.peer_slot >= 0 && static_cast<size_t>(e.peer_slot) < peer_slots_.size()) {
                return reinterpret_cast<const uint8_t*>(
                    peer_virtual_base_ + peer_slots_[static_cast<size_t>(e.peer_slot)].byte_offset);
            }
            return nullptr;
        case ExpertLocationKind::SsdODirectRing:
        case ExpertLocationKind::SkippedTurbo:
            return nullptr;
    }
    return nullptr;
}

float AdaptiveExpertTierStore::effective_heat_locked(const ExpertState& e) const noexcept {
    const float lw = (e.moe_slot < layer_weights_.size()) ? layer_weights_[e.moe_slot] : 1.0f;
    return lw * e.decayed_heat;
}

void AdaptiveExpertTierStore::clear_expired_shields_locked(uint32_t finished_moe_slot) noexcept {
    for (auto& vs : vram_slots_) {
        if (vs.lookahead_shielded && vs.shield_until_moe_slot <= finished_moe_slot) {
            vs.lookahead_shielded = false;
        }
    }
}

LayerDispatchPlan AdaptiveExpertTierStore::plan_and_learn_layer(
    uint32_t        moe_slot,
    const uint32_t* selected_experts,
    const float*    selected_weights,
    uint32_t        batch_rows,
    uint32_t        top_k) {
    LayerDispatchPlan plan{};
    plan.moe_slot = moe_slot;
    plan.batch_rows = batch_rows;
    plan.top_k = top_k;

    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || selected_experts == nullptr ||
        batch_rows == 0u || top_k == 0u) {
        return plan;
    }

    const size_t layer_base = static_cast<size_t>(moe_slot) * n_experts_;

    // 1. Exponential decay on per-(moe_slot, expert_id) heat
    const double half_life = static_cast<double>(opts_.victim_half_life_tokens);
    const float decay = (half_life > 0.0)
        ? static_cast<float>(std::exp2(-static_cast<double>(batch_rows) / half_life))
        : 1.0f;
    for (uint32_t e = 0; e < n_experts_; ++e) {
        experts_[layer_base + e].decayed_heat *= decay;
    }

    // 2. Tally usage counts and determine per-row TurboSSD tail cutoffs
    const size_t total_sel = static_cast<size_t>(batch_rows) * top_k;
    plan.total_routed_selections = static_cast<uint32_t>(total_sel);
    std::vector<uint8_t> skip_turbo_mask(total_sel, 0u);
    std::vector<uint8_t> used_in_layer(n_experts_, 0u);

    const float default_w = 1.0f / static_cast<float>(top_k);
    uint32_t best_eid_for_layer = 0u;
    float best_w_for_layer = -1.0f;

    struct RowSel {
        uint32_t k_idx;
        uint32_t eid;
        float    weight;
        ExpertLocationKind loc;
    };
    std::vector<RowSel> row_items(top_k);

    for (uint32_t r = 0; r < batch_rows; ++r) {
        float row_mass = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(r) * top_k + k;
            const uint32_t eid = selected_experts[idx];
            const float w = (selected_weights != nullptr && std::isfinite(selected_weights[idx]))
                ? std::max(0.0f, selected_weights[idx]) : default_w;
            row_mass += w;

            ExpertLocationKind loc = ExpertLocationKind::SsdODirectRing;
            if (eid < n_experts_) {
                auto& st = experts_[layer_base + eid];
                st.decayed_heat += 1.0f;
                st.recent_uses += 1u;
                used_in_layer[eid] = 1u;
                loc = resolve_effective_location_locked(st);
                if (w > best_w_for_layer) {
                    best_w_for_layer = w;
                    best_eid_for_layer = eid;
                }
            }
            row_items[k] = {k, eid, w, loc};
        }

        if (opts_.turbo_ssd && !uma_mode_ && row_mass > 0.0f) {
            std::sort(row_items.begin(), row_items.end(), [](const RowSel& a, const RowSel& b) {
                if (a.weight != b.weight) return a.weight > b.weight;
                return a.k_idx < b.k_idx;
            });
            float cum_mass = 0.0f;
            for (uint32_t j = 0; j < top_k; ++j) {
                const auto& item = row_items[j];
                const float frac_before = cum_mass / row_mass;
                if (j > 0u && frac_before >= opts_.turbo_mass_cutoff &&
                    item.loc == ExpertLocationKind::SsdODirectRing) {
                    skip_turbo_mask[static_cast<size_t>(r) * top_k + item.k_idx] = 1u;
                } else {
                    cum_mass += item.weight;
                }
            }
        }
    }

    last_selected_per_layer_[moe_slot] = best_eid_for_layer;
    total_tokens_processed_ += batch_rows;

    // 3. Group token selections by expert_id and assign strictly to one tier
    //    CRITICAL INVARIANT: On single-GPU, 100% of RamPinnedInPlace misses go to
    //    cpu_ram_in_place_assignments (NEVER split critical-path misses across PCIe + CPU).
    struct GroupedExpert {
        bool               active = false;
        ExpertLocationKind loc = ExpertLocationKind::RamPinnedInPlace;
        int32_t            slot_idx = -1;
        bool               is_scratch_hit = false;
        const uint8_t*     ptr = nullptr;
        std::vector<uint32_t> rows;
        std::vector<float>    weights;
    };
    std::vector<GroupedExpert> grouped(n_experts_);
    std::vector<GroupedExpert> grouped_skipped(n_experts_);

    for (uint32_t r = 0; r < batch_rows; ++r) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(r) * top_k + k;
            const uint32_t eid = selected_experts[idx];
            if (eid >= n_experts_) continue;
            const float w = (selected_weights != nullptr && std::isfinite(selected_weights[idx]))
                ? selected_weights[idx] : default_w;

            if (skip_turbo_mask[idx] != 0u) {
                auto& gs = grouped_skipped[eid];
                gs.active = true;
                gs.loc = ExpertLocationKind::SkippedTurbo;
                gs.slot_idx = -1;
                gs.ptr = nullptr;
                gs.rows.push_back(r);
                gs.weights.push_back(w);
                continue;
            }

            auto& g = grouped[eid];
            if (!g.active) {
                const auto& st = experts_[layer_base + eid];
                const ExpertLocationKind loc = resolve_effective_location_locked(st);
                g.active = true;
                g.loc = loc;
                g.ptr = resolve_effective_ptr_locked(st, loc);
                if (loc == ExpertLocationKind::UmaZeroCopy) {
                    g.slot_idx = st.uma_slot;
                } else if (loc == ExpertLocationKind::VramResident) {
                    if (st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
                        vram_slots_[static_cast<size_t>(st.vram_slot)].mapped) {
                        g.slot_idx = st.vram_slot;
                    } else {
                        g.slot_idx = static_cast<int32_t>(vram_slots_.size()) + st.scratch_slot;
                        g.is_scratch_hit = true;
                    }
                } else if (loc == ExpertLocationKind::PeerCardResident) {
                    g.slot_idx = st.peer_slot;
                } else if (loc == ExpertLocationKind::SsdODirectRing) {
                    const uint32_t ring_sz = std::max<uint32_t>(1u, opts_.odirect_ring_slots);
                    g.slot_idx = static_cast<int32_t>(odirect_ring_cursor_ % ring_sz);
                    ++odirect_ring_cursor_;
                } else {
                    g.slot_idx = -1;
                }
            }
            g.rows.push_back(r);
            g.weights.push_back(w);
        }
    }

    for (uint32_t eid = 0; eid < n_experts_; ++eid) {
        if (grouped[eid].active) {
            auto& g = grouped[eid];
            RoutedExpertAssignment assign{};
            assign.expert_id = eid;
            assign.location = g.loc;
            assign.slot_index = g.slot_idx;
            assign.data_ptr = g.ptr;
            assign.token_rows = std::move(g.rows);
            assign.gate_weights = std::move(g.weights);
            const uint32_t row_cnt = static_cast<uint32_t>(assign.token_rows.size());

            switch (g.loc) {
                case ExpertLocationKind::UmaZeroCopy:
                case ExpertLocationKind::VramResident:
                    plan.vram_hits += row_cnt;
                    if (g.is_scratch_hit) plan.scratch_hits += row_cnt;
                    plan.vram_gpu_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::PeerCardResident:
                    plan.peer_hits += row_cnt;
                    plan.peer_gpu_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::RamPinnedInPlace:
                    plan.cpu_ram_misses += row_cnt;
                    plan.cpu_ram_in_place_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::SsdODirectRing:
                    plan.ssd_misses += row_cnt;
                    plan.ssd_ring_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::SkippedTurbo:
                    plan.skipped_turbo += row_cnt;
                    plan.skipped_turbo_assignments.push_back(std::move(assign));
                    break;
            }
        }
        if (grouped_skipped[eid].active) {
            auto& gs = grouped_skipped[eid];
            RoutedExpertAssignment assign{};
            assign.expert_id = eid;
            assign.location = ExpertLocationKind::SkippedTurbo;
            assign.slot_index = -1;
            assign.data_ptr = nullptr;
            assign.token_rows = std::move(gs.rows);
            assign.gate_weights = std::move(gs.weights);
            plan.skipped_turbo += static_cast<uint32_t>(assign.token_rows.size());
            plan.skipped_turbo_assignments.push_back(std::move(assign));
        }
    }

    // 4. Adaptive background promotion evaluation (only on discrete dynamic pool)
    //    Swaps are queued asynchronously in plan.background_promotions AFTER current token's
    //    assignments are locked in, so current token never stalls on H2D PCIe copies.
    if (!uma_mode_ && dynamic_pool_active_ && opts_.adapt_swaps_per_step > 0u && !vram_slots_.empty()) {
        std::vector<uint32_t> candidates;
        for (uint32_t eid = 0; eid < n_experts_; ++eid) {
            if (!used_in_layer[eid]) continue;
            const auto& st = experts_[layer_base + eid];
            const bool main_vram_resident =
                st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
                vram_slots_[static_cast<size_t>(st.vram_slot)].mapped;
            if (!main_vram_resident && st.recent_uses >= opts_.admit_min_uses) {
                candidates.push_back(static_cast<uint32_t>(layer_base + eid));
            }
        }

        std::sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
            const float ha = effective_heat_locked(experts_[a]);
            const float hb = effective_heat_locked(experts_[b]);
            if (ha != hb) return ha > hb;
            return a < b;
        });

        uint32_t swaps_done = 0u;
        for (uint32_t cand_gidx : candidates) {
            if (swaps_done >= opts_.adapt_swaps_per_step) break;
            auto& cand = experts_[cand_gidx];
            const uint32_t need_bytes = std::max<uint32_t>(cand.body_bytes, kTensorAlignBytes);
            const float cand_heat = effective_heat_locked(cand);

            // Prefer an empty mapped slot first
            int32_t chosen_slot = -1;
            float victim_heat = 0.0f;
            for (uint32_t s = 0; s < live_main_slots_; ++s) {
                const auto& vs = vram_slots_[s];
                if (vs.mapped && vs.resident_global_idx < 0 && vs.capacity_bytes >= need_bytes) {
                    chosen_slot = static_cast<int32_t>(s);
                    break;
                }
            }

            // Otherwise find lowest-heat unshielded victim not active in current batch
            if (chosen_slot < 0) {
                float min_victim_heat = std::numeric_limits<float>::max();
                for (uint32_t s = 0; s < live_main_slots_; ++s) {
                    const auto& vs = vram_slots_[s];
                    if (!vs.mapped || vs.resident_global_idx < 0) continue;
                    if (vs.lookahead_shielded) continue; // skip lookahead-shielded slots
                    if (vs.capacity_bytes < need_bytes) continue;

                    const uint32_t vgidx = static_cast<uint32_t>(vs.resident_global_idx);
                    const auto& vest = experts_[vgidx];
                    if (vest.moe_slot == moe_slot && used_in_layer[vest.expert_id]) continue;

                    const float vh = effective_heat_locked(vest);
                    // Tie-break toward highest slot index so coldest residents cluster toward the tail
                    if (vh < min_victim_heat || (vh == min_victim_heat && static_cast<int32_t>(s) > chosen_slot)) {
                        min_victim_heat = vh;
                        chosen_slot = static_cast<int32_t>(s);
                    }
                }
                if (chosen_slot >= 0) {
                    victim_heat = min_victim_heat;
                    if (cand_heat < victim_heat * opts_.admit_margin) {
                        chosen_slot = -1; // hysteresis gate rejects swap
                    }
                }
            }

            if (chosen_slot < 0) continue;

            auto& target_vs = vram_slots_[static_cast<size_t>(chosen_slot)];
            uint32_t evicted_eid = 0xFFFFFFFFu;
            if (target_vs.resident_global_idx >= 0) {
                auto& victim = experts_[static_cast<size_t>(target_vs.resident_global_idx)];
                evicted_eid = victim.expert_id;
                victim.vram_slot = -1;
                victim.recent_uses = 0u;
            }

            target_vs.resident_global_idx = static_cast<int32_t>(cand_gidx);
            cand.vram_slot = chosen_slot;
            if (cand.scratch_slot >= 0 && static_cast<size_t>(cand.scratch_slot) < scratch_slots_.size()) {
                scratch_slots_[static_cast<size_t>(cand.scratch_slot)].staged_global_idx = -1;
                scratch_slots_[static_cast<size_t>(cand.scratch_slot)].ready = false;
                cand.scratch_slot = -1;
            }

            copy_to_vram_slot_locked(chosen_slot, cand);

            BackgroundPromotionOp op{};
            op.moe_slot = cand.moe_slot;
            op.admit_expert_id = cand.expert_id;
            op.evict_expert_id = evicted_eid;
            op.target_slot_index = chosen_slot;
            op.src_host_ptr = cand.host_ptr;
            op.dst_device_ptr = reinterpret_cast<uint8_t*>(vram_virtual_base_ + target_vs.byte_offset);
            op.bytes = cand.body_bytes;
            op.use_scratch_slot = false;
            op.admit_heat = cand_heat;
            op.victim_heat = victim_heat;
            plan.background_promotions.push_back(op);

            ++total_promotions_queued_;
            ++swaps_done;
        }
    }

    // Clear shields targeting <= this finished layer after promotion evaluation
    clear_expired_shields_locked(moe_slot);

    return plan;
}

LookaheadK2Result AdaptiveExpertTierStore::apply_lookahead_k2(
    uint32_t        current_moe_slot,
    const float*    latent_768,
    const float*    lookahead_router_w,
    const uint16_t* coactivation_top16) {
    LookaheadK2Result res{};
    const uint32_t target_slot = current_moe_slot + opts_.lookahead_k;
    res.target_moe_slot = target_slot;

    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || target_slot >= n_moe_layers_) {
        return res;
    }
    res.valid = true;

    // Reclaim stale inflight scratch capacity for layers already reached or passed
    for (auto& ss : scratch_slots_) {
        if (ss.staged_global_idx >= 0 && ss.target_moe_slot <= current_moe_slot) {
            if (lookahead_inflight_bytes_ >= ss.staged_bytes) {
                lookahead_inflight_bytes_ -= ss.staged_bytes;
            } else {
                lookahead_inflight_bytes_ = 0ull;
            }
            ss.staged_bytes = 0u;
        }
    }

    const size_t target_base = static_cast<size_t>(target_slot) * n_experts_;
    const uint32_t hint_rank = std::min<uint32_t>(opts_.lookahead_hint_rank, n_experts_);
    const uint32_t ldim = std::max<uint32_t>(1u, model_cfg_.latent_dim);

    std::vector<std::pair<float, uint32_t>> scored(n_experts_);
    if (latent_768 != nullptr && lookahead_router_w != nullptr) {
        float max_abs = 1e-6f;
        for (uint32_t e = 0; e < n_experts_; ++e) {
            const float* w = lookahead_router_w + static_cast<size_t>(e) * ldim;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            uint32_t d = 0u;
            for (; d + 4u <= ldim; d += 4u) {
                s0 += w[d + 0u] * latent_768[d + 0u];
                s1 += w[d + 1u] * latent_768[d + 1u];
                s2 += w[d + 2u] * latent_768[d + 2u];
                s3 += w[d + 3u] * latent_768[d + 3u];
            }
            float acc = (s0 + s1) + (s2 + s3);
            for (; d < ldim; ++d) {
                acc += w[d] * latent_768[d];
            }
            scored[e] = {acc, e};
            const float ab = std::fabs(acc);
            if (ab > max_abs) max_abs = ab;
        }

        if (coactivation_top16 != nullptr) {
            // Find top router seed and combine with current layer's last selected expert
            uint32_t top_router_eid = 0u;
            float top_router_sc = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < n_experts_; ++e) {
                if (scored[e].first > top_router_sc) {
                    top_router_sc = scored[e].first;
                    top_router_eid = e;
                }
            }
            const float boost = 0.15f * max_abs;
            const uint32_t seeds[2] = {
                top_router_eid,
                (current_moe_slot < last_selected_per_layer_.size()) ? last_selected_per_layer_[current_moe_slot] : 0u
            };
            for (uint32_t seed : seeds) {
                if (seed >= n_experts_) continue;
                const uint16_t* row = coactivation_top16 + static_cast<size_t>(seed) * 16u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint16_t co = row[j];
                    if (co < n_experts_) {
                        scored[co].first += boost * static_cast<float>(16u - j) / 16.0f;
                    }
                }
            }
        }
    } else if (coactivation_top16 != nullptr) {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            scored[e] = {experts_[target_base + e].decayed_heat * 1e-3f, e};
        }
        const uint32_t seed = (current_moe_slot < last_selected_per_layer_.size())
            ? last_selected_per_layer_[current_moe_slot] : 0u;
        if (seed < n_experts_) {
            const uint16_t* row = coactivation_top16 + static_cast<size_t>(seed) * 16u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint16_t co = row[j];
                if (co < n_experts_) {
                    scored[co].first += static_cast<float>(16u - j);
                }
            }
        }
    } else {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            const auto& st = experts_[target_base + e];
            scored[e] = {st.decayed_heat + st.strp_prior, e};
        }
    }

    std::partial_sort(scored.begin(), scored.begin() + hint_rank, scored.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    res.predicted_experts.reserve(hint_rank);
    for (uint32_t i = 0; i < hint_rank; ++i) {
        const uint32_t eid = scored[i].second;
        res.predicted_experts.push_back(eid);
        if (uma_mode_) continue;

        const size_t gidx = target_base + eid;
        auto& st = experts_[gidx];

        // 1. Resident hit -> shield from eviction until target_slot finishes
        if (st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
            vram_slots_[static_cast<size_t>(st.vram_slot)].mapped) {
            auto& vs = vram_slots_[static_cast<size_t>(st.vram_slot)];
            vs.lookahead_shielded = true;
            if (vs.shield_until_moe_slot < target_slot) {
                vs.shield_until_moe_slot = target_slot;
            }
            res.shielded_vram_slots.push_back(st.vram_slot);
            ++total_lookahead_shields_;
            continue;
        }

        // 2. Cold miss -> stage into non-evicting fetch_scratch slot within inflight cap
        if (scratch_slots_.empty()) continue;

        // Already staged in scratch?
        if (st.scratch_slot >= 0 && static_cast<size_t>(st.scratch_slot) < scratch_slots_.size() &&
            scratch_slots_[static_cast<size_t>(st.scratch_slot)].staged_global_idx == static_cast<int32_t>(gidx)) {
            auto& ss = scratch_slots_[static_cast<size_t>(st.scratch_slot)];
            ss.target_moe_slot = target_slot;
            ss.lru_seq = ++scratch_lru_counter_;
            continue;
        }

        const uint32_t stage_bytes = st.body_bytes;
        if (lookahead_inflight_bytes_ + stage_bytes > opts_.lookahead_inflight_cap_bytes) {
            continue;
        }

        // Pick free scratch slot first, else oldest LRU scratch slot (never evicting main VRAM!)
        int32_t chosen_scratch = -1;
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (size_t s = 0; s < scratch_slots_.size(); ++s) {
            const auto& ss = scratch_slots_[s];
            if (ss.capacity_bytes < stage_bytes) continue;
            if (ss.staged_global_idx < 0) {
                chosen_scratch = static_cast<int32_t>(s);
                break;
            }
            if (ss.lru_seq < best_lru) {
                best_lru = ss.lru_seq;
                chosen_scratch = static_cast<int32_t>(s);
            }
        }
        if (chosen_scratch < 0) continue;

        auto& target_ss = scratch_slots_[static_cast<size_t>(chosen_scratch)];
        if (target_ss.staged_global_idx >= 0) {
            const size_t old_gidx = static_cast<size_t>(target_ss.staged_global_idx);
            if (old_gidx < experts_.size()) {
                experts_[old_gidx].scratch_slot = -1;
            }
            if (lookahead_inflight_bytes_ >= target_ss.staged_bytes) {
                lookahead_inflight_bytes_ -= target_ss.staged_bytes;
            } else {
                lookahead_inflight_bytes_ = 0ull;
            }
        }

        target_ss.staged_global_idx = static_cast<int32_t>(gidx);
        target_ss.target_moe_slot = target_slot;
        target_ss.lru_seq = ++scratch_lru_counter_;
        target_ss.staged_bytes = stage_bytes;
        target_ss.ready = true;
        st.scratch_slot = chosen_scratch;

        lookahead_inflight_bytes_ += stage_bytes;
        copy_to_scratch_slot_locked(chosen_scratch, st);

        BackgroundPromotionOp stage_op{};
        stage_op.moe_slot = target_slot;
        stage_op.admit_expert_id = eid;
        stage_op.evict_expert_id = 0xFFFFFFFFu;
        stage_op.target_slot_index = static_cast<int32_t>(vram_slots_.size()) + chosen_scratch;
        stage_op.src_host_ptr = st.host_ptr;
        stage_op.dst_device_ptr = reinterpret_cast<uint8_t*>(scratch_virtual_base_ + target_ss.byte_offset);
        stage_op.bytes = stage_bytes;
        stage_op.use_scratch_slot = true;
        stage_op.admit_heat = effective_heat_locked(st);
        res.staged_scratch_ops.push_back(stage_op);
        ++total_lookahead_stages_;
    }

    res.inflight_bytes_used = lookahead_inflight_bytes_;
    return res;
}

bool AdaptiveExpertTierStore::evict_tail_slots_past_locked(
    uint32_t new_live_slots, ElasticVmmResizeResult& res) {
    if (new_live_slots >= live_main_slots_) return true;

    // Ensure coldest resident experts sit in the tail slots [new_live_slots, live_main_slots_)
    // by swapping any hotter tail resident with a colder prefix resident of compatible capacity.
    for (uint32_t t = new_live_slots; t < live_main_slots_; ++t) {
        auto& tail_vs = vram_slots_[t];
        if (!tail_vs.mapped || tail_vs.resident_global_idx < 0) continue;

        const uint32_t tail_gidx = static_cast<uint32_t>(tail_vs.resident_global_idx);
        const float tail_heat = effective_heat_locked(experts_[tail_gidx]);

        int32_t best_prefix = -1;
        float min_prefix_heat = tail_heat;
        for (uint32_t p = 0; p < new_live_slots; ++p) {
            const auto& pref_vs = vram_slots_[p];
            if (!pref_vs.mapped) continue;
            if (pref_vs.resident_global_idx < 0) {
                if (pref_vs.capacity_bytes >= experts_[tail_gidx].body_bytes) {
                    best_prefix = static_cast<int32_t>(p);
                    break;
                }
                continue;
            }
            if (pref_vs.lookahead_shielded) continue;
            const uint32_t pref_gidx = static_cast<uint32_t>(pref_vs.resident_global_idx);
            if (pref_vs.capacity_bytes < experts_[tail_gidx].body_bytes ||
                tail_vs.capacity_bytes < experts_[pref_gidx].body_bytes) {
                continue;
            }
            const float ph = effective_heat_locked(experts_[pref_gidx]);
            if (ph < min_prefix_heat) {
                min_prefix_heat = ph;
                best_prefix = static_cast<int32_t>(p);
            }
        }

        if (best_prefix >= 0) {
            auto& pref_vs = vram_slots_[static_cast<size_t>(best_prefix)];
            const int32_t pref_gidx = pref_vs.resident_global_idx;

            pref_vs.resident_global_idx = static_cast<int32_t>(tail_gidx);
            experts_[tail_gidx].vram_slot = best_prefix;
            copy_to_vram_slot_locked(best_prefix, experts_[tail_gidx]);

            tail_vs.resident_global_idx = pref_gidx;
            if (pref_gidx >= 0) {
                experts_[static_cast<size_t>(pref_gidx)].vram_slot = static_cast<int32_t>(t);
                copy_to_vram_slot_locked(static_cast<int32_t>(t), experts_[static_cast<size_t>(pref_gidx)]);
            }
        }
    }

    for (uint32_t s = new_live_slots; s < live_main_slots_; ++s) {
        auto& vs = vram_slots_[s];
        vs.mapped = false;
        vs.lookahead_shielded = false;
        if (vs.resident_global_idx >= 0) {
            const uint32_t gidx = static_cast<uint32_t>(vs.resident_global_idx);
            auto& st = experts_[gidx];
            st.vram_slot = -1;
            vs.resident_global_idx = -1;
            ++res.retired_expert_count;
            res.retired_expert_global_ids.push_back(gidx);

            const ExpertLocationKind fb = resolve_effective_location_locked(st);
            if (fb == ExpertLocationKind::PeerCardResident) {
                ++res.peer_fallback_count;
            } else if (fb == ExpertLocationKind::RamPinnedInPlace) {
                ++res.ram_fallback_count;
            } else {
                ++res.ssd_fallback_count;
            }
        }
    }

    live_main_slots_ = new_live_slots;
    return true;
}

ElasticVmmResizeResult AdaptiveExpertTierStore::grow_kv_elastic(uint64_t extra_kv_bytes) {
    ElasticVmmResizeResult res{};
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || uma_mode_ || !opts_.vram_elastic_vmm || total_vmm_granules_ == 0ull) {
        return res;
    }

    const uint64_t need_granules = (extra_kv_bytes + kVmmGranuleBytes - 1ull) / kVmmGranuleBytes;
    const uint64_t reclaim = std::min(need_granules, mapped_vmm_granules_);
    const uint64_t new_mapped = mapped_vmm_granules_ - reclaim;
    const uint64_t keep_bytes = new_mapped * kVmmGranuleBytes;

    uint32_t new_live_slots = 0u;
    for (uint32_t s = 0u; s < static_cast<uint32_t>(vram_slots_.size()); ++s) {
        if (vram_slots_[s].byte_end <= keep_bytes) {
            new_live_slots = s + 1u;
        } else {
            break;
        }
    }

    (void) evict_tail_slots_past_locked(new_live_slots, res);

    if (vram_va_from_hook_ && hooks_.vmm_unmap_granule) {
        for (uint64_t g = new_mapped; g < mapped_vmm_granules_; ++g) {
            (void) hooks_.vmm_unmap_granule(
                hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes);
        }
    }

    mapped_vmm_granules_ = new_mapped;
    kv_elastic_borrowed_bytes_ += reclaim * kVmmGranuleBytes;

    res.ok = true;
    res.granules_changed = reclaim;
    res.bytes_changed = reclaim * kVmmGranuleBytes;
    res.mapped_granules = mapped_vmm_granules_;
    res.total_granules = total_vmm_granules_;
    res.live_main_vram_slots = live_main_slots_;
    return res;
}

ElasticVmmResizeResult AdaptiveExpertTierStore::shrink_kv_elastic(uint64_t freed_kv_bytes) {
    ElasticVmmResizeResult res{};
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || uma_mode_ || !opts_.vram_elastic_vmm || total_vmm_granules_ == 0ull) {
        return res;
    }

    const uint64_t release_bytes = std::min(freed_kv_bytes, kv_elastic_borrowed_bytes_);
    const uint64_t new_borrowed = kv_elastic_borrowed_bytes_ - release_bytes;
    const uint64_t unmapped_granules = (new_borrowed + kVmmGranuleBytes - 1ull) / kVmmGranuleBytes;
    const uint64_t target_mapped = (total_vmm_granules_ > unmapped_granules)
        ? (total_vmm_granules_ - unmapped_granules) : 0ull;

    const uint64_t restore_granules = (target_mapped > mapped_vmm_granules_)
        ? (target_mapped - mapped_vmm_granules_) : 0ull;

    uint64_t actual_mapped = mapped_vmm_granules_;
    if (vram_va_from_hook_ && hooks_.vmm_map_granule) {
        for (uint64_t g = mapped_vmm_granules_; g < target_mapped; ++g) {
            if (!hooks_.vmm_map_granule(
                    hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes)) {
                break;
            }
            ++actual_mapped;
        }
    } else {
        actual_mapped = target_mapped;
    }

    const uint64_t actual_restored = (actual_mapped > mapped_vmm_granules_)
        ? (actual_mapped - mapped_vmm_granules_) : 0ull;
    mapped_vmm_granules_ = actual_mapped;
    kv_elastic_borrowed_bytes_ = (total_vmm_granules_ - mapped_vmm_granules_) * kVmmGranuleBytes;
    (void) restore_granules;

    const uint64_t live_bytes = mapped_vmm_granules_ * kVmmGranuleBytes;
    uint32_t new_live_slots = 0u;
    for (uint32_t s = 0u; s < static_cast<uint32_t>(vram_slots_.size()); ++s) {
        if (vram_slots_[s].byte_end <= live_bytes) {
            vram_slots_[s].mapped = true;
            new_live_slots = s + 1u;
        } else {
            break;
        }
    }
    live_main_slots_ = new_live_slots;

    res.ok = true;
    res.granules_changed = actual_restored;
    res.bytes_changed = actual_restored * kVmmGranuleBytes;
    res.mapped_granules = mapped_vmm_granules_;
    res.total_granules = total_vmm_granules_;
    res.live_main_vram_slots = live_main_slots_;
    return res;
}

bool AdaptiveExpertTierStore::allocate_host_kv_ring_tokens(uint64_t tokens) noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || tokens > host_kv_ring_cap_tokens_ - host_kv_ring_used_tokens_) {
        return false;
    }
    host_kv_ring_used_tokens_ += tokens;
    return true;
}

void AdaptiveExpertTierStore::free_host_kv_ring_tokens(uint64_t tokens) noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    host_kv_ring_used_tokens_ = (host_kv_ring_used_tokens_ > tokens)
        ? (host_kv_ring_used_tokens_ - tokens) : 0ull;
}

bool AdaptiveExpertTierStore::evict_one_parked_ram_entry_locked(bool allow_disk_spill) {
    auto victim_it = parked_convs_.end();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (auto it = parked_convs_.begin(); it != parked_convs_.end(); ++it) {
        if (it->second.in_ram && !it->second.in_flight && it->second.lru_seq < oldest) {
            oldest = it->second.lru_seq;
            victim_it = it;
        }
    }
    if (victim_it == parked_convs_.end()) return false;

    auto& victim = victim_it->second;
    const uint64_t bytes = victim.byte_size;

    // Optionally spill RAM victim to disk queue before freeing RAM buffer
    if (allow_disk_spill && !spill_dir_path_.empty() &&
        bytes <= opts_.conversation_cache_disk_queue_bytes) {
        while (conv_disk_used_bytes_ + bytes > opts_.conversation_cache_disk_queue_bytes) {
            if (!evict_one_parked_disk_entry_locked()) break;
        }
        if (conv_disk_used_bytes_ + bytes <= opts_.conversation_cache_disk_queue_bytes) {
            std::error_code ec;
            std::filesystem::create_directories(spill_dir_path_, ec);
            const std::filesystem::path fpath = std::filesystem::path(spill_dir_path_) /
                (sanitize_conv_id_for_filename(victim.conv_id) + "_" + std::to_string(victim.lru_seq) + ".kvbin");
            std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
            if (ofs.is_open()) {
                ofs.write(static_cast<const char*>(victim.locked_buf), static_cast<std::streamsize>(bytes));
                ofs.flush();
                if (ofs.good()) {
                    ofs.close();
                    if (victim.locked_buf) {
                        free_page_locked_buffer(victim.locked_buf, victim.locked_alloc_sz, victim.page_locked);
                        victim.locked_buf = nullptr;
                        victim.locked_alloc_sz = 0u;
                        victim.page_locked = false;
                        victim.in_ram = false;
                    }
                    conv_ram_used_bytes_ = (conv_ram_used_bytes_ > bytes) ? (conv_ram_used_bytes_ - bytes) : 0ull;
                    victim.spilled_to_disk = true;
                    victim.disk_spill_path = fpath.string();
                    conv_disk_used_bytes_ += bytes;
                    return true;
                }
            }
        }
    }

    free_parked_entry_resources(victim);
    conv_ram_used_bytes_ = (conv_ram_used_bytes_ > bytes) ? (conv_ram_used_bytes_ - bytes) : 0ull;
    parked_convs_.erase(victim_it);
    return true;
}

bool AdaptiveExpertTierStore::evict_one_parked_disk_entry_locked() {
    auto victim_it = parked_convs_.end();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (auto it = parked_convs_.begin(); it != parked_convs_.end(); ++it) {
        if (it->second.spilled_to_disk && !it->second.in_flight && it->second.lru_seq < oldest) {
            oldest = it->second.lru_seq;
            victim_it = it;
        }
    }
    if (victim_it == parked_convs_.end()) return false;

    const uint64_t bytes = victim_it->second.byte_size;
    free_parked_entry_resources(victim_it->second);
    conv_disk_used_bytes_ = (conv_disk_used_bytes_ > bytes) ? (conv_disk_used_bytes_ - bytes) : 0ull;
    parked_convs_.erase(victim_it);
    return true;
}

bool AdaptiveExpertTierStore::park_conversation(
    const std::string& conv_id,
    const void*        kv_data,
    size_t             bytes,
    bool               allow_disk_spill) {
    if (conv_id.empty() || (bytes > 0u && kv_data == nullptr)) return false;

    std::lock_guard<std::mutex> clk(conv_mu_);

    // Replace existing non-in-flight entry with the same conv_id
    if (auto existing = parked_convs_.find(conv_id); existing != parked_convs_.end()) {
        if (existing->second.in_flight) return false;
        if (existing->second.in_ram) {
            conv_ram_used_bytes_ = (conv_ram_used_bytes_ > existing->second.byte_size)
                ? (conv_ram_used_bytes_ - existing->second.byte_size) : 0ull;
        }
        if (existing->second.spilled_to_disk) {
            conv_disk_used_bytes_ = (conv_disk_used_bytes_ > existing->second.byte_size)
                ? (conv_disk_used_bytes_ - existing->second.byte_size) : 0ull;
        }
        free_parked_entry_resources(existing->second);
        parked_convs_.erase(existing);
    }

    const uint64_t ubytes = static_cast<uint64_t>(bytes);

    // Try page-locked RAM cache first
    if (ubytes <= opts_.conversation_cache_ram_bytes) {
        while (conv_ram_used_bytes_ + ubytes > opts_.conversation_cache_ram_bytes) {
            if (!evict_one_parked_ram_entry_locked(allow_disk_spill)) break;
        }
        if (conv_ram_used_bytes_ + ubytes <= opts_.conversation_cache_ram_bytes) {
            size_t alloc_sz = 0u;
            bool locked = false;
            void* buf = (bytes > 0u) ? alloc_page_locked_buffer(bytes, alloc_sz, locked) : nullptr;
            if (bytes == 0u || buf != nullptr) {
                if (bytes > 0u) {
                    std::memcpy(buf, kv_data, bytes);
                }
                ParkedConversationEntry entry{};
                entry.conv_id = conv_id;
                entry.byte_size = ubytes;
                entry.lru_seq = ++conv_lru_counter_;
                entry.in_ram = true;
                entry.page_locked = locked;
                entry.locked_buf = buf;
                entry.locked_alloc_sz = alloc_sz;
                parked_convs_.emplace(conv_id, std::move(entry));
                conv_ram_used_bytes_ += ubytes;
                return true;
            }
        }
    }

    // Fallback to LRU disk spill queue if allowed
    if (!allow_disk_spill || ubytes > opts_.conversation_cache_disk_queue_bytes) {
        return false;
    }
    while (conv_disk_used_bytes_ + ubytes > opts_.conversation_cache_disk_queue_bytes) {
        if (!evict_one_parked_disk_entry_locked()) return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(spill_dir_path_, ec);
    const uint64_t seq = ++conv_lru_counter_;
    const std::filesystem::path fpath = std::filesystem::path(spill_dir_path_) /
        (sanitize_conv_id_for_filename(conv_id) + "_" + std::to_string(seq) + ".kvbin");
    std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    if (bytes > 0u) {
        ofs.write(static_cast<const char*>(kv_data), static_cast<std::streamsize>(bytes));
    }
    ofs.flush();
    if (!ofs.good()) {
        ofs.close();
        std::filesystem::remove(fpath, ec);
        return false;
    }
    ofs.close();

    ParkedConversationEntry entry{};
    entry.conv_id = conv_id;
    entry.byte_size = ubytes;
    entry.lru_seq = seq;
    entry.spilled_to_disk = true;
    entry.disk_spill_path = fpath.string();
    parked_convs_.emplace(conv_id, std::move(entry));
    conv_disk_used_bytes_ += ubytes;
    return true;
}

bool AdaptiveExpertTierStore::restore_conversation(
    const std::string& conv_id,
    void*              out_kv_data,
    size_t             max_bytes,
    size_t&            out_bytes,
    bool               erase_on_restore) {
    out_bytes = 0u;
    std::lock_guard<std::mutex> clk(conv_mu_);
    auto it = parked_convs_.find(conv_id);
    if (it == parked_convs_.end()) return false;

    auto& entry = it->second;
    if (entry.byte_size > max_bytes) return false;
    if (entry.byte_size > 0u && out_kv_data == nullptr) return false;

    if (entry.in_ram) {
        if (entry.byte_size > 0u) {
            std::memcpy(out_kv_data, entry.locked_buf, static_cast<size_t>(entry.byte_size));
        }
    } else if (entry.spilled_to_disk) {
        std::ifstream ifs(entry.disk_spill_path, std::ios::binary);
        if (!ifs.is_open()) return false;
        if (entry.byte_size > 0u) {
            ifs.read(static_cast<char*>(out_kv_data), static_cast<std::streamsize>(entry.byte_size));
            if (!ifs || ifs.gcount() != static_cast<std::streamsize>(entry.byte_size)) {
                return false;
            }
        }
    } else {
        return false;
    }

    out_bytes = static_cast<size_t>(entry.byte_size);
    entry.lru_seq = ++conv_lru_counter_;

    if (erase_on_restore && !entry.in_flight) {
        if (entry.in_ram) {
            conv_ram_used_bytes_ = (conv_ram_used_bytes_ > entry.byte_size)
                ? (conv_ram_used_bytes_ - entry.byte_size) : 0ull;
        }
        if (entry.spilled_to_disk) {
            conv_disk_used_bytes_ = (conv_disk_used_bytes_ > entry.byte_size)
                ? (conv_disk_used_bytes_ - entry.byte_size) : 0ull;
        }
        free_parked_entry_resources(entry);
        parked_convs_.erase(it);
    }
    return true;
}

bool AdaptiveExpertTierStore::restore_conversation(
    const std::string&    conv_id,
    std::vector<uint8_t>& out_kv_data,
    bool                  erase_on_restore) {
    size_t sz = 0u;
    {
        std::lock_guard<std::mutex> clk(conv_mu_);
        auto it = parked_convs_.find(conv_id);
        if (it == parked_convs_.end()) return false;
        sz = static_cast<size_t>(it->second.byte_size);
    }
    out_kv_data.resize(sz);
    size_t actual = 0u;
    if (!restore_conversation(conv_id, out_kv_data.data(), sz, actual, erase_on_restore)) {
        out_kv_data.clear();
        return false;
    }
    out_kv_data.resize(actual);
    return true;
}

bool AdaptiveExpertTierStore::mark_conversation_in_flight(const std::string& conv_id, bool in_flight) {
    std::lock_guard<std::mutex> clk(conv_mu_);
    auto it = parked_convs_.find(conv_id);
    if (it == parked_convs_.end()) return false;
    it->second.in_flight = in_flight;
    return true;
}

ClearConversationCacheResult AdaptiveExpertTierStore::clear_conversation_cache() {
    ClearConversationCacheResult res{};
    std::lock_guard<std::mutex> clk(conv_mu_);
    for (auto it = parked_convs_.begin(); it != parked_convs_.end(); ) {
        if (it->second.in_flight) {
            ++res.skipped_in_flight;
            ++it;
            continue;
        }
        if (it->second.in_ram) {
            res.freed_ram_bytes += it->second.byte_size;
            conv_ram_used_bytes_ = (conv_ram_used_bytes_ > it->second.byte_size)
                ? (conv_ram_used_bytes_ - it->second.byte_size) : 0ull;
        }
        if (it->second.spilled_to_disk) {
            res.freed_disk_bytes += it->second.byte_size;
            conv_disk_used_bytes_ = (conv_disk_used_bytes_ > it->second.byte_size)
                ? (conv_disk_used_bytes_ - it->second.byte_size) : 0ull;
        }
        free_parked_entry_resources(it->second);
        it = parked_convs_.erase(it);
        ++res.cleared_entries;
    }
    return res;
}

bool AdaptiveExpertTierStore::save_learned_profile(const std::string& path, std::string& err) const {
    err.clear();
    if (path.empty()) {
        err = "empty profile output path";
        return false;
    }

    std::vector<LearnedProfileRecordV31> records;
    LearnedProfileHeaderV31 hdr{};
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        if (!initialized_) {
            err = "tier store is not initialized";
            return false;
        }

        std::memcpy(hdr.magic, kLearnedProfileMagic, sizeof(kLearnedProfileMagic));
        hdr.version = kLearnedProfileVersion;
        hdr.n_moe_layers = n_moe_layers_;
        hdr.n_experts = n_experts_;
        hdr.num_records = static_cast<uint64_t>(experts_.size());
        hdr.total_tokens_seen = total_tokens_processed_;

        records.reserve(experts_.size());
        uint64_t res_count = 0ull;
        for (const auto& st : experts_) {
            const ExpertLocationKind loc = resolve_effective_location_locked(st);
            const bool is_res = (loc == ExpertLocationKind::VramResident || loc == ExpertLocationKind::UmaZeroCopy);
            if (is_res) ++res_count;
            LearnedProfileRecordV31 rec{};
            rec.moe_slot = static_cast<uint16_t>(st.moe_slot);
            rec.expert_id = static_cast<uint16_t>(st.expert_id);
            rec.resident = is_res ? 1u : 0u;
            rec.decayed_heat = st.decayed_heat;
            rec.strp_prior = st.strp_prior;
            records.push_back(rec);
        }
        hdr.resident_count = res_count;

        // Sort strictly by: resident > decayed_heat > strp_prior > (moe_slot, expert_id)
        std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
            if (a.resident != b.resident) return a.resident > b.resident;
            if (a.decayed_heat != b.decayed_heat) return a.decayed_heat > b.decayed_heat;
            if (a.strp_prior != b.strp_prior) return a.strp_prior > b.strp_prior;
            if (a.moe_slot != b.moe_slot) return a.moe_slot < b.moe_slot;
            return a.expert_id < b.expert_id;
        });

        for (size_t i = 0; i < records.size(); ++i) {
            records[i].rank_index = static_cast<uint32_t>(i);
        }
    }

    const std::filesystem::path dst_path(path);
    std::error_code ec;
    if (dst_path.has_parent_path()) {
        std::filesystem::create_directories(dst_path.parent_path(), ec);
    }

    const std::filesystem::path tmp_path(path + ".tmp");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            err = "failed to open temp profile path: " + tmp_path.string();
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!records.empty()) {
            ofs.write(reinterpret_cast<const char*>(records.data()),
                      static_cast<std::streamsize>(records.size() * sizeof(LearnedProfileRecordV31)));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            err = "failed writing temp profile path: " + tmp_path.string();
            return false;
        }
    }

    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        err = "atomic rename failed for profile: " + ec.message();
        return false;
    }
    return true;
}

bool AdaptiveExpertTierStore::load_learned_profile(
    const std::string& path, std::string& err, bool rebalance_resident_tiers) {
    err.clear();
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_) {
        err = "tier store must be initialized before load_learned_profile";
        return false;
    }

    std::vector<LearnedProfileRecordV31> recs;
    LearnedProfileHeaderV31 hdr{};
    if (!read_learned_profile_records(path, n_moe_layers_, n_experts_, recs, hdr, err)) {
        return false;
    }

    total_tokens_processed_ = hdr.total_tokens_seen;
    for (const auto& rec : recs) {
        const size_t gidx = static_cast<size_t>(rec.moe_slot) * n_experts_ + rec.expert_id;
        experts_[gidx].learned_rank = rec.rank_index;
        experts_[gidx].decayed_heat = std::isfinite(rec.decayed_heat) ? rec.decayed_heat : 0.0f;
        if (std::isfinite(rec.strp_prior) && rec.strp_prior >= 0.0f) {
            experts_[gidx].strp_prior = rec.strp_prior;
        }
    }

    if (rebalance_resident_tiers && !uma_mode_) {
        std::vector<uint32_t> sorted_indices(experts_.size());
        std::iota(sorted_indices.begin(), sorted_indices.end(), 0u);
        std::sort(sorted_indices.begin(), sorted_indices.end(), [&](uint32_t a, uint32_t b) {
            const auto& ea = experts_[a];
            const auto& eb = experts_[b];
            if (ea.learned_rank != eb.learned_rank) return ea.learned_rank < eb.learned_rank;
            if (ea.decayed_heat != eb.decayed_heat) return ea.decayed_heat > eb.decayed_heat;
            if (ea.strp_prior != eb.strp_prior) return ea.strp_prior > eb.strp_prior;
            return a < b;
        });
        if (!rebalance_from_ranks_locked(sorted_indices, err)) {
            return false;
        }
    }
    return true;
}

ExpertLocationKind AdaptiveExpertTierStore::expert_location(uint32_t moe_slot, uint32_t expert_id) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || expert_id >= n_experts_) {
        return ExpertLocationKind::SsdODirectRing;
    }
    return resolve_effective_location_locked(experts_[static_cast<size_t>(moe_slot) * n_experts_ + expert_id]);
}

int32_t AdaptiveExpertTierStore::expert_vram_slot(uint32_t moe_slot, uint32_t expert_id) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || expert_id >= n_experts_) return -1;
    const auto& st = experts_[static_cast<size_t>(moe_slot) * n_experts_ + expert_id];
    if (st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
        vram_slots_[static_cast<size_t>(st.vram_slot)].mapped) {
        return st.vram_slot;
    }
    return -1;
}

int32_t AdaptiveExpertTierStore::expert_peer_slot(uint32_t moe_slot, uint32_t expert_id) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || expert_id >= n_experts_) return -1;
    return experts_[static_cast<size_t>(moe_slot) * n_experts_ + expert_id].peer_slot;
}

bool AdaptiveExpertTierStore::is_slot_lookahead_shielded(int32_t vram_slot) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (vram_slot < 0 || static_cast<size_t>(vram_slot) >= vram_slots_.size()) return false;
    return vram_slots_[static_cast<size_t>(vram_slot)].lookahead_shielded;
}

const uint8_t* AdaptiveExpertTierStore::vram_slot_virtual_ptr(int32_t vram_slot) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (vram_slot < 0 || static_cast<size_t>(vram_slot) >= vram_slots_.size()) return nullptr;
    return reinterpret_cast<const uint8_t*>(
        vram_virtual_base_ + vram_slots_[static_cast<size_t>(vram_slot)].byte_offset);
}

TierStoreStats AdaptiveExpertTierStore::stats() const noexcept {
    TierStoreStats s{};
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        s.initialized = initialized_;
        s.uma_mode = uma_mode_;
        s.dynamic_tier_pool_active = dynamic_pool_active_;
        s.vram_elastic_active = opts_.vram_elastic_vmm && !uma_mode_;
        s.non_borrowing_prefill = opts_.non_borrowing_prefill;
        s.prefill_borrows_expert_slots = false;

        s.n_moe_layers = n_moe_layers_;
        s.n_experts_per_layer = n_experts_;
        s.total_experts = static_cast<uint32_t>(experts_.size());

        s.full_main_vram_slots = static_cast<uint32_t>(vram_slots_.size());
        s.live_main_vram_slots = live_main_slots_;
        s.scratch_slots_total = static_cast<uint32_t>(scratch_slots_.size());
        for (const auto& ss : scratch_slots_) {
            if (ss.staged_global_idx >= 0) ++s.scratch_slots_used;
        }
        s.peer_slots_total = static_cast<uint32_t>(peer_slots_.size());
        for (const auto& ps : peer_slots_) {
            if (ps.resident_global_idx >= 0) {
                if (ps.is_duplicate_of_gpu0) ++s.peer_duplicate_experts;
                else ++s.peer_unique_experts;
            }
        }

        for (const auto& st : experts_) {
            const ExpertLocationKind loc = resolve_effective_location_locked(st);
            switch (loc) {
                case ExpertLocationKind::UmaZeroCopy:      ++s.uma_resident_experts; break;
                case ExpertLocationKind::VramResident:     ++s.main_vram_resident_experts; break;
                case ExpertLocationKind::PeerCardResident: break;
                case ExpertLocationKind::RamPinnedInPlace: ++s.ram_resident_experts; break;
                case ExpertLocationKind::SsdODirectRing:   ++s.ssd_resident_experts; break;
                case ExpertLocationKind::SkippedTurbo:     break;
            }
        }

        s.vram_reserve_bytes = vram_reserve_bytes_;
        s.kv_bytes_per_token = kv_bytes_per_token_;
        s.kv_vram_floor_bytes = kv_vram_floor_bytes_;
        s.kv_elastic_borrowed_bytes = kv_elastic_borrowed_bytes_;
        s.host_kv_ring_capacity_bytes = host_kv_ring_cap_bytes_;
        s.host_kv_ring_capacity_tokens = host_kv_ring_cap_tokens_;
        s.host_kv_ring_used_tokens = host_kv_ring_used_tokens_;
        s.prefill_host_pinned_roof_bytes = prefill_roof_bytes_;
        s.prefill_workspace_bytes = prefill_workspace_bytes_;
        s.mapped_vmm_granules = mapped_vmm_granules_;
        s.total_vmm_granules = total_vmm_granules_;
        s.vram_virtual_base = static_cast<uint64_t>(vram_virtual_base_);
        s.total_tokens_processed = total_tokens_processed_;
        s.total_promotions_queued = total_promotions_queued_;
        s.total_lookahead_shields = total_lookahead_shields_;
        s.total_lookahead_stages = total_lookahead_stages_;
    }
    {
        std::lock_guard<std::mutex> clk(conv_mu_);
        s.parked_conversations = parked_convs_.size();
        s.parked_ram_bytes = conv_ram_used_bytes_;
        s.parked_disk_bytes = conv_disk_used_bytes_;
    }
    return s;
}

} // namespace strata::nemochonk

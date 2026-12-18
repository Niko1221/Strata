// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/custom_moe/moe_cold_store.hpp - Generic 3-tier VRAM / RAM / NVMe SSD ColdStore
// for custom MoE GGUF & .strata models, built directly on Strata's reusable streaming primitives:
//   - include/strata/core/moe_wave_plan.hpp
//   - include/strata/core/ssd_stream_scheduler.hpp
//   - include/strata/platform/direct_file.hpp

#pragma once

#include "strata/core/moe_wave_plan.hpp"
#include "strata/core/ssd_stream_scheduler.hpp"
#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::custom_moe {

enum class ExpertTier : uint8_t {
    VRAM = 0,
    RAM  = 1,
    SSD  = 2,
};

struct CustomExpertDesc {
    int64_t  key        = -1;  ///< layer * n_experts + expert_id
    uint64_t file_off   = 0;   ///< byte offset in model file
    uint32_t body_bytes = 0;   ///< total expert weight bytes (gate + up + down)
    ExpertTier tier     = ExpertTier::SSD;
};

struct ColdStoreStats {
    uint64_t vram_hits      = 0;
    uint64_t ram_hits       = 0;
    uint64_t lru_hits       = 0;
    uint64_t ssd_reads      = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t lru_evictions  = 0;
};

/// Bounded LRU + O_DIRECT / FILE_FLAG_NO_BUFFERING ColdStore for Tier 3 SSD-streamed MoE experts.
/// Handles arbitrary GGUF offsets via sector-aligned bounce reads so zero OS page-cache bloat occurs.
class MoeColdStore {
public:
    MoeColdStore() = default;
    ~MoeColdStore() { close(); }

    MoeColdStore(const MoeColdStore&) = delete;
    MoeColdStore& operator=(const MoeColdStore&) = delete;

    bool open(const std::string& model_path,
              std::vector<CustomExpertDesc> descs,
              size_t max_expert_bytes,
              size_t budget_bytes,
              std::string& err) {
        close();
        if (max_expert_bytes == 0) {
            err = "MoeColdStore: max_expert_bytes is 0";
            return false;
        }
        descs_ = std::move(descs);
        max_expert_bytes_ = max_expert_bytes;

#ifdef _WIN32
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING;
        h_ = CreateFileA(model_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                         nullptr, OPEN_EXISTING, flags, nullptr);
        if (h_ != INVALID_HANDLE_VALUE) {
            direct_ = true;
            FILE_STORAGE_INFO fsi{};
            if (GetFileInformationByHandleEx(h_, FileStorageInfo, &fsi, sizeof(fsi))) {
                const size_t phys = fsi.PhysicalBytesPerSectorForPerformance
                    ? static_cast<size_t>(fsi.PhysicalBytesPerSectorForPerformance)
                    : static_cast<size_t>(fsi.LogicalBytesPerSector);
                sector_align_ = strata::platform::round_up_sector_alignment(static_cast<uint32_t>(phys));
            }
        } else {
            direct_ = false;
            h_ = CreateFileA(model_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h_ == INVALID_HANDLE_VALUE) {
                err = "MoeColdStore: cannot open " + model_path;
                return false;
            }
        }
#else
#if defined(O_DIRECT)
        fd_ = ::open(model_path.c_str(), O_RDONLY | O_DIRECT);
#else
        fd_ = -1;
#endif
        if (fd_ >= 0) {
            direct_ = true;
            sector_align_ = 4096u;
        } else {
            direct_ = false;
            fd_ = ::open(model_path.c_str(), O_RDONLY);
            if (fd_ < 0) {
                err = "MoeColdStore: cannot open " + model_path;
                return false;
            }
        }
#endif

        slot_stride_ = ((max_expert_bytes_ + sector_align_ - 1u) / sector_align_) * sector_align_;
        const size_t n_slots = std::max<size_t>(2u, budget_bytes / std::max<size_t>(1u, slot_stride_));
        n_slots_ = n_slots;
        pool_bytes_ = n_slots_ * slot_stride_;
        pool_ = static_cast<uint8_t*>(strata::platform::DirectFile::alloc_aligned(pool_bytes_));
        bounce_bytes_ = slot_stride_ + 2u * sector_align_;
        bounce_ = static_cast<uint8_t*>(strata::platform::DirectFile::alloc_aligned(bounce_bytes_));
        if (!pool_ || !bounce_) {
            close();
            err = "MoeColdStore: failed to allocate aligned LRU / bounce buffers";
            return false;
        }
        slot_keys_.assign(n_slots_, -1);
        for (size_t i = 0; i < n_slots_; ++i) {
            free_slots_.push_back(static_cast<int>(i));
        }
        for (size_t i = 0; i < descs_.size(); ++i) {
            key_to_desc_[descs_[i].key] = i;
        }
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (pool_) {
            strata::platform::DirectFile::free_aligned(pool_);
            pool_ = nullptr;
        }
        if (bounce_) {
            strata::platform::DirectFile::free_aligned(bounce_);
            bounce_ = nullptr;
        }
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) {
            CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        lru_order_.clear();
        key_to_slot_.clear();
        key_to_lru_.clear();
        key_to_desc_.clear();
        free_slots_.clear();
        slot_keys_.clear();
        n_slots_ = 0;
    }

    /// Fetch cold expert `key` into the bounded LRU cache and return a pointer to its bytes.
    const uint8_t* fetch(int64_t key, uint32_t& out_bytes, std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        auto dit = key_to_desc_.find(key);
        if (dit == key_to_desc_.end()) {
            err = "MoeColdStore: unknown expert key " + std::to_string(key);
            return nullptr;
        }
        const CustomExpertDesc& desc = descs_[dit->second];
        out_bytes = desc.body_bytes;

        // 1. LRU cache hit
        auto hit = key_to_slot_.find(key);
        if (hit != key_to_slot_.end()) {
            touch_lru(key);
            stats_.lru_hits++;
            return pool_ + static_cast<size_t>(hit->second) * slot_stride_;
        }

        // 2. Acquire slot (free list or LRU victim eviction)
        int slot = -1;
        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        } else {
            const int64_t victim = lru_order_.back();
            lru_order_.pop_back();
            slot = key_to_slot_[victim];
            key_to_slot_.erase(victim);
            key_to_lru_.erase(victim);
            slot_keys_[static_cast<size_t>(slot)] = -1;
            stats_.lru_evictions++;
        }

        uint8_t* dst = pool_ + static_cast<size_t>(slot) * slot_stride_;
        if (!read_unbuffered(desc.file_off, desc.body_bytes, dst, err)) {
            free_slots_.push_back(slot);
            return nullptr;
        }

        slot_keys_[static_cast<size_t>(slot)] = key;
        key_to_slot_[key] = slot;
        lru_order_.push_front(key);
        key_to_lru_[key] = lru_order_.begin();
        stats_.ssd_reads++;
        stats_.ssd_bytes_read += desc.body_bytes;
        return dst;
    }

    /// Plan an Order-A prefill wave schedule for `active_experts` using Strata's shared wave planner.
    strata::core::MoeWavePlan plan_prefill_waves(const std::vector<int32_t>& active_experts,
                                                 const std::vector<float>& w_pe,
                                                 int64_t layer,
                                                 int64_t n_experts_per_layer) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<uint8_t> resident(static_cast<size_t>(std::max<int64_t>(0, n_experts_per_layer)), 0);
        for (int64_t e = 0; e < n_experts_per_layer; ++e) {
            const int64_t key = layer * n_experts_per_layer + e;
            if (key_to_slot_.find(key) != key_to_slot_.end()) {
                resident[static_cast<size_t>(e)] = 1;
            }
        }
        return strata::core::plan_moe_waves(active_experts, resident, w_pe, static_cast<int>(n_slots_));
    }

    bool is_direct() const noexcept { return direct_; }
    size_t capacity_slots() const noexcept { return n_slots_; }
    ColdStoreStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    void touch_lru(int64_t key) {
        auto it = key_to_lru_.find(key);
        if (it != key_to_lru_.end()) {
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second);
        }
    }

    bool read_unbuffered(uint64_t file_off, uint32_t nbytes, uint8_t* dst, std::string& err) {
        const uint64_t aligned_off = (file_off / sector_align_) * sector_align_;
        const size_t head_pad = static_cast<size_t>(file_off - aligned_off);
        const size_t need = head_pad + nbytes;
        const size_t aligned_len = ((need + sector_align_ - 1u) / sector_align_) * sector_align_;
        if (aligned_len > bounce_bytes_) {
            err = "MoeColdStore: read exceeds bounce buffer";
            return false;
        }
        uint8_t* target = (head_pad == 0 && aligned_len <= slot_stride_) ? dst : bounce_;

#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
        DWORD got = 0;
        if (!ReadFile(h_, target, static_cast<DWORD>(aligned_len), &got, &ov)) {
            err = "MoeColdStore: ReadFile failed";
            return false;
        }
        if (got < need) {
            err = "MoeColdStore: short ReadFile";
            return false;
        }
#else
        ssize_t got = ::pread(fd_, target, aligned_len, static_cast<off_t>(aligned_off));
        if (got < 0 || static_cast<size_t>(got) < need) {
            err = "MoeColdStore: pread failed";
            return false;
        }
#endif
        if (target != dst) {
            std::memcpy(dst, bounce_ + head_pad, nbytes);
        }
        return true;
    }

    mutable std::mutex mu_;
    std::vector<CustomExpertDesc> descs_;
    std::unordered_map<int64_t, size_t> key_to_desc_;
    size_t max_expert_bytes_ = 0;
    size_t sector_align_     = 4096u;
    size_t slot_stride_      = 0;
    size_t n_slots_          = 0;
    size_t pool_bytes_       = 0;
    size_t bounce_bytes_     = 0;
    uint8_t* pool_           = nullptr;
    uint8_t* bounce_         = nullptr;
    bool direct_             = false;

    std::vector<int64_t> slot_keys_;
    std::vector<int> free_slots_;
    std::list<int64_t> lru_order_;
    std::unordered_map<int64_t, int> key_to_slot_;
    std::unordered_map<int64_t, std::list<int64_t>::iterator> key_to_lru_;
    ColdStoreStats stats_{};

#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

}  // namespace strata::custom_moe

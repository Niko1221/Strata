// ncx_kvarena.hpp - elastic KV cache & elastic expert pool: virtual address range reserved up front, physical memory
// mapped on demand in 2 MiB granules (CUDA VMM / HIP VMM) and transferred directly between PoolArena and KvArena for
// --kv-grow (zero driver churn) and given back on reset().
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "ncx_elastic_hip.hpp"  // ElasticBuf::supported() self-test (rejects aliasing TheRock Windows builds)

namespace ncx {

class KvArena {
public:
    using Handle = hipMemGenericAllocationHandle_t;
    struct Region {
        uint8_t* va = nullptr;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        size_t zeroed = 0;
        size_t unmapped_hi = 0;
        struct Chunk { Handle h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    ~KvArena() { release_all(); }

    bool init(int dev, size_t max_tokens) {
        release_all();
        if (!ElasticBuf::supported(dev)) return false;
        dev_ = dev;
        max_tokens_ = max_tokens;
        prop_ = {};
        prop_.type = hipMemAllocationTypePinned;
        prop_.location.type = hipMemLocationTypeDevice;
        prop_.location.id = dev;
        size_t min_gran = 0;
        const hipError_t ge = hipMemGetAllocationGranularity(&min_gran, &prop_, hipMemAllocationGranularityMinimum);
        if (ge != hipSuccess) {
            clear_recoverable_vmm_err(ge);
            return false;
        }
        if (min_gran == 0) return false;
        const size_t wanted = ElasticBuf::chunk_size();
        gran_ = std::max(min_gran, ((wanted + min_gran - 1) / min_gran) * min_gran);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    void* add(size_t bytes_per_token) {
        if (gran_ == 0 || bytes_per_token == 0) return nullptr;
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        void* p = nullptr;
        const hipError_t re = hipMemAddressReserve(&p, r.reserved, gran_, nullptr, 0);
        if (re != hipSuccess || !p) {
            if (re != hipSuccess) clear_recoverable_vmm_err(re);
            return nullptr;
        }
        r.va = static_cast<uint8_t*>(p);
        regions_.push_back(r);
        return (void*)r.va;
    }

    template <class TakeFn>
    bool ensure_with(size_t tokens, TakeFn&& take_chunk) {
        for (auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            const size_t prev_mapped = r.mapped;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            size_t target = std::min(r.reserved, std::max<size_t>(need, r.mapped + step));
            target = round_up(target);
            while (r.mapped < target) {
                Handle h = nullptr;
                size_t add = target - r.mapped;
                if (add >= gran_) {
                    Handle borrowed = take_chunk();
                    if (borrowed != nullptr) {
                        h = borrowed;
                        add = gran_;
                        ++borrowed_chunks_;
                    }
                }
                if (h == nullptr) {
                    // Map in gran_-sized chunks so shrink_with() can return handles back to PoolArena cleanly.
                    add = std::min(add, gran_);
                    hipError_t ce = hipMemCreate(&h, add, &prop_, 0);
                    if (ce != hipSuccess) {
                        clear_recoverable_vmm_err(ce);
                        std::fprintf(stderr, "[kv] hipMemCreate(%.1f MiB) failed: %s\n", add / 1048576.0, hipGetErrorString(ce));
                        if (r.mapped > prev_mapped && prev_mapped < r.unmapped_hi) flush_pending_ = true;
                        return false;
                    }
                }
                hipError_t me = hipMemMap(r.va + r.mapped, add, 0, h, 0);
                if (me != hipSuccess) {
                    std::fprintf(stderr, "[kv] hipMemMap(%.1f MiB) failed: %s\n", add / 1048576.0, hipGetErrorString(me));
                    if (hipMemRelease(h) == hipSuccess) clear_recoverable_vmm_err(me);
                    if (r.mapped > prev_mapped && prev_mapped < r.unmapped_hi) flush_pending_ = true;
                    return false;
                }
                hipMemAccessDesc d{};
                d.location = prop_.location;
                d.flags = hipMemAccessFlagsProtReadWrite;
                hipError_t ae = hipMemSetAccess(r.va + r.mapped, add, &d, 1);
                if (ae != hipSuccess) {
                    std::fprintf(stderr, "[kv] hipMemSetAccess(%.1f MiB) failed: %s\n", add / 1048576.0, hipGetErrorString(ae));
                    const hipError_t ue = hipMemUnmap(r.va + r.mapped, add);
                    const hipError_t re = hipMemRelease(h);
                    if (ue == hipSuccess && re == hipSuccess) clear_recoverable_vmm_err(ae);
                    if (r.mapped + add > r.unmapped_hi) r.unmapped_hi = r.mapped + add;
                    if (r.mapped > prev_mapped && prev_mapped < r.unmapped_hi) flush_pending_ = true;
                    return false;
                }
                r.chunks.push_back({h, r.mapped, add});
                r.mapped += add;
            }
            if (r.mapped > prev_mapped && prev_mapped < r.unmapped_hi) flush_pending_ = true;
        }
        // Linux AMDKFD (#9409): flush GPU UTCL2 before hipMemset/kernel access whenever newly-mapped chunks
        // reuse VAs previously unmapped by a partial shrink (trim_kv_for).
        if (flush_pending_) {
            if (!ElasticBuf::flush_tlb()) return false;
            flush_pending_ = false;
            for (auto& r : regions_) {
                if (r.mapped >= r.unmapped_hi) r.unmapped_hi = 0;
            }
        }
        bool did_memset = false;
        for (auto& r : regions_) {
            if (r.zeroed >= r.mapped) continue;
            const size_t zlen = r.mapped - r.zeroed;
            const hipError_t se = hipMemset(r.va + r.zeroed, 0, zlen);
            if (se != hipSuccess) {
                std::fprintf(stderr, "[kv] hipMemset(%.1f MiB) failed: %s\n", zlen / 1048576.0, hipGetErrorString(se));
                return false;
            }
            did_memset = true;
        }
        if (did_memset) {
            const hipError_t sy = hipStreamSynchronize(nullptr);
            if (sy != hipSuccess) {
                std::fprintf(stderr, "[kv] hipStreamSynchronize after memset failed: %s\n", hipGetErrorString(sy));
                return false;
            }
            for (auto& r : regions_) r.zeroed = r.mapped;
        }
        return true;
    }

    bool ensure(size_t tokens) {
        return ensure_with(tokens, []() -> Handle { return nullptr; });
    }

    template <class GiveFn>
    void shrink_with(size_t tokens, GiveFn&& give_chunk) {
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            if (!r.chunks.empty() && r.chunks.back().off >= keep && r.mapped > r.unmapped_hi) {
                r.unmapped_hi = r.mapped;
            }
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                hipMemUnmap(r.va + c.off, c.size);
                if (c.size == gran_ && give_chunk(c.h)) {
                    ++returned_chunks_;
                } else {
                    hipMemRelease(c.h);
                }
                r.mapped = c.off;
                if (r.zeroed > r.mapped) r.zeroed = r.mapped;
            }
        }
        if (mapped_bytes() == 0) flush_pending_ = false;
    }

    void shrink(size_t tokens) {
        shrink_with(tokens, [](Handle) { return false; });
    }

    void release_all() {
        shrink(0);
        for (auto& r : regions_) {
            if (r.va) hipMemAddressFree(r.va, r.reserved);
        }
        regions_.clear();
        gran_ = 0;
        borrowed_chunks_ = returned_chunks_ = 0;
        flush_pending_ = false;
    }

    // ROCm AMDKFD workaround: re-mapping a fresh physical BO onto a previously-used VA can leave stale
    // Compute TLB entries pointing to the unmapped page. When all regions are unmapped (mapped == 0 after
    // shrink_with(0)), reserve fresh VAs BEFORE freeing the old VAs so every region gets a guaranteed-new VA.
    bool rotate_vas() {
        if (regions_.empty()) return true;
        for (const auto& r : regions_) {
            if (r.mapped != 0 || !r.chunks.empty()) return false;
        }
        std::vector<uint8_t*> fresh(regions_.size(), nullptr);
        hipError_t fail_err = hipSuccess;
        bool ok = true;
        for (size_t i = 0; i < regions_.size(); ++i) {
            void* p = nullptr;
            const hipError_t re = hipMemAddressReserve(&p, regions_[i].reserved, gran_, nullptr, 0);
            if (re != hipSuccess || !p) {
                fail_err = re;
                ok = false;
                break;
            }
            fresh[i] = static_cast<uint8_t*>(p);
        }
        if (!ok) {
            bool cleanup_ok = true;
            for (size_t i = 0; i < regions_.size(); ++i) {
                if (fresh[i] && hipMemAddressFree(fresh[i], regions_[i].reserved) != hipSuccess) cleanup_ok = false;
            }
            if (cleanup_ok && fail_err != hipSuccess) clear_recoverable_vmm_err(fail_err);
            return false;
        }
        for (size_t i = 0; i < regions_.size(); ++i) {
            if (regions_[i].va) hipMemAddressFree(regions_[i].va, regions_[i].reserved);
            regions_[i].va = fresh[i];
            regions_[i].zeroed = 0;
            regions_[i].unmapped_hi = 0;
        }
        flush_pending_ = false;
        return true;
    }
    void* region_va(size_t idx) const { return idx < regions_.size() ? (void*)regions_[idx].va : nullptr; }
    size_t region_count() const { return regions_.size(); }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    size_t bytes_needed(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            const size_t target = round_up(std::min(r.reserved, std::max<size_t>(need, r.mapped + step)));
            total += target - r.mapped;
        }
        return total;
    }
    size_t bytes_reclaimable(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            for (size_t i = r.chunks.size(); i > 0 && r.chunks[i - 1].off >= keep; --i) {
                total += r.chunks[i - 1].size;
            }
        }
        return total;
    }
    size_t tokens_max() const { return max_tokens_; }
    size_t borrowed_chunks() const { return borrowed_chunks_; }
    size_t returned_chunks() const { return returned_chunks_; }

private:
    size_t round_up(size_t n) const { return gran_ ? ((n + gran_ - 1) / gran_ * gran_) : 0; }
    int dev_ = 0;
    hipMemAllocationProp prop_{};
    size_t max_tokens_ = 0, gran_ = 0;
    size_t borrowed_chunks_ = 0, returned_chunks_ = 0;
    bool flush_pending_ = false;
    std::vector<Region> regions_;
};

class PoolArena {
public:
    using Handle = hipMemGenericAllocationHandle_t;
    ~PoolArena() { release_all(); }

    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20, size_t fine_tail_bytes = 0) {
        release_all();
        if (!ElasticBuf::supported(dev) || bytes == 0) return false;
        dev_ = dev;
        prop_ = {};
        prop_.type = hipMemAllocationTypePinned;
        prop_.location.type = hipMemLocationTypeDevice;
        prop_.location.id = dev;
        size_t min_gran = 0;
        const hipError_t ge = hipMemGetAllocationGranularity(&min_gran, &prop_, hipMemAllocationGranularityMinimum);
        if (ge != hipSuccess) {
            clear_recoverable_vmm_err(ge);
            return false;
        }
        if (min_gran == 0) return false;
        const size_t wanted = ElasticBuf::chunk_size();
        gran_ = std::max(min_gran, ((wanted + min_gran - 1) / min_gran) * min_gran);
        chunk_ = round_up(std::max(gran_, chunk_hint));
        // On ROCm AMDKFD, mixing 64 MiB and 2 MiB BOs inside one hipMemAddressReserve VA range fails with
        // hipErrorInvalidValue at the coarse/fine boundary. Use uniform chunk_-sized BOs across the whole
        // PoolArena (coarse_limit_ = reserved_) so init() succeeds on Try 1 and trim_to()/grow_to() cleanly
        // shrink/restore 64 MiB chunks for --kv-grow without ever falling back to non-shrinkable hipMalloc.
        (void)fine_tail_bytes;
        size_t req = (bytes / chunk_) * chunk_;
        if (req == 0) return false;
        for (int tries = 0; tries < 4 && req >= chunk_; ++tries) {
            release_all();
            reserved_ = req;
            coarse_limit_ = reserved_;
            void* p = nullptr;
            hipError_t re = hipMemAddressReserve(&p, reserved_, chunk_, nullptr, 0);
            if (re != hipSuccess || !p) {
                if (re != hipSuccess) clear_recoverable_vmm_err(re);
                std::fprintf(stderr, "[ncx] hip PoolArena reserve(%.2f GiB) failed: %s\n", reserved_ / 1073741824.0, hipGetErrorString(re));
                va_ = nullptr;
                reserved_ = 0;
                return false;
            }
            va_ = static_cast<uint8_t*>(p);
            if (grow_to(reserved_) == reserved_) return true;
            const size_t got = mapped_;
            std::fprintf(stderr, "[ncx] hip PoolArena grow_to(%.2f GiB) mapped %.2f GiB (%zu chunks, last=%s), retrying smaller\n",
                         reserved_ / 1073741824.0, got / 1073741824.0, chunks_.size(), hipGetErrorString(last_err_));
            release_all();
            const size_t margin = std::max<size_t>(chunk_, (size_t)128 << 20);
            if (got <= margin) break;
            req = ((got - margin) / chunk_) * chunk_;
        }
        return false;
    }

    uint8_t* base() const { return va_; }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }
    size_t chunk_size() const { return chunk_; }
    // Largest keep_bytes boundary such that trim_to(keep) frees >= want_free bytes (0 if entire pool must be trimmed).
    size_t keep_limit_for_free(size_t want_free) const {
        if (want_free == 0) return mapped_;
        size_t freed = 0;
        for (size_t i = chunks_.size(); i > 0; --i) {
            freed += chunks_[i - 1].size;
            if (freed >= want_free) return chunks_[i - 1].off;
        }
        return 0;
    }
    bool can_take_chunk(size_t floor_bytes) const {
        return va_ != nullptr && !chunks_.empty() && chunks_.back().size == gran_ && chunks_.back().off >= round_up(floor_bytes);
    }

    // what trim_to(keep_bytes) would free: only whole chunks past keep_bytes
    size_t trimmable(size_t keep_bytes) const {
        const size_t keep = round_up(keep_bytes);
        size_t n = 0;
        for (const Chunk& c : chunks_) if (c.off >= keep) n += c.size;
        return n;
    }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const size_t keep = round_up(keep_bytes);
        if (!chunks_.empty() && chunks_.back().off >= keep && mapped_ > unmapped_hi_) {
            unmapped_hi_ = mapped_;
        }
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            hipMemUnmap(va_ + c.off, c.size);
            hipMemRelease(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        if (mapped_ == 0) flush_pending_ = false;
        return freed;
    }

    // Unmap whole tail chunks until at least `want` bytes are freed, never unmapping a chunk below `floor_bytes`.
    size_t trim_bytes(size_t want, size_t floor_bytes) {
        if (!va_ || want == 0) return 0;
        const size_t floor = round_up(floor_bytes);
        size_t freed = 0;
        while (freed < want && !chunks_.empty() && chunks_.back().off >= floor) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            hipMemUnmap(va_ + c.off, c.size);
            hipMemRelease(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const size_t prev_mapped = mapped_;
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const bool in_fine = (mapped_ >= coarse_limit_);
            size_t add = in_fine ? gran_ : std::min(chunk_, coarse_limit_ - mapped_);
            add = std::min(add, target - mapped_);
            if (add == 0) add = std::min(gran_, target - mapped_);
            Handle h = nullptr;
            hipError_t e = hipMemCreate(&h, add, &prop_, 0);
            if (e != hipSuccess) { last_err_ = e; clear_recoverable_vmm_err(e); break; }
            e = hipMemMap(va_ + mapped_, add, 0, h, 0);
            if (e != hipSuccess) {
                last_err_ = e;
                if (hipMemRelease(h) == hipSuccess) clear_recoverable_vmm_err(e);
                break;
            }
            hipMemAccessDesc d{};
            d.location = prop_.location;
            d.flags = hipMemAccessFlagsProtReadWrite;
            e = hipMemSetAccess(va_ + mapped_, add, &d, 1);
            if (e != hipSuccess) {
                last_err_ = e;
                const hipError_t ue = hipMemUnmap(va_ + mapped_, add);
                const hipError_t re = hipMemRelease(h);
                if (ue == hipSuccess && re == hipSuccess) clear_recoverable_vmm_err(e);
                if (mapped_ + add > unmapped_hi_) unmapped_hi_ = mapped_ + add;
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        if (mapped_ > prev_mapped && prev_mapped < unmapped_hi_) flush_pending_ = true;
        if (flush_pending_ && ElasticBuf::flush_tlb()) {
            flush_pending_ = false;
            if (mapped_ >= unmapped_hi_) unmapped_hi_ = 0;
        }
        return mapped_;
    }

    bool give_chunk(Handle h) {
        if (!va_ || h == nullptr || chunk_ != gran_ || mapped_ + gran_ > reserved_) return false;
        const size_t prev_mapped = mapped_;
        const hipError_t me = hipMemMap(va_ + mapped_, gran_, 0, h, 0);
        if (me != hipSuccess) { clear_recoverable_vmm_err(me); return false; }
        hipMemAccessDesc d{};
        d.location = prop_.location;
        d.flags = hipMemAccessFlagsProtReadWrite;
        const hipError_t ae = hipMemSetAccess(va_ + mapped_, gran_, &d, 1);
        if (ae != hipSuccess) {
            if (hipMemUnmap(va_ + mapped_, gran_) == hipSuccess) clear_recoverable_vmm_err(ae);
            if (mapped_ + gran_ > unmapped_hi_) unmapped_hi_ = mapped_ + gran_;
            return false;
        }
        chunks_.push_back({h, mapped_, gran_});
        mapped_ += gran_;
        if (prev_mapped < unmapped_hi_) flush_pending_ = true;
        if (flush_pending_ && ElasticBuf::flush_tlb()) {
            flush_pending_ = false;
            if (mapped_ >= unmapped_hi_) unmapped_hi_ = 0;
        }
        return true;
    }

    Handle take_chunk(size_t floor_bytes) {
        if (!va_ || chunks_.empty()) return nullptr;
        const Chunk c = chunks_.back();
        if (c.size != gran_ || c.off < round_up(floor_bytes)) return nullptr;
        if (mapped_ > unmapped_hi_) unmapped_hi_ = mapped_;
        chunks_.pop_back();
        hipMemUnmap(va_ + c.off, c.size);
        mapped_ = c.off;
        if (mapped_ == 0) flush_pending_ = false;
        return c.h;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        hipMemAddressFree(va_, reserved_);
        va_ = nullptr;
        reserved_ = 0;
        mapped_ = 0;
        coarse_limit_ = 0;
        unmapped_hi_ = 0;
        flush_pending_ = false;
    }

private:
    struct Chunk { Handle h; size_t off, size; };
    size_t round_up(size_t n) const { return gran_ ? ((n + gran_ - 1) / gran_ * gran_) : 0; }
    int dev_ = 0;
    hipMemAllocationProp prop_{};
    uint8_t* va_ = nullptr;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0, coarse_limit_ = 0;
    size_t unmapped_hi_ = 0;
    bool flush_pending_ = false;
    hipError_t last_err_ = hipSuccess;
    std::vector<Chunk> chunks_;
};

}  // namespace ncx
#else
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nc_elastic.hpp"  // NcVmmApi (driver entry points resolved at run time, no -lcuda)

namespace ncx {

class KvArena {
public:
    using Handle = CUmemGenericAllocationHandle;
    struct Region {
        CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        borrowed_chunks_ = returned_chunks_ = 0;
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    // reserve VA for one tensor of max_tokens x bytes_per_token; returns the device pointer (nothing mapped yet) or null
    void* add(size_t bytes_per_token) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        if (a.reserve(&r.va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) return nullptr;
        regions_.push_back(r);
        return (void*)r.va;
    }

    // map physical memory so that the first `tokens` rows of every tensor are backed; false when the GPU is out of memory.
    // Optional take_chunk callback (for --kv-grow) borrows a 1-granule physical handle directly from PoolArena without driver churn.
    template <class TakeFn>
    bool ensure_with(size_t tokens, TakeFn&& take_chunk) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            // grow in steps of one granule (2 MiB) initially so 8-12 GB cards do not over-map 192 MiB at 4K context,
            // then 4 MiB steps once mapped to keep driver calls low at long context
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            size_t target = std::min(r.reserved, std::max<size_t>(need, r.mapped + step));
            target = round_up(target);
            while (r.mapped < target) {
                CUmemGenericAllocationHandle h = 0;
                size_t add = target - r.mapped;
                if (add >= gran_) {
                    CUmemGenericAllocationHandle borrowed = take_chunk();
                    if (borrowed != 0) {
                        h = borrowed;
                        add = gran_;
                        ++borrowed_chunks_;
                    }
                }
                CUmemAllocationProp prop{};
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                prop.location.id = dev_;
                if (h == 0) {
                    // Allocate in 1-granule chunks so shrink_with() can return handles seamlessly back to PoolArena.
                    add = std::min(add, gran_);
                    if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
                }
                if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); return false; }
                CUmemAccessDesc d{};
                d.location = prop.location;
                d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) { a.unmap(r.va + r.mapped, add); a.release(h); return false; }
                (void)cudaMemset(reinterpret_cast<void*>(r.va + r.mapped), 0, add);
                (void)cudaStreamSynchronize(nullptr);
                r.chunks.push_back({h, r.mapped, add});
                r.mapped += add;
            }
        }
        return true;
    }

    bool ensure(size_t tokens) {
        return ensure_with(tokens, []() -> CUmemGenericAllocationHandle { return 0; });
    }

    // give back every chunk that lies wholly beyond the first `tokens` rows (optionally returning 1-granule handles to PoolArena)
    template <class GiveFn>
    void shrink_with(size_t tokens, GiveFn&& give_chunk) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                a.unmap(r.va + c.off, c.size);
                if (c.size == gran_ && give_chunk(c.h)) {
                    ++returned_chunks_;
                } else {
                    a.release(c.h);
                }
                r.mapped = c.off;
            }
        }
    }

    void shrink(size_t tokens) {
        shrink_with(tokens, [](CUmemGenericAllocationHandle) { return false; });
    }

    void release_all() {
        shrink(0);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            if (r.va) a.free_va(r.va, r.reserved);
        }
        regions_.clear();
        gran_ = 0;
        borrowed_chunks_ = returned_chunks_ = 0;
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    // bytes the arena needs for `tokens` tokens (what ensure(tokens) would have mapped)
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    // additional bytes ensure(tokens) must map across regions (0 when every region already covers `tokens` rows).
    // Checking per region prevents skipping ensure() when one region overshot due to the 4 MiB growth step while another needs growth.
    size_t bytes_needed(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            const size_t target = round_up(std::min(r.reserved, std::max<size_t>(need, r.mapped + step)));
            total += target - r.mapped;
        }
        return total;
    }
    size_t bytes_reclaimable(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            for (size_t i = r.chunks.size(); i > 0 && r.chunks[i - 1].off >= keep; --i) {
                total += r.chunks[i - 1].size;
            }
        }
        return total;
    }
    size_t tokens_max() const { return max_tokens_; }
    size_t borrowed_chunks() const { return borrowed_chunks_; }
    size_t returned_chunks() const { return returned_chunks_; }

private:
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    size_t borrowed_chunks_ = 0, returned_chunks_ = 0;
    std::vector<Region> regions_;
};

// Elastic VMM backing for the expert pool: reserves one contiguous VA range and maps physical
// VRAM in chunk_gran (default 16 MiB) steps for the lower hot region and 1-granule (2 MiB) steps
// for the upper `fine_tail_bytes` region so tail hot slots can transfer physical handles directly
// to KvArena via take_chunk() / give_chunk() for --kv-grow without driver churn.
class PoolArena {
public:
    using Handle = CUmemGenericAllocationHandle;
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20, size_t fine_tail_bytes = 0) {
        release_all();
        dev_ = dev;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = (bytes / gran_) * gran_;
        if (reserved_ == 0) return false;
        const size_t fine_r = std::min(reserved_, round_up(fine_tail_bytes));
        coarse_limit_ = reserved_ > fine_r ? ((reserved_ - fine_r) / chunk_ * chunk_) : 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.reserve(&va_, reserved_, gran_, 0, 0) != CUDA_SUCCESS) { va_ = 0; reserved_ = 0; return false; }
        if (grow_to(reserved_) < reserved_) { release_all(); return false; }
        return true;
    }
    uint8_t* base() const { return reinterpret_cast<uint8_t*>(va_); }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }
    size_t chunk_size() const { return chunk_; }
    // Largest keep_bytes boundary such that trim_to(keep) frees >= want_free bytes (0 if entire pool must be trimmed).
    size_t keep_limit_for_free(size_t want_free) const {
        if (want_free == 0) return mapped_;
        size_t freed = 0;
        for (size_t i = chunks_.size(); i > 0; --i) {
            freed += chunks_[i - 1].size;
            if (freed >= want_free) return chunks_[i - 1].off;
        }
        return 0;
    }
    bool can_take_chunk(size_t floor_bytes) const {
        return va_ != 0 && !chunks_.empty() && chunks_.back().size == gran_ && chunks_.back().off >= round_up(floor_bytes);
    }

    // what trim_to(keep_bytes) would free: only whole chunks past keep_bytes
    size_t trimmable(size_t keep_bytes) const {
        const size_t keep = round_up(keep_bytes);
        size_t n = 0;
        for (const Chunk& c : chunks_) if (c.off >= keep) n += c.size;
        return n;
    }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t keep = round_up(keep_bytes);
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            a.unmap(va_ + c.off, c.size);
            a.release(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    // Unmap whole tail chunks until at least `want` bytes are freed, never unmapping a chunk below `floor_bytes`.
    size_t trim_bytes(size_t want, size_t floor_bytes) {
        if (!va_ || want == 0) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t floor = round_up(floor_bytes);
        size_t freed = 0;
        while (freed < want && !chunks_.empty() && chunks_.back().off >= floor) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            a.unmap(va_ + c.off, c.size);
            a.release(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const bool in_fine = (mapped_ >= coarse_limit_);
            size_t add = in_fine ? gran_ : std::min(chunk_, coarse_limit_ - mapped_);
            add = std::min(add, target - mapped_);
            if (add == 0) add = std::min(gran_, target - mapped_);
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) break;
            if (a.map(va_ + mapped_, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); break; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(va_ + mapped_, add, &d, 1) != CUDA_SUCCESS) {
                a.unmap(va_ + mapped_, add);
                a.release(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        return mapped_;
    }

    // Return a previously borrowed 1-granule handle directly to the top of PoolArena (for --kv-grow reset)
    bool give_chunk(CUmemGenericAllocationHandle h) {
        if (!va_ || h == 0 || mapped_ + gran_ > reserved_) return false;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.map(va_ + mapped_, gran_, 0, h, 0) != CUDA_SUCCESS) return false;
        CUmemAccessDesc d{};
        d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        d.location.id = dev_;
        d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (a.access(va_ + mapped_, gran_, &d, 1) != CUDA_SUCCESS) {
            a.unmap(va_ + mapped_, gran_);
            return false;
        }
        chunks_.push_back({h, mapped_, gran_});
        mapped_ += gran_;
        return true;
    }

    // Unmap and transfer ownership of the topmost 1-granule handle (if chunk size == gran_) for --kv-grow
    CUmemGenericAllocationHandle take_chunk(size_t floor_bytes) {
        if (!va_ || chunks_.empty()) return 0;
        const Chunk c = chunks_.back();
        if (c.size != gran_ || c.off < round_up(floor_bytes)) return 0;
        chunks_.pop_back();
        const auto& a = strata::nemochonk::NcVmmApi::get();
        a.unmap(va_ + c.off, c.size);
        mapped_ = c.off;
        return c.h;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        a.free_va(va_, reserved_);
        va_ = 0;
        reserved_ = 0;
        mapped_ = 0;
        coarse_limit_ = 0;
    }

private:
    struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    CUdeviceptr va_ = 0;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0, coarse_limit_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace ncx
#endif  // STRATA_USE_HIP

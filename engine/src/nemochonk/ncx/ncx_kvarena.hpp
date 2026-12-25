// ncx_kvarena.hpp - elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the
// context grows (2 MiB granules, CUDA VMM) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1).
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
#pragma once
#if defined(STRATA_USE_HIP)
// AMD: the CUDA driver VMM API is not available. HIP builds use ncx_elastic_hip.hpp (ElasticBuf, NCX_ELASTIC_KV=1, self-tested: off where the chunks alias,
// i.e. TheRock 10.2 on Windows); this stub keeps the engine code that talks to a KvArena compiling and always reports "unavailable".
#include <cstddef>
#include <cstdint>
namespace ncx {
class KvArena {
public:
    bool init(int, size_t) { return false; }
    size_t granule() const { return 0; }
    void* add(size_t) { return nullptr; }
    bool ensure(size_t) { return true; }
    template <class TakeFn> bool ensure_with(size_t, TakeFn&&) { return true; }
    void shrink(size_t) {}
    template <class GiveFn> void shrink_with(size_t, GiveFn&&) {}
    size_t mapped_bytes() const { return 0; }
    size_t reserved_bytes() const { return 0; }
    size_t bytes_for(size_t) const { return 0; }
    size_t bytes_needed(size_t) const { return 0; }
};

class PoolArena {
public:
    bool init(int, size_t, size_t = 0) { return false; }
    uint8_t* base() const { return nullptr; }
    size_t mapped_bytes() const { return 0; }
    size_t reserved_bytes() const { return 0; }
    size_t granule() const { return 0; }
    size_t trim_to(size_t) { return 0; }
    size_t grow_to(size_t) { return 0; }
    bool give_chunk(uint64_t) { return false; }
    uint64_t take_chunk(size_t) { return 0; }
    void release_all() {}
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
                    }
                }
                CUmemAllocationProp prop{};
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                prop.location.id = dev_;
                if (h == 0) {
                    if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
                }
                if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); return false; }
                CUmemAccessDesc d{};
                d.location = prop.location;
                d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) { a.unmap(r.va + r.mapped, add); a.release(h); return false; }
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
                    // ownership transferred back to PoolArena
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
    size_t tokens_max() const { return max_tokens_; }

private:
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
};

// Elastic VMM backing for the expert pool: reserves one contiguous VA range and maps physical
// VRAM in chunk_gran (default 16 MiB) steps so tail hot slots can be unmapped to feed elastic KV
// growth at 128K-512K-1M context without OOM, then re-mapped on reset().
class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.reserve(&va_, reserved_, gran_, 0, 0) != CUDA_SUCCESS) { va_ = 0; reserved_ = 0; return false; }
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    uint8_t* base() const { return reinterpret_cast<uint8_t*>(va_); }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }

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

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const size_t add = std::min(chunk_, target - mapped_);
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
    }

private:
    struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    CUdeviceptr va_ = 0;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace ncx
#endif  // STRATA_USE_HIP

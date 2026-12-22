#pragma once
// CUDA & ROCm 6+ HIP virtual memory (the elastic K/V & expert pool): an address range reserved once, whose physical memory
// is mapped and unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks
// the expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls are
// reached through the runtime's entry-point query on CUDA (and hipMemMap on ROCm 6+ HIP), so nothing links libcuda directly.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::core {

/// Whether HIP virtual memory (hipMemMap / hipMemUnmap) is enabled for a device and host OS.
/// Explicit STRATA_HIP_VMM=0 disables it everywhere; STRATA_HIP_VMM=1 opts in everywhere.
/// When unset/empty: disabled by default on Windows HIP (WDDM silent corruption on gfx1201) and
/// on Linux gfx103x (RX 6000 / RDNA2, ROCm hipMemUnmap->hipMemMap UTCL2 fault, #7884).
inline bool hip_vmm_enabled(const char* gcn_arch, bool linux_host, bool win_host, const char* env) noexcept {
    if (env != nullptr && env[0] != '\0') {
        if (env[0] == '0') return false;
        if (env[0] == '1') return true;
    }
    if (win_host) return false;
    if (linux_host && gcn_arch != nullptr && std::strncmp(gcn_arch, "gfx103", 6) == 0) return false;
    return true;
}

inline bool hip_vmm_enabled_for_arch(const char* gcn_arch, bool linux_host, const char* env) noexcept {
    return hip_vmm_enabled(gcn_arch, linux_host, false, env);
}

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
/// A single physical allocation of `bytes` rounded up to vmm_granularity() (0: out of memory).
VmmChunk vmm_chunk_new_bytes(uint64_t bytes);
void vmm_chunk_free(VmmChunk h);

/// A single-handle VMM address range (e.g. a batch slot's whole GDN state): reserved once at a fixed
/// virtual address so captured graphs never invalidate, and mapped/unmapped in one driver call.
class VmmBlock {
public:
    VmmBlock() = default;
    ~VmmBlock() { release(); }
    VmmBlock(const VmmBlock&) = delete;
    VmmBlock& operator=(const VmmBlock&) = delete;

    bool reserve(uint64_t bytes);
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    uint64_t reserved_bytes() const { return bytes_; }
    bool mapped() const { return handle_ != 0; }
    uint64_t mapped_bytes() const { return handle_ != 0 ? bytes_ : 0; }
    /// Map `h` (or allocate a fresh block if `h == 0`) over the entire reserved range.
    bool map(VmmChunk h = 0);
    /// Unmap and return the physical handle (0 if not mapped). Caller owns the returned handle.
    VmmChunk unmap();

private:
    unsigned long long base_ = 0;
    uint64_t bytes_ = 0;
    VmmChunk handle_ = 0;
};

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    uint64_t mapped_bytes() const { return (uint64_t) mapped_count() * vmm_granularity(); }
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);
    /// Maps a contiguous run [lo, hi) from existing handles[0..hi-lo-1] and sets read/write access once.
    /// Chunks in [lo, hi) must currently be unmapped. On failure, unmaps any newly mapped chunks (does NOT free handles).
    bool map_existing_run(int64_t lo, int64_t hi, const VmmChunk* handles);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace strata::core

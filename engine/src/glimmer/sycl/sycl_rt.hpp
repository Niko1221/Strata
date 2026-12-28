#pragma once
// engine/src/glimmer/sycl/sycl_rt.hpp
// Cleanroom Intel Arc SYCL runtime (Windows & Linux portable, zero unguarded Win32 calls).
// Supports Xe2 Battlemage (Arc Pro B70 bmg-g31 32GB, Arc B580 bmg-g21 12GB), Alchemist, and SPIR-V.

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::glimmer::sycl_rt {

enum class IntelArch : int {
    Unknown = 0,
    Alchemist = 1,
    BmgG21 = 2,   // Arc B580 / B570 (12 GB / 10 GB Xe2)
    BmgG31 = 3,   // Arc Pro B70 / B60 / B65 (32 GB / 24 GB Xe2)
    LunarLake = 4,
    Xe3 = 5,
};

struct DeviceInfo {
    int index = 0;
    std::string name;
    IntelArch arch = IntelArch::Unknown;
    bool is_bmg = false;
    bool is_xe2_plus = false;
    bool is_uma = false;
    uint32_t max_compute_units = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t free_vram_bytes = 0;
    size_t max_work_group_size = 256;
    bool has_sg16 = false;
    bool has_sg32 = false;
};

struct SyclIqTables {
    const uint64_t* iq1s_grid = nullptr;     // [2048]
    const uint64_t* iq2xxs_grid = nullptr;   // [256]
    const uint64_t* iq2xs_grid = nullptr;    // [512]
    const uint64_t* iq2s_grid = nullptr;     // [1024]
    const uint32_t* iq3xxs_grid = nullptr;   // [256]
    const uint32_t* iq3s_grid = nullptr;     // [512]
    const int8_t*   kvalues_iq4nl = nullptr; // [16]
    const int8_t*   kvalues_fp4 = nullptr;   // [16]
    const uint8_t*  ksigns_iq2xs = nullptr;  // [128]
    const uint8_t*  kmask_iq2xs = nullptr;   // [8]
};

// Early Level Zero v2 / relaxed-alloc / flat-hierarchy initialization (zero user env vars required).
void ensure_sycl_env_init();

// Device discovery & queue access (in-order, NO enable_profiling()).
int device_count();
int current_device();
void set_current_device(int dev);
sycl::queue& queue_of(int dev = -1);
sycl::queue& copy_queue_of(int dev = -1);
const DeviceInfo& device_info(int dev = -1);
const char* arch_class_name(int dev = -1);
bool query_vram(int dev, size_t& free_bytes, size_t& total_bytes);

// Device-resident 24 KiB IQ lookup tables (allocated once per device, L1/L2 resident).
const SyclIqTables& iq_tables_of(int dev = -1);

// Chunked zero-fill (avoids blitter CAT timeout on huge >256 MiB memsets on Arc B70 xe driver).
void big_fill_zero(sycl::queue& q, void* ptr, size_t bytes);

// Dynamic Level Zero VMM elastic buffer (gracefully returns false if VMM is unavailable).
struct SyclVmmBuffer {
    int dev = 0;
    void* base = nullptr;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    std::vector<void*> phys_handles;

    bool init(int device, size_t max_bytes, size_t initial_bytes);
    bool ensure_mapped(size_t needed_bytes);
    void release();
    ~SyclVmmBuffer() { release(); }
};

// Audit AOT / JIT kernel register spills via Level Zero zeKernelGetProperties().spillMemSize.
// Returns total spilled bytes across all inspected kernels (0 == clean zero-spill).
struct SpillEntry {
    std::string name;
    uint32_t spill_bytes = 0;
    uint32_t private_bytes = 0;
};
size_t audit_kernel_spills(int dev, const std::vector<sycl::kernel_id>& ids,
                           std::vector<SpillEntry>& out_entries, bool print_report = true);
size_t audit_all_bundle_spills(int dev, bool print_report = true);

} // namespace strata::glimmer::sycl_rt

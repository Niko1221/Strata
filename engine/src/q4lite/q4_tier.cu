// src/q4lite/q4_tier.cu - GpuModel::load_experts: the routed experts split between a VRAM pool and pinned host memory (see q4_tier.hpp)
#include "q4_model.hpp"
#include "q4_tier.hpp"
#include "q4_halo.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace strata::q4lite {

namespace {
constexpr size_t kStage = 64ull << 20;
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }
}  // namespace

#ifdef __linux__
// MemAvailable of /proc/meminfo in bytes (0 when it cannot be read)
static uint64_t q4_linux_mem_available_bytes() {
    uint64_t r = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
        std::fclose(f);
        r = kb * 1024ull;
    }
    return r;
}
#endif

uint64_t q4_free_device_bytes(int device, uint64_t* total_bytes, bool* integrated) {
    cudaSetDevice(device);
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    int integ = 0;
    cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, device);
    if (total_bytes) *total_bytes = tot;
    if (integrated) *integrated = integ != 0;
#ifdef __linux__
    // unified memory: the page cache of the model file is reclaimable but cudaMemGetInfo counts it as used
    // STRATA_HALO_Q4 on a Strix Halo with a small BIOS carve-out: hipMemGetInfo is the carve-out only, so the expert pool is sized from it and the rest goes to zero-copy GTT
    // (load_experts, which checks that rest against MemAvailable and falls back to the stock pinned allocation); every other integrated card keeps the MemAvailable rule below.
    if (integ && !halo_q4_on(device)) {
        const uint64_t avail = q4_linux_mem_available_bytes();
        if (avail) {
            const uint64_t os = 6ull << 30;
            if (total_bytes) *total_bytes = std::max<uint64_t>(*total_bytes, avail);
            return avail > os ? avail - os : 0;
        }
    }
#endif
    return fr;
}

bool GpuModel::load_experts(const Q4File& f, const ExpertPlan& plan, std::string& err) {
    if (cudaSetDevice(device_) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::string d_err;
    if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return false; }
    const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
    experts.assign(n, ExpertDesc{});
    std::vector<uint64_t> file_off(n);   // offset inside Section 4
    uint64_t total = 0;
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
            experts[k] = d;
            file_off[k] = en.body_offset;
            total += en.body_bytes;
            min_code = std::min({min_code, d.gu_code, d.dn_code});
            has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
        }
    if (total != f.section_bytes(4)) { err = "expert bytes do not add up to Section 4"; return false; }

    // ---- which experts go to the card: the hottest ones that fit the budget
    uint64_t budget = plan.vram_frac >= 0.0 ? static_cast<uint64_t>(plan.vram_frac * static_cast<double>(total)) : plan.vram_budget;
    if (budget > total) budget = total;
    std::vector<uint32_t> order = plan.order;
    if (order.size() != n) { order.resize(n); std::iota(order.begin(), order.end(), 0u); }
    expert_in_vram.assign(n, 0);
    uint64_t vram_bytes = 0;
    if (budget >= total) {
        std::fill(expert_in_vram.begin(), expert_in_vram.end(), 1);
        vram_bytes = total;
    } else {
        for (uint32_t k : order) {
            const uint64_t b = experts[k].body_bytes;
            if (vram_bytes + b > budget) break;
            expert_in_vram[k] = 1;
            vram_bytes += b;
        }
    }
    const uint64_t host_bytes = total - vram_bytes;

    // ---- pool and pinned block; placement in file order so that neighbouring slabs of one kind are contiguous in the pool
    std::vector<uint32_t> by_file(n);
    std::iota(by_file.begin(), by_file.end(), 0u);
    std::sort(by_file.begin(), by_file.end(), [&](uint32_t a, uint32_t b) { return file_off[a] < file_off[b]; });
    std::vector<uint64_t> pos(n);   // offset inside the pool (VRAM or host) the slab goes to
    {
        uint64_t pv = 0, ph = 0;
        for (uint32_t k : by_file) {
            if (expert_in_vram[k]) { pos[k] = pv; pv += experts[k].body_bytes; }
            else { pos[k] = ph; ph += experts[k].body_bytes; }
        }
    }
    cudaError_t e = cudaSuccess;
    uint8_t* h_dev = nullptr;   // the device-side address of the pinned block
    if (vram_bytes) {
        e = cudaMalloc(reinterpret_cast<void**>(&sec4_), static_cast<size_t>(vram_bytes));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (expert pool, " + std::to_string(vram_bytes >> 20) + " MiB)"); return false; }
    }
    if (host_bytes) {
        void* hp = nullptr;
#if defined(STRATA_USE_HIP)
        // STRATA_HALO_Q4 (Strix Halo): the experts that do not fit the carve-out go to zero-copy coherent host memory (GTT).  That memory is the machine's RAM: on Linux the request is
        // checked against MemAvailable first (6 GiB stay free for the system; hipMemGetInfo said nothing about it), and a start never ends here: when the zero-copy allocation is
        // refused by the check or by the driver, the stock pinned allocation (cudaHostAlloc) is tried, which is what the switch off does.
        bool zc = halo_q4_on(device_);
#ifdef __linux__
        if (zc) {
            const uint64_t avail = q4_linux_mem_available_bytes();
            if (avail != 0 && host_bytes + (6ull << 30) > avail) {
                std::fprintf(stderr, "strata-q4-lite: STRATA_HALO_Q4: %llu MiB of experts for host memory but MemAvailable is %llu MiB (6 GiB stay free): no zero-copy GTT allocation, the stock pinned allocation is used\n",
                             static_cast<unsigned long long>(host_bytes >> 20), static_cast<unsigned long long>(avail >> 20));
                zc = false;
            }
        }
#endif
        e = cudaErrorMemoryAllocation;   // "not allocated yet" for the fallback below
        if (zc) {
            unsigned int flags = hipHostMallocPortable | hipHostMallocMapped;
#ifdef hipHostMallocCoherent
            flags |= hipHostMallocCoherent;
#endif
            e = hipHostMalloc(&hp, static_cast<size_t>(host_bytes), flags);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "strata-q4-lite: STRATA_HALO_Q4: zero-copy host allocation of %llu MiB failed (%s): the stock pinned allocation is used\n",
                             static_cast<unsigned long long>(host_bytes >> 20), cudaGetErrorString(e));
                (void) cudaGetLastError();
                hp = nullptr;
            }
        }
        if (e != cudaSuccess) e = cudaHostAlloc(&hp, static_cast<size_t>(host_bytes), cudaHostAllocPortable | cudaHostAllocMapped);
#else
        e = cudaHostAlloc(&hp, static_cast<size_t>(host_bytes), cudaHostAllocPortable | cudaHostAllocMapped);
#endif
        if (e != cudaSuccess) { err = cuda_err(e, "cudaHostAlloc (pinned experts, " + std::to_string(host_bytes >> 20) + " MiB)"); return false; }
        h_sec4_ = static_cast<uint8_t*>(hp);
        void* dp = nullptr;
        e = cudaHostGetDevicePointer(&dp, hp, 0);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaHostGetDevicePointer"); return false; }
        h_dev = static_cast<uint8_t*>(dp);
    }

    // ---- read Section 4 in file order through a staging buffer (windows of up to 64 MiB), distribute the slabs
    void* st = nullptr;
    e = cudaMallocHost(&st, kStage);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); return false; }
    uint8_t* stage = static_cast<uint8_t*>(st);
    const uint64_t base = f.section_offset(4);
    size_t i = 0;
    bool ok = true;
    while (i < n && ok) {
        const uint64_t w0 = file_off[by_file[i]];
        size_t j = i;
        uint64_t w1 = w0;
        while (j < n && file_off[by_file[j]] == w1 && w1 + experts[by_file[j]].body_bytes - w0 <= kStage) { w1 += experts[by_file[j]].body_bytes; ++j; }
        if (j == i) { err = "slab larger than the staging window"; ok = false; break; }
        if (!f.reader().read_at(base + w0, stage, static_cast<size_t>(w1 - w0), err)) { ok = false; break; }
        // consecutive VRAM slabs of the window are one contiguous copy
        size_t a = i;
        while (a < j) {
            const uint32_t k = by_file[a];
            if (expert_in_vram[k]) {
                size_t b = a + 1;
                uint64_t len = experts[k].body_bytes;
                while (b < j && expert_in_vram[by_file[b]]) { len += experts[by_file[b]].body_bytes; ++b; }
                e = cudaMemcpy(sec4_ + pos[k], stage + (file_off[k] - w0), static_cast<size_t>(len), cudaMemcpyHostToDevice);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); ok = false; break; }
                a = b;
            } else {
                std::memcpy(h_sec4_ + pos[k], stage + (file_off[k] - w0), experts[k].body_bytes);
                ++a;
            }
        }
        i = j;
    }
    cudaFreeHost(st);
    if (!ok) return false;

    // ---- tables
    std::vector<const uint8_t*> slabs(n);
    rdna23_host_slabs.resize(n);
    rdna23_vram_slabs.resize(n);
    for (size_t k = 0; k < n; ++k) {
        slabs[k] = expert_in_vram[k] ? sec4_ + pos[k] : h_dev + pos[k];
        rdna23_host_slabs[k] = expert_in_vram[k] ? nullptr : (h_sec4_ + pos[k]);
        rdna23_vram_slabs[k] = expert_in_vram[k] ? (sec4_ + pos[k]) : nullptr;
    }
    e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
    if (e == cudaSuccess) e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
    if (e == cudaSuccess) e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return false; }
    d_slab_ptrs = slab_tab_;
    d_sec4 = sec4_ ? sec4_ : h_dev;   // kernels address slabs through slab_ptrs; this only has to be non-null
    expert_bytes = total;
    expert_vram_bytes = vram_bytes;
    expert_host_bytes = host_bytes;
    experts_vram = static_cast<int>(std::count(expert_in_vram.begin(), expert_in_vram.end(), 1));
    experts_host = static_cast<int>(n) - experts_vram;

    // ---- E4a expert helper card (the tier's fourth home; off by default).  The overflow experts (the ones the pinned host block holds) get an
    // ADDITIONAL staged copy in the helper card's VRAM: hottest first (the hot order), whole slabs, capped by the budget.  Nothing else moves:
    // expert_in_vram, the pinned block, the pool and the slab_ptrs table keep today's values, and the staged addresses go ONLY into a table
    // allocated on the helper card (d_helper_slab_ptrs) that no primary-card kernel ever reads — there is no cross-device peer access in this
    // engine, ever.  Staging is fail-soft: any failure on the helper card leaves the run exactly at today's homes.
    if (plan.helper_device >= 0 && plan.helper_budget_bytes > 0 && host_bytes) {
        const int hd = plan.helper_device;
        size_t hfr0 = 0, htot = 0;
        if (cudaSetDevice(hd) == cudaSuccess && cudaMemGetInfo(&hfr0, &htot) == cudaSuccess) {
            std::vector<uint8_t> staged(n, 0);
            std::vector<uint64_t> hpos(n, 0);
            uint64_t hb = 0;
            int nh = 0;
            for (uint32_t k : order) {
                if (expert_in_vram[k]) continue;   // the overflow experts only, hottest first
                const uint64_t b = static_cast<uint64_t>(experts[k].body_bytes);
                if (hb + b > plan.helper_budget_bytes) break;
                staged[k] = 1;
                hpos[k] = hb;
                hb += b;
                ++nh;
            }
            if (nh == 0) {
                std::fprintf(stderr, "strata-q4-lite: expert helper card %d: nothing to stage (overflow %llu MiB, budget %llu MiB)\n",
                             hd, static_cast<unsigned long long>(host_bytes >> 20), static_cast<unsigned long long>(plan.helper_budget_bytes >> 20));
            } else {
                e = cudaMalloc(reinterpret_cast<void**>(&helper_sec4_), static_cast<size_t>(hb));
                for (size_t k = 0; e == cudaSuccess && k < n; ++k)
                    if (staged[k])
                        e = cudaMemcpy(helper_sec4_ + hpos[k], h_sec4_ + pos[k], static_cast<size_t>(experts[k].body_bytes), cudaMemcpyHostToDevice);
                if (e == cudaSuccess) {
                    std::vector<const uint8_t*> htab(n, nullptr);
                    for (size_t k = 0; k < n; ++k) if (staged[k]) htab[k] = helper_sec4_ + hpos[k];
                    e = cudaMalloc(reinterpret_cast<void**>(&helper_slab_tab_), n * sizeof(void*));
                    if (e == cudaSuccess) e = cudaMemcpy(helper_slab_tab_, htab.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
                }
                if (e != cudaSuccess) {   // fail-soft: the experts stay in pinned host memory exactly as without the flag
                    std::fprintf(stderr, "strata-q4-lite: expert helper card %d: staging %llu MiB failed (%s): the overflow experts stay in pinned host memory\n",
                                 hd, static_cast<unsigned long long>(hb >> 20), cudaGetErrorString(e));
                    (void) cudaGetLastError();
                    if (helper_sec4_) cudaFree(helper_sec4_);
                    if (helper_slab_tab_) cudaFree(const_cast<uint8_t**>(helper_slab_tab_));   // the mirror of elastic's :597 fail-soft free: an allocated table is never nulled without a free
                    helper_sec4_ = nullptr;
                    helper_slab_tab_ = nullptr;
                } else {
                    helper_device = hd;
                    d_helper_slab_ptrs = helper_slab_tab_;
                    expert_helper_bytes = hb;
                    experts_helper = nh;
                    expert_helper_home = std::move(staged);
                    size_t hfr1 = 0;
                    const bool r1 = cudaMemGetInfo(&hfr1, &htot) == cudaSuccess;   // the read is reported only when it worked
                    if (r1) std::printf("expert helper: %d overflow experts (%.2f GiB) staged on card %d (budget %.2f GiB); card %d free %.2f GiB -> %.2f GiB\n",
                                        nh, static_cast<double>(hb) / 1073741824.0, hd, static_cast<double>(plan.helper_budget_bytes) / 1073741824.0,
                                        hd, static_cast<double>(hfr0) / 1073741824.0, static_cast<double>(hfr1) / 1073741824.0);
                    else std::printf("expert helper: %d overflow experts (%.2f GiB) staged on card %d (budget %.2f GiB)\n",
                                     nh, static_cast<double>(hb) / 1073741824.0, hd, static_cast<double>(plan.helper_budget_bytes) / 1073741824.0);
                }
            }
            cudaSetDevice(device_);   // the primary card's context, as before this block, for everything below
        } else {
            std::fprintf(stderr, "strata-q4-lite: expert helper card %d: cudaSetDevice / cudaMemGetInfo failed: the overflow experts stay in pinned host memory\n", hd);
            (void) cudaGetLastError();
            cudaSetDevice(device_);
        }
    }
    if (!sync_rdna23_slab_split(err)) return false;
    cudaDeviceSynchronize();
    load_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::q4lite

#if defined(STRATA_USE_HIP) && defined(_WIN32)
// the HIP shim routes cudaMemGetInfo through the main engine's WDDM-budget helper (src/core/device.cu); this standalone engine uses the runtime's own numbers (as src/ling32 does)
namespace strata::hip_compat {
hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes) { return hipMemGetInfo(free_bytes, total_bytes); }
}  // namespace strata::hip_compat
#endif

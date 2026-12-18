// src/core/shared_kv_pool.cpp - S10 Shared Paged KV Pool & Cross-Slot Prefix CoW (#9057).
#include "strata/core/shared_kv_pool.hpp"

#include "strata/core/device.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_idx_pool_contract.hpp"
#include "strata/core/swarm_mtp.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

struct ScopedDevice {
    int prev = 0;
    bool switched = false;
    explicit ScopedDevice(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) switched = true;
        }
    }
    ~ScopedDevice() {
        if (switched) (void) cudaSetDevice(prev);
    }
};

bool env_flag_set(const char* name, bool& val) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return false;
    val = (e[0] != '0');
    return true;
}

}  // namespace

bool shared_kv_pool_enabled() {
#if defined(STRATA_GPU_METAL)
    // Metal's window and slot copies do not use the shared page table.
    return false;
#else
    static const bool on = [] {
        bool v = false;
        return env_flag_set("STRATA_SHARED_KV_POOL", v) && v;
    }();
    return on;
#endif
}

bool prefix_cow_enabled() {
    static const bool on = [] {
        bool v = false;
        if (env_flag_set("STRATA_PREFIX_COW", v)) return v;
        return shared_kv_pool_enabled() || mtp_prefix_cascade_env();
    }();
    return on;
}

int64_t shared_kv_pool_cells_env() {
    static const int64_t n = [] {
        const char* e = std::getenv("STRATA_SHARED_KV_CELLS");
        if (e == nullptr || e[0] == '\0') return (int64_t) 0;
        const long long v = std::atoll(e);
        return v > 0 ? (int64_t) v : (int64_t) 0;
    }();
    return n;
}

SharedKvArena::~SharedKvArena() {
    if (device_buf != nullptr) {
        const ScopedDevice on(device);
        (void) cudaFree(device_buf);
        device_buf = nullptr;
    }
}

SharedKvStats SharedKvArena::stats() {
    std::lock_guard<std::mutex> lk(mu);
    SharedKvStats s;
    s.total_pages = core.total_pages;
    s.used_pages = core.used_pages;
    s.peak_used_pages = core.peak_used_pages;
    s.page_size = core.page_size;
    s.pool_bytes = device_bytes;
    s.alloc_ops = core.alloc_ops;
    s.free_ops = core.free_ops;
    s.cow_page_copies = core.cow_page_copies;
    s.prefix_share_calls = core.prefix_share_calls;
    s.prefix_shared_pages = core.prefix_shared_pages;
    s.evict_ops = core.evict_ops;
    s.evicted_pages = core.evicted_pages;
    return s;
}

int64_t SharedKvArena::free_pages() {
    std::lock_guard<std::mutex> lk(mu);
    return core.free_pages();
}

void SharedKvArena::note_eviction(int64_t pages_freed) {
    std::lock_guard<std::mutex> lk(mu);
    ++core.evict_ops;
    if (pages_freed > 0) core.evicted_pages += (uint64_t) pages_freed;
}

void* SharedKvArena::layer_array_ptr(int64_t local_layer, int array_idx) const {
    if (local_layer < 0 || local_layer >= (int64_t) layers.size()) return nullptr;
    const SharedKvLayer& ly = layers[(size_t) local_layer];
    if (kv_format == strata::kernels::kKvHybrid) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q4;
        if (array_idx == 2) return ly.k_scale;
        return nullptr;
    }
    if (kv_format == strata::kernels::kKvQ4) {
        if (array_idx == 0) return ly.k_q4;
        if (array_idx == 1) return ly.v_q4;
        return nullptr;
    }
    if (kv_format == strata::kernels::kKvInt8) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q;
        if (array_idx == 2) return ly.k_scale;
        if (array_idx == 3) return ly.v_scale;
        return nullptr;
    }
    if (array_idx == 0) return ly.k_pool;
    if (array_idx == 1) return ly.v_pool;
    return nullptr;
}

float* SharedKvArena::layer_idx_pooled_ptr(int64_t local_layer) const {
    if (!idx_pooled_enabled || local_layer < 0 || local_layer >= (int64_t) idx_pooled.size()) return nullptr;
    return idx_pooled[(size_t) local_layer];
}

SharedKvBinding::~SharedKvBinding() {
    if (arena && host_page_table != nullptr) {
        shared_kv_release_from(*this, 0, nullptr);
    }
    if (host_page_table != nullptr) {
        if (host_pinned) {
            (void) cudaFreeHost(host_page_table);
        } else {
            delete[] host_page_table;
        }
        host_page_table = nullptr;
    }
}

std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot, int device,
                                                      std::string& err, bool enable_idx_pool) {
    if (n_qsa_layers <= 0 || total_cells <= 0) {
        err = "shared_kv_pool: invalid layer count or cell capacity";
        return nullptr;
    }
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const int64_t total_pages = (total_cells + s.page_size - 1) / s.page_size;
    auto arena = std::make_shared<SharedKvArena>();
    arena->device = device;
    arena->kv_format = kv_format;
    arena->kv_rot = kv_rot;
    arena->n_qsa_layers = n_qsa_layers;
    arena->qsa_ord0 = qsa_ord0;
    arena->total_pages = total_pages;
    arena->page_size = s.page_size;
    arena->n_head_kv = s.n_head_kv;
    arena->head_dim = s.head_dim;

    const size_t page_rows = (size_t) s.n_head_kv * (size_t) s.page_size;
    const size_t q8_codes = page_rows * (size_t) s.head_dim;
    const size_t q8_scales = page_rows * (size_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    const size_t q4_bytes = page_rows * (size_t) strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const size_t f16_bytes = page_rows * (size_t) s.head_dim * 2;

    if (kv_format == strata::kernels::kKvHybrid) {
        arena->n_arrays = 3;
        arena->array_page_bytes[0] = q8_codes;
        arena->array_page_bytes[1] = q4_bytes;
        arena->array_page_bytes[2] = q8_scales;
    } else if (kv_format == strata::kernels::kKvQ4) {
        arena->n_arrays = 2;
        arena->array_page_bytes[0] = q4_bytes;
        arena->array_page_bytes[1] = q4_bytes;
    } else if (kv_format == strata::kernels::kKvInt8) {
        arena->n_arrays = 4;
        arena->array_page_bytes[0] = q8_codes;
        arena->array_page_bytes[1] = q8_codes;
        arena->array_page_bytes[2] = q8_scales;
        arena->array_page_bytes[3] = q8_scales;
    } else {
        arena->n_arrays = 2;
        arena->array_page_bytes[0] = f16_bytes;
        arena->array_page_bytes[1] = f16_bytes;
    }

    uint64_t per_layer_bytes = 0;
    for (int a = 0; a < arena->n_arrays; ++a)
        per_layer_bytes += align256((uint64_t) total_pages * (uint64_t) arena->array_page_bytes[a]);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    const bool want_idx = enable_idx_pool &&
                          shared_idx_pool::shared_idx_pool_enabled() &&
                          strata::kernels::native_qsa_indexer_enabled() &&
                          shared_idx_pool::shared_idx_pool_eligible(s.idx_block, s.page_size, s.idx_dim, total_pages);
#else
    (void) enable_idx_pool;
    const bool want_idx = false;
#endif
    if (want_idx) {
        arena->idx_pooled_enabled = true;
        arena->idx_page_bytes = (size_t) s.idx_dim * sizeof(float);
        per_layer_bytes += align256((uint64_t) total_pages * (uint64_t) arena->idx_page_bytes);
    }
    const uint64_t total_bytes = per_layer_bytes * (uint64_t) n_qsa_layers;

    const ScopedDevice on(device);
    cudaError_t ce = cudaMalloc(&arena->device_buf, (size_t) total_bytes);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: cudaMalloc failed (") +
              std::to_string((double) total_bytes / (1024.0 * 1024.0)) + " MiB): " + cudaGetErrorString(ce);
        return nullptr;
    }
    ce = cudaMemset(arena->device_buf, 0, (size_t) total_bytes);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: cudaMemset failed: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    arena->device_bytes = total_bytes;
    arena->layers.resize((size_t) n_qsa_layers);
    if (arena->idx_pooled_enabled) arena->idx_pooled.resize((size_t) n_qsa_layers, nullptr);

    uint8_t* p = static_cast<uint8_t*>(arena->device_buf);
    auto take = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* r = p;
        p += align256(bytes);
        return r;
    };
    for (int64_t l = 0; l < n_qsa_layers; ++l) {
        SharedKvLayer& ly = arena->layers[(size_t) l];
        if (kv_format == strata::kernels::kKvHybrid) {
            ly.k_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.v_q4 = take((uint64_t) total_pages * q4_bytes);
            ly.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
        } else if (kv_format == strata::kernels::kKvQ4) {
            ly.k_q4 = take((uint64_t) total_pages * q4_bytes);
            ly.v_q4 = take((uint64_t) total_pages * q4_bytes);
        } else if (kv_format == strata::kernels::kKvInt8) {
            ly.k_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.v_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
            ly.v_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
        } else {
            ly.k_pool = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * f16_bytes));
            ly.v_pool = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * f16_bytes));
        }
        if (arena->idx_pooled_enabled) {
            arena->idx_pooled[(size_t) l] =
                reinterpret_cast<float*>(take((uint64_t) total_pages * (uint64_t) arena->idx_page_bytes));
        }
    }

    if (arena->idx_pooled_enabled) {
        const double idx_mib = (double) ((uint64_t) n_qsa_layers * (uint64_t) total_pages *
                                         (uint64_t) arena->idx_page_bytes) / 1048576.0;
        std::fprintf(stderr, "strata: STRATA_SHARED_IDX_POOL=1: pooled CoW idx_pooled active on CUDA%d "
                             "(%lld pages x %lld layers = %.1f MiB, 1:1 with KV pages)\n",
                     device, (long long) total_pages, (long long) n_qsa_layers, idx_mib);
    }

    arena->core.init(total_pages, s.page_size);
    return arena;
}

std::shared_ptr<SharedKvBinding> shared_kv_create_binding(const std::shared_ptr<SharedKvArena>& arena,
                                                          int32_t* dev_page_table, int64_t max_pages,
                                                          std::string& err) {
    if (!arena || dev_page_table == nullptr || max_pages <= 0) {
        err = "shared_kv_pool: invalid binding arguments";
        return nullptr;
    }
    auto b = std::make_shared<SharedKvBinding>();
    b->arena = arena;
    b->dev_page_table = dev_page_table;
    b->max_pages = max_pages;
    b->active_pages = 0;
    const size_t bytes = (size_t) max_pages * sizeof(int32_t);
    const ScopedDevice on(arena->device);
    if (cudaHostAlloc(reinterpret_cast<void**>(&b->host_page_table), bytes, cudaHostAllocPortable) == cudaSuccess) {
        b->host_pinned = true;
    } else {
        (void) cudaGetLastError();
        b->host_page_table = new int32_t[(size_t) max_pages];
        b->host_pinned = false;
    }
    for (int64_t i = 0; i < max_pages; ++i) b->host_page_table[i] = -1;
    const cudaError_t ce = cudaMemcpy(b->dev_page_table, b->host_page_table, bytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: init page_table upload failed: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    return b;
}

void shared_kv_release_from(SharedKvBinding& b, int64_t first_logical_page, void* /*stream*/) {
    if (!b.arena || b.host_page_table == nullptr) return;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    a.core.release_from(b.host_page_table, b.active_pages, first_logical_page);
}

void shared_kv_truncate(SharedKvBinding& b, int64_t upto_cells, void* stream) {
    if (!b.arena) return;
    const int64_t ps = b.arena->page_size;
    const int64_t keep_pages = upto_cells > 0 ? (upto_cells + ps - 1) / ps : 0;
    shared_kv_release_from(b, keep_pages, stream);
}

void shared_kv_truncate(SessionState& s, int64_t upto_cells, void* stream) {
    if (!s.shared_kv) return;
    shared_kv_truncate(*s.shared_kv, upto_cells, stream);
}

int64_t shared_kv_estimate_write_pages(const SharedKvBinding& b, int64_t pos0, int64_t n_tokens) {
    if (!b.arena || n_tokens <= 0) return 0;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    return a.core.estimate_write_pages(b.host_page_table, b.max_pages, pos0, n_tokens);
}

int64_t shared_kv_estimate_write_pages(const SessionState& s, int64_t pos0, int64_t n_tokens) {
    if (!s.shared_kv) return 0;
    return shared_kv_estimate_write_pages(*s.shared_kv, pos0, n_tokens);
}

int64_t shared_kv_exclusive_pages(const SharedKvBinding& b) {
    if (!b.arena) return 0;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    return a.core.exclusive_pages(b.host_page_table, b.active_pages);
}

int64_t shared_kv_exclusive_pages(const SessionState& s) {
    if (!s.shared_kv) return 0;
    return shared_kv_exclusive_pages(*s.shared_kv);
}

int64_t shared_kv_mapped_prefix_cells(const SharedKvBinding& b, int64_t upto_cells) {
    if (!b.arena || upto_cells <= 0) return 0;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    return mtp_shared_kv_mapped_prefix_cells(b.host_page_table, b.max_pages, a.page_size, upto_cells);
}

static bool copy_physical_page_d2d(SharedKvArena& a, int32_t src_phys, int32_t dst_phys, cudaStream_t cs,
                                   std::string& err) {
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            const cudaError_t ce = cudaMemcpyAsync(base + (size_t) dst_phys * pb, base + (size_t) src_phys * pb, pb,
                                                   cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: CoW page copy failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (a.idx_pooled_enabled) {
            uint8_t* idx_base = reinterpret_cast<uint8_t*>(a.layer_idx_pooled_ptr(l));
            const size_t ib = a.idx_page_bytes;
            const cudaError_t ce = cudaMemcpyAsync(idx_base + (size_t) dst_phys * ib,
                                                   idx_base + (size_t) src_phys * ib, ib,
                                                   cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: CoW idx_pooled page copy failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    return true;
}

bool shared_kv_prepare_write(SharedKvBinding& b, int64_t pos0, int64_t n_tokens, void* stream, std::string& err) {
    if (n_tokens <= 0 || !b.arena) return true;
    SharedKvArena& a = *b.arena;
    SharedKvPrepareResult res;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        res = a.core.prepare_write(b.host_page_table, b.max_pages, b.active_pages, pos0, n_tokens, err);
    }
    if (!res.ok) return false;
    if (res.dirty_hi < res.dirty_lo && res.cow_copies.empty()) return true;

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (const SharedKvCowCopy& cc : res.cow_copies) {
        if (!copy_physical_page_d2d(a, cc.src, cc.dst, cs, err)) return false;
    }
    if (res.dirty_hi >= res.dirty_lo) {
        const size_t n_upload = (size_t) (res.dirty_hi - res.dirty_lo + 1);
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table + res.dirty_lo, b.host_page_table + res.dirty_lo,
                                               n_upload * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_prepare_write(SessionState& s, int64_t pos0, int64_t n_tokens, void* stream, std::string& err) {
    if (!s.shared_kv) return true;
    return shared_kv_prepare_write(*s.shared_kv, pos0, n_tokens, stream, err);
}

bool shared_kv_share_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena) {
        err = "shared_kv_pool: share_prefix requires bindings on the same arena";
        return false;
    }
    if (&from == &to) return true;
    SharedKvArena& a = *from.arena;
    int64_t n_pages = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (!a.core.share_prefix(from.host_page_table, from.max_pages, to.host_page_table, to.max_pages,
                                 to.active_pages, upto_cells, n_pages, err))
            return false;
    }
    if (n_pages > 0) {
        const ScopedDevice on(a.device);
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               (size_t) n_pages * sizeof(int32_t), cudaMemcpyHostToDevice,
                                               static_cast<cudaStream_t>(stream));
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: share_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_clone_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena) {
        err = "shared_kv_pool: clone_prefix requires bindings on the same arena";
        return false;
    }
    if (&from == &to) return true;
    SharedKvArena& a = *from.arena;
    std::vector<int32_t> src_pages, dst_pages;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (!a.core.clone_prefix(from.host_page_table, from.max_pages, to.host_page_table, to.max_pages,
                                 to.active_pages, upto_cells, src_pages, dst_pages, err))
            return false;
    }
    const int64_t n_pages = (int64_t) src_pages.size();
    std::vector<SharedKvCopyRun> runs;
    shared_kv_coalesce_copy_runs(src_pages, dst_pages, runs);

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            for (const SharedKvCopyRun& r : runs) {
                const cudaError_t ce = cudaMemcpyAsync(base + (size_t) r.dst_start * pb,
                                                       base + (size_t) r.src_start * pb,
                                                       (size_t) r.count * pb, cudaMemcpyDeviceToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: clone_prefix D2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        if (a.idx_pooled_enabled) {
            uint8_t* idx_base = reinterpret_cast<uint8_t*>(a.layer_idx_pooled_ptr(l));
            const size_t ib = a.idx_page_bytes;
            for (const SharedKvCopyRun& r : runs) {
                const cudaError_t ce = cudaMemcpyAsync(idx_base + (size_t) r.dst_start * ib,
                                                       idx_base + (size_t) r.src_start * ib,
                                                       (size_t) r.count * ib, cudaMemcpyDeviceToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: clone_prefix idx_pooled D2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    if (n_pages > 0) {
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               (size_t) n_pages * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: clone_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_save_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                                std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= b.arena->n_arrays) return true;
    const SharedKvArena& a = *b.arena;
    const size_t pb = a.array_page_bytes[array_idx];
    const uint8_t* base = static_cast<const uint8_t*>(a.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!emit((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}

bool shared_kv_restore_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                   const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                   std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= b.arena->n_arrays) return true;
    const SharedKvArena& a = *b.arena;
    const size_t pb = a.array_page_bytes[array_idx];
    uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!fill((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}

bool shared_kv_save_idx_pooled(const SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
                               const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                               std::string& err) {
    if (!b.arena || !b.arena->idx_pooled_enabled || n_completed_blocks <= 0) return true;
    const SharedKvArena& a = *b.arena;
    const size_t ib = a.idx_page_bytes;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(a.layer_idx_pooled_ptr(local_layer));
    if (ib == 0 || base == nullptr) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_completed_blocks, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!emit((size_t) r.logical_start * ib, base + (size_t) r.phys_start * ib, (size_t) r.count * ib))
            return false;
    }
    return true;
}

bool shared_kv_restore_idx_pooled(const SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
                                  const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                  std::string& err) {
    if (!b.arena || !b.arena->idx_pooled_enabled || n_completed_blocks <= 0) return true;
    const SharedKvArena& a = *b.arena;
    const size_t ib = a.idx_page_bytes;
    uint8_t* base = reinterpret_cast<uint8_t*>(a.layer_idx_pooled_ptr(local_layer));
    if (ib == 0 || base == nullptr) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_completed_blocks, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!fill((size_t) r.logical_start * ib, base + (size_t) r.phys_start * ib, (size_t) r.count * ib))
            return false;
    }
    return true;
}

}  // namespace strata::core

// src/core/shared_kv_pool.cpp - S10 Shared Paged KV Pool & Cross-Slot Prefix CoW (#9057).
#include "strata/core/shared_kv_pool.hpp"

#include "strata/core/device.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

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
    static const bool on = [] {
        bool v = false;
        return env_flag_set("STRATA_SHARED_KV_POOL", v) && v;
    }();
    return on;
}

bool prefix_cow_enabled() {
    static const bool on = [] {
        bool v = false;
        if (env_flag_set("STRATA_PREFIX_COW", v)) return v;
        return shared_kv_pool_enabled();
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
    s.total_pages = total_pages;
    s.used_pages = used_pages;
    s.peak_used_pages = peak_used_pages;
    s.page_size = page_size;
    s.pool_bytes = device_bytes;
    s.alloc_ops = alloc_ops;
    s.free_ops = free_ops;
    s.cow_page_copies = cow_page_copies;
    s.prefix_share_calls = prefix_share_calls;
    s.prefix_shared_pages = prefix_shared_pages;
    return s;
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
                                                      std::string& err) {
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
    }

    arena->refcount.assign((size_t) total_pages, 0u);
    arena->free_list.resize((size_t) total_pages);
    // Stack pops from back: place 0 at back so first allocations hand out 0, 1, 2, ...
    for (int64_t i = 0; i < total_pages; ++i)
        arena->free_list[(size_t) i] = (int32_t) (total_pages - 1 - i);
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
    if (first_logical_page < 0) first_logical_page = 0;
    if (first_logical_page >= b.active_pages) return;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    for (int64_t p = first_logical_page; p < b.active_pages; ++p) {
        const int32_t phys = b.host_page_table[p];
        if (phys >= 0) {
            if (a.refcount[(size_t) phys] > 0) {
                --a.refcount[(size_t) phys];
                if (a.refcount[(size_t) phys] == 0) {
                    a.free_list.push_back(phys);
                    --a.used_pages;
                    ++a.free_ops;
                }
            }
            b.host_page_table[p] = -1;
        }
    }
    b.active_pages = first_logical_page;
}

void shared_kv_truncate(SessionState& s, int64_t upto_cells, void* stream) {
    if (!s.shared_kv || !s.shared_kv->arena) return;
    const int64_t ps = s.shared_kv->arena->page_size;
    const int64_t keep_pages = upto_cells > 0 ? (upto_cells + ps - 1) / ps : 0;
    shared_kv_release_from(*s.shared_kv, keep_pages, stream);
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
    }
    return true;
}

bool shared_kv_prepare_write(SharedKvBinding& b, int64_t pos0, int64_t n_tokens, void* stream, std::string& err) {
    if (n_tokens <= 0 || !b.arena) return true;
    SharedKvArena& a = *b.arena;
    const int64_t ps = a.page_size;
    if (pos0 < 0) {
        err = "shared_kv_pool: negative pos0";
        return false;
    }
    const int64_t p0 = pos0 / ps;
    const int64_t p1 = (pos0 + n_tokens - 1) / ps;
    if (p1 >= b.max_pages) {
        err = "shared_kv_pool: logical page out of range";
        return false;
    }

    int64_t dirty_lo = b.max_pages;
    int64_t dirty_hi = -1;
    struct CowCopy { int32_t src; int32_t dst; };
    std::vector<CowCopy> cow_copies;

    {
        std::lock_guard<std::mutex> lk(a.mu);
        // Fast path: check if all pages in [p0, p1] are already exclusively owned (refcount == 1)
        bool fast_ok = true;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = b.host_page_table[p];
            if (phys < 0 || a.refcount[(size_t) phys] != 1u) {
                fast_ok = false;
                break;
            }
        }
        if (fast_ok) return true;

        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t old_phys = b.host_page_table[p];
            if (old_phys >= 0 && a.refcount[(size_t) old_phys] == 1u) continue;
            if (a.free_list.empty()) {
                err = "shared_kv_pool: out of physical pages (" + std::to_string(a.used_pages) + "/" +
                      std::to_string(a.total_pages) + " used; increase STRATA_SHARED_KV_CELLS)";
                return false;
            }
            const int32_t new_phys = a.free_list.back();
            a.free_list.pop_back();
            a.refcount[(size_t) new_phys] = 1u;
            ++a.used_pages;
            if (a.used_pages > a.peak_used_pages) a.peak_used_pages = a.used_pages;
            ++a.alloc_ops;

            if (old_phys >= 0) {
                // Copy-on-Write: preserve existing cells on partial boundary pages
                const bool partial_head = (p == p0) && ((pos0 % ps) != 0);
                const bool partial_tail = (p == p1) && (((pos0 + n_tokens) % ps) != 0);
                if (partial_head || partial_tail) {
                    cow_copies.push_back({old_phys, new_phys});
                    ++a.cow_page_copies;
                }
                if (a.refcount[(size_t) old_phys] > 0) --a.refcount[(size_t) old_phys];
            }
            b.host_page_table[p] = new_phys;
            if (p < dirty_lo) dirty_lo = p;
            if (p > dirty_hi) dirty_hi = p;
        }
        if (p1 + 1 > b.active_pages) b.active_pages = p1 + 1;
    }

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (const CowCopy& cc : cow_copies) {
        if (!copy_physical_page_d2d(a, cc.src, cc.dst, cs, err)) return false;
    }
    if (dirty_hi >= dirty_lo) {
        const size_t n_upload = (size_t) (dirty_hi - dirty_lo + 1);
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table + dirty_lo, b.host_page_table + dirty_lo,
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
    const int64_t ps = a.page_size;
    const int64_t n_pages = upto_cells > 0 ? (upto_cells + ps - 1) / ps : 0;
    if (n_pages > from.max_pages || n_pages > to.max_pages) {
        err = "shared_kv_pool: share_prefix page count exceeds max_pages";
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(a.mu);
        for (int64_t p = 0; p < n_pages; ++p) {
            if (from.host_page_table[p] < 0) {
                err = "shared_kv_pool: share_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
        }
        // Increment source refcounts first so shared pages never drop to 0 during target release
        for (int64_t p = 0; p < n_pages; ++p) {
            ++a.refcount[(size_t) from.host_page_table[p]];
        }
        // Release target's previous pages
        for (int64_t p = 0; p < to.active_pages; ++p) {
            const int32_t old_phys = to.host_page_table[p];
            if (old_phys >= 0) {
                if (a.refcount[(size_t) old_phys] > 0) {
                    --a.refcount[(size_t) old_phys];
                    if (a.refcount[(size_t) old_phys] == 0) {
                        a.free_list.push_back(old_phys);
                        --a.used_pages;
                        ++a.free_ops;
                    }
                }
                to.host_page_table[p] = -1;
            }
        }
        for (int64_t p = 0; p < n_pages; ++p) {
            to.host_page_table[p] = from.host_page_table[p];
        }
        to.active_pages = n_pages;
        ++a.prefix_share_calls;
        a.prefix_shared_pages += (uint64_t) n_pages;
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
    const int64_t ps = a.page_size;
    const int64_t n_pages = upto_cells > 0 ? (upto_cells + ps - 1) / ps : 0;
    if (n_pages > from.max_pages || n_pages > to.max_pages) {
        err = "shared_kv_pool: clone_prefix page count exceeds max_pages";
        return false;
    }

    std::vector<int32_t> src_pages((size_t) n_pages);
    std::vector<int32_t> dst_pages((size_t) n_pages);

    {
        std::lock_guard<std::mutex> lk(a.mu);
        for (int64_t p = 0; p < n_pages; ++p) {
            if (from.host_page_table[p] < 0) {
                err = "shared_kv_pool: clone_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
            src_pages[(size_t) p] = from.host_page_table[p];
        }
        // Release target's previous pages first
        for (int64_t p = 0; p < to.active_pages; ++p) {
            const int32_t old_phys = to.host_page_table[p];
            if (old_phys >= 0) {
                if (a.refcount[(size_t) old_phys] > 0) {
                    --a.refcount[(size_t) old_phys];
                    if (a.refcount[(size_t) old_phys] == 0) {
                        a.free_list.push_back(old_phys);
                        --a.used_pages;
                        ++a.free_ops;
                    }
                }
                to.host_page_table[p] = -1;
            }
        }
        to.active_pages = 0;
        if ((int64_t) a.free_list.size() < n_pages) {
            err = "shared_kv_pool: clone_prefix out of physical pages (" + std::to_string(a.used_pages) + "/" +
                  std::to_string(a.total_pages) + ", need " + std::to_string(n_pages) + ")";
            return false;
        }
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t np = a.free_list.back();
            a.free_list.pop_back();
            a.refcount[(size_t) np] = 1u;
            ++a.used_pages;
            if (a.used_pages > a.peak_used_pages) a.peak_used_pages = a.used_pages;
            ++a.alloc_ops;
            to.host_page_table[p] = np;
            dst_pages[(size_t) p] = np;
        }
        to.active_pages = n_pages;
    }

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    // Coalesce contiguous runs where both src and dst increment by +1
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            for (int64_t p = 0; p < n_pages;) {
                int64_t run = 1;
                while (p + run < n_pages &&
                       src_pages[(size_t) (p + run)] == src_pages[(size_t) (p + run - 1)] + 1 &&
                       dst_pages[(size_t) (p + run)] == dst_pages[(size_t) (p + run - 1)] + 1) {
                    ++run;
                }
                const cudaError_t ce = cudaMemcpyAsync(base + (size_t) dst_pages[(size_t) p] * pb,
                                                       base + (size_t) src_pages[(size_t) p] * pb,
                                                       (size_t) run * pb, cudaMemcpyDeviceToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: clone_prefix D2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                p += run;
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
    for (int64_t p = 0; p < n_pages;) {
        const int32_t phys0 = b.host_page_table[p];
        if (phys0 < 0) {
            err = "shared_kv_pool: save encountered unmapped logical page " + std::to_string(p);
            return false;
        }
        int64_t run = 1;
        while (p + run < n_pages && b.host_page_table[p + run] == phys0 + (int32_t) run) ++run;
        if (!emit((size_t) p * pb, base + (size_t) phys0 * pb, (size_t) run * pb)) return false;
        p += run;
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
    for (int64_t p = 0; p < n_pages;) {
        const int32_t phys0 = b.host_page_table[p];
        if (phys0 < 0) {
            err = "shared_kv_pool: restore encountered unmapped logical page " + std::to_string(p);
            return false;
        }
        int64_t run = 1;
        while (p + run < n_pages && b.host_page_table[p + run] == phys0 + (int32_t) run) ++run;
        if (!fill((size_t) p * pb, base + (size_t) phys0 * pb, (size_t) run * pb)) return false;
        p += run;
    }
    return true;
}

}  // namespace strata::core

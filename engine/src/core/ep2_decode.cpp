#include "strata/core/ep2_decode.hpp"

#include "strata/core/device.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/pending_cuda_error.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#endif
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/ep2_kernels.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <thread>
#if defined(__GNUC__) && !defined(_WIN32)
#include <cxxabi.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::core {
namespace {

constexpr uint64_t kAlign = 256;
constexpr float kEpsDefault = 1e-6f;

struct Bump {
    uint8_t* p = nullptr;
    uint64_t off = 0;
    template <class T>
    T* take(uint64_t count) {
        off = (off + kAlign - 1) & ~(kAlign - 1);
        T* out = p ? reinterpret_cast<T*>(p + off) : nullptr;
        off += count * sizeof(T);
        return out;
    }
};

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

inline void store_fence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#endif
}

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("ep2: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

bool alloc_owned(int dev, std::vector<void*>& list, size_t bytes, void** out, const char* what, std::string& err) {
    OnDevice on(dev);
    void* p = nullptr;
    if (!ck(cudaMalloc(&p, bytes), what, err)) return false;
    list.push_back(p);
    *out = p;
    return true;
}

bool copy_dev0_to_host(int dev0, const void* dev_ptr, size_t bytes, std::vector<uint8_t>& host,
                       const char* what, std::string& err) {
    host.resize(bytes);
    OnDevice on(dev0);
    return ck(cudaMemcpy(host.data(), dev_ptr, bytes, cudaMemcpyDefault), what, err);
}

struct WeightArenaBuilder {
    std::vector<uint8_t> host;
    std::vector<std::pair<void**, size_t>> fixups;

    size_t append(const void* data, size_t bytes) {
        const size_t off = (host.size() + kAlign - 1) & ~(kAlign - 1);
        host.resize(off + bytes);
        if (bytes > 0 && data != nullptr) std::memcpy(host.data() + off, data, bytes);
        return off;
    }

    size_t append_zero(size_t bytes) {
        const size_t off = (host.size() + kAlign - 1) & ~(kAlign - 1);
        host.resize(off + bytes, 0);
        return off;
    }

    template <class T>
    void bind(T*& dst, size_t off) {
        fixups.emplace_back(reinterpret_cast<void**>(&dst), off);
    }

    template <class T>
    void bind(const T*& dst, size_t off) {
        fixups.emplace_back(reinterpret_cast<void**>(const_cast<T**>(&dst)), off);
    }

    void apply(void* base) const {
        uint8_t* b = static_cast<uint8_t*>(base);
        for (const auto& fx : fixups) *fx.first = b + fx.second;
    }
};

bool stage_dev0_copy(int dev0, const void* src0, size_t bytes, WeightArenaBuilder& dst, size_t& out_off,
                     const char* what, std::string& err) {
    const size_t off = (dst.host.size() + kAlign - 1) & ~(kAlign - 1);
    dst.host.resize(off + bytes);
    if (bytes > 0) {
        OnDevice on(dev0);
        if (!ck(cudaMemcpy(dst.host.data() + off, src0, bytes, cudaMemcpyDefault), what, err)) return false;
    }
    out_off = off;
    return true;
}

const WeightRef* need_w(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* w = v.get(suffix);
    if (w == nullptr) err = "ep2: missing weight " + v.name(suffix);
    return w;
}

bool stage_quant_rows(int dev0, const WeightRef* w, int n_in,
                      const std::vector<std::pair<int64_t, int64_t>>& row_ranges,
                      WeightArenaBuilder& dst, size_t& out_off, uint64_t& out_bytes,
                      const char* what, std::string& err) {
    if (!w || !w->native_data || w->native_type < 0) {
        err = std::string("ep2: missing native weight for ") + what;
        return false;
    }
    const size_t rb = strata::kernels::native_mmvq_weight_bytes(w->native_type, n_in, 1);
    int64_t total_rows = 0;
    for (const auto& rg : row_ranges) total_rows += rg.second;
    const size_t dst_bytes = (size_t) total_rows * rb;
    const size_t off = (dst.host.size() + kAlign - 1) & ~(kAlign - 1);
    dst.host.resize(off + dst_bytes);
    size_t pos = off;
    OnDevice on0(dev0);
    for (const auto& rg : row_ranges) {
        const size_t src_off = (size_t) rg.first * rb;
        const size_t len = (size_t) rg.second * rb;
        if (!ck(cudaMemcpy(dst.host.data() + pos,
                           static_cast<const uint8_t*>(w->native_data) + src_off,
                           len, cudaMemcpyDeviceToHost), what, err))
            return false;
        pos += len;
    }
    out_off = off;
    out_bytes = (uint64_t) dst_bytes;
    return true;
}

// Reads full row-parallel matrix once from dev0 and slices both ranks' column ranges into their respective builders.
bool stage_quant_cols_pair(int dev0, const WeightRef* w, int full_n_in, int n_out,
                           const std::vector<std::pair<int64_t, int64_t>>& r0_ranges,
                           const std::vector<std::pair<int64_t, int64_t>>& r1_ranges,
                           WeightArenaBuilder& dst0, size_t& out_off0, uint64_t& out_bytes0,
                           WeightArenaBuilder& dst1, size_t& out_off1, uint64_t& out_bytes1,
                           const char* what, std::string& err) {
    if (!w || !w->native_data || w->native_type < 0) {
        err = std::string("ep2: missing native weight for ") + what;
        return false;
    }
    const size_t full_rb = strata::kernels::native_mmvq_weight_bytes(w->native_type, full_n_in, 1);
    const size_t full_bytes = full_rb * (size_t) n_out;
    std::vector<uint8_t> h_src;
    if (!copy_dev0_to_host(dev0, w->native_data, full_bytes, h_src, what, err)) return false;

    auto pack_rank = [&](const std::vector<std::pair<int64_t, int64_t>>& col_ranges,
                         WeightArenaBuilder& dst, size_t& out_off, uint64_t& out_bytes) -> bool {
        std::vector<std::pair<size_t, size_t>> byte_ranges;
        size_t half_rb = 0;
        for (const auto& rg : col_ranges) {
            if ((rg.first % 256) != 0 || (rg.second % 256) != 0) {
                err = std::string("ep2: column slice not aligned to 256 for ") + what;
                return false;
            }
            const size_t off_b = rg.first == 0 ? 0 : strata::kernels::native_mmvq_weight_bytes(w->native_type, (int) rg.first, 1);
            const size_t len_b = strata::kernels::native_mmvq_weight_bytes(w->native_type, (int) rg.second, 1);
            byte_ranges.emplace_back(off_b, len_b);
            half_rb += len_b;
        }
        const size_t dst_bytes = half_rb * (size_t) n_out;
        const size_t off = (dst.host.size() + kAlign - 1) & ~(kAlign - 1);
        dst.host.resize(off + dst_bytes);
        uint8_t* out_base = dst.host.data() + off;
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* src_row = h_src.data() + (size_t) r * full_rb;
            uint8_t* dst_row = out_base + (size_t) r * half_rb;
            size_t pos = 0;
            for (const auto& br : byte_ranges) {
                std::memcpy(dst_row + pos, src_row + br.first, br.second);
                pos += br.second;
            }
        }
        out_off = off;
        out_bytes = (uint64_t) dst_bytes;
        return true;
    };
    return pack_rank(r0_ranges, dst0, out_off0, out_bytes0) &&
           pack_rank(r1_ranges, dst1, out_off1, out_bytes1);
}

bool stage_dense_rows(int dev0, const void* src0, size_t row_bytes,
                      const std::vector<std::pair<int64_t, int64_t>>& row_ranges,
                      WeightArenaBuilder& dst, size_t& out_off, const char* what, std::string& err) {
    int64_t total_rows = 0;
    for (const auto& rg : row_ranges) total_rows += rg.second;
    const size_t dst_bytes = (size_t) total_rows * row_bytes;
    const size_t off = (dst.host.size() + kAlign - 1) & ~(kAlign - 1);
    dst.host.resize(off + dst_bytes);
    size_t pos = off;
    OnDevice on0(dev0);
    for (const auto& rg : row_ranges) {
        const size_t src_off = (size_t) rg.first * row_bytes;
        const size_t len = (size_t) rg.second * row_bytes;
        if (!ck(cudaMemcpy(dst.host.data() + pos, static_cast<const uint8_t*>(src0) + src_off, len,
                           cudaMemcpyDeviceToHost), what, err))
            return false;
        pos += len;
    }
    out_off = off;
    return true;
}

bool alloc_mapped_portable(size_t bytes, int dev0, int dev1, void** h_out, void** d0_out, void** d1_out,
                           const char* what, std::string& err) {
    void* hp = nullptr;
    if (!ck(cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable), what, err)) return false;
    std::memset(hp, 0, bytes);
    {
        OnDevice on0(dev0);
        if (!ck(cudaHostGetDevicePointer(d0_out, hp, 0), what, err)) { cudaFreeHost(hp); return false; }
    }
    {
        OnDevice on1(dev1);
        if (!ck(cudaHostGetDevicePointer(d1_out, hp, 0), what, err)) { cudaFreeHost(hp); return false; }
    }
    *h_out = hp;
    return true;
}

std::string short_kernel_name(const char* raw) {
    if (!raw || raw[0] == '\0') return "kernel";
    std::string s(raw);
#if defined(__GNUC__) && !defined(_WIN32)
    int status = 0;
    char* dem = abi::__cxa_demangle(raw, nullptr, nullptr, &status);
    if (status == 0 && dem != nullptr) {
        s = dem;
        std::free(dem);
    }
#endif
    return ep2_format_demangled_kernel_name(s, raw);
}

void dump_graph_nodes(cudaGraph_t graph, int dev, const char* label) {
    size_t nn = 0;
    if (cudaGraphGetNodes(graph, nullptr, &nn) != cudaSuccess || nn == 0) return;
    std::vector<cudaGraphNode_t> nodes(nn);
    if (cudaGraphGetNodes(graph, nodes.data(), &nn) != cudaSuccess) return;
    std::map<std::string, int> kinds;
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty{};
        if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess) continue;
        std::string name = "type" + std::to_string((int) ty);
        if (ty == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams kp{};
            if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
                const char* fn = nullptr;
                if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn != nullptr) {
                    name = short_kernel_name(fn);
                } else {
                    name = "kernel";
                }
#else
                name = "kernel";
#endif
            }
        } else if (ty == cudaGraphNodeTypeMemcpy) {
            name = "memcpy";
        } else if (ty == cudaGraphNodeTypeMemset) {
            name = "memset";
        }
        ++kinds[name];
    }
    std::vector<std::pair<int, std::string>> sorted;
    sorted.reserve(kinds.size());
    for (const auto& kv : kinds) sorted.emplace_back(kv.second, kv.first);
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::fprintf(stderr, "strata ep2 profile: %s GPU%d graph (%zu nodes):", label, dev, nn);
    for (size_t i = 0; i < sorted.size() && i < 48; ++i) {
        std::fprintf(stderr, " %d x %s;", sorted[i].first, sorted[i].second.c_str());
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

constexpr int kProfLayerEvents = 9;

inline bool ep2_mmvq_il_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMVQ_IL");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool ep2_kv_pack_plane(int d0, int d1, bool p2p, cudaStream_t cs,
                       void* dst0, void* dst1, const void* src_dual,
                       int64_t page_begin, int64_t n_pages, int64_t head_stride_b, std::string& err,
                       uint8_t* h_bounce = nullptr, size_t h_bounce_b = 0,
                       uint8_t* d_tmp = nullptr, size_t d_tmp_b = 0) {
    if (!src_dual || !dst0 || !dst1 || n_pages <= 0) return true;
    const uint8_t* s_base = static_cast<const uint8_t*>(src_dual) + (size_t) page_begin * 2u * (size_t) head_stride_b;
    uint8_t* d0_base = static_cast<uint8_t*>(dst0) + (size_t) page_begin * (size_t) head_stride_b;
    uint8_t* d1_base = static_cast<uint8_t*>(dst1) + (size_t) page_begin * (size_t) head_stride_b;
    {
        OnDevice on0(d0);
        strata::kernels::ep2_copy_kv_head_bytes(d0_base, s_base, n_pages, head_stride_b, 0, true, cs);
    }
    if (p2p) {
        OnDevice on0(d0);
        strata::kernels::ep2_copy_kv_head_bytes(d1_base, s_base, n_pages, head_stride_b, 1, true, cs);
    } else {
        const size_t hb = (size_t) head_stride_b;
        const bool use_pool = d_tmp != nullptr && d_tmp_b >= hb && h_bounce != nullptr && h_bounce_b >= hb;
        const size_t cap_b = use_pool ? std::min(d_tmp_b, h_bounce_b) : (4ull << 20);
        const int64_t chunk_pages = std::min(n_pages, ep2_kv_sync_chunk_pages(head_stride_b, cap_b));
        const size_t chunk_b = (size_t) chunk_pages * hb;
        uint8_t* tmp = use_pool ? d_tmp : nullptr;
        uint8_t* own_tmp = nullptr;
        if (!use_pool) {
            OnDevice on0(d0);
            if (!ck(cudaMalloc((void**) &own_tmp, chunk_b), "kv tmp", err)) return false;
            tmp = own_tmp;
        }
        struct TmpFree {
            int dev;
            uint8_t* p;
            ~TmpFree() { if (p) { OnDevice on(dev); cudaFree(p); } }
        } tmp_guard{d0, own_tmp};
        std::vector<uint8_t> h_vec;
        uint8_t* h_buf = use_pool ? h_bounce : nullptr;
        if (!use_pool) {
            h_vec.resize(chunk_b);
            h_buf = h_vec.data();
        }
        for (int64_t p0 = 0; p0 < n_pages; p0 += chunk_pages) {
            const int64_t np = std::min(chunk_pages, n_pages - p0);
            const size_t nb = (size_t) np * hb;
            {
                OnDevice on0(d0);
                strata::kernels::ep2_copy_kv_head_bytes(
                    tmp, s_base + (size_t) p0 * 2u * hb, np, head_stride_b, 1, true, cs);
                if (!ck(cudaMemcpyAsync(h_buf, tmp, nb, cudaMemcpyDeviceToHost, cs), "kv d2h0", err) ||
                    !ck(cudaStreamSynchronize(cs), "sync kv tmp", err))
                    return false;
            }
            {
                OnDevice on1(d1);
                if (!ck(cudaMemcpy(d1_base + (size_t) p0 * hb, h_buf, nb, cudaMemcpyHostToDevice),
                        "kv h2d1", err) ||
                    !ck(cudaStreamSynchronize(0), "sync kv h2d1", err))
                    return false;
            }
        }
    }
    return true;
}

bool ep2_kv_unpack_plane(int d0, int d1, bool p2p, cudaStream_t cs,
                         void* dst_dual, const void* src0, const void* src1,
                         int64_t page_begin, int64_t n_pages, int64_t head_stride_b, std::string& err,
                         uint8_t* h_bounce = nullptr, size_t h_bounce_b = 0,
                         uint8_t* d_tmp = nullptr, size_t d_tmp_b = 0) {
    if (!dst_dual || !src0 || !src1 || n_pages <= 0) return true;
    uint8_t* d_base = static_cast<uint8_t*>(dst_dual) + (size_t) page_begin * 2u * (size_t) head_stride_b;
    const uint8_t* s0_base = static_cast<const uint8_t*>(src0) + (size_t) page_begin * (size_t) head_stride_b;
    const uint8_t* s1_base = static_cast<const uint8_t*>(src1) + (size_t) page_begin * (size_t) head_stride_b;
    OnDevice on0(d0);
    strata::kernels::ep2_copy_kv_head_bytes(d_base, s0_base, n_pages, head_stride_b, 0, false, cs);
    if (p2p) {
        strata::kernels::ep2_copy_kv_head_bytes(d_base, s1_base, n_pages, head_stride_b, 1, false, cs);
    } else {
        const size_t hb = (size_t) head_stride_b;
        const bool use_pool = d_tmp != nullptr && d_tmp_b >= hb && h_bounce != nullptr && h_bounce_b >= hb;
        const size_t cap_b = use_pool ? std::min(d_tmp_b, h_bounce_b) : (4ull << 20);
        const int64_t chunk_pages = std::min(n_pages, ep2_kv_sync_chunk_pages(head_stride_b, cap_b));
        const size_t chunk_b = (size_t) chunk_pages * hb;
        uint8_t* tmp = use_pool ? d_tmp : nullptr;
        uint8_t* own_tmp = nullptr;
        if (!use_pool) {
            if (!ck(cudaMalloc((void**) &own_tmp, chunk_b), "kv tmp back", err)) return false;
            tmp = own_tmp;
        }
        struct TmpFree {
            int dev;
            uint8_t* p;
            ~TmpFree() { if (p) { OnDevice on(dev); cudaFree(p); } }
        } tmp_guard{d0, own_tmp};
        std::vector<uint8_t> h_vec;
        uint8_t* h_buf = use_pool ? h_bounce : nullptr;
        if (!use_pool) {
            h_vec.resize(chunk_b);
            h_buf = h_vec.data();
        }
        for (int64_t p0 = 0; p0 < n_pages; p0 += chunk_pages) {
            const int64_t np = std::min(chunk_pages, n_pages - p0);
            const size_t nb = (size_t) np * hb;
            {
                OnDevice on1(d1);
                if (!ck(cudaMemcpy(h_buf, s1_base + (size_t) p0 * hb, nb, cudaMemcpyDeviceToHost),
                        "kv d2h1", err) ||
                    !ck(cudaStreamSynchronize(0), "sync kv d2h1", err))
                    return false;
            }
            if (!ck(cudaMemcpyAsync(tmp, h_buf, nb, cudaMemcpyHostToDevice, cs), "kv h2d0 back", err)) return false;
            strata::kernels::ep2_copy_kv_head_bytes(
                d_base + (size_t) p0 * 2u * hb, tmp, np, head_stride_b, 1, false, cs);
            if (!ck(cudaStreamSynchronize(cs), "sync kv tmp back", err)) return false;
        }
    }
    return true;
}

uint8_t* ep2_host_cpu_ptr(const QsaState& st, const void* dev_ptr) {
    if (!dev_ptr || !st.host_cpu_base || !st.host_device_base) return nullptr;
    const uintptr_t base = reinterpret_cast<uintptr_t>(st.host_device_base);
    const uintptr_t p = reinterpret_cast<uintptr_t>(dev_ptr);
    if (p < base || (size_t) (p - base) >= st.host_allocation_bytes) return nullptr;
    return st.host_cpu_base + (size_t) (p - base);
}

bool ep2_kv_host_pack_plane(QsaState& d0_st, void* d0_host_dev, QsaState& d1_st, void* d1_host_dev,
                            const QsaState& src, const void* src_host_dev,
                            int64_t n_pages, int64_t head_stride_b, std::string& err) {
    if (n_pages <= 0) return true;
    uint8_t* p0 = ep2_host_cpu_ptr(d0_st, d0_host_dev);
    uint8_t* p1 = ep2_host_cpu_ptr(d1_st, d1_host_dev);
    const uint8_t* ps = ep2_host_cpu_ptr(src, src_host_dev);
    if (!p0 || !p1 || !ps) {
        err = "ep2: streamed KV host pack missing mapped CPU pointer";
        return false;
    }
    const size_t hb = (size_t) head_stride_b;
    for (int64_t p = 0; p < n_pages; ++p) {
        const uint8_t* s = ps + (size_t) p * 2u * hb;
        std::memcpy(p0 + (size_t) p * hb, s, hb);
        std::memcpy(p1 + (size_t) p * hb, s + hb, hb);
    }
    return true;
}

bool ep2_kv_host_unpack_plane(QsaState& dst, void* dst_host_dev,
                              const QsaState& s0, const void* s0_host_dev,
                              const QsaState& s1, const void* s1_host_dev,
                              int64_t n_pages, int64_t head_stride_b, std::string& err) {
    if (n_pages <= 0) return true;
    uint8_t* pd = ep2_host_cpu_ptr(dst, dst_host_dev);
    const uint8_t* p0 = ep2_host_cpu_ptr(s0, s0_host_dev);
    const uint8_t* p1 = ep2_host_cpu_ptr(s1, s1_host_dev);
    if (!pd || !p0 || !p1) {
        err = "ep2: streamed KV host unpack missing mapped CPU pointer";
        return false;
    }
    const size_t hb = (size_t) head_stride_b;
    for (int64_t p = 0; p < n_pages; ++p) {
        uint8_t* d = pd + (size_t) p * 2u * hb;
        std::memcpy(d, p0 + (size_t) p * hb, hb);
        std::memcpy(d + hb, p1 + (size_t) p * hb, hb);
    }
    return true;
}

bool ep2_kv_stage_in_host_plane(int d0, uint8_t* bounce, size_t bounce_bytes, cudaStream_t cs,
                                void* stage_dual_dev,
                                const QsaState& s0, const void* s0_host_dev,
                                const QsaState& s1, const void* s1_host_dev,
                                int64_t n_pages, int64_t head_stride_b, std::string& err) {
    if (!stage_dual_dev || n_pages <= 0) return true;
    const uint8_t* p0 = ep2_host_cpu_ptr(s0, s0_host_dev);
    const uint8_t* p1 = ep2_host_cpu_ptr(s1, s1_host_dev);
    if (!p0 || !p1) {
        err = "ep2: streamed split-KV stage_in missing mapped CPU pointer";
        return false;
    }
    const size_t hb = (size_t) head_stride_b;
    const size_t cap_b = (bounce && bounce_bytes >= 2u * hb) ? bounce_bytes : std::max<size_t>(2u * hb, 8ull << 20);
    const int64_t chunk_pages = std::min(n_pages, ep2_kv_dual_chunk_pages(head_stride_b, cap_b));
    std::vector<uint8_t> fallback;
    uint8_t* buf = bounce;
    if (!buf || bounce_bytes < (size_t) chunk_pages * 2u * hb) {
        fallback.resize((size_t) chunk_pages * 2u * hb);
        buf = fallback.data();
    }
    uint8_t* d_base = static_cast<uint8_t*>(stage_dual_dev);
    OnDevice on0(d0);
    for (int64_t pg = 0; pg < n_pages; pg += chunk_pages) {
        const int64_t np = std::min(chunk_pages, n_pages - pg);
        for (int64_t i = 0; i < np; ++i) {
            const size_t src_off = (size_t) (pg + i) * hb;
            uint8_t* dst = buf + (size_t) i * 2u * hb;
            std::memcpy(dst, p0 + src_off, hb);
            std::memcpy(dst + hb, p1 + src_off, hb);
        }
        const size_t nb = (size_t) np * 2u * hb;
        if (!ck(cudaMemcpyAsync(d_base + (size_t) pg * 2u * hb, buf, nb, cudaMemcpyHostToDevice, cs),
                "stream kv stage_in h2d", err) ||
            !ck(cudaStreamSynchronize(cs), "stream kv stage_in sync", err))
            return false;
    }
    return true;
}

bool ep2_kv_stage_out_host_plane(int d0, uint8_t* bounce, size_t bounce_bytes, cudaStream_t cs,
                                 QsaState& s0, void* s0_host_dev,
                                 QsaState& s1, void* s1_host_dev,
                                 const void* stage_dual_dev,
                                 int64_t page_begin, int64_t n_pages, int64_t head_stride_b, std::string& err) {
    if (!stage_dual_dev || n_pages <= 0) return true;
    uint8_t* p0 = ep2_host_cpu_ptr(s0, s0_host_dev);
    uint8_t* p1 = ep2_host_cpu_ptr(s1, s1_host_dev);
    if (!p0 || !p1) {
        err = "ep2: streamed split-KV stage_out missing mapped CPU pointer";
        return false;
    }
    const size_t hb = (size_t) head_stride_b;
    const size_t cap_b = (bounce && bounce_bytes >= 2u * hb) ? bounce_bytes : std::max<size_t>(2u * hb, 8ull << 20);
    const int64_t chunk_pages = std::min(n_pages, ep2_kv_dual_chunk_pages(head_stride_b, cap_b));
    std::vector<uint8_t> fallback;
    uint8_t* buf = bounce;
    if (!buf || bounce_bytes < (size_t) chunk_pages * 2u * hb) {
        fallback.resize((size_t) chunk_pages * 2u * hb);
        buf = fallback.data();
    }
    const uint8_t* s_base = static_cast<const uint8_t*>(stage_dual_dev) + (size_t) page_begin * 2u * hb;
    OnDevice on0(d0);
    for (int64_t off = 0; off < n_pages; off += chunk_pages) {
        const int64_t np = std::min(chunk_pages, n_pages - off);
        const size_t nb = (size_t) np * 2u * hb;
        if (!ck(cudaMemcpyAsync(buf, s_base + (size_t) off * 2u * hb, nb, cudaMemcpyDeviceToHost, cs),
                "stream kv stage_out d2h", err) ||
            !ck(cudaStreamSynchronize(cs), "stream kv stage_out sync", err))
            return false;
        for (int64_t i = 0; i < np; ++i) {
            const uint8_t* src = buf + (size_t) i * 2u * hb;
            const size_t dst_off = (size_t) (page_begin + off + i) * hb;
            std::memcpy(p0 + dst_off, src, hb);
            std::memcpy(p1 + dst_off, src + hb, hb);
        }
    }
    return true;
}

bool ep2_kv_stage_in_cb(const Ep2KvSplit& kv, const strata::kernels::KvHostPools& stage,
                        const ModelGeometry& g, int64_t n_pages, void* stream, std::string& err) {
    if (n_pages <= 0) return true;
    if (!kv.rank[0] || !kv.rank[1]) {
        err = "ep2: split-KV stage_in missing rank state";
        return false;
    }
    const QsaState& s0 = *kv.rank[0];
    const QsaState& s1 = *kv.rank[1];
    if (n_pages > s0.n_pages || n_pages > s1.n_pages) {
        err = "ep2: split-KV stage_in page count exceeds rank capacity";
        return false;
    }
    if (s0.kv_mode != s1.kv_mode) {
        err = "ep2: split-KV stage_in rank kv_mode mismatch";
        return false;
    }
    const strata::kernels::QsaShapes sh = qsa_shapes(ep2_half_geometry(g));
    const int64_t ps = sh.page_size, hd = sh.head_dim;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (s0.kv_mode == 1) {
        if (!s0.host.present() || !s1.host.present()) {
            err = "ep2: streamed split-KV stage_in missing host KV pools";
            return false;
        }
        auto in_plane = [&](void* dst_dual, const void* h0, const void* h1, int64_t hb) -> bool {
            return ep2_kv_stage_in_host_plane(kv.dev[0], kv.stage_bounce, kv.stage_bounce_bytes, cs,
                                              dst_dual, s0, h0, s1, h1, n_pages, hb, err);
        };
        if (s0.kv_hybrid) {
            return in_plane(stage.k_q, s0.host.k_q, s1.host.k_q, ps * hd) &&
                   in_plane(stage.k_scale, s0.host.k_scale, s1.host.k_scale, ps * (hd / 64) * 2) &&
                   in_plane(stage.v_q4, s0.host.v_q4, s1.host.v_q4, ps * (hd / 32) * 18);
        }
        if (s0.kv_q4) {
            const int64_t hb = ps * (hd / 32) * 18;
            return in_plane(stage.k_q4, s0.host.k_q4, s1.host.k_q4, hb) &&
                   in_plane(stage.v_q4, s0.host.v_q4, s1.host.v_q4, hb);
        }
        if (s0.kv_int8) {
            const int64_t hb = ps * hd;
            const int64_t sb = ps * (hd / 64) * 2;
            return in_plane(stage.k_q, s0.host.k_q, s1.host.k_q, hb) &&
                   in_plane(stage.v_q, s0.host.v_q, s1.host.v_q, hb) &&
                   in_plane(stage.k_scale, s0.host.k_scale, s1.host.k_scale, sb) &&
                   in_plane(stage.v_scale, s0.host.v_scale, s1.host.v_scale, sb);
        }
        const int64_t hb = ps * hd * 2;
        return in_plane(stage.k_pool, s0.host.k_pool, s1.host.k_pool, hb) &&
               in_plane(stage.v_pool, s0.host.v_pool, s1.host.v_pool, hb);
    }
    if (s0.kv_hybrid) {
        return ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.k_q, s0.k_q, s1.k_q, 0, n_pages, ps * hd, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.k_scale, s0.k_scale, s1.k_scale, 0, n_pages, ps * (hd / 64) * 2, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.v_q4, s0.v_q4, s1.v_q4, 0, n_pages, ps * (hd / 32) * 18, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
    }
    if (s0.kv_q4) {
        const int64_t hb = ps * (hd / 32) * 18;
        return ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.k_q4, s0.k_q4, s1.k_q4, 0, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.v_q4, s0.v_q4, s1.v_q4, 0, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
    }
    if (s0.kv_int8) {
        const int64_t hb = ps * hd;
        const int64_t sb = ps * (hd / 64) * 2;
        return ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.k_q, s0.k_q, s1.k_q, 0, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.v_q, s0.v_q, s1.v_q, 0, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.k_scale, s0.k_scale, s1.k_scale, 0, n_pages, sb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.v_scale, s0.v_scale, s1.v_scale, 0, n_pages, sb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
    }
    const int64_t hb = ps * hd * 2;
    return ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.k_pool, s0.k_pool, s1.k_pool, 0, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
           ep2_kv_unpack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, stage.v_pool, s0.v_pool, s1.v_pool, 0, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
}

bool ep2_kv_stage_out_cb(const Ep2KvSplit& kv, const strata::kernels::KvHostPools& stage,
                         const ModelGeometry& g, int64_t page_begin, int64_t page_end,
                         void* stream, std::string& err) {
    const int64_t n_pages = page_end - page_begin;
    if (n_pages <= 0) return true;
    if (!kv.rank[0] || !kv.rank[1]) {
        err = "ep2: split-KV stage_out missing rank state";
        return false;
    }
    QsaState& d0_st = *kv.rank[0];
    QsaState& d1_st = *kv.rank[1];
    if (page_begin < 0 || page_end > d0_st.n_pages || page_end > d1_st.n_pages) {
        err = "ep2: split-KV stage_out page range out of bounds";
        return false;
    }
    if (d0_st.kv_mode != d1_st.kv_mode) {
        err = "ep2: split-KV stage_out rank kv_mode mismatch";
        return false;
    }
    const strata::kernels::QsaShapes sh = qsa_shapes(ep2_half_geometry(g));
    const int64_t ps = sh.page_size, hd = sh.head_dim;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (d0_st.kv_mode == 1) {
        if (!d0_st.host.present() || !d1_st.host.present()) {
            err = "ep2: streamed split-KV stage_out missing host KV pools";
            return false;
        }
        auto out_plane = [&](void* h0, void* h1, const void* src_dual, int64_t hb) -> bool {
            return ep2_kv_stage_out_host_plane(kv.dev[0], kv.stage_bounce, kv.stage_bounce_bytes, cs,
                                               d0_st, h0, d1_st, h1, src_dual, page_begin, n_pages, hb, err);
        };
        if (d0_st.kv_hybrid) {
            return out_plane(d0_st.host.k_q, d1_st.host.k_q, stage.k_q, ps * hd) &&
                   out_plane(d0_st.host.k_scale, d1_st.host.k_scale, stage.k_scale, ps * (hd / 64) * 2) &&
                   out_plane(d0_st.host.v_q4, d1_st.host.v_q4, stage.v_q4, ps * (hd / 32) * 18);
        }
        if (d0_st.kv_q4) {
            const int64_t hb = ps * (hd / 32) * 18;
            return out_plane(d0_st.host.k_q4, d1_st.host.k_q4, stage.k_q4, hb) &&
                   out_plane(d0_st.host.v_q4, d1_st.host.v_q4, stage.v_q4, hb);
        }
        if (d0_st.kv_int8) {
            const int64_t hb = ps * hd;
            const int64_t sb = ps * (hd / 64) * 2;
            return out_plane(d0_st.host.k_q, d1_st.host.k_q, stage.k_q, hb) &&
                   out_plane(d0_st.host.v_q, d1_st.host.v_q, stage.v_q, hb) &&
                   out_plane(d0_st.host.k_scale, d1_st.host.k_scale, stage.k_scale, sb) &&
                   out_plane(d0_st.host.v_scale, d1_st.host.v_scale, stage.v_scale, sb);
        }
        const int64_t hb = ps * hd * 2;
        return out_plane(d0_st.host.k_pool, d1_st.host.k_pool, stage.k_pool, hb) &&
               out_plane(d0_st.host.v_pool, d1_st.host.v_pool, stage.v_pool, hb);
    }
    if (d0_st.kv_hybrid) {
        return ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.k_q, d1_st.k_q, stage.k_q, page_begin, n_pages, ps * hd, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.k_scale, d1_st.k_scale, stage.k_scale, page_begin, n_pages, ps * (hd / 64) * 2, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.v_q4, d1_st.v_q4, stage.v_q4, page_begin, n_pages, ps * (hd / 32) * 18, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
    }
    if (d0_st.kv_q4) {
        const int64_t hb = ps * (hd / 32) * 18;
        return ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.k_q4, d1_st.k_q4, stage.k_q4, page_begin, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.v_q4, d1_st.v_q4, stage.v_q4, page_begin, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
    }
    if (d0_st.kv_int8) {
        const int64_t hb = ps * hd;
        const int64_t sb = ps * (hd / 64) * 2;
        return ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.k_q, d1_st.k_q, stage.k_q, page_begin, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.v_q, d1_st.v_q, stage.v_q, page_begin, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.k_scale, d1_st.k_scale, stage.k_scale, page_begin, n_pages, sb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
               ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.v_scale, d1_st.v_scale, stage.v_scale, page_begin, n_pages, sb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
    }
    const int64_t hb = ps * hd * 2;
    return ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.k_pool, d1_st.k_pool, stage.k_pool, page_begin, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes) &&
           ep2_kv_pack_plane(kv.dev[0], kv.dev[1], kv.p2p, cs, d0_st.v_pool, d1_st.v_pool, stage.v_pool, page_begin, n_pages, hb, err, kv.stage_bounce, kv.stage_bounce_bytes, kv.dev_bounce, kv.dev_bounce_bytes);
}

void ep2_kv_zero_ranks_cb(const Ep2KvSplit& kv, const ModelGeometry& g, void* stream) {
    const ModelGeometry gh = ep2_half_geometry(g);
    if (kv.rank[0] != nullptr) {
        OnDevice on0(kv.dev[0]);
        qsa_state_zero(*kv.rank[0], gh, stream);
    }
    if (kv.rank[1] != nullptr) {
        OnDevice on1(kv.dev[1]);
        qsa_state_zero(*kv.rank[1], gh, nullptr);
        (void) cudaDeviceSynchronize();
    }
}

}  // namespace

Ep2Decode::~Ep2Decode() { close(); }

bool Ep2StageLink::init(int max_t_in, int64_t hc_x_n, int64_t n_embd_in, int s0_dev, int s1_dev0, int s1_dev1,
                        const std::vector<std::pair<int, int>>& s0_taps, std::string& err) {
    close();
    max_t = max_t_in;
    r_floats = (int64_t) max_t_in * hc_x_n;
    tap_floats = (int64_t) max_t_in * n_embd_in;
    src_dev = s0_dev;
    dst_dev[0] = s1_dev0;
    dst_dev[1] = s1_dev1;
    n_s0_taps = std::min<int>((int) s0_taps.size(), 8);
    for (int i = 0; i < n_s0_taps; ++i) {
        s0_tap_layers[i] = s0_taps[(size_t) i].first;
        s0_tap_slots[i] = s0_taps[(size_t) i].second;
    }

    auto alloc_map = [&](size_t bytes, void** host_out, void** dev_src, void** dev_d0, void** dev_d1, const char* what) -> bool {
        if (!ck(cudaHostAlloc(host_out, bytes, cudaHostAllocPortable | cudaHostAllocMapped), what, err)) return false;
        std::memset(*host_out, 0, bytes);
        if (dev_src) {
            OnDevice on(s0_dev);
            if (!ck(cudaHostGetDevicePointer(dev_src, *host_out, 0), what, err)) return false;
        }
        if (dev_d0) {
            OnDevice on(s1_dev0);
            if (!ck(cudaHostGetDevicePointer(dev_d0, *host_out, 0), what, err)) return false;
        }
        if (dev_d1) {
            OnDevice on(s1_dev1);
            if (!ck(cudaHostGetDevicePointer(dev_d1, *host_out, 0), what, err)) return false;
        }
        return true;
    };

    const size_t r_bytes = (size_t) r_floats * sizeof(float);
    if (!alloc_map(r_bytes, (void**) &h_R, (void**) &d_out_R, (void**) &d_in_R[0], (void**) &d_in_R[1], "stage link R") ||
        !alloc_map(16 * sizeof(uint32_t), (void**) &h_flags, (void**) &d_out_flags, (void**) &d_in_flags[0], (void**) &d_in_flags[1], "stage link flags")) {
        close();
        return false;
    }
    if (n_s0_taps > 0) {
        const size_t t_bytes = (size_t) n_s0_taps * (size_t) tap_floats * sizeof(float);
        if (!alloc_map(t_bytes, (void**) &h_taps, (void**) &d_out_taps, (void**) &d_in_taps[0], nullptr, "stage link taps")) {
            close();
            return false;
        }
    }
    return true;
}

void Ep2Decode::set_df2_taps(float* landing, int n_taps_total, const std::vector<std::pair<int, int>>& local_taps) {
    df2_landing_ = landing;
    df2_n_taps_ = n_taps_total;
    df2_tap_slot_.assign((size_t) g_.n_layers, -1);
    for (const auto& lp : local_taps) {
        if (lp.first >= 0 && lp.first < (int) df2_tap_slot_.size() && lp.second >= 0 && lp.second < n_taps_total) {
            df2_tap_slot_[(size_t) lp.first] = lp.second;
        }
    }
}

void Ep2StageLink::close() {
    auto fh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    fh(h_R);
    fh(h_flags);
    fh(h_taps);
    d_out_R = nullptr;
    d_out_flags = nullptr;
    d_out_taps = nullptr;
    d_in_R[0] = d_in_R[1] = nullptr;
    d_in_flags[0] = d_in_flags[1] = nullptr;
    d_in_taps[0] = d_in_taps[1] = nullptr;
    n_s0_taps = 0;
    max_t = 0;
    r_floats = 0;
    src_dev = -1;
    dst_dev[0] = dst_dev[1] = -1;
}

void Ep2Decode::close() {
    if (ss0_ != nullptr && ss0_->qsa_states != nullptr) {
        for (int64_t j = 0; j < ss0_->qsa_alloc; ++j) {
            ss0_->qsa_states[ss0_->qsa_ord0 + j].ep2_kv = nullptr;
        }
    }
    kv_splits_.clear();
    ss0_split_kv_ = false;
    if (wt0_ != nullptr) {
        for (const std::string& name : split_names_) {
            if (WeightRef* r = wt0_->find_mut(name)) r->ep2_split = nullptr;
        }
    }
    split_specs_.clear();
    split_names_.clear();
    for (int rk = 0; rk < 2; ++rk) {
        if (r_[rk].dev < 0) continue;
        OnDevice on(r_[rk].dev);
        if (r_[rk].cs) (void) cudaStreamSynchronize(r_[rk].cs);
        if (r_[rk].adapt_cs) (void) cudaStreamSynchronize(r_[rk].adapt_cs);
        for (int t = 0; t <= strata::kernels::kVerifyNarrowT; ++t) {
            if (r_[rk].exec[t]) { cudaGraphExecDestroy(r_[rk].exec[t]); r_[rk].exec[t] = nullptr; }
            r_[rk].exec_nodes[t] = 0;
        }
        if (r_[rk].commit_exec) { cudaGraphExecDestroy(r_[rk].commit_exec); r_[rk].commit_exec = nullptr; }
        if (r_[rk].commit_done) { cudaEventDestroy(r_[rk].commit_done); r_[rk].commit_done = nullptr; }
        if (r_[rk].adapt_done) { cudaEventDestroy(r_[rk].adapt_done); r_[rk].adapt_done = nullptr; }
        for (auto& qs : r_[rk].qsa_states) {
            if (qs.owns_rope) {
                strata::kernels::rope_table_release(qs.cos_tab);
                qs.owns_rope = false;
            }
            if (qs.host_step) cudaFreeHost(qs.host_step);
            if (qs.host_pos) cudaFreeHost(qs.host_pos);
            qs.host_step = nullptr;
            qs.host_pos = nullptr;
        }
        r_[rk].qsa_states.clear();
        if (r_[rk].qsa_arena) { cudaFree(r_[rk].qsa_arena); r_[rk].qsa_arena = nullptr; }
        if (r_[rk].state_arena) { cudaFree(r_[rk].state_arena); r_[rk].state_arena = nullptr; }
        if (r_[rk].ws_arena) { cudaFree(r_[rk].ws_arena); r_[rk].ws_arena = nullptr; }
        if (r_[rk].wt_arena) { cudaFree(r_[rk].wt_arena); r_[rk].wt_arena = nullptr; }
        if (r_[rk].slot_off_d) { cudaFree(r_[rk].slot_off_d); r_[rk].slot_off_d = nullptr; }
        if (r_[rk].d_res) { cudaFree(r_[rk].d_res); r_[rk].d_res = nullptr; }
        if (r_[rk].d_res_union) { cudaFree(r_[rk].d_res_union); r_[rk].d_res_union = nullptr; }
        for (void* p : r_[rk].owned_allocs) if (p) cudaFree(p);
        r_[rk].owned_allocs.clear();
        for (cudaEvent_t ev : r_[rk].prof_ev) {
            if (ev) cudaEventDestroy(ev);
        }
        r_[rk].prof_ev.clear();
        if (r_[rk].cs) { cudaStreamDestroy(r_[rk].cs); r_[rk].cs = nullptr; }
        if (r_[rk].adapt_cs) { cudaStreamDestroy(r_[rk].adapt_cs); r_[rk].adapt_cs = nullptr; }
        if (rk == 1) cache1_.close();
        if (rk == 0 && full_logits_dev0_) { cudaFree(full_logits_dev0_); full_logits_dev0_ = nullptr; }
        if (rk == 0 && d_kv_tmp_) { cudaFree(d_kv_tmp_); d_kv_tmp_ = nullptr; d_kv_tmp_bytes_ = 0; }
        (void) cudaGetLastError();
        r_[rk] = RankState{};
    }
    auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    free_host(h_tok_);
    free_host(h_step_);
    free_host(h_pos_);
    free_host(h_commit_);
    free_host(h_ple_);
    free_host(h_ple_ready_);
    free_host(h_prof_go_);
    free_host(h_out_);
    free_host(h_x_);
    free_host(h_ids_);
    free_host(h_miss_layer_);
    free_host(h_miss_seq_);
    free_host(h_miss_ack_);
    free_host(h_ymiss_);
    free_host(h_win_done_);
    free_host(h_err_);
    free_host(h_all_ids_);
    free_host(h_res_stage_[0]);
    free_host(h_res_stage_[1]);
    free_host(h_res_union_stage_);
    for (int rk = 0; rk < 2; ++rk) {
        free_host(h_mbox_buf_[rk]);
        free_host(h_mbox_flag_[rk]);
    }
    free_host(h_head_val_);
    free_host(h_head_idx_);
    free_host(h_head_flag_);
    free_host(h_sel_mbox_);
    free_host(h_sel_flag_);
    free_host(h_kv_stage_);
    free_host(h_logits1_);
    h_logits1_floats_ = 0;
    free_host(h_topk1_);
    d_topk0_ = nullptr;
    d_topk1_mapped0_ = nullptr;
    d_topk1_mapped1_ = nullptr;
    h_kv_stage_bytes_ = 0;
    kv_streamed_ = false;
    kv_resident_cells_ = 0;
    host_res_[0].clear();
    host_res_[1].clear();
    host_res_union_.clear();
    profile_rank_.clear();
    adapt_usage_.clear();
    adapt_load_[0].clear();
    adapt_load_[1].clear();
    adapt_active_.clear();
    active_ = false;
    p2p_active_ = false;
    hc_q8_active_ = false;
    hc_fast_active_ = false;
    hc_split_active_ = false;
    dropped_native_dense_ = false;
    commit_pending_ = false;
    adapt_enabled_ = false;
    adapt_pending_[0] = false;
    adapt_pending_[1] = false;
    adapt_windows_ = 0;
    adapt_req_windows_ = 0;
    adapt_every_env_ = nullptr;
    adapt_swaps_env_ = nullptr;
    adapt_min_gain_env_ = nullptr;
    vram_native_freed_ = 0;
    max_cells_ = 0;
    vram_ss0_qsa_ = 0;
    kv_fmt_ = "fp16";
    check_done_ = false;
    check_multi_done_ = false;
    multi_chk_ = MultiCheckState{};
    stamps_every_ = 0;
    stamp_acc_ = Ep2StampAccum{};
    layer_is_qsa_.clear();
    h_stamps_scratch_.clear();
    wt0_ = nullptr;
    head0_ = nullptr;
    ss0_ = nullptr;
    cache0_ = nullptr;
    src_ = nullptr;
}

bool Ep2Decode::init(const Config& cfg,
                     WeightTable& wt0,
                     NativeDense* native_dense0,
                     const ModelGeometry& g,
                     SessionState& ss0,
                     const NativeHead& head0,
                     ExpertCache& cache0,
                     ExpertSource& src,
                     const std::vector<std::pair<int32_t, int32_t>>& ranked,
                     std::string& err) {
    close();
    if (cfg.dev0 < 0 || cfg.dev1 < 0 || cfg.dev0 == cfg.dev1) {
        err = "ep2: invalid GPU device pair";
        return false;
    }
    const NativeEmbed* ne = native_embed();

    g_ = g;
    g_half_ = ep2_half_geometry(g);
#if defined(STRATA_GDN_PAIR_GROUPED)
    gdn_grouped_ = true;
#else
    gdn_grouped_ = false;
#endif
    shexp_r1_ = ep2_env_on(std::getenv("STRATA_EP2_SHEXP_R1"));
    shexp_ff_[0] = shexp_r1_ ? 0 : g_half_.n_ff_shexp;
    shexp_ff_[1] = shexp_r1_ ? g.n_ff_shexp : g_half_.n_ff_shexp;
    idx_r1_ = ep2_env_on(std::getenv("STRATA_EP2_IDX_R1"));
    miss_r1_ = ep2_env_on(std::getenv("STRATA_EP2_MISS_R1"));
    gdn_k0_ = 8;
    if (const char* v = std::getenv("STRATA_EP2_GDN_K0"); v && v[0]) {
        const int k = std::atoi(v);
        if (k >= 2 && k <= 14 && (k % 2) == 0) gdn_k0_ = k;
    }
    head_pct0_ = 50;
    if (const char* v = std::getenv("STRATA_EP2_HEAD_PCT0"); v && v[0]) {
        const int p = std::atoi(v);
        if (p >= 20 && p <= 80) head_pct0_ = p;
    }
    for (int rk = 0; rk < 2; ++rk) {
        g_rank_[rk] = g_half_;
        const int64_t kh = (rk == 0) ? gdn_k0_ : (g.ssm_k_heads - gdn_k0_);
        const int64_t vh = 2 * kh;
        g_rank_[rk].ssm_k_heads = kh;
        g_rank_[rk].ssm_v_heads = vh;
        g_rank_[rk].ssm_value_dim = vh * g.ssm_state_size;
        g_rank_[rk].ssm_conv_channels = (2 * kh + vh) * g.ssm_state_size;
        g_rank_[rk].n_ff_shexp = shexp_ff_[rk];
    }
    wt0_ = &wt0;
    head0_ = &head0;
    ss0_ = &ss0;
    cache0_ = &cache0;
    src_ = &src;
    layer_begin_ = std::max<int64_t>(0, cfg.layer_begin);
    layer_end_ = (cfg.layer_end < 0) ? g.n_layers : std::min<int64_t>(g.n_layers, cfg.layer_end);
    if (layer_begin_ >= layer_end_) {
        err = "ep2: empty layer range";
        close();
        return false;
    }
    is_first_stage_ = cfg.is_first_stage;
    is_last_stage_ = cfg.is_last_stage;
    stage_in_ = cfg.stage_in;
    stage_out_ = cfg.stage_out;
    gdn_ord_begin_ = 0;
    qsa_ord_begin_ = 0;
    nG_local_ = 0;
    nQ_local_ = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const bool is_q = is_qsa_layer(g, l);
        if (l < layer_begin_) {
            if (is_q) ++qsa_ord_begin_;
            else ++gdn_ord_begin_;
        } else if (l < layer_end_) {
            if (is_q) ++nQ_local_;
            else ++nG_local_;
        }
    }
    ple_enabled_ = is_first_stage_ && (layer_begin_ <= 1 && 1 < layer_end_) && ss0.ple.ready();
    check_mode_ = ep2_check_mode();
    profile_every_ = ep2_profile_every();
    stamps_every_ = ep2_stamps_every();
    commit_async_ = ep2_commit_async_enabled();
    commit_pending_ = false;
    adapt_enabled_ = ep2_adapt_enabled(check_mode_);
    adapt_pending_[0] = false;
    adapt_pending_[1] = false;
    adapt_windows_ = 0;
    adapt_req_windows_ = 0;
    card_cost_[0] = 1.0;
    card_cost_[1] = 1.0;
    bool cost_from_env = false;
    if (const char* cost_env = std::getenv("STRATA_EP2_CARD_COST"); cost_env != nullptr && cost_env[0] != '\0') {
        if (ep2_parse_card_cost(cost_env, card_cost_[0], card_cost_[1])) {
            cost_from_env = true;
        } else {
            std::fprintf(stderr,
                         "strata ep2: ignoring invalid STRATA_EP2_CARD_COST=%s (expected \"c0,c1\" positive numbers); "
                         "falling back to startup speed probe\n",
                         cost_env);
        }
    }
    // --deterministic: the startup speed probe measures a few percent of noise, which moves experts between the cards (a different sum order per
    // card) from one start to the next; equal costs give the same placement every start.  STRATA_EP2_CARD_COST still wins.
    bool cost_deterministic = false;
    if (!cost_from_env && ep2_deterministic_of(std::getenv("STRATA_DETERMINISTIC"))) {
        card_cost_[0] = 1.0;
        card_cost_[1] = 1.0;
        cost_from_env = true;
        cost_deterministic = true;
    }
    adapt_decay_ = ep2_adapt_decay();
    adapt_every_env_ = std::getenv("STRATA_EP2_ADAPT_EVERY");
    adapt_swaps_env_ = std::getenv("STRATA_EP2_ADAPT_SWAPS");
    adapt_min_gain_env_ = std::getenv("STRATA_EP2_ADAPT_MIN_GAIN");
    check_done_ = false;
    check_multi_done_ = false;
    multi_chk_ = MultiCheckState{};
    prof_acc_ = ProfileAccum{};
    stamp_acc_ = Ep2StampAccum{};
    layer_is_qsa_.assign((size_t) g.n_layers, 0);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        layer_is_qsa_[(size_t) l] = is_qsa_layer(g, l) ? 1u : 0u;
    }
    if (stamps_every_ > 0) {
        h_stamps_scratch_.assign(2u * (size_t) ep2_stamp_total_slots(g.n_layers), 0ull);
    }
    max_t_ = std::max(1, std::min(cfg.max_t, strata::kernels::kVerifyNarrowT));
    n_vocab_ = g.n_vocab;

    if (!validate_weights(wt0, head0, ss0, err)) {
        close();
        return false;
    }

    const strata::kernels::QsaShapes sh_half = qsa_shapes(g_half_);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, sh_half);
    max_blocks_ = (ss0.max_cells + sh_half.idx_block - 1) / sh_half.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, sh_half);
    {
        const int64_t capx = (int64_t) max_t_ * g.n_expert_used;
        const int64_t i32 = 4 + (capx + 1) + capx + capx;
        plan_ptr_off_ = (i32 + 1) & ~1ll;
        plan_i32_ = ((plan_ptr_off_ + 4 * capx + (capx + 1) + 2) & ~1ll) + 32;
    }

    r_[0].dev = cfg.dev0;
    r_[1].dev = cfg.dev1;
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaStreamCreateWithFlags(&r_[rk].cs, cudaStreamNonBlocking), "create stream", err) ||
            !ck(cudaStreamCreateWithFlags(&r_[rk].adapt_cs, cudaStreamNonBlocking), "create adapt stream", err) ||
            !ck(cudaEventCreateWithFlags(&r_[rk].commit_done, cudaEventDisableTiming), "create commit event", err) ||
            !ck(cudaEventCreateWithFlags(&r_[rk].adapt_done, cudaEventDisableTiming), "create adapt event", err)) {
            close();
            return false;
        }
        strata::kernels::fused_gr_check();
        int clock_khz = 0;
        if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, r_[rk].dev) == cudaSuccess && clock_khz > 0) {
            r_[rk].clock_khz = (double) clock_khz;
        } else {
            r_[rk].clock_khz = 1500000.0;
        }
        if (profile_every_ > 0) {
            const size_t n_ev = 2u + (size_t) g_.n_layers * kProfLayerEvents + 2u;
            r_[rk].prof_ev.resize(n_ev, nullptr);
            for (size_t i = 0; i < n_ev; ++i) {
                if (!ck(cudaEventCreate(&r_[rk].prof_ev[i]), "create prof event", err)) {
                    close();
                    return false;
                }
            }
        }
    }
    timeout_cycles_ = (unsigned long long) (r_[0].clock_khz * 1000.0 * 15.0);

    if (!init_mailbox(err) || !probe_p2p(err)) {
        close();
        return false;
    }
    if (ne->in_vram() && !p2p_active_) {
        err = "ep2: token_embd sits in GPU 0 VRAM without working P2P (unset STRATA_EMBED_VRAM or free pinned host RAM)";
        close();
        return false;
    }
    auto query_mem = [](int dev, uint64_t& free_out, uint64_t& total_out) {
        OnDevice on(dev);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
            free_out = (uint64_t) fb;
            total_out = (uint64_t) tb;
        } else {
            (void) cudaGetLastError();
            free_out = 0;
            total_out = 0;
        }
    };
    for (int rk = 0; rk < 2; ++rk) {
        query_mem(r_[rk].dev, r_[rk].vram_free_before, r_[rk].vram_total);
    }
    if (!init_weights(wt0, native_dense0, head0, ss0, err)) {
        close();
        return false;
    }
    if (check_mode_ >= 1 && !dropped_native_dense_) {
        if (!verify_split_prefill_parity(wt0, err)) {
            close();
            return false;
        }
    }
    if (!init_decode_state(ss0, err) ||
        !init_workspace(0, ss0, err) ||
        !init_workspace(1, ss0, err)) {
        close();
        return false;
    }

    // Size both GPUs' expert caches from remaining free VRAM after TP weights + decode state + workspace,
    // using exact per-layer slot stride bytes so neither card overshoots its reserve floor.
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.max_blob == 0) {
        err = "ep2: native expert layout not initialized";
        close();
        return false;
    }
    std::vector<uint64_t> layer_slot_bytes((size_t) g.n_layers, 0);
    for (int64_t l = layer_begin_; l < layer_end_; ++l) {
        layer_slot_bytes[(size_t) l] = (uint64_t) ExpertCache::slot_stride((int64_t) lay.blob_bytes(l), 0);
    }
    std::vector<std::pair<int32_t, int32_t>> ranked_local;
    ranked_local.reserve(ranked.size());
    for (const auto& pr : ranked) {
        if (pr.first >= layer_begin_ && pr.first < layer_end_) ranked_local.push_back(pr);
    }
    reserve_mib_ = std::max(cfg.reserve_mib, 256);
    reserve0_extra_ = cfg.reserve0_extra_bytes;
    graph_headroom_[0] = cfg.graph_headroom0_bytes;
    graph_headroom_[1] = cfg.graph_headroom1_bytes;
    const uint64_t res_b = (uint64_t) reserve_mib_ << 20;
    const uint64_t res0_b = []() -> uint64_t {
        const char* v = std::getenv("STRATA_EP2_RESERVE0_MIB");
        if (v && v[0]) return (uint64_t) std::max(std::atoi(v), 128) << 20;
        return 0ull;
    }();
    const uint64_t res1_b = []() -> uint64_t {
        const char* v = std::getenv("STRATA_EP2_RESERVE1_MIB");
        if (v && v[0]) return (uint64_t) std::max(std::atoi(v), 64) << 20;
        return 0ull;
    }();

    auto free_budget_on = [&](int rk) -> uint64_t {
        uint64_t fb = 0, tb = 0;
        query_mem(r_[rk].dev, fb, tb);
        const uint64_t rb = (rk == 0 && res0_b > 0) ? res0_b : ((rk == 1 && res1_b > 0) ? res1_b : res_b);
        const uint64_t keep = rb + graph_headroom_[rk] + (rk == 0 ? reserve0_extra_ : 0ull);
        r_[rk].vram_keep = keep;
        return fb > keep ? (fb - keep) : 0ull;
    };

    const uint64_t budget0 = cache0.valid() ? (uint64_t) cache0.bytes() : free_budget_on(0);
    const uint64_t budget1 = free_budget_on(1);
    const int64_t cap0_slots = cache0.valid() ? cache0.slots() : -1;
    const int64_t cap1_slots = cfg.max_slots_gpu1 > 0 ? cfg.max_slots_gpu1 : -1;
    const Ep2ExpertUnionPlan uplan = ep2_plan_expert_union(
        ranked_local, g.n_layers, g.n_expert, layer_slot_bytes,
        budget0, budget1, cap0_slots, cap1_slots);

    auto open_cache_from_plan = [&](int rank, ExpertCache& ec, const std::vector<int64_t>& counts, int64_t total) -> bool {
        OnDevice on(r_[rank].dev);
        if (ec.valid()) ec.close();
        if (total <= 0) return true;
        std::vector<int64_t> sb;
        sb.reserve((size_t) total);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int64_t b = (int64_t) lay.blob_bytes(l);
            for (int64_t k = 0; k < counts[(size_t) l]; ++k) sb.push_back(b);
        }
        return ec.open_sized(sb, g.n_layers, g.n_expert, err);
    };

    const auto fill_t0 = std::chrono::steady_clock::now();
    if (!open_cache_from_plan(0, cache0, uplan.n0, uplan.cnt0) ||
        !open_cache_from_plan(1, cache1_, uplan.n1, uplan.cnt1)) {
        close();
        return false;
    }

    const char* cost_source = cost_deterministic ? "deterministic" : (cost_from_env ? "env" : "default");
    if (!cost_from_env) {
        double pms0 = 0.0, pms1 = 0.0;
        int64_t probe_layer = -1;
        int probe_slots = 0, probe_evals = 0;
        if (!probe_card_speed(cache0, cache1_, src, pms0, pms1, probe_layer, probe_slots, probe_evals, err)) {
            close();
            return false;
        }
        if (pms0 > 0.0 && pms1 > 0.0) {
            ep2_card_costs_from_ms(pms0, pms1, card_cost_[0], card_cost_[1]);
            cost_source = "probe";
            const double ts0 = ep2_target_share0_from_costs(card_cost_[0], card_cost_[1]);
            std::fprintf(stderr,
                         "strata ep2: card speed probe (%d scattered slots, layer %lld, %d evals): "
                         "CUDA%d=%.2f ms CUDA%d=%.2f ms -> cost=%.2f,%.2f (target hits %.1f%%/%.1f%%)\n",
                         probe_slots, (long long) probe_layer, probe_evals,
                         r_[0].dev, pms0, r_[1].dev, pms1,
                         card_cost_[0], card_cost_[1], ts0 * 100.0, (1.0 - ts0) * 100.0);
        }
    }

    std::vector<std::pair<int32_t, int32_t>> p0, p1;
    const Ep2PlacementSummary psum = ep2_assign_expert_union(uplan, card_cost_[0], card_cost_[1], p0, p1);

    auto fill_cache = [&](int rank, ExpertCache& ec, const std::vector<std::pair<int32_t, int32_t>>& pairs) -> bool {
        OnDevice on(r_[rank].dev);
        if (pairs.empty()) return true;
        for (const auto& pr : pairs) {
            const int32_t slot = ec.admit(pr.first, pr.second);
            if (slot == kNotResident) {
                err = "ep2: expert cache slot exhaustion during fill";
                return false;
            }
            const int64_t nb = (int64_t) lay.blob_bytes(pr.first);
            if ((int64_t) ec.slot_capacity(slot) < nb) {
                err = "ep2: expert cache slot capacity mismatch during fill";
                return false;
            }
            const uint8_t* b = src.blob_stable(pr.first, pr.second);
            if (b == nullptr || !ec.fill_slot_blocking(slot, b, err, nb)) return false;
        }
        const int32_t s0 = ec.slot_of(pairs[0].first, pairs[0].second);
        if (s0 >= 0 && !ec.verify_slot(s0, src.blob_stable(pairs[0].first, pairs[0].second), err,
                                       (int64_t) lay.blob_bytes(pairs[0].first)))
            return false;
        return true;
    };

    if (!fill_cache(0, cache0, p0) || !fill_cache(1, cache1_, p1)) {
        close();
        return false;
    }
    const double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_t0).count();

    const int64_t local_pairs = (layer_end_ - layer_begin_) * g.n_expert;
    const int64_t total_pairs = g.n_layers * g.n_expert;
    host_res_[0].assign((size_t) total_pairs, kNotResident);
    host_res_[1].assign((size_t) total_pairs, kNotResident);
    host_res_union_.assign((size_t) total_pairs, kNotResident);
    slots0_ = 0;
    slots1_ = 0;
    union_resident_ = 0;
    dup_resident_ = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const size_t idx = (size_t) (l * g.n_expert + e);
            const int32_t s0 = cache0.valid() ? cache0.slot_of(l, e) : kNotResident;
            const int32_t s1 = cache1_.valid() ? cache1_.slot_of(l, e) : kNotResident;
            host_res_[0][idx] = s0;
            host_res_[1][idx] = s1;
            if (s0 >= 0) ++slots0_;
            if (s1 >= 0) ++slots1_;
            if (s0 >= 0 && s1 >= 0) ++dup_resident_;
            if (s0 >= 0 || s1 >= 0) {
                host_res_union_[idx] = 1;
                ++union_resident_;
            }
        }
    }
    r_[0].vram_cache = cache0.valid() ? (uint64_t) cache0.bytes() : 0ull;
    r_[1].vram_cache = cache1_.valid() ? (uint64_t) cache1_.bytes() : 0ull;

    auto bind_cache = [&](int rank, const ExpertCache& ec) -> bool {
        OnDevice on(r_[rank].dev);
        r_[rank].cache_base = ec.valid() ? ec.device_slot(0) : nullptr;
        r_[rank].slot_off_h = ec.valid() ? ec.slot_offsets() : nullptr;
        r_[rank].n_slots = ec.valid() ? ec.slots() : 0;
        r_[rank].blob_max = (int64_t) lay.max_blob;
        if (!ck(cudaMalloc((void**) &r_[rank].d_res, (size_t) total_pairs * sizeof(int32_t)), "d_res", err) ||
            !ck(cudaMemcpy(r_[rank].d_res, host_res_[rank].data(), (size_t) total_pairs * sizeof(int32_t),
                           cudaMemcpyHostToDevice), "upload d_res", err))
            return false;
        r_[rank].vram_ws += (uint64_t) total_pairs * sizeof(int32_t);
        const int miss_rk = miss_r1_ ? 1 : 0;
        if (rank == miss_rk) {
            if (!ck(cudaMalloc((void**) &r_[miss_rk].d_res_union, (size_t) total_pairs * sizeof(int32_t)), "d_res_union", err) ||
                !ck(cudaMemcpy(r_[miss_rk].d_res_union, host_res_union_.data(), (size_t) total_pairs * sizeof(int32_t),
                               cudaMemcpyHostToDevice), "upload d_res_union", err))
                return false;
            r_[miss_rk].vram_ws += (uint64_t) total_pairs * sizeof(int32_t);
        }
        if (r_[rank].slot_off_h != nullptr && r_[rank].n_slots > 0) {
            const size_t bytes = (size_t) (r_[rank].n_slots + 1) * sizeof(unsigned long long);
            if (!ck(cudaMalloc((void**) &r_[rank].slot_off_d, bytes), "slot_off_d", err) ||
                !ck(cudaMemcpy(r_[rank].slot_off_d, r_[rank].slot_off_h, bytes, cudaMemcpyHostToDevice),
                    "upload slot_off_d", err))
                return false;
            r_[rank].vram_ws += (uint64_t) bytes;
        }
        return true;
    };
    if (!bind_cache(0, cache0) || !bind_cache(1, cache1_)) {
        close();
        return false;
    }

    profile_rank_.assign((size_t) total_pairs, (int32_t) total_pairs);
    for (size_t i = 0; i < ranked.size(); ++i) {
        const int32_t l = ranked[i].first;
        const int32_t e = ranked[i].second;
        if (l >= 0 && l < g.n_layers && e >= 0 && e < g.n_expert) {
            const size_t idx = (size_t) (l * g.n_expert + e);
            if (profile_rank_[idx] == (int32_t) total_pairs) profile_rank_[idx] = (int32_t) i;
        }
    }
    adapt_usage_.assign((size_t) total_pairs, 0.0f);
    adapt_load_[0].assign((size_t) g.n_layers, 0.0f);
    adapt_load_[1].assign((size_t) g.n_layers, 0.0f);
    adapt_active_.assign((size_t) total_pairs, 0);
    if (adapt_enabled_) {
        const size_t res_bytes = (size_t) total_pairs * sizeof(int32_t);
        if (!ck(cudaHostAlloc((void**) &h_res_stage_[0], res_bytes, cudaHostAllocPortable), "h_res_stage0", err) ||
            !ck(cudaHostAlloc((void**) &h_res_stage_[1], res_bytes, cudaHostAllocPortable), "h_res_stage1", err) ||
            !ck(cudaHostAlloc((void**) &h_res_union_stage_, res_bytes, cudaHostAllocPortable), "h_res_union_stage", err)) {
            close();
            return false;
        }
    }

    active_ = true;
    std::fprintf(stderr,
                 "strata ep2: TP=2 + EP=2 active on CUDA%d + CUDA%d (L[%lld,%lld), GDN %s %lldK/%lldV+%lldK/%lldV, QSA 8Q/1KV%s, "
                 "shexp %lld+%lld, hc=%s, head %d+%d rows%s, wt_arena %lld+%lld MiB%s, transport=%s %.1f us/AR, "
                 "experts GPU%d=%lld GPU%d=%lld union=%lld/%lld adapt=%s%s in %.1f s)\n",
                 r_[0].dev, r_[1].dev, (long long) layer_begin_, (long long) layer_end_, gdn_grouped_ ? "grouped" : "tiled",
                 (long long) g_rank_[0].ssm_k_heads, (long long) g_rank_[0].ssm_v_heads,
                 (long long) g_rank_[1].ssm_k_heads, (long long) g_rank_[1].ssm_v_heads,
                 idx_r1_ ? (miss_r1_ ? " (idx=r1,miss=r1)" : " (idx=r1)") : (miss_r1_ ? " (miss=r1)" : ""),
                 (long long) shexp_ff_[0], (long long) shexp_ff_[1],
                 hc_split_active_ ? "Q8_0-split" : (hc_fast_active_ ? "Q8_0-fast" : (hc_q8_active_ ? "Q8_0" : "BF16")),
                 r_[0].head.rows, r_[1].head.rows,
                 head0.is_split() ? " (split)" : "",
                 (long long) (r_[0].vram_weights >> 20), (long long) (r_[1].vram_weights >> 20),
                 dropped_native_dense_ ? " [1-card dense dropped]" : "",
                 p2p_active_ ? "P2P" : "mapped-host", probe_us_,
                 r_[0].dev, (long long) slots0_, r_[1].dev, (long long) slots1_,
                 (long long) union_resident_, (long long) local_pairs,
                 adapt_enabled_ ? "on" : "off",
                 stamps_every_ > 0 ? " stamps=on" : "", fill_s);
    std::fprintf(stderr,
                 "strata ep2: placement (source=%s, cost=%.2f,%.2f, target_hits=%.1f%%/%.1f%%, "
                 "expected_hits=%.1f%%/%.1f%%, expected_time_ratio=%.2f, "
                 "GPU%d=%lld GPU%d=%lld union=%lld/%lld dup=%lld)\n",
                 cost_source, psum.cost0, psum.cost1,
                 psum.target_share0 * 100.0, (1.0 - psum.target_share0) * 100.0,
                 psum.expected_share0 * 100.0, (1.0 - psum.expected_share0) * 100.0,
                 psum.expected_time_ratio,
                 r_[0].dev, (long long) slots0_, r_[1].dev, (long long) slots1_,
                 (long long) union_resident_, (long long) total_pairs, (long long) dup_resident_);
    print_vram_budget("init");
    return true;
}

bool Ep2Decode::init_mailbox(std::string& err) {
    const int d0 = r_[0].dev, d1 = r_[1].dev;
    const size_t T = (size_t) max_t_;
    const size_t N = (size_t) g_.n_embd;
    const size_t K = (size_t) g_.n_expert_used;
    const size_t pos_elems = T * (size_t) (g_half_.n_head + g_half_.n_head_kv + g_half_.idx_q_heads);

    bool ok =
        alloc_mapped_portable(T * 4, d0, d1, (void**) &h_tok_, (void**) &r_[0].m_tok, (void**) &r_[1].m_tok, "m_tok", err) &&
        alloc_mapped_portable(T * strata::kernels::kStepCount * 4, d0, d1, (void**) &h_step_, (void**) &r_[0].m_step, (void**) &r_[1].m_step, "m_step", err) &&
        alloc_mapped_portable(pos_elems * 4, d0, d1, (void**) &h_pos_, (void**) &r_[0].m_pos, (void**) &r_[1].m_pos, "m_pos", err) &&
        alloc_mapped_portable((2 + T) * 4 + 16, d0, d1, (void**) &h_commit_, (void**) &r_[0].m_commit, (void**) &r_[1].m_commit, "m_commit", err) &&
        alloc_mapped_portable(T * N * 4, d0, d1, (void**) &h_ple_, (void**) &r_[0].m_ple, (void**) &r_[1].m_ple, "m_ple", err) &&
        alloc_mapped_portable(64, d0, d1, (void**) &h_ple_ready_, (void**) &r_[0].m_ple_ready, (void**) &r_[1].m_ple_ready, "m_ple_ready", err) &&
        alloc_mapped_portable(64, d0, d1, (void**) &h_prof_go_, (void**) &r_[0].m_prof_go, (void**) &r_[1].m_prof_go, "m_prof_go", err) &&
        alloc_mapped_portable(T * 4 + 16, d0, d1, (void**) &h_out_, (void**) &r_[0].m_out, (void**) &r_[1].m_out, "m_out", err) &&
        alloc_mapped_portable(T * N * 4, d0, d1, (void**) &h_x_, (void**) &r_[0].m_x, (void**) &r_[1].m_x, "m_x", err) &&
        alloc_mapped_portable(T * K * 4, d0, d1, (void**) &h_ids_, (void**) &r_[0].m_ids, (void**) &r_[1].m_ids, "m_ids", err) &&
        alloc_mapped_portable(64, d0, d1, (void**) &h_miss_layer_, (void**) &r_[0].m_miss_layer, (void**) &r_[1].m_miss_layer, "m_miss_layer", err) &&
        alloc_mapped_portable(64, d0, d1, (void**) &h_miss_seq_, (void**) &r_[0].m_miss_seq, (void**) &r_[1].m_miss_seq, "m_miss_seq", err) &&
        alloc_mapped_portable(64, d0, d1, (void**) &h_miss_ack_, (void**) &r_[0].m_miss_ack, (void**) &r_[1].m_miss_ack, "m_miss_ack", err) &&
        alloc_mapped_portable(T * K * N * 4, d0, d1, (void**) &h_ymiss_, (void**) &r_[0].m_ymiss, (void**) &r_[1].m_ymiss, "m_ymiss", err) &&
        alloc_mapped_portable(64, d0, d1, (void**) &h_win_done_, (void**) &r_[0].m_win_done, (void**) &r_[1].m_win_done, "m_win_done", err) &&
        alloc_mapped_portable(64, d0, d1, (void**) &h_err_, (void**) &r_[0].m_err, (void**) &r_[1].m_err, "m_err", err) &&
        alloc_mapped_portable((size_t) g_.n_layers * T * K * 4, d0, d1, (void**) &h_all_ids_, (void**) &r_[0].m_all_ids, (void**) &r_[1].m_all_ids, "m_all_ids", err);
    if (!ok) return false;
    if (idx_r1_ && nQ_local_ > 0) {
        const size_t sel_b = (size_t) nQ_local_ * (size_t) max_t_ * (size_t) cap_ * sizeof(int32_t);
        if (!alloc_mapped_portable(sel_b, d0, d1, (void**) &h_sel_mbox_, (void**) &r_[0].m_sel_buf, (void**) &r_[1].m_sel_buf, "m_sel_buf", err) ||
            !alloc_mapped_portable(16 * sizeof(uint32_t), d0, d1, (void**) &h_sel_flag_, (void**) &r_[0].m_sel_flag, (void**) &r_[1].m_sel_flag, "m_sel_flag", err))
            return false;
    }

    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        void* p = nullptr;
        if (!alloc_owned(r_[rk].dev, r_[rk].owned_allocs, 64, &p, "ep2 counters", err)) return false;
        if (!ck(cudaMemset(p, 0, 64), "zero ep2 counters", err)) return false;
        auto* u = static_cast<uint32_t*>(p);
        r_[rk].d_win_gen = u + 0;
        r_[rk].d_miss_seq = u + 1;
        r_[rk].d_has_miss = u + 2;
        r_[rk].d_hit_count = reinterpret_cast<unsigned long long*>(u + 4);
        r_[rk].d_miss_layers = reinterpret_cast<unsigned long long*>(u + 6);
        r_[rk].d_group_count = reinterpret_cast<unsigned long long*>(u + 8);
    }
    return true;
}

bool Ep2Decode::probe_p2p(std::string& err) {
    const int d0 = r_[0].dev, d1 = r_[1].dev;
    const size_t stride = (size_t) max_t_ * (size_t) g_.n_embd;
    const size_t buf_bytes = 2 * stride * sizeof(float);
    const bool force_host = ep2_env_on(std::getenv("STRATA_EP2_HOST_MBOX"));

    bool p2p_ok = false;
    if (!force_host) {
        int a01 = 0, a10 = 0;
        cudaDeviceCanAccessPeer(&a01, d0, d1);
        cudaDeviceCanAccessPeer(&a10, d1, d0);
        if (a01 && a10) {
            cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
            {
                OnDevice on0(d0);
                e0 = cudaDeviceEnablePeerAccess(d1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e0 = cudaSuccess; }
            }
            {
                OnDevice on1(d1);
                e1 = cudaDeviceEnablePeerAccess(d0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e1 = cudaSuccess; }
            }
            p2p_ok = (e0 == cudaSuccess && e1 == cudaSuccess);
        }
    }

    auto bind_host_mailbox = [&]() -> bool {
        void *d0_b0 = nullptr, *d1_b0 = nullptr, *d0_b1 = nullptr, *d1_b1 = nullptr;
        void *d0_f0 = nullptr, *d1_f0 = nullptr, *d0_f1 = nullptr, *d1_f1 = nullptr;
        void *d0_hv = nullptr, *d1_hv = nullptr, *d0_hi = nullptr, *d1_hi = nullptr, *d0_hf = nullptr, *d1_hf = nullptr;
        if (!alloc_mapped_portable(buf_bytes, d0, d1, (void**) &h_mbox_buf_[0], &d0_b0, &d1_b0, "host mbox0", err) ||
            !alloc_mapped_portable(buf_bytes, d0, d1, (void**) &h_mbox_buf_[1], &d0_b1, &d1_b1, "host mbox1", err) ||
            !alloc_mapped_portable(64, d0, d1, (void**) &h_mbox_flag_[0], &d0_f0, &d1_f0, "host flag0", err) ||
            !alloc_mapped_portable(64, d0, d1, (void**) &h_mbox_flag_[1], &d0_f1, &d1_f1, "host flag1", err) ||
            !alloc_mapped_portable((size_t) max_t_ * sizeof(float) + 16, d0, d1, (void**) &h_head_val_, &d0_hv, &d1_hv, "host head val", err) ||
            !alloc_mapped_portable((size_t) max_t_ * sizeof(int32_t) + 16, d0, d1, (void**) &h_head_idx_, &d0_hi, &d1_hi, "host head idx", err) ||
            !alloc_mapped_portable(64, d0, d1, (void**) &h_head_flag_, &d0_hf, &d1_hf, "host head flag", err))
            return false;
        r_[0].mbox_local_buf = static_cast<float*>(d0_b0);
        r_[0].mbox_peer_buf = static_cast<float*>(d0_b1);
        r_[0].mbox_local_flag = static_cast<uint32_t*>(d0_f0);
        r_[0].mbox_peer_flag = static_cast<uint32_t*>(d0_f1);
        r_[1].mbox_local_buf = static_cast<float*>(d1_b1);
        r_[1].mbox_peer_buf = static_cast<float*>(d1_b0);
        r_[1].mbox_local_flag = static_cast<uint32_t*>(d1_f1);
        r_[1].mbox_peer_flag = static_cast<uint32_t*>(d1_f0);
        r_[0].head_local_val = static_cast<float*>(d0_hv);
        r_[0].head_local_idx = static_cast<int32_t*>(d0_hi);
        r_[0].head_local_flag = static_cast<uint32_t*>(d0_hf);
        r_[1].head_peer_val = static_cast<float*>(d1_hv);
        r_[1].head_peer_idx = static_cast<int32_t*>(d1_hi);
        r_[1].head_peer_flag = static_cast<uint32_t*>(d1_hf);
        p2p_active_ = false;
        return true;
    };

    auto run_probe = [&](double& out_us) -> bool {
        const int N = (int) g_.n_embd;
        std::vector<float> a(N), b(N), got0(N), got1(N);
        for (int i = 0; i < N; ++i) {
            a[i] = 1.0f + 0.001f * (float) (i % 97);
            b[i] = -0.5f + 0.002f * (float) ((i * 13) % 89);
        }
        float *dx0 = nullptr, *dx1 = nullptr;
        {
            OnDevice on0(d0);
            if (cudaMalloc((void**) &dx0, (size_t) N * 4) != cudaSuccess) return false;
            cudaMemcpy(dx0, a.data(), (size_t) N * 4, cudaMemcpyHostToDevice);
        }
        {
            OnDevice on1(d1);
            if (cudaMalloc((void**) &dx1, (size_t) N * 4) != cudaSuccess) { OnDevice on0(d0); cudaFree(dx0); return false; }
            cudaMemcpy(dx1, b.data(), (size_t) N * 4, cudaMemcpyHostToDevice);
        }
        *(volatile uint32_t*) h_err_ = 0u;
        store_fence();
        const unsigned long long probe_to = timeout_cycles_ / 5ull;   // ~3 s max for startup probe
        {
            OnDevice on0(d0);
            strata::kernels::ep2_window_prologue(r_[0].d_win_gen, r_[0].d_miss_seq, r_[0].d_has_miss, r_[0].cs);
            strata::kernels::ep2_allreduce_f32(dx0, N, r_[0].mbox_peer_buf, r_[0].mbox_local_buf, (int) stride,
                                               r_[0].mbox_peer_flag, r_[0].mbox_local_flag, r_[0].m_err,
                                               r_[0].d_win_gen, 0u, 0, probe_to, r_[0].cs);
        }
        {
            OnDevice on1(d1);
            strata::kernels::ep2_window_prologue(r_[1].d_win_gen, r_[1].d_miss_seq, r_[1].d_has_miss, r_[1].cs);
            strata::kernels::ep2_allreduce_f32(dx1, N, r_[1].mbox_peer_buf, r_[1].mbox_local_buf, (int) stride,
                                               r_[1].mbox_peer_flag, r_[1].mbox_local_flag, r_[1].m_err,
                                               r_[1].d_win_gen, 0u, 1, probe_to, r_[1].cs);
        }
        cudaError_t s0 = cudaSuccess, s1 = cudaSuccess;
        { OnDevice on0(d0); s0 = cudaStreamSynchronize(r_[0].cs); }
        { OnDevice on1(d1); s1 = cudaStreamSynchronize(r_[1].cs); }
        bool exact = (s0 == cudaSuccess && s1 == cudaSuccess && *(volatile uint32_t*) h_err_ == 0u);
        if (exact) {
            { OnDevice on0(d0); cudaMemcpy(got0.data(), dx0, (size_t) N * 4, cudaMemcpyDeviceToHost); }
            { OnDevice on1(d1); cudaMemcpy(got1.data(), dx1, (size_t) N * 4, cudaMemcpyDeviceToHost); }
            for (int i = 0; i < N; ++i) {
                const float exp_v = a[i] + b[i];
                if (std::memcmp(&got0[i], &exp_v, 4) != 0 || std::memcmp(&got1[i], &exp_v, 4) != 0) {
                    exact = false;
                    break;
                }
            }
        }
        if (exact) {
            constexpr int kReps = 40;
            const auto t0 = std::chrono::steady_clock::now();
            {
                OnDevice on0(d0);
                for (int s = 0; s < kReps; ++s)
                    strata::kernels::ep2_allreduce_f32(dx0, N, r_[0].mbox_peer_buf, r_[0].mbox_local_buf, (int) stride,
                                                       r_[0].mbox_peer_flag, r_[0].mbox_local_flag, r_[0].m_err,
                                                       r_[0].d_win_gen, (uint32_t) (s + 1), 0, probe_to, r_[0].cs);
                (void) cudaStreamQuery(r_[0].cs);
            }
            {
                OnDevice on1(d1);
                for (int s = 0; s < kReps; ++s)
                    strata::kernels::ep2_allreduce_f32(dx1, N, r_[1].mbox_peer_buf, r_[1].mbox_local_buf, (int) stride,
                                                       r_[1].mbox_peer_flag, r_[1].mbox_local_flag, r_[1].m_err,
                                                       r_[1].d_win_gen, (uint32_t) (s + 1), 1, probe_to, r_[1].cs);
                (void) cudaStreamQuery(r_[1].cs);
            }
            { OnDevice on0(d0); s0 = cudaStreamSynchronize(r_[0].cs); }
            { OnDevice on1(d1); s1 = cudaStreamSynchronize(r_[1].cs); }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (s0 != cudaSuccess || s1 != cudaSuccess || *(volatile uint32_t*) h_err_ != 0u) {
                exact = false;
            } else {
                { OnDevice on0(d0); cudaMemcpy(got0.data(), dx0, (size_t) N * 4, cudaMemcpyDeviceToHost); }
                { OnDevice on1(d1); cudaMemcpy(got1.data(), dx1, (size_t) N * 4, cudaMemcpyDeviceToHost); }
                for (int i = 0; i < N; ++i) {
                    const float exp_v = std::ldexp(a[i] + b[i], kReps);
                    if (std::memcmp(&got0[i], &exp_v, 4) != 0 || std::memcmp(&got1[i], &exp_v, 4) != 0) {
                        exact = false;
                        break;
                    }
                }
                if (exact) out_us = us / (double) kReps;
            }
        }
        { OnDevice on0(d0); cudaFree(dx0); }
        { OnDevice on1(d1); cudaFree(dx1); }
        return exact;
    };

    if (p2p_ok) {
        void *b0 = nullptr, *b1 = nullptr, *f0 = nullptr, *f1 = nullptr;
        void *hv0 = nullptr, *hi0 = nullptr, *hf0 = nullptr;
        const bool alloc_ok =
            alloc_owned(d0, r_[0].owned_allocs, buf_bytes, &b0, "p2p mbox0", err) &&
            alloc_owned(d0, r_[0].owned_allocs, 64, &f0, "p2p flag0", err) &&
            alloc_owned(d0, r_[0].owned_allocs, (size_t) max_t_ * sizeof(float) + 16, &hv0, "p2p head val0", err) &&
            alloc_owned(d0, r_[0].owned_allocs, (size_t) max_t_ * sizeof(int32_t) + 16, &hi0, "p2p head idx0", err) &&
            alloc_owned(d0, r_[0].owned_allocs, 64, &hf0, "p2p head flag0", err) &&
            alloc_owned(d1, r_[1].owned_allocs, buf_bytes, &b1, "p2p mbox1", err) &&
            alloc_owned(d1, r_[1].owned_allocs, 64, &f1, "p2p flag1", err);
        if (alloc_ok) {
            { OnDevice on0(d0); cudaMemset(f0, 0, 64); cudaMemset(hf0, 0, 64); }
            { OnDevice on1(d1); cudaMemset(f1, 0, 64); }
            r_[0].mbox_local_buf = static_cast<float*>(b0);
            r_[0].mbox_local_flag = static_cast<uint32_t*>(f0);
            r_[0].mbox_peer_buf = static_cast<float*>(b1);
            r_[0].mbox_peer_flag = static_cast<uint32_t*>(f1);
            r_[1].mbox_local_buf = static_cast<float*>(b1);
            r_[1].mbox_local_flag = static_cast<uint32_t*>(f1);
            r_[1].mbox_peer_buf = static_cast<float*>(b0);
            r_[1].mbox_peer_flag = static_cast<uint32_t*>(f0);
            r_[0].head_local_val = static_cast<float*>(hv0);
            r_[0].head_local_idx = static_cast<int32_t*>(hi0);
            r_[0].head_local_flag = static_cast<uint32_t*>(hf0);
            r_[1].head_peer_val = static_cast<float*>(hv0);
            r_[1].head_peer_idx = static_cast<int32_t*>(hi0);
            r_[1].head_peer_flag = static_cast<uint32_t*>(hf0);

            const bool probe_forced_fail = ep2_env_on(std::getenv("STRATA_EP2_PROBE_FAIL"));   // debug: act as if the P2P probe failed
            if (!probe_forced_fail && run_probe(probe_us_)) {
                p2p_active_ = true;
                std::fprintf(stderr, "strata ep2: P2P allreduce probe OK (CUDA%d <-> CUDA%d, 8192 B, %.1f us/AR, bit-exact)\n",
                             d0, d1, probe_us_);
                return true;
            }
            std::fprintf(stderr, "strata ep2: P2P allreduce probe failed, falling back to portable mapped host mailbox\n");
        }
    }

    if (!bind_host_mailbox()) return false;
    if (!run_probe(probe_us_)) {
        err = "ep2: mapped-host allreduce probe failed";
        return false;
    }
    std::fprintf(stderr, "strata ep2: mapped-host allreduce probe OK (CUDA%d <-> CUDA%d, 8192 B, %.1f us/AR, bit-exact)\n",
                 d0, d1, probe_us_);
    return true;
}

bool Ep2Decode::probe_card_speed(ExpertCache& cache0, ExpertCache& cache1, ExpertSource& src,
                                 double& ms0_out, double& ms1_out, int64_t& probe_layer_out,
                                 int& probe_slots_out, int& probe_evals_out, std::string& err) {
    ms0_out = 0.0;
    ms1_out = 0.0;
    probe_layer_out = -1;
    probe_slots_out = 0;
    probe_evals_out = 0;
    if (!cache0.valid() || !cache1.valid() || cache0.slots() < 4 || cache1.slots() < 4) return true;

    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || (int64_t) lay.fmt.size() < g_.n_layers) return true;

    int64_t probe_layer = -1;
    size_t blob_b = SIZE_MAX;
    const uint8_t* blob = nullptr;
    for (int64_t l = layer_begin_; l < layer_end_; ++l) {
        const size_t b = (size_t) lay.blob_bytes(l);
        if (b == 0 || b >= blob_b) continue;
        const uint8_t* p = src.blob_stable(l, 0);
        if (p == nullptr) continue;
        probe_layer = l;
        blob_b = b;
        blob = p;
    }
    if (probe_layer < 0 || blob == nullptr) return true;

    constexpr int kWantSlots = 64;
    constexpr int kTimedPasses = 2;
    ExpertCache* caches[2] = {&cache0, &cache1};
    std::vector<int32_t> slots[2];
    slots[0] = ep2_select_probe_slots(cache0.slots(), kWantSlots);
    slots[1] = ep2_select_probe_slots(cache1.slots(), kWantSlots);
    const int n_probe = std::min((int) slots[0].size(), (int) slots[1].size());
    const int G = std::min(4, std::min(n_probe, (int) (max_t_ * g_.n_expert_used)));
    const int n_batches = (G > 0) ? (n_probe / G) : 0;
    if (G <= 0 || n_batches <= 0) return true;
    const int n_used = n_batches * G;
    for (int rk = 0; rk < 2; ++rk) {
        for (int i = 0; i < n_used; ++i) {
            if (caches[rk]->slot_capacity(slots[rk][(size_t) i]) < blob_b) return true;
        }
    }

    const int ptr_off = ((4 + (G + 1) + 2 * G) + 1) & ~1;
    const int batch_i32 = (ptr_off + 2 * G + 1) & ~1;
    const size_t plan_bytes = (size_t) n_batches * (size_t) batch_i32 * sizeof(int32_t);

    int32_t* d_plans[2] = {nullptr, nullptr};
    cudaEvent_t ev_s[2] = {nullptr, nullptr};
    cudaEvent_t ev_e[2] = {nullptr, nullptr};
    struct Cleanup {
        int dev[2];
        int32_t** plans;
        cudaEvent_t* es;
        cudaEvent_t* ee;
        ~Cleanup() {
            for (int rk = 0; rk < 2; ++rk) {
                OnDevice on(dev[rk]);
                if (ee[rk]) cudaEventDestroy(ee[rk]);
                if (es[rk]) cudaEventDestroy(es[rk]);
                if (plans[rk]) cudaFree(plans[rk]);
            }
        }
    } cleanup{{r_[0].dev, r_[1].dev}, d_plans, ev_s, ev_e};

    std::vector<float> hx((size_t) g_.n_embd, 0.0f);
    for (int64_t i = 0; i < g_.n_embd; ++i) hx[(size_t) i] = (float) ((i % 17) - 8) * 0.05f;
    std::vector<int32_t> h_plans((size_t) n_batches * (size_t) batch_i32, 0);

    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaMalloc((void**) &d_plans[rk], plan_bytes), "probe_card_speed plans", err) ||
            !ck(cudaEventCreate(&ev_s[rk]), "probe_card_speed ev_s", err) ||
            !ck(cudaEventCreate(&ev_e[rk]), "probe_card_speed ev_e", err))
            return false;

        std::fill(h_plans.begin(), h_plans.end(), 0);
        for (int b = 0; b < n_batches; ++b) {
            int32_t* pl = h_plans.data() + (size_t) b * (size_t) batch_i32;
            pl[0] = G;
            pl[1] = G;
            pl[2] = 0;
            int32_t* start = pl + 4;
            int32_t* dst = start + (G + 1);
            int32_t* tok = dst + G;
            for (int j = 0; j < G; ++j) {
                start[j] = j;
                dst[j] = j;
                tok[j] = 0;
                const unsigned long long addr = (unsigned long long) caches[rk]->device_slot(slots[rk][(size_t) (b * G + j)]);
                std::memcpy(pl + ptr_off + 2 * j, &addr, sizeof(addr));
            }
            start[G] = G;
        }
        if (!ck(cudaMemcpyAsync(d_plans[rk], h_plans.data(), plan_bytes, cudaMemcpyHostToDevice, r_[rk].cs),
                "probe_card_speed upload plans", err) ||
            !ck(cudaMemcpyAsync(r_[rk].mixed, hx.data(), (size_t) g_.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, r_[rk].cs),
                "probe_card_speed upload x", err))
            return false;
        strata::kernels::quantize_q8_1_rows(r_[rk].mixed, 1, g_.n_embd, r_[rk].nat_xq, r_[rk].cs);

        uint8_t* dst0 = caches[rk]->device_slot(slots[rk][0]);
        if (!ck(cudaMemcpyAsync(dst0, blob, blob_b, cudaMemcpyHostToDevice, r_[rk].cs),
                "probe_card_speed h2d blob", err))
            return false;
        for (int i = 1; i < n_used; ++i) {
            uint8_t* dst_i = caches[rk]->device_slot(slots[rk][(size_t) i]);
            if (!ck(cudaMemcpyAsync(dst_i, dst0, blob_b, cudaMemcpyDeviceToDevice, r_[rk].cs),
                    "probe_card_speed d2d blob", err))
                return false;
        }
    }

    const auto& f = lay.fmt[(size_t) probe_layer];
    auto launch_pass = [&](int rk) {
        auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (f.had_d) {
            L.had_block = f.had_block;
            L.d_signs = r_[rk].had_sh;
        }
        for (int b = 0; b < n_batches; ++b) {
            const int32_t* pl = d_plans[rk] + (size_t) b * (size_t) batch_i32;
            const int32_t* p_counts = pl;
            const int32_t* p_start = pl + 4;
            const int32_t* p_dst = p_start + (G + 1);
            const int32_t* p_tok = p_dst + G;
            const unsigned long long* p_ptr = reinterpret_cast<const unsigned long long*>(pl + ptr_off);
            strata::kernels::native_expert_grouped(L, p_ptr, p_start, p_counts, p_dst, p_tok, G, G,
                                                   r_[rk].nat_xq, r_[rk].hit_scratch, r_[rk].hit_out, r_[rk].cs);
        }
    };

    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        launch_pass(rk);
        (void) cudaStreamQuery(r_[rk].cs);
    }
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaStreamSynchronize(r_[rk].cs), "probe_card_speed warmup sync", err)) return false;
    }

    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaEventRecord(ev_s[rk], r_[rk].cs), "probe_card_speed start", err)) return false;
        for (int p = 0; p < kTimedPasses; ++p) launch_pass(rk);
        if (!ck(cudaEventRecord(ev_e[rk], r_[rk].cs), "probe_card_speed stop", err)) return false;
        (void) cudaStreamQuery(r_[rk].cs);
    }

    float fms[2] = {0.0f, 0.0f};
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaStreamSynchronize(r_[rk].cs), "probe_card_speed timed sync", err) ||
            !ck(cudaEventElapsedTime(&fms[rk], ev_s[rk], ev_e[rk]), "probe_card_speed elapsed", err))
            return false;
    }

    ms0_out = (double) fms[0];
    ms1_out = (double) fms[1];
    probe_layer_out = probe_layer;
    probe_slots_out = n_used;
    probe_evals_out = kTimedPasses * n_used;
    return true;
}

bool Ep2Decode::validate_weights(const WeightTable& wt0, const NativeHead& head0, const SessionState& ss0,
                                 std::string& err) const {
    std::vector<std::string> problems;

    if (is_first_stage_ && native_embed() == nullptr) problems.push_back("token_embd.weight (NativeEmbed not loaded)");
    if (is_last_stage_) {
        if (!head0.loaded() || head0.weights() == nullptr || head0.row_bytes() == 0) {
            problems.push_back("output.weight (NativeHead not loaded)");
        } else if (!strata::kernels::native_mmvq_supported(head0.type())) {
            problems.push_back("output.weight (unsupported native head type " + std::to_string(head0.type()) + ")");
        }
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.max_blob == 0) {
        problems.push_back("blk.*.ffn_*_exps.weight (native expert layout not initialized)");
    }

    const std::vector<Ep2WeightSpec> specs = ep2_required_weights(g_, ple_enabled_, layer_begin_, layer_end_, is_last_stage_);
    for (const Ep2WeightSpec& spec : specs) {
        const WeightRef* w = wt0.find(spec.name);
        if (w == nullptr) {
            problems.push_back(spec.name + " (missing)");
            continue;
        }
        switch (spec.kind) {
            case Ep2WeightKind::F32:
            case Ep2WeightKind::Bf16:
            case Ep2WeightKind::PleF16:
                if (w->data == nullptr || w->bytes == 0) problems.push_back(spec.name + " (no device data)");
                break;
            case Ep2WeightKind::NativeQuant:
                if (w->native_data == nullptr || w->native_type < 0) {
                    problems.push_back(spec.name + " (no native_data)");
                } else if (!strata::kernels::native_mmvq_supported(w->native_type)) {
                    problems.push_back(spec.name + " (unsupported native_type " + std::to_string(w->native_type) + ")");
                } else if (w->native_type == 8) {
                    const int8_t* pqs = nullptr;
                    if (strata::kernels::native_q8_0_packed_lookup(w->native_data, &pqs, nullptr, nullptr, nullptr) &&
                        static_cast<const void*>(pqs) == w->native_data) {
                        problems.push_back(spec.name + " (Q8_0 packed in-place; unset STRATA_Q8_INPLACE)");
                    }
                }
                break;
            case Ep2WeightKind::HcProj:
                if (w->hc_q8 == nullptr && w->data == nullptr) {
                    problems.push_back(spec.name + " (no hc_q8 or data)");
                } else if (w->hc_q8 != nullptr && (w->ne0 <= 0 || (w->ne0 % 32) != 0 || w->ne1 <= 0)) {
                    problems.push_back(spec.name + " (invalid hc_q8 shape)");
                } else if (w->hc_q8 == nullptr && w->q8_scale != nullptr &&
                           (w->elements <= 0 || (w->elements % 32) != 0)) {
                    problems.push_back(spec.name + " (invalid q8_scale shape)");
                } else if (w->hc_q8 == nullptr && w->q8_scale == nullptr && w->bytes == 0) {
                    problems.push_back(spec.name + " (zero bytes)");
                }
                break;
            case Ep2WeightKind::HcInject:
                if (w->hc_q8 == nullptr && w->data == nullptr) {
                    problems.push_back(spec.name + " (no hc_q8 or data)");
                } else if (w->hc_q8 != nullptr && (w->ne0 <= 0 || (w->ne0 % 32) != 0 || w->ne1 <= 0)) {
                    problems.push_back(spec.name + " (invalid hc_q8 shape)");
                } else if (w->hc_q8 == nullptr && w->bytes == 0) {
                    problems.push_back(spec.name + " (zero bytes)");
                }
                break;
            case Ep2WeightKind::PleKey: {
                const bool has_bf16 = ss0.ple.w.key_bf16 != nullptr && w->bytes > 0;
                const bool has_s2 = ss0.ple.w.key_codes != nullptr && ss0.ple.w.key_scales != nullptr && w->bytes > 0;
                const bool has_nat = ss0.ple.w.key_native_data != nullptr && w->native_bytes > 0 &&
                                     strata::kernels::native_mmvq_supported(ss0.ple.w.key_native_type);
                if (!has_bf16 && !has_s2 && !has_nat) {
                    problems.push_back(spec.name + " (no active PLE key projection in ss0.ple.w)");
                }
                break;
            }
        }
    }

    auto check_hc_pair = [&](const std::string& dn, const std::string& un) {
        const WeightRef* wd = wt0.find(dn);
        const WeightRef* wu = wt0.find(un);
        if (!wd || !wu) return;
        const bool q8_mismatch = (wd->hc_q8 != nullptr) != (wu->hc_q8 != nullptr);
        if (q8_mismatch && (wd->data == nullptr || wu->data == nullptr)) {
            problems.push_back(dn + " / " + un + " (mismatched hc_q8 without bf16 fallback)");
        }
    };
    for (int64_t l = layer_begin_; l < layer_end_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        check_hc_pair(p + "hc_attn_down.weight", p + "hc_attn_up.weight");
        check_hc_pair(p + "hc_ffn_down.weight", p + "hc_ffn_up.weight");
    }
    if (is_last_stage_) check_hc_pair("output_hc_down.weight", "output_hc_up.weight");

    if (ple_enabled_) {
        if (ss0.ple.w.value_bf16 == nullptr) problems.push_back("ss0.ple.w.value_bf16 (null)");
        if (ss0.ple.w.norm_key == nullptr) problems.push_back("ss0.ple.w.norm_key (null)");
        if (ss0.ple.w.norm_query == nullptr) problems.push_back("ss0.ple.w.norm_query (null)");
        if (ss0.ple.w.norm_conv == nullptr) problems.push_back("ss0.ple.w.norm_conv (null)");
        if (ss0.ple.w.conv1d_f16 == nullptr) problems.push_back("ss0.ple.w.conv1d_f16 (null)");
    }

    if (!problems.empty()) {
        err = ep2_format_missing_weights(problems);
        return false;
    }
    return true;
}

bool Ep2Decode::init_weights(WeightTable& wt0, NativeDense* native_dense0, const NativeHead& head0,
                             const SessionState& ss0, std::string& err) {
    const int d0 = r_[0].dev, d1 = r_[1].dev;
    const int64_t N = g_.n_embd, NL = g_.n_layers, S = g_.ssm_state_size, HD = g_.head_dim;
    r_[0].layers.resize((size_t) NL);
    r_[1].layers.resize((size_t) NL);

    WeightArenaBuilder b[2];
    b[0].host.reserve(768ull << 20);
    b[1].host.reserve(960ull << 20);

    struct PendingSplit {
        std::string name;
        int type = -1;
        int split_axis = 0;
        int rank_cols = 0;
        int rank_cols1 = -1;
        int64_t full_dim = 0;
        int64_t rank_dim = 0;
        int64_t rank_dim1 = -1;
        const NativeSlice* s0 = nullptr;
        const NativeSlice* s1 = nullptr;
        std::vector<std::pair<int64_t, int64_t>> r0_ranges;
        std::vector<std::pair<int64_t, int64_t>> r1_ranges;
    };
    std::vector<PendingSplit> pending_splits;
    pending_splits.reserve((size_t) NL * 7);
    std::set<std::string> split_set;

    auto hc_data_bytes = [](const WeightRef* w) -> size_t {
        return w->q8_scale != nullptr ? (size_t) w->elements : (size_t) w->bytes;
    };
    auto hc_q8_bytes = [](const WeightRef* w) -> size_t {
        return (size_t) (w->ne0 / 32) * 34 * (size_t) w->ne1;
    };
    auto hc_scale_bytes = [](const WeightRef* w) -> size_t {
        return (size_t) (w->elements / 32) * sizeof(float);
    };

    auto dup1 = [&](const void* src0, size_t bytes, auto& dst1_ptr, const char* what) -> bool {
        size_t off = 0;
        if (!stage_dev0_copy(d0, src0, bytes, b[1], off, what, err)) return false;
        b[1].bind(dst1_ptr, off);
        return true;
    };

    bool all_hc_q8 = true;
    for (int64_t l = layer_begin_; l < layer_end_ && all_hc_q8; ++l) {
        const LayerView v(wt0, l);
        for (const char* pfx : {"hc_attn_", "hc_ffn_"}) {
            const WeightRef* wd = v.get((std::string(pfx) + "down.weight").c_str());
            const WeightRef* wu = v.get((std::string(pfx) + "up.weight").c_str());
            if (!wd || !wu || wd->hc_q8 == nullptr || wu->hc_q8 == nullptr) {
                all_hc_q8 = false;
                break;
            }
        }
    }
    if (is_last_stage_) {
        const WeightRef* hd_chk = wt0.find("output_hc_down.weight");
        const WeightRef* hu_chk = wt0.find("output_hc_up.weight");
        if (!hd_chk || !hu_chk || hd_chk->hc_q8 == nullptr || hu_chk->hc_q8 == nullptr) all_hc_q8 = false;
    }
    hc_q8_active_ = all_hc_q8;
    hc_split_active_ = all_hc_q8 && ep2_hc_split_enabled() && g_.n_embd == 2048 && g_.hc == 4 && g_.hc_lr == 256;
    hc_fast_active_ = all_hc_q8 && !hc_split_active_ && ep2_hc_fast_enabled() && g_.n_embd == 2048 && g_.hc == 4 && g_.hc_lr == 256;
    const size_t hc_down_row_b = (size_t) ((g_.hc * g_.n_embd) / 32) * 34u;
    const size_t hc_up_row_b = (size_t) (g_.hc_lr / 32) * 34u;
    const std::vector<std::pair<int64_t, int64_t>> hc_down_r1{{g_.hc_lr / 2, g_.hc_lr / 2}};
    const std::vector<std::pair<int64_t, int64_t>> hc_up_r1{
        {N / 2, N / 2}, {N + N / 2, N / 2}, {2 * N + N / 2, N / 2}, {3 * N + N / 2, N / 2}};

    for (int64_t l = layer_begin_; l < layer_end_; ++l) {
        const LayerView v(wt0, l);
        LayerShard& ls0 = r_[0].layers[(size_t) l];
        LayerShard& ls1 = r_[1].layers[(size_t) l];

        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        for (int h = 0; h < 2; ++h) {
            const WeightRef* wn = need_w(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            const WeightRef* wd = need_w(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            const WeightRef* wu = need_w(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            const WeightRef* wi = need_w(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn || !wd || !wu || !wi) return false;

            const bool use_q8 = (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr);
            ls0.hc_norm[h] = static_cast<const float*>(wn->data);
            if (!dup1(wn->data, (size_t) wn->bytes, ls1.hc_norm[h], "hc_norm")) return false;

            if (use_q8) {
                ls0.hc_q8_down[h] = static_cast<const uint8_t*>(wd->hc_q8);
                ls0.hc_q8_up[h] = static_cast<const uint8_t*>(wu->hc_q8);
                if (hc_split_active_) {
                    size_t od = 0, ou = 0;
                    if (!stage_dense_rows(d0, wd->hc_q8, hc_down_row_b, hc_down_r1, b[1], od, "hc_q8_down1", err) ||
                        !stage_dense_rows(d0, wu->hc_q8, hc_up_row_b, hc_up_r1, b[1], ou, "hc_q8_up1", err))
                        return false;
                    b[1].bind(ls1.hc_q8_down[h], od);
                    b[1].bind(ls1.hc_q8_up[h], ou);
                    if (wi->hc_q8 != nullptr) ls0.hc_q8_inj[h] = static_cast<const uint8_t*>(wi->hc_q8);
                    else ls0.hc_inj[h] = static_cast<const uint16_t*>(wi->data);
                } else {
                    if (!dup1(wd->hc_q8, hc_q8_bytes(wd), ls1.hc_q8_down[h], "hc_q8_down") ||
                        !dup1(wu->hc_q8, hc_q8_bytes(wu), ls1.hc_q8_up[h], "hc_q8_up"))
                        return false;
                    if (wi->hc_q8 != nullptr) {
                        ls0.hc_q8_inj[h] = static_cast<const uint8_t*>(wi->hc_q8);
                        if (!dup1(wi->hc_q8, hc_q8_bytes(wi), ls1.hc_q8_inj[h], "hc_q8_inj")) return false;
                    } else {
                        ls0.hc_inj[h] = static_cast<const uint16_t*>(wi->data);
                        if (!dup1(wi->data, (size_t) wi->bytes, ls1.hc_inj[h], "hc_inj")) return false;
                    }
                }
            } else {
                ls0.hc_down[h] = static_cast<const uint16_t*>(wd->data);
                ls0.hc_up[h] = static_cast<const uint16_t*>(wu->data);
                ls0.hc_inj[h] = static_cast<const uint16_t*>(wi->data);
                ls0.hc_s_down[h] = wd->q8_scale;
                ls0.hc_s_up[h] = wu->q8_scale;
                if (!dup1(wd->data, hc_data_bytes(wd), ls1.hc_down[h], "hc_down") ||
                    !dup1(wu->data, hc_data_bytes(wu), ls1.hc_up[h], "hc_up") ||
                    !dup1(wi->data, (size_t) wi->bytes, ls1.hc_inj[h], "hc_inj"))
                    return false;
                if (wd->q8_scale != nullptr && !dup1(wd->q8_scale, hc_scale_bytes(wd), ls1.hc_s_down[h], "hc_s_down"))
                    return false;
                if (wu->q8_scale != nullptr && !dup1(wu->q8_scale, hc_scale_bytes(wu), ls1.hc_s_up[h], "hc_s_up"))
                    return false;
            }
        }

        const WeightRef* wr = need_w(v, "ffn_gate_inp.weight", err);
        const WeightRef* wgi = need_w(v, "ffn_gate_inp_shexp.weight", err);
        const WeightRef* wsg = need_w(v, "ffn_gate_shexp.weight", err);
        const WeightRef* wsu = need_w(v, "ffn_up_shexp.weight", err);
        const WeightRef* wsd = need_w(v, "ffn_down_shexp.weight", err);
        if (!wr || !wgi || !wsg || !wsu || !wsd) return false;

        ls0.router = static_cast<const uint16_t*>(wr->data);
        ls0.shexp_gate_inp = static_cast<const uint16_t*>(wgi->data);
        if (!dup1(wr->data, (size_t) wr->bytes, ls1.router, "router") ||
            !dup1(wgi->data, (size_t) wgi->bytes, ls1.shexp_gate_inp, "shexp_gi"))
            return false;

        // Shared expert TP split: 256+256 by default, or 0+512 (100% on rank 1) with STRATA_EP2_SHEXP_R1=1.
        ls0.shexp_gate.type = ls1.shexp_gate.type = wsg->native_type;
        ls0.shexp_up.type = ls1.shexp_up.type = wsu->native_type;
        ls0.shexp_down.type = ls1.shexp_down.type = wsd->native_type;
        size_t o0 = 0, o1 = 0;
        if (shexp_r1_) {
            const std::vector<std::pair<int64_t, int64_t>> ff_all{{0, g_.n_ff_shexp}};
            const std::vector<std::pair<int64_t, int64_t>> ff_none{};
            ls0.shexp_gate.data = ls0.shexp_up.data = ls0.shexp_down.data = nullptr;
            ls0.shexp_gate.bytes = ls0.shexp_up.bytes = ls0.shexp_down.bytes = 0;
            if (!stage_quant_rows(d0, wsg, (int) N, ff_all, b[1], o1, ls1.shexp_gate.bytes, "shexp_gate1", err)) return false;
            b[1].bind(ls1.shexp_gate.data, o1);
            pending_splits.push_back({v.name("ffn_gate_shexp.weight"), wsg->native_type, 0, 0, -1, g_.n_ff_shexp, 0, g_.n_ff_shexp,
                                      &ls0.shexp_gate, &ls1.shexp_gate, ff_none, ff_all});
            split_set.insert(v.name("ffn_gate_shexp.weight"));

            if (!stage_quant_rows(d0, wsu, (int) N, ff_all, b[1], o1, ls1.shexp_up.bytes, "shexp_up1", err)) return false;
            b[1].bind(ls1.shexp_up.data, o1);
            pending_splits.push_back({v.name("ffn_up_shexp.weight"), wsu->native_type, 0, 0, -1, g_.n_ff_shexp, 0, g_.n_ff_shexp,
                                      &ls0.shexp_up, &ls1.shexp_up, ff_none, ff_all});
            split_set.insert(v.name("ffn_up_shexp.weight"));

            if (!stage_quant_cols_pair(d0, wsd, (int) g_.n_ff_shexp, (int) N, ff_none, ff_all,
                                       b[0], o0, ls0.shexp_down.bytes, b[1], o1, ls1.shexp_down.bytes,
                                       "shexp_down", err))
                return false;
            b[1].bind(ls1.shexp_down.data, o1);
            pending_splits.push_back({v.name("ffn_down_shexp.weight"), wsd->native_type, 1, 0, (int) g_.n_ff_shexp, g_.n_ff_shexp,
                                      0, g_.n_ff_shexp, &ls0.shexp_down, &ls1.shexp_down, ff_none, ff_all});
            split_set.insert(v.name("ffn_down_shexp.weight"));
        } else {
            const int64_t ff_half = g_half_.n_ff_shexp;
            const std::vector<std::pair<int64_t, int64_t>> ff_r0{{0, ff_half}};
            const std::vector<std::pair<int64_t, int64_t>> ff_r1{{ff_half, ff_half}};
            if (!stage_quant_rows(d0, wsg, (int) N, ff_r0, b[0], o0, ls0.shexp_gate.bytes, "shexp_gate0", err) ||
                !stage_quant_rows(d0, wsg, (int) N, ff_r1, b[1], o1, ls1.shexp_gate.bytes, "shexp_gate1", err))
                return false;
            b[0].bind(ls0.shexp_gate.data, o0);
            b[1].bind(ls1.shexp_gate.data, o1);
            pending_splits.push_back({v.name("ffn_gate_shexp.weight"), wsg->native_type, 0, 0, -1, g_.n_ff_shexp, ff_half, -1,
                                      &ls0.shexp_gate, &ls1.shexp_gate, ff_r0, ff_r1});
            split_set.insert(v.name("ffn_gate_shexp.weight"));

            if (!stage_quant_rows(d0, wsu, (int) N, ff_r0, b[0], o0, ls0.shexp_up.bytes, "shexp_up0", err) ||
                !stage_quant_rows(d0, wsu, (int) N, ff_r1, b[1], o1, ls1.shexp_up.bytes, "shexp_up1", err))
                return false;
            b[0].bind(ls0.shexp_up.data, o0);
            b[1].bind(ls1.shexp_up.data, o1);
            pending_splits.push_back({v.name("ffn_up_shexp.weight"), wsu->native_type, 0, 0, -1, g_.n_ff_shexp, ff_half, -1,
                                      &ls0.shexp_up, &ls1.shexp_up, ff_r0, ff_r1});
            split_set.insert(v.name("ffn_up_shexp.weight"));

            if (!stage_quant_cols_pair(d0, wsd, (int) g_.n_ff_shexp, (int) N, ff_r0, ff_r1,
                                       b[0], o0, ls0.shexp_down.bytes, b[1], o1, ls1.shexp_down.bytes,
                                       "shexp_down", err))
                return false;
            b[0].bind(ls0.shexp_down.data, o0);
            b[1].bind(ls1.shexp_down.data, o1);
            pending_splits.push_back({v.name("ffn_down_shexp.weight"), wsd->native_type, 1, (int) ff_half, -1, g_.n_ff_shexp,
                                      ff_half, -1, &ls0.shexp_down, &ls1.shexp_down, ff_r0, ff_r1});
            split_set.insert(v.name("ffn_down_shexp.weight"));
        }

        if (!is_qsa_layer(g_, l)) {
            const WeightRef* wqkv = need_w(v, "attn_qkv.weight", err);
            const WeightRef* wg = need_w(v, "attn_gate.weight", err);
            const WeightRef* wout = need_w(v, "ssm_out.weight", err);
            const WeightRef* wa = need_w(v, "ssm_alpha.weight", err);
            const WeightRef* wb = need_w(v, "ssm_beta.weight", err);
            const WeightRef* wc = need_w(v, "ssm_conv1d.weight", err);
            const WeightRef* wnm = need_w(v, "ssm_norm.weight", err);
            const WeightRef* wdt = need_w(v, "ssm_dt.bias", err);
            const WeightRef* wsa = need_w(v, "ssm_a", err);
            if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;

            ls0.gdn_norm = static_cast<const float*>(wnm->data);
            if (!dup1(wnm->data, (size_t) wnm->bytes, ls1.gdn_norm, "ssm_norm")) return false;

            std::vector<std::pair<int64_t, int64_t>> qkv_rows[2], v_rows[2], v_heads[2];
            for (int rk = 0; rk < 2; ++rk) {
                const Ep2GdnSlices sl = ep2_gdn_slices(rk, gdn_grouped_, gdn_k0_);
                qkv_rows[rk].emplace_back(sl.q.begin * S, sl.q.count * S);
                qkv_rows[rk].emplace_back(g_.ssm_k_heads * S + sl.k.begin * S, sl.k.count * S);
                for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                    qkv_rows[rk].emplace_back(2 * g_.ssm_k_heads * S + sl.v[vi].begin * S, sl.v[vi].count * S);
                    v_rows[rk].emplace_back(sl.v[vi].begin * S, sl.v[vi].count * S);
                    v_heads[rk].emplace_back(sl.v[vi].begin, sl.v[vi].count);
                }
            }

            ls0.gdn_qkv.type = ls1.gdn_qkv.type = wqkv->native_type;
            ls0.gdn_gate.type = ls1.gdn_gate.type = wg->native_type;
            ls0.gdn_out.type = ls1.gdn_out.type = wout->native_type;

            if (!stage_quant_rows(d0, wqkv, (int) N, qkv_rows[0], b[0], o0, ls0.gdn_qkv.bytes, "gdn_qkv0", err) ||
                !stage_quant_rows(d0, wqkv, (int) N, qkv_rows[1], b[1], o1, ls1.gdn_qkv.bytes, "gdn_qkv1", err))
                return false;
            b[0].bind(ls0.gdn_qkv.data, o0);
            b[1].bind(ls1.gdn_qkv.data, o1);
            pending_splits.push_back({v.name("attn_qkv.weight"), wqkv->native_type, 0, 0, -1, g_.ssm_conv_channels,
                                      g_rank_[0].ssm_conv_channels, g_rank_[1].ssm_conv_channels, &ls0.gdn_qkv, &ls1.gdn_qkv, qkv_rows[0], qkv_rows[1]});
            split_set.insert(v.name("attn_qkv.weight"));

            if (!stage_quant_rows(d0, wg, (int) N, v_rows[0], b[0], o0, ls0.gdn_gate.bytes, "gdn_gate0", err) ||
                !stage_quant_rows(d0, wg, (int) N, v_rows[1], b[1], o1, ls1.gdn_gate.bytes, "gdn_gate1", err))
                return false;
            b[0].bind(ls0.gdn_gate.data, o0);
            b[1].bind(ls1.gdn_gate.data, o1);
            pending_splits.push_back({v.name("attn_gate.weight"), wg->native_type, 0, 0, -1, g_.ssm_value_dim,
                                      g_rank_[0].ssm_value_dim, g_rank_[1].ssm_value_dim, &ls0.gdn_gate, &ls1.gdn_gate, v_rows[0], v_rows[1]});
            split_set.insert(v.name("attn_gate.weight"));

            if (!stage_quant_cols_pair(d0, wout, (int) g_.ssm_value_dim, (int) N, v_rows[0], v_rows[1],
                                       b[0], o0, ls0.gdn_out.bytes, b[1], o1, ls1.gdn_out.bytes, "gdn_out", err))
                return false;
            b[0].bind(ls0.gdn_out.data, o0);
            b[1].bind(ls1.gdn_out.data, o1);
            pending_splits.push_back({v.name("ssm_out.weight"), wout->native_type, 1, (int) g_rank_[0].ssm_value_dim,
                                      (int) g_rank_[1].ssm_value_dim, g_.ssm_value_dim, g_rank_[0].ssm_value_dim,
                                      g_rank_[1].ssm_value_dim, &ls0.gdn_out, &ls1.gdn_out,
                                      v_rows[0], v_rows[1]});
            split_set.insert(v.name("ssm_out.weight"));

            for (int rk = 0; rk < 2; ++rk) {
                LayerShard& ls = r_[rk].layers[(size_t) l];
                const Ep2GdnSlices sl = ep2_gdn_slices(rk, gdn_grouped_, gdn_k0_);
                size_t oc = 0;
                if (!stage_dense_rows(d0, wc->data, (size_t) g_.ssm_d_conv * sizeof(float), qkv_rows[rk],
                                      b[rk], oc, "gdn_conv", err))
                    return false;
                b[rk].bind(ls.gdn_conv, oc);
                const bool alias_v0 = (rk == 0 && sl.n_v_ranges == 1 && sl.v[0].begin == 0);
                if (alias_v0) {
                    ls.gdn_alpha = static_cast<const uint16_t*>(wa->data);
                    ls.gdn_beta = static_cast<const uint16_t*>(wb->data);
                    ls.gdn_dt = static_cast<const float*>(wdt->data);
                    ls.gdn_a = static_cast<const float*>(wsa->data);
                } else {
                    size_t oa = 0, ob = 0, odt = 0, osa = 0;
                    if (!stage_dense_rows(d0, wa->data, (size_t) N * sizeof(uint16_t), v_heads[rk], b[rk], oa, "gdn_alpha", err) ||
                        !stage_dense_rows(d0, wb->data, (size_t) N * sizeof(uint16_t), v_heads[rk], b[rk], ob, "gdn_beta", err) ||
                        !stage_dense_rows(d0, wdt->data, sizeof(float), v_heads[rk], b[rk], odt, "gdn_dt", err) ||
                        !stage_dense_rows(d0, wsa->data, sizeof(float), v_heads[rk], b[rk], osa, "gdn_a", err))
                        return false;
                    b[rk].bind(ls.gdn_alpha, oa);
                    b[rk].bind(ls.gdn_beta, ob);
                    b[rk].bind(ls.gdn_dt, odt);
                    b[rk].bind(ls.gdn_a, osa);
                }
            }
        } else {
            const WeightRef* wq = need_w(v, "attn_q.weight", err);
            const WeightRef* wk = need_w(v, "attn_k.weight", err);
            const WeightRef* wv = need_w(v, "attn_v.weight", err);
            const WeightRef* wo = need_w(v, "attn_output.weight", err);
            const WeightRef* wqn = need_w(v, "attn_q_norm.weight", err);
            const WeightRef* wkn = need_w(v, "attn_k_norm.weight", err);
            const WeightRef* wik = need_w(v, "indexer.k_proj.weight", err);
            const WeightRef* wikn = need_w(v, "indexer.k_norm.weight", err);
            const WeightRef* wiq = need_w(v, "indexer.q_proj.weight", err);
            const WeightRef* wiqn = need_w(v, "indexer.q_norm.weight", err);
            if (!wq || !wk || !wv || !wo || !wqn || !wkn || !wik || !wikn || !wiq || !wiqn) return false;

            const int64_t q_half_rows = g_half_.n_head * 2 * HD;
            const int64_t kv_half_rows = g_half_.n_head_kv * HD;
            const int64_t o_half_cols = g_half_.n_head * HD;

            ls0.qsa_q.type = ls1.qsa_q.type = wq->native_type;
            ls0.qsa_k.type = ls1.qsa_k.type = wk->native_type;
            ls0.qsa_v.type = ls1.qsa_v.type = wv->native_type;
            ls0.qsa_o.type = ls1.qsa_o.type = wo->native_type;

            const std::vector<std::pair<int64_t, int64_t>> qr0{{0, q_half_rows}}, qr1{{q_half_rows, q_half_rows}};
            const std::vector<std::pair<int64_t, int64_t>> kvr0{{0, kv_half_rows}}, kvr1{{kv_half_rows, kv_half_rows}};
            const std::vector<std::pair<int64_t, int64_t>> or0{{0, o_half_cols}}, or1{{o_half_cols, o_half_cols}};

            if (!stage_quant_rows(d0, wq, (int) N, qr0, b[0], o0, ls0.qsa_q.bytes, "qsa_q0", err) ||
                !stage_quant_rows(d0, wq, (int) N, qr1, b[1], o1, ls1.qsa_q.bytes, "qsa_q1", err))
                return false;
            b[0].bind(ls0.qsa_q.data, o0);
            b[1].bind(ls1.qsa_q.data, o1);
            pending_splits.push_back({v.name("attn_q.weight"), wq->native_type, 0, 0, -1, g_.n_head * 2 * HD, q_half_rows, -1,
                                      &ls0.qsa_q, &ls1.qsa_q, qr0, qr1});
            split_set.insert(v.name("attn_q.weight"));

            if (!stage_quant_rows(d0, wk, (int) N, kvr0, b[0], o0, ls0.qsa_k.bytes, "qsa_k0", err) ||
                !stage_quant_rows(d0, wk, (int) N, kvr1, b[1], o1, ls1.qsa_k.bytes, "qsa_k1", err))
                return false;
            b[0].bind(ls0.qsa_k.data, o0);
            b[1].bind(ls1.qsa_k.data, o1);
            pending_splits.push_back({v.name("attn_k.weight"), wk->native_type, 0, 0, -1, g_.n_head_kv * HD, kv_half_rows, -1,
                                      &ls0.qsa_k, &ls1.qsa_k, kvr0, kvr1});
            split_set.insert(v.name("attn_k.weight"));

            if (!stage_quant_rows(d0, wv, (int) N, kvr0, b[0], o0, ls0.qsa_v.bytes, "qsa_v0", err) ||
                !stage_quant_rows(d0, wv, (int) N, kvr1, b[1], o1, ls1.qsa_v.bytes, "qsa_v1", err))
                return false;
            b[0].bind(ls0.qsa_v.data, o0);
            b[1].bind(ls1.qsa_v.data, o1);
            pending_splits.push_back({v.name("attn_v.weight"), wv->native_type, 0, 0, -1, g_.n_head_kv * HD, kv_half_rows, -1,
                                      &ls0.qsa_v, &ls1.qsa_v, kvr0, kvr1});
            split_set.insert(v.name("attn_v.weight"));

            if (!stage_quant_cols_pair(d0, wo, (int) (g_.n_head * HD), (int) N, or0, or1,
                                       b[0], o0, ls0.qsa_o.bytes, b[1], o1, ls1.qsa_o.bytes, "qsa_o", err))
                return false;
            b[0].bind(ls0.qsa_o.data, o0);
            b[1].bind(ls1.qsa_o.data, o1);
            pending_splits.push_back({v.name("attn_output.weight"), wo->native_type, 1, (int) o_half_cols, -1,
                                      g_.n_head * HD, o_half_cols, -1, &ls0.qsa_o, &ls1.qsa_o, or0, or1});
            split_set.insert(v.name("attn_output.weight"));

            ls0.qsa_q_norm = static_cast<const float*>(wqn->data);
            ls0.qsa_k_norm = static_cast<const float*>(wkn->data);
            ls0.idx_k = static_cast<const uint16_t*>(wik->data);
            ls0.idx_k_norm = static_cast<const float*>(wikn->data);
            ls0.idx_q = static_cast<const uint16_t*>(wiq->data);
            ls0.idx_q_norm = static_cast<const float*>(wiqn->data);

            if (!dup1(wqn->data, (size_t) wqn->bytes, ls1.qsa_q_norm, "q_norm") ||
                !dup1(wkn->data, (size_t) wkn->bytes, ls1.qsa_k_norm, "k_norm") ||
                !dup1(wik->data, (size_t) wik->bytes, ls1.idx_k, "idx_k") ||
                !dup1(wikn->data, (size_t) wikn->bytes, ls1.idx_k_norm, "idx_k_norm") ||
                !dup1(wiq->data, (size_t) wiq->bytes, ls1.idx_q, "idx_q") ||
                !dup1(wiqn->data, (size_t) wiqn->bytes, ls1.idx_q_norm, "idx_q_norm"))
                return false;
        }
    }

    // Layer 1 PLE weights on rank 1 (rank 0 aliases ss0.ple.w).
    if (ple_enabled_) {
        r_[0].ple_w = ss0.ple.w;
        const WeightRef* wk = wt0.find("blk.1.ple_key.weight");
        const WeightRef* wv = wt0.find("blk.1.ple_value.weight");
        const WeightRef* wnk = wt0.find("blk.1.ple_norm_key.weight");
        const WeightRef* wnq = wt0.find("blk.1.ple_norm_query.weight");
        const WeightRef* wnc = wt0.find("blk.1.ple_norm_conv.weight");
        const WeightRef* wc = wt0.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            err = "ep2: missing blk.1.ple_* tensors";
            return false;
        }
        strata::kernels::PleWeights& pw1 = r_[1].ple_w;
        pw1 = strata::kernels::PleWeights{};
        if (ss0.ple.w.key_bf16 != nullptr) {
            if (!dup1(ss0.ple.w.key_bf16, (size_t) wk->bytes, pw1.key_bf16, "ple_key_bf16")) return false;
        } else if (ss0.ple.w.key_codes != nullptr) {
            size_t off = 0;
            if (!stage_dev0_copy(d0, ss0.ple.w.key_codes, (size_t) wk->bytes, b[1], off, "ple_key_s2", err)) return false;
            b[1].bind(pw1.key_codes, off);
            b[1].bind(pw1.key_scales, off + (size_t) wk->codes_bytes);
        }
        if (ss0.ple.w.key_native_data != nullptr) {
            if (!dup1(ss0.ple.w.key_native_data, (size_t) wk->native_bytes, pw1.key_native_data, "ple_key_native"))
                return false;
            pw1.key_native_type = ss0.ple.w.key_native_type;
            const size_t q8_off = b[1].append_zero(strata::kernels::native_q8_1_bytes((int) N, 1));
            b[1].bind(pw1.key_native_q8_1, q8_off);
        }
        if (!dup1(ss0.ple.w.value_bf16, (size_t) wv->bytes, pw1.value_bf16, "ple_value") ||
            !dup1(ss0.ple.w.norm_key, (size_t) wnk->bytes, pw1.norm_key, "ple_nk") ||
            !dup1(ss0.ple.w.norm_query, (size_t) wnq->bytes, pw1.norm_query, "ple_nq") ||
            !dup1(ss0.ple.w.norm_conv, (size_t) wnc->bytes, pw1.norm_conv, "ple_nc") ||
            !dup1(ss0.ple.w.conv1d_f16, (size_t) wc->bytes, pw1.conv1d_f16, "ple_conv"))
            return false;
    }

    // Output HC + 50/50 vocab-parallel LM head across GPU 0 and GPU 1 (last stage only).
    if (is_last_stage_) {
    const WeightRef* hn = wt0.find("output_hc_norm.weight");
    const WeightRef* hd = wt0.find("output_hc_down.weight");
    const WeightRef* hu = wt0.find("output_hc_up.weight");
    if (!hn || !hd || !hu) {
        err = "ep2: missing output_hc_* weights";
        return false;
    }
    const bool out_use_q8 = (hd->hc_q8 != nullptr && hu->hc_q8 != nullptr);
    r_[0].head.hc_norm = static_cast<const float*>(hn->data);
    if (!dup1(hn->data, (size_t) hn->bytes, r_[1].head.hc_norm, "out_hc_norm")) return false;
    if (out_use_q8) {
        r_[0].head.hc_q8_down = static_cast<const uint8_t*>(hd->hc_q8);
        r_[0].head.hc_q8_up = static_cast<const uint8_t*>(hu->hc_q8);
        if (hc_split_active_) {
            size_t od = 0, ou = 0;
            if (!stage_dense_rows(d0, hd->hc_q8, hc_down_row_b, hc_down_r1, b[1], od, "out_hc_q8_down1", err) ||
                !stage_dense_rows(d0, hu->hc_q8, hc_up_row_b, hc_up_r1, b[1], ou, "out_hc_q8_up1", err))
                return false;
            b[1].bind(r_[1].head.hc_q8_down, od);
            b[1].bind(r_[1].head.hc_q8_up, ou);
        } else {
            if (!dup1(hd->hc_q8, hc_q8_bytes(hd), r_[1].head.hc_q8_down, "out_hc_q8_down") ||
                !dup1(hu->hc_q8, hc_q8_bytes(hu), r_[1].head.hc_q8_up, "out_hc_q8_up"))
                return false;
        }
    } else {
        r_[0].head.hc_down = static_cast<const uint16_t*>(hd->data);
        r_[0].head.hc_up = static_cast<const uint16_t*>(hu->data);
        r_[0].head.hc_s_down = hd->q8_scale;
        r_[0].head.hc_s_up = hu->q8_scale;
        if (!dup1(hd->data, hc_data_bytes(hd), r_[1].head.hc_down, "out_hc_down") ||
            !dup1(hu->data, hc_data_bytes(hu), r_[1].head.hc_up, "out_hc_up"))
            return false;
        if (hd->q8_scale != nullptr && !dup1(hd->q8_scale, hc_scale_bytes(hd), r_[1].head.hc_s_down, "out_hc_s_down"))
            return false;
        if (hu->q8_scale != nullptr && !dup1(hu->q8_scale, hc_scale_bytes(hu), r_[1].head.hc_s_up, "out_hc_s_up"))
            return false;
    }

    const int64_t pct0_raw = (n_vocab_ * head_pct0_) / 100;
    const int rows0 = (head_pct0_ == 50) ? (int) (n_vocab_ / 2) : (int) ((pct0_raw / 256) * 256);
    const int rows1 = (int) (n_vocab_ - rows0);
    const size_t head_rb = head0.row_bytes();
    r_[0].head.type = r_[1].head.type = head0.type();
    r_[0].head.rows = rows0;
    r_[0].head.row_offset = 0;
    r_[0].head.bytes = (uint64_t) rows0 * head_rb;
    r_[0].head.w = const_cast<void*>(head0.weights());
    r_[0].head.owned = false;

    r_[1].head.rows = rows1;
    r_[1].head.row_offset = rows0;
    r_[1].head.bytes = (uint64_t) rows1 * head_rb;
    if (head0.is_split() && head0.peer_device() == d1 && head0.split_rows0() == rows0 && head0.split_rows1() == rows1) {
        r_[1].head.w = const_cast<void*>(head0.peer_weights());
        r_[1].head.owned = false;
    } else {
        size_t off = 0;
        if (!stage_dev0_copy(d0, static_cast<const uint8_t*>(head0.weights()) + r_[0].head.bytes,
                             (size_t) r_[1].head.bytes, b[1], off, "head1_weights", err))
            return false;
        b[1].bind(r_[1].head.w, off);
        r_[1].head.owned = false;
    }
    }  // is_last_stage_

    // Release the full 1-card native dense projections on GPU 0 BEFORE allocating r_[0].wt_arena so peak VRAM drops immediately.
    if (native_dense0 != nullptr && ep2_should_drop_native_dense(true, check_mode_, ep2_keep_native_requested())) {
        OnDevice on0(d0);
        size_t f_before = 0, f_after = 0, t_dev = 0;
        (void) cudaMemGetInfo(&f_before, &t_dev);
        uint64_t alloc_freed = 0;
        const uint64_t payload_freed = native_dense0->release_matrices(split_set, wt0, &alloc_freed);
        (void) cudaMemGetInfo(&f_after, &t_dev);
        dropped_native_dense_ = true;
        vram_native_freed_ = f_after > f_before ? (uint64_t) (f_after - f_before) : alloc_freed;
        r_[0].vram_free_before = (uint64_t) f_after;
        std::fprintf(stderr,
                     "strata ep2: released %zu 1-card native dense matrices on CUDA%d (payload %.1f MiB, VRAM freed %lld MiB)\n",
                     split_set.size(), d0, (double) payload_freed / (1024.0 * 1024.0),
                     (long long) (vram_native_freed_ >> 20));
    }

    // Upload each rank's weights as a single contiguous 256B-aligned arena (eliminates ~2 MiB per-matrix granule waste).
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!b[rk].host.empty()) {
            if (!ck(cudaMalloc(&r_[rk].wt_arena, b[rk].host.size()), rk == 0 ? "wt_arena0" : "wt_arena1", err) ||
                !ck(cudaMemcpy(r_[rk].wt_arena, b[rk].host.data(), b[rk].host.size(), cudaMemcpyHostToDevice),
                    rk == 0 ? "upload wt_arena0" : "upload wt_arena1", err))
                return false;
            b[rk].apply(r_[rk].wt_arena);
        }
        r_[rk].vram_weights = (uint64_t) b[rk].host.size();
    }

    // Build and attach Ep2WeightSplit descriptors so 1-card Prefill reconstructs every TP-split projection from rank 0 + rank 1.
    split_specs_.clear();
    split_names_.clear();
    split_specs_.reserve(pending_splits.size());
    split_names_.reserve(pending_splits.size());
    for (const auto& ps : pending_splits) {
        Ep2WeightSplit sp{};
        sp.type = ps.type;
        sp.split_axis = ps.split_axis;
        sp.dev0 = d0;
        sp.dev1 = d1;
        sp.rank_cols = ps.rank_cols;
        sp.rank_cols1 = ps.rank_cols1;
        sp.rank_data[0] = ps.s0->data;
        sp.rank_data[1] = ps.s1->data;
        sp.rank_bytes[0] = ps.s0->bytes;
        sp.rank_bytes[1] = ps.s1->bytes;
        sp.p2p = p2p_active_;
        ep2_add_split_pieces(sp, 0, ps.r0_ranges);
        ep2_add_split_pieces(sp, 1, ps.r1_ranges);
        if (!ep2_validate_split_pieces(sp, ps.full_dim, ps.rank_dim, ps.rank_dim1)) {
            err = "ep2: invalid split descriptor for " + ps.name;
            return false;
        }
        WeightRef* wr_mut = wt0.find_mut(ps.name);
        if (wr_mut == nullptr) {
            err = "ep2: missing WeightRef while attaching split for " + ps.name;
            return false;
        }
        split_specs_.push_back(sp);
        split_names_.push_back(ps.name);
        wr_mut->ep2_split = &split_specs_.back();
    }
    return true;
}

bool Ep2Decode::verify_split_prefill_parity(const WeightTable& wt0, std::string& err) {
    OnDevice on0(r_[0].dev);
    const std::vector<std::string> sample_names = {
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
    };
    constexpr int64_t kScratchElems = 32ll << 20;
    uint16_t* d_ref = nullptr;
    uint16_t* d_rec = nullptr;
    if (!ck(cudaMalloc((void**) &d_ref, (size_t) (16ll << 20) * sizeof(uint16_t)), "chk split ref", err) ||
        !ck(cudaMalloc((void**) &d_rec, (size_t) kScratchElems * sizeof(uint16_t)), "chk split rec", err)) {
        if (d_ref) cudaFree(d_ref);
        if (d_rec) cudaFree(d_rec);
        return false;
    }

    int checked = 0;
    int64_t total_elems = 0;
    for (const std::string& name : sample_names) {
        const WeightRef* w = wt0.find(name);
        if (!w || !w->native_data || !w->ep2_split) {
            cudaFree(d_ref);
            cudaFree(d_rec);
            err = "ep2: split-prefill parity check missing weight/split for " + name;
            return false;
        }
        const Ep2WeightSplit& sp = *w->ep2_split;
        const int64_t N = w->ne1;
        const int64_t K = w->ne0;
        const int rc0 = sp.rank_cols;
        const int rc1 = sp.rank_cols1 >= 0 ? sp.rank_cols1 : sp.rank_cols;
        const int64_t need = ep2_split_scratch_elems_needed(sp.split_axis, N, K, rc0, sp.rank_bytes[1], rc1);
        if (need > kScratchElems) {
            cudaFree(d_ref);
            cudaFree(d_rec);
            err = "ep2: split-prefill scratch overflow for " + name;
            return false;
        }
        // Reference: full 1-card dequant_f16
        strata::kernels::dequant_f16(w->native_type, w->native_data, 0, N, K, d_ref, r_[0].cs);

        // Split reconstruction: identical sequence to Gemm::native_split
        auto align128 = [](int64_t e) { return (e + 127) & ~127ll; };
        int64_t off = align128(N * K);
        uint16_t* tmp0 = nullptr;
        uint16_t* tmp1 = nullptr;
        if (sp.split_axis == 1 && rc0 > 0 && rc1 > 0) {
            tmp0 = d_rec + off;
            off += align128(N * rc0);
            tmp1 = d_rec + off;
            off += align128(N * rc1);
        }
        uint8_t* stage1 = reinterpret_cast<uint8_t*>(d_rec + off);
        const cudaError_t cp_err = sp.p2p
            ? cudaMemcpyPeerAsync(stage1, sp.dev0, sp.rank_data[1], sp.dev1, (size_t) sp.rank_bytes[1], r_[0].cs)
            : cudaMemcpyAsync(stage1, sp.rank_data[1], (size_t) sp.rank_bytes[1], cudaMemcpyDefault, r_[0].cs);
        if (!ck(cp_err, "chk split copy rank1", err)) {
            cudaFree(d_ref);
            cudaFree(d_rec);
            return false;
        }
        if (sp.split_axis == 0) {
            for (int i = 0; i < sp.n_pieces; ++i) {
                const auto& pc = sp.pieces[i];
                const void* qsrc = (pc.rank == 0) ? sp.rank_data[0] : static_cast<const void*>(stage1);
                strata::kernels::dequant_f16(sp.type, qsrc, pc.src_off, pc.count, K,
                                             d_rec + (int64_t) pc.dst_off * K, r_[0].cs);
            }
        } else if (rc0 == 0) {
            strata::kernels::dequant_f16(sp.type, stage1, 0, N, rc1, d_rec, r_[0].cs);
        } else {
            strata::kernels::dequant_f16(sp.type, sp.rank_data[0], 0, N, rc0, tmp0, r_[0].cs);
            strata::kernels::dequant_f16(sp.type, stage1, 0, N, rc1, tmp1, r_[0].cs);
            for (int i = 0; i < sp.n_pieces; ++i) {
                const auto& pc = sp.pieces[i];
                const uint16_t* fsrc = (pc.rank == 0) ? tmp0 : tmp1;
                const int src_cols = (pc.rank == 0) ? rc0 : rc1;
                strata::kernels::ep2_scatter_cols_f16(fsrc, d_rec, (int) N, src_cols, (int) K,
                                                      pc.src_off, pc.dst_off, pc.count, r_[0].cs);
            }
        }
        if (!ck(cudaStreamSynchronize(r_[0].cs), "chk split sync", err)) {
            cudaFree(d_ref);
            cudaFree(d_rec);
            return false;
        }
        std::vector<uint16_t> h_ref((size_t) (N * K));
        std::vector<uint16_t> h_rec((size_t) (N * K));
        if (!ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "chk d2h ref", err) ||
            !ck(cudaMemcpy(h_rec.data(), d_rec, h_rec.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "chk d2h rec", err)) {
            cudaFree(d_ref);
            cudaFree(d_rec);
            return false;
        }
        int64_t diffs = 0;
        for (size_t idx = 0; idx < h_ref.size(); ++idx) {
            if (h_ref[idx] != h_rec[idx]) ++diffs;
        }
        if (diffs != 0) {
            cudaFree(d_ref);
            cudaFree(d_rec);
            err = "ep2: split-prefill parity MISMATCH on " + name + ": " + std::to_string(diffs) + " mismatched FP16 elems";
            return false;
        }
        ++checked;
        total_elems += N * K;
    }
    cudaFree(d_ref);
    cudaFree(d_rec);
    std::fprintf(stderr, "strata ep2: check[split-prefill] %d/10 matrix kinds bit-exact (0/%lld mismatched FP16 elems)\n",
                 checked, (long long) total_elems);
    return true;
}

bool Ep2Decode::init_decode_state(SessionState& ss0, std::string& err) {
    const int64_t nG = nG_local_;
    const int64_t nQ = nQ_local_;
    max_cells_ = ss0.max_cells;
    ss0_split_kv_ = (ss0.qsa_states != nullptr && nQ > 0 && ss0.qsa_states[ss0.qsa_primary()].kv_external);
    if (ss0.qsa_states != nullptr && nQ > 0) {
        const QsaState& st0 = ss0.qsa_states[ss0.qsa_primary()];
        kv_fmt_ = ep2_kv_format_name(st0.kv_hybrid, st0.kv_q4, st0.kv_int8, strata::kernels::kv_fp8_enabled());
    } else {
        kv_fmt_ = "none";
    }
    {
        const bool prev_ext = qsa_kv_external();
        qsa_set_kv_external(ss0_split_kv_);
        uint64_t ss0_qsa = 0;
        for (int64_t qi = 0; qi < nQ; ++qi) {
            ss0_qsa = (ss0_qsa + kAlign - 1) & ~(kAlign - 1);
            ss0_qsa += qsa_state_bytes(g_, ss0.max_cells, qi == 0);
        }
        qsa_set_kv_external(prev_ext);
        vram_ss0_qsa_ = ss0_qsa;
    }
    const uint64_t ple_hist_floats = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t ple_scr_bytes = ple_enabled_ ? ple_run_scratch_bytes() : 0;

    for (int rk = 0; rk < 2; ++rk) {
        const uint64_t gdn_floats =
            (uint64_t) g_rank_[rk].ssm_state_size * g_rank_[rk].ssm_v_heads * g_rank_[rk].ssm_state_size +
            (uint64_t) g_rank_[rk].ssm_conv_channels * (g_rank_[rk].ssm_d_conv - 1);
        OnDevice on(r_[rk].dev);
        Bump sz{};
        sz.take<float>((uint64_t) nG * gdn_floats);
        if (ple_enabled_) {
            sz.take<float>(ple_hist_floats);
            sz.take<uint8_t>(ple_scr_bytes);
        }
        if (!ck(cudaMalloc(&r_[rk].state_arena, (size_t) sz.off), "state_arena", err) ||
            !ck(cudaMemset(r_[rk].state_arena, 0, (size_t) sz.off), "zero state_arena", err))
            return false;
        Bump b{static_cast<uint8_t*>(r_[rk].state_arena), 0};
        r_[rk].gdn_state = b.take<float>((uint64_t) nG * gdn_floats);
        if (ple_enabled_) {
            r_[rk].ple_hist = b.take<float>(ple_hist_floats);
            r_[rk].ple_scratch = reinterpret_cast<float*>(b.take<uint8_t>(ple_scr_bytes));
        }

        // Rank 0 shares ss0's RoPE table (and idx_pooled when split-KV is active) so GPU0 holds one copy.
        const bool own_rope0 = (rk != 0);
        const bool share_idx0 = (rk == 0 && ss0_split_kv_);
        uint64_t qsa_total = 0;
        for (int64_t qi = 0; qi < nQ; ++qi) {
            qsa_total = (qsa_total + kAlign - 1) & ~(kAlign - 1);
            qsa_total += qsa_state_bytes(g_half_, ss0.max_cells, own_rope0 && qi == 0, 0, !share_idx0);
        }
        if (!ck(cudaMalloc(&r_[rk].qsa_arena, (size_t) qsa_total), "qsa_arena", err) ||
            !ck(cudaMemset(r_[rk].qsa_arena, 0, (size_t) qsa_total), "zero qsa_arena", err))
            return false;
        r_[rk].qsa_states.resize((size_t) nQ);
        uint64_t qoff = 0;
        uint64_t host_kv = 0;
        for (int64_t qi = 0; qi < nQ; ++qi) {
            qoff = (qoff + kAlign - 1) & ~(kAlign - 1);
            const QsaState* share_rope =
                (rk == 0) ? &ss0.qsa_states[ss0.qsa_primary()]
                          : (qi == 0 ? nullptr : &r_[rk].qsa_states[0]);
            const QsaState* share_idx = share_idx0 ? &ss0.qsa_states[(size_t) (qsa_ord_begin_ + qi)] : nullptr;
            const uint64_t used = qsa_state_init(g_half_, ss0.max_cells,
                                                 static_cast<uint8_t*>(r_[rk].qsa_arena) + qoff,
                                                 r_[rk].qsa_states[(size_t) qi],
                                                 share_rope, 0, share_idx);
            if (used == 0 || qoff + used > qsa_total) {
                err = "ep2: qsa_state_init failed on GPU" + std::to_string(r_[rk].dev) +
                      " layer " + std::to_string(qi);
                return false;
            }
            qoff += used;
            host_kv += (uint64_t) r_[rk].qsa_states[(size_t) qi].host_allocation_bytes;
            qsa_state_zero(r_[rk].qsa_states[(size_t) qi], g_half_, r_[rk].cs);
        }
        if (!ck(cudaStreamSynchronize(r_[rk].cs), "sync init state", err)) return false;
        r_[rk].vram_gdn = sz.off;
        r_[rk].vram_qsa = qsa_total;
        r_[rk].vram_state = sz.off + qsa_total;
        r_[rk].host_kv_bytes = host_kv;
    }

    kv_streamed_ = (nQ > 0 && r_[0].qsa_states[0].kv_mode == 1);
    kv_resident_cells_ = (nQ > 0)
        ? (kv_streamed_ ? r_[0].qsa_states[0].n_slots * qsa_shapes(g_half_).page_size : ss0.max_cells)
        : 0;
    if (kv_streamed_ || (!p2p_active_ && ss0_split_kv_)) {
        constexpr size_t kStageBounceBytes = 8ull << 20;
        if (!ck(cudaHostAlloc((void**) &h_kv_stage_, kStageBounceBytes, cudaHostAllocPortable), "h_kv_stage", err)) {
            return false;
        }
        h_kv_stage_bytes_ = kStageBounceBytes;
        if (!p2p_active_ && ss0_split_kv_) {
            constexpr size_t kDevBounceBytes = 4ull << 20;
            OnDevice on0(r_[0].dev);
            if (!ck(cudaMalloc((void**) &d_kv_tmp_, kDevBounceBytes), "d_kv_tmp", err)) {
                return false;
            }
            d_kv_tmp_bytes_ = kDevBounceBytes;
        }
    }
    if (kv_streamed_) {
        if (r_[1].qsa_states[0].kv_mode != 1) {
            err = "ep2: rank KV streaming mode mismatch";
            return false;
        }
        std::fprintf(stderr,
                     "strata ep2: KV streaming active: %lld of %lld cells/layer in VRAM per card (%lld slots), "
                     "host KV %.2f + %.2f = %.2f GiB pinned\n",
                     (long long) kv_resident_cells_, (long long) ss0.max_cells,
                     (long long) r_[0].qsa_states[0].n_slots,
                     (double) r_[0].host_kv_bytes / 1073741824.0,
                     (double) r_[1].host_kv_bytes / 1073741824.0,
                     (double) (r_[0].host_kv_bytes + r_[1].host_kv_bytes) / 1073741824.0);
    }

    kv_splits_.clear();
    if (ss0_split_kv_) {
        kv_splits_.resize((size_t) nQ);
        for (int64_t qi = 0; qi < nQ; ++qi) {
            Ep2KvSplit& sp = kv_splits_[(size_t) qi];
            sp.rank[0] = &r_[0].qsa_states[(size_t) qi];
            sp.rank[1] = &r_[1].qsa_states[(size_t) qi];
            sp.dev[0] = r_[0].dev;
            sp.dev[1] = r_[1].dev;
            sp.p2p = p2p_active_;
            sp.stage_bounce = h_kv_stage_;
            sp.stage_bounce_bytes = h_kv_stage_bytes_;
            sp.dev_bounce = d_kv_tmp_;
            sp.dev_bounce_bytes = d_kv_tmp_bytes_;
            sp.stage_in = &ep2_kv_stage_in_cb;
            sp.stage_out = &ep2_kv_stage_out_cb;
            sp.zero_ranks = &ep2_kv_zero_ranks_cb;
            ss0.qsa_states[(size_t) (qsa_ord_begin_ + qi)].ep2_kv = &sp;
        }
    }
    return true;
}

bool Ep2Decode::init_workspace(int rk, const SessionState& ss0, std::string& err) {
    OnDevice on(r_[rk].dev);
    const uint64_t T = (uint64_t) max_t_;
    const uint64_t N = (uint64_t) g_.n_embd, HC = (uint64_t) g_.hc, K = (uint64_t) g_.n_expert_used;
    const uint64_t C = (uint64_t) g_rank_[rk].ssm_conv_channels, ZV = (uint64_t) g_rank_[rk].ssm_value_dim;
    const uint64_t HV = (uint64_t) g_rank_[rk].ssm_v_heads;
    const uint64_t NH = (uint64_t) g_half_.n_head, NKV = (uint64_t) g_half_.n_head_kv, HD = (uint64_t) g_half_.head_dim;
    const uint64_t IQ = (uint64_t) g_half_.idx_q_heads, ID = (uint64_t) g_half_.idx_key_dim;
    const uint64_t nG = (uint64_t) nG_local_, nQ = (uint64_t) nQ_local_;
    const strata::kernels::QsaShapes sh = qsa_shapes(g_half_);
    const uint64_t TS = (uint64_t) (sh.idx_block - 1) * ID;
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t max_in = std::max<uint64_t>(N, std::max<uint64_t>(ZV, NH * HD));
    const auto& lay = strata::kernels::cpu::expert_layout();
    bool had_gu_any = false, had_d_any = false;
    for (int64_t l = layer_begin_; l < layer_end_ && (size_t) l < lay.fmt.size(); ++l) {
        had_gu_any |= lay.fmt[(size_t) l].had_gu;
        had_d_any |= lay.fmt[(size_t) l].had_d;
    }

    auto carve = [&](Bump& b) {
        r_[rk].tok = b.take<int32_t>(T);
        r_[rk].step = b.take<int32_t>(T * strata::kernels::kStepCount);
        r_[rk].pos = b.take<int32_t>(T * (NH + NKV + IQ));
        r_[rk].commit_buf = b.take<int32_t>(2 + T);
        r_[rk].emb = b.take<float>(T * N);
        r_[rk].R = b.take<float>(T * HC * N);
        r_[rk].bo = b.take<float>(T * N);
        r_[rk].inj = b.take<float>(T * HC);
        r_[rk].inj2 = b.take<float>(T * HC);
        r_[rk].lo = b.take<float>(T * (uint64_t) g_.hc_lr);
        r_[rk].rs = b.take<float>(T * HC);
        r_[rk].mixed = b.take<float>(T * N);
        r_[rk].xn = b.take<float>(T * HC * N);
        r_[rk].ple = b.take<float>(T * N);
        r_[rk].hist_snap = b.take<float>(T * HS);
        r_[rk].xq = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) max_in, (int) T));
        r_[rk].xil = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes((int) max_in, (int) T));
        r_[rk].qcnt = b.take<unsigned>(N / 32);
        r_[rk].nat_xq = b.take<uint8_t>(T * (N / 32) * 36);
        r_[rk].nat_xr = had_gu_any ? b.take<float>(T * N) : nullptr;
        r_[rk].had_sx = had_gu_any ? b.take<float>(N) : nullptr;
        r_[rk].had_sh = had_d_any ? b.take<float>((uint64_t) g_.n_ff) : nullptr;
        r_[rk].qkv_L = b.take<float>(nG * T * C);
        r_[rk].h_L = b.take<float>(nG * T * C);
        r_[rk].gate_L = b.take<float>(nG * T * HV);
        r_[rk].beta_L = b.take<float>(nG * T * HV);
        r_[rk].z = b.take<float>(T * ZV);
        r_[rk].y = b.take<float>(T * ZV);
        r_[rk].qfull = b.take<float>(T * NH * 2 * HD);
        r_[rk].qcur = b.take<float>(T * NH * HD);
        r_[rk].kcur = b.take<float>(T * NKV * HD);
        r_[rk].vcur = b.take<float>(T * NKV * HD);
        r_[rk].idx_raw_L = b.take<float>(nQ * T * ID);
        r_[rk].qidx = b.take<float>(T * IQ * ID);
        r_[rk].scores = b.take<float>(T * (uint64_t) max_blocks_);
        r_[rk].sel = b.take<int32_t>(T * (uint64_t) cap_);
        r_[rk].attn = b.take<float>(T * NH * HD);
        r_[rk].attn32 = b.take<float>(T * NH * HD);
        r_[rk].attn_scratch = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        r_[rk].tail_snap = b.take<float>(nQ * TS);
        r_[rk].router_logits = b.take<float>(T * (uint64_t) g_.n_expert);
        r_[rk].ids = b.take<int32_t>(T * K);
        r_[rk].w = b.take<float>(T * K);
        r_[rk].sh_bf16 = b.take<uint16_t>(T * N);
        r_[rk].sh_gate = shexp_ff_[rk] > 0 ? b.take<float>(T * (uint64_t) shexp_ff_[rk]) : nullptr;
        r_[rk].sh_up = shexp_ff_[rk] > 0 ? b.take<float>(T * (uint64_t) shexp_ff_[rk]) : nullptr;
        r_[rk].sh_g = b.take<float>(T);
        r_[rk].shared = b.take<float>(T * N);
        r_[rk].hit_out = b.take<float>(T * K * N);
        r_[rk].plan = b.take<int32_t>((uint64_t) plan_i32_);
        r_[rk].hit_scratch = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g_.n_ff),
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g_.n_embd, g_.n_ff)));
        r_[rk].head_mixed = b.take<float>(T * N);
        r_[rk].head_logits = b.take<float>(T * (uint64_t) r_[rk].head.rows);
        r_[rk].arg_scratch = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        r_[rk].max_val = b.take<float>(T);
        r_[rk].max_idx = b.take<int32_t>(T);
        r_[rk].one = b.take<int32_t>(4);
        r_[rk].d_prof_ns = profile_every_ > 0 ? b.take<unsigned long long>(4) : nullptr;
        r_[rk].d_stamps = stamps_every_ > 0 ? b.take<unsigned long long>((uint64_t) ep2_stamp_total_slots(g_.n_layers)) : nullptr;
    };

    Bump sz{};
    carve(sz);
    if (!ck(cudaMalloc(&r_[rk].ws_arena, (size_t) sz.off), "ws_arena", err) ||
        !ck(cudaMemset(r_[rk].ws_arena, 0, (size_t) sz.off), "zero ws_arena", err))
        return false;
    Bump b{static_cast<uint8_t*>(r_[rk].ws_arena), 0};
    carve(b);
    r_[rk].vram_ws += sz.off;

    const int32_t one_h = 1;
    if (!ck(cudaMemcpy(r_[rk].one, &one_h, sizeof(int32_t), cudaMemcpyHostToDevice), "upload one", err)) return false;
    if (had_gu_any) {
        if (!ck(cudaMemcpy(r_[rk].had_sx, strata::kernels::cpu::hadamard_signs((int) N),
                           (size_t) N * sizeof(float), cudaMemcpyHostToDevice), "had_sx", err))
            return false;
    }
    if (had_d_any) {
        if (!ck(cudaMemcpy(r_[rk].had_sh, strata::kernels::cpu::hadamard_signs((int) g_.n_ff),
                           (size_t) g_.n_ff * sizeof(float), cudaMemcpyHostToDevice), "had_sh", err))
            return false;
    }
    (void) ss0;
    return true;
}

bool Ep2Decode::sync_from_prefill(const SessionState& ss0, int64_t n_ctx, std::string& err) {
    if (!active_) { err = "ep2: not initialized"; return false; }
    if (!wait_commit(err) || !wait_adapt(err)) return false;
    adapt_req_windows_ = 0;
    if (adapt_enabled_) {
        for (float& v : adapt_usage_) v *= 0.50f;
        for (float& v : adapt_load_[0]) v *= 0.50f;
        for (float& v : adapt_load_[1]) v *= 0.50f;
    }
    const int d0 = r_[0].dev, d1 = r_[1].dev;
    const int64_t S = g_.ssm_state_size;
    const uint64_t gdn_full_floats =
        (uint64_t) S * g_.ssm_v_heads * S + (uint64_t) g_.ssm_conv_channels * (g_.ssm_d_conv - 1);
    const uint64_t full_conv_off = (uint64_t) S * g_.ssm_v_heads * S;
    const int64_t nG = nG_local_;
    const int64_t nQ = nQ_local_;

    {
        OnDevice on0(d0);
        ss0.flush_gdn_deferred(r_[0].cs);
        if (!ck(cudaStreamSynchronize(r_[0].cs), "flush gdn deferred", err)) return false;
    }

    // 1. GDN recurrent state [S, h_v, S] + conv history [C, d_conv - 1].
    const size_t spitch_gdn = ep2_gdn_state_row_stride_bytes(g_.ssm_v_heads, S);
    for (int64_t gi_loc = 0; gi_loc < nG; ++gi_loc) {
        const int64_t gi = gdn_ord_begin_ + gi_loc;
        const float* src_st = ss0.gdn_state + (size_t) (gi - ss0.gdn_ord0) * gdn_full_floats;
        const float* src_cv = src_st + full_conv_off;
        for (int rk = 0; rk < 2; ++rk) {
            const Ep2GdnSlices sl = ep2_gdn_slices(rk, gdn_grouped_, gdn_k0_);
            const uint64_t gdn_rk_floats =
                (uint64_t) S * g_rank_[rk].ssm_v_heads * S + (uint64_t) g_rank_[rk].ssm_conv_channels * (g_.ssm_d_conv - 1);
            const uint64_t rk_conv_off = (uint64_t) S * g_rank_[rk].ssm_v_heads * S;
            const size_t dpitch_gdn = ep2_gdn_state_row_stride_bytes(g_rank_[rk].ssm_v_heads, S);
            float* dst_st = r_[rk].gdn_state + (size_t) gi_loc * gdn_rk_floats;
            float* dst_cv = dst_st + rk_conv_off;
            const cudaMemcpyKind mk = (rk == 0) ? cudaMemcpyDeviceToDevice : cudaMemcpyDefault;
            OnDevice on(r_[rk].dev);
            int64_t dst_v = 0;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                const size_t width = ep2_gdn_state_slice_width_bytes(sl.v[vi].count, S);
                if (!ck(cudaMemcpy2DAsync(dst_st + ep2_gdn_state_head_offset_floats(dst_v, S), dpitch_gdn,
                                          src_st + ep2_gdn_state_head_offset_floats(sl.v[vi].begin, S), spitch_gdn,
                                          width, (size_t) S, mk, r_[rk].cs), "sync gdn_state", err))
                    return false;
                dst_v += sl.v[vi].count;
            }
            const size_t conv_row_b = (size_t) (g_.ssm_d_conv - 1) * sizeof(float);
            auto copy_cv = [&](int64_t dst_ch, int64_t src_ch, int64_t cnt) -> bool {
                return ck(cudaMemcpyAsync(dst_cv + (size_t) dst_ch * (size_t) (g_.ssm_d_conv - 1),
                                          src_cv + (size_t) src_ch * (size_t) (g_.ssm_d_conv - 1),
                                          (size_t) cnt * conv_row_b, mk, r_[rk].cs), "sync gdn_conv", err);
            };
            int64_t dc = 0;
            if (!copy_cv(dc, sl.q.begin * S, sl.q.count * S)) return false;
            dc += sl.q.count * S;
            if (!copy_cv(dc, g_.ssm_k_heads * S + sl.k.begin * S, sl.k.count * S)) return false;
            dc += sl.k.count * S;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                if (!copy_cv(dc, 2 * g_.ssm_k_heads * S + sl.v[vi].begin * S, sl.v[vi].count * S)) return false;
                dc += sl.v[vi].count * S;
            }
        }
    }

    // 2. QSA KV cache (head 0 -> rank 0, head 1 -> rank 1) + indexer state.
    const strata::kernels::QsaShapes sh = qsa_shapes(g_half_);
    const int64_t cap_pages = std::min(ss0.qsa_states[ss0.qsa_primary()].n_pages, r_[0].qsa_states[0].n_pages);
    const int64_t cap_blocks = std::min(ss0.qsa_states[ss0.qsa_primary()].idx_pooled_rows, r_[0].qsa_states[0].idx_pooled_rows);
    const Ep2QsaSyncCounts qsc = ep2_qsa_sync_counts(n_ctx, sh.page_size, sh.idx_block, cap_pages, cap_blocks);
    const int64_t used_pages = qsc.used_pages;
    const int64_t used_blocks = qsc.used_blocks;
    const int64_t tail_floats = (sh.idx_block - 1) * sh.idx_dim;

    for (int64_t qi = 0; qi < nQ; ++qi) {
        const QsaState& src = ss0.qsa_states[(size_t) (qsa_ord_begin_ + qi)];
        QsaState& d0_st = r_[0].qsa_states[(size_t) qi];
        QsaState& d1_st = r_[1].qsa_states[(size_t) qi];

        if (src.kv_external) {
            if (d0_st.kv_mode == 1) {
                OnDevice on0(d0);
                strata::kernels::kv_stream_reset(d0_st.map, r_[0].cs);
            }
            if (d1_st.kv_mode == 1) {
                OnDevice on1(d1);
                strata::kernels::kv_stream_reset(d1_st.map, r_[1].cs);
            }
        } else if (src.kv_mode == 1) {
            if (d0_st.kv_mode != 1 || d1_st.kv_mode != 1 ||
                !src.host.present() || !d0_st.host.present() || !d1_st.host.present()) {
                err = "ep2: sync_from_prefill streamed KV state mismatch";
                return false;
            }
            auto pack_h = [&](void* h0, void* h1, const void* hs, int64_t hb) -> bool {
                return ep2_kv_host_pack_plane(d0_st, h0, d1_st, h1, src, hs, used_pages, hb, err);
            };
            const int64_t ps = sh.page_size, hd = sh.head_dim;
            if (src.kv_hybrid) {
                if (!pack_h(d0_st.host.k_q, d1_st.host.k_q, src.host.k_q, ps * hd) ||
                    !pack_h(d0_st.host.k_scale, d1_st.host.k_scale, src.host.k_scale, ps * (hd / 64) * 2) ||
                    !pack_h(d0_st.host.v_q4, d1_st.host.v_q4, src.host.v_q4, ps * (hd / 32) * 18))
                    return false;
            } else if (src.kv_q4) {
                const int64_t hb = ps * (hd / 32) * 18;
                if (!pack_h(d0_st.host.k_q4, d1_st.host.k_q4, src.host.k_q4, hb) ||
                    !pack_h(d0_st.host.v_q4, d1_st.host.v_q4, src.host.v_q4, hb))
                    return false;
            } else if (src.kv_int8) {
                const int64_t hb = ps * hd;
                const int64_t sb = ps * (hd / 64) * 2;
                if (!pack_h(d0_st.host.k_q, d1_st.host.k_q, src.host.k_q, hb) ||
                    !pack_h(d0_st.host.v_q, d1_st.host.v_q, src.host.v_q, hb) ||
                    !pack_h(d0_st.host.k_scale, d1_st.host.k_scale, src.host.k_scale, sb) ||
                    !pack_h(d0_st.host.v_scale, d1_st.host.v_scale, src.host.v_scale, sb))
                    return false;
            } else {
                const int64_t hb = ps * hd * 2;
                if (!pack_h(d0_st.host.k_pool, d1_st.host.k_pool, src.host.k_pool, hb) ||
                    !pack_h(d0_st.host.v_pool, d1_st.host.v_pool, src.host.v_pool, hb))
                    return false;
            }
            { OnDevice on0(d0); strata::kernels::kv_stream_reset(d0_st.map, r_[0].cs); }
            { OnDevice on1(d1); strata::kernels::kv_stream_reset(d1_st.map, r_[1].cs); }
        } else {
            auto sync_plane = [&](void* dst0, void* dst1, const void* src_dual, int64_t head_stride_b) -> bool {
                return ep2_kv_pack_plane(d0, d1, p2p_active_, r_[0].cs, dst0, dst1, src_dual, 0, used_pages,
                                         head_stride_b, err);
            };
            const int64_t ps = sh.page_size, hd = sh.head_dim;
            if (src.kv_hybrid) {
                if (!sync_plane(d0_st.k_q, d1_st.k_q, src.k_q, ps * hd) ||
                    !sync_plane(d0_st.k_scale, d1_st.k_scale, src.k_scale, ps * (hd / 64) * 2) ||
                    !sync_plane(d0_st.v_q4, d1_st.v_q4, src.v_q4, ps * (hd / 32) * 18))
                    return false;
            } else if (src.kv_q4) {
                const int64_t hb = ps * (hd / 32) * 18;
                if (!sync_plane(d0_st.k_q4, d1_st.k_q4, src.k_q4, hb) ||
                    !sync_plane(d0_st.v_q4, d1_st.v_q4, src.v_q4, hb))
                    return false;
            } else if (src.kv_int8) {
                const int64_t hb = ps * hd;
                const int64_t sb = ps * (hd / 64) * 2;
                if (!sync_plane(d0_st.k_q, d1_st.k_q, src.k_q, hb) ||
                    !sync_plane(d0_st.v_q, d1_st.v_q, src.v_q, hb) ||
                    !sync_plane(d0_st.k_scale, d1_st.k_scale, src.k_scale, sb) ||
                    !sync_plane(d0_st.v_scale, d1_st.v_scale, src.v_scale, sb))
                    return false;
            } else {
                const int64_t hb = ps * hd * 2;
                if (!sync_plane(d0_st.k_pool, d1_st.k_pool, src.k_pool, hb) ||
                    !sync_plane(d0_st.v_pool, d1_st.v_pool, src.v_pool, hb))
                    return false;
            }
        }

        for (int rk = 0; rk < 2; ++rk) {
            QsaState& dst = r_[rk].qsa_states[(size_t) qi];
            const cudaMemcpyKind mk = (rk == 0) ? cudaMemcpyDeviceToDevice : cudaMemcpyDefault;
            OnDevice on(r_[rk].dev);
            if (!ck(cudaMemcpyAsync(dst.idx_tail, src.idx_tail, (size_t) tail_floats * sizeof(float), mk, r_[rk].cs), "idx_tail", err) ||
                !ck(cudaMemcpyAsync(dst.idx_dead, src.idx_dead, (size_t) sh.idx_dim * sizeof(float), mk, r_[rk].cs), "idx_dead", err) ||
                (used_blocks > 0 && dst.idx_pooled != src.idx_pooled &&
                 !ck(cudaMemcpyAsync(dst.idx_pooled, src.idx_pooled, (size_t) used_blocks * (size_t) sh.idx_dim * sizeof(float), mk, r_[rk].cs), "idx_pooled", err)) ||
                !ck(cudaMemcpyAsync(dst.idx_block_pos, src.idx_block_pos, qsc.idx_block_pos_bytes, mk, r_[rk].cs), "idx_bpos", err))
                return false;
        }
    }

    // 3. Layer 1 PLE history.
    if (ple_enabled_) {
        const size_t hb = (size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(r_[rk].dev);
            const cudaMemcpyKind mk = (rk == 0) ? cudaMemcpyDeviceToDevice : cudaMemcpyDefault;
            if (!ck(cudaMemcpyAsync(r_[rk].ple_hist, ss0.ple.hist, hb, mk, r_[rk].cs), "sync ple_hist", err)) return false;
        }
    }

    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaStreamSynchronize(r_[rk].cs), "sync_from_prefill", err)) return false;
    }
    if (check_mode_ >= 2) check_done_ = false;
    return true;
}

bool Ep2Decode::sync_to_prefill(SessionState& ss0, int64_t n_ctx, std::string& err) {
    if (!active_) return true;
    if (!wait_commit(err) || !wait_adapt(err)) return false;
    const int d0 = r_[0].dev, d1 = r_[1].dev;
    const int64_t S = g_.ssm_state_size;
    const uint64_t gdn_full_floats =
        (uint64_t) S * g_.ssm_v_heads * S + (uint64_t) g_.ssm_conv_channels * (g_.ssm_d_conv - 1);
    const uint64_t full_conv_off = (uint64_t) S * g_.ssm_v_heads * S;
    const int64_t nG = nG_local_;
    const int64_t nQ = nQ_local_;

    const size_t dpitch_gdn = ep2_gdn_state_row_stride_bytes(g_.ssm_v_heads, S);
    for (int64_t gi_loc = 0; gi_loc < nG; ++gi_loc) {
        const int64_t gi = gdn_ord_begin_ + gi_loc;
        float* dst_st = ss0.gdn_state + (size_t) (gi - ss0.gdn_ord0) * gdn_full_floats;
        float* dst_cv = dst_st + full_conv_off;
        for (int rk = 0; rk < 2; ++rk) {
            const Ep2GdnSlices sl = ep2_gdn_slices(rk, gdn_grouped_, gdn_k0_);
            const uint64_t gdn_rk_floats =
                (uint64_t) S * g_rank_[rk].ssm_v_heads * S + (uint64_t) g_rank_[rk].ssm_conv_channels * (g_.ssm_d_conv - 1);
            const uint64_t rk_conv_off = (uint64_t) S * g_rank_[rk].ssm_v_heads * S;
            const size_t spitch_gdn = ep2_gdn_state_row_stride_bytes(g_rank_[rk].ssm_v_heads, S);
            const float* src_st = r_[rk].gdn_state + (size_t) gi_loc * gdn_rk_floats;
            const float* src_cv = src_st + rk_conv_off;
            const cudaMemcpyKind mk = (rk == 0) ? cudaMemcpyDeviceToDevice : cudaMemcpyDefault;
            OnDevice on(d0);
            int64_t sv = 0;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                const size_t width = ep2_gdn_state_slice_width_bytes(sl.v[vi].count, S);
                if (!ck(cudaMemcpy2DAsync(dst_st + ep2_gdn_state_head_offset_floats(sl.v[vi].begin, S), dpitch_gdn,
                                          src_st + ep2_gdn_state_head_offset_floats(sv, S), spitch_gdn,
                                          width, (size_t) S, mk, r_[0].cs), "sync_back gdn_state", err))
                    return false;
                sv += sl.v[vi].count;
            }
            const size_t conv_row_b = (size_t) (g_.ssm_d_conv - 1) * sizeof(float);
            auto copy_cv = [&](int64_t dst_ch, int64_t src_ch, int64_t cnt) -> bool {
                return ck(cudaMemcpyAsync(dst_cv + (size_t) dst_ch * (size_t) (g_.ssm_d_conv - 1),
                                          src_cv + (size_t) src_ch * (size_t) (g_.ssm_d_conv - 1),
                                          (size_t) cnt * conv_row_b, mk, r_[0].cs), "sync_back gdn_conv", err);
            };
            int64_t sc = 0;
            if (!copy_cv(sl.q.begin * S, sc, sl.q.count * S)) return false;
            sc += sl.q.count * S;
            if (!copy_cv(g_.ssm_k_heads * S + sl.k.begin * S, sc, sl.k.count * S)) return false;
            sc += sl.k.count * S;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                if (!copy_cv(2 * g_.ssm_k_heads * S + sl.v[vi].begin * S, sc, sl.v[vi].count * S)) return false;
                sc += sl.v[vi].count * S;
            }
        }
    }

    const strata::kernels::QsaShapes sh = qsa_shapes(g_half_);
    const int64_t cap_pages = std::min(ss0.qsa_states[ss0.qsa_primary()].n_pages, r_[0].qsa_states[0].n_pages);
    const int64_t cap_blocks = std::min(ss0.qsa_states[ss0.qsa_primary()].idx_pooled_rows, r_[0].qsa_states[0].idx_pooled_rows);
    const Ep2QsaSyncCounts qsc = ep2_qsa_sync_counts(n_ctx, sh.page_size, sh.idx_block, cap_pages, cap_blocks);
    const int64_t used_pages = qsc.used_pages;
    const int64_t used_blocks = qsc.used_blocks;
    const int64_t tail_floats = (sh.idx_block - 1) * sh.idx_dim;

    if (kv_streamed_) {
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(r_[rk].dev);
            if (!ck(cudaStreamSynchronize(r_[rk].cs), "sync_to_prefill host kv", err)) return false;
        }
    }

    for (int64_t qi = 0; qi < nQ; ++qi) {
        QsaState& dst = ss0.qsa_states[(size_t) (qsa_ord_begin_ + qi)];
        const QsaState& s0 = r_[0].qsa_states[(size_t) qi];
        const QsaState& s1 = r_[1].qsa_states[(size_t) qi];

        if (!dst.kv_external && dst.kv_mode == 1) {
            if (s0.kv_mode != 1 || s1.kv_mode != 1 ||
                !dst.host.present() || !s0.host.present() || !s1.host.present()) {
                err = "ep2: sync_to_prefill streamed KV state mismatch";
                return false;
            }
            auto unpack_h = [&](void* hd_dst, const void* h0, const void* h1, int64_t hb) -> bool {
                return ep2_kv_host_unpack_plane(dst, hd_dst, s0, h0, s1, h1, used_pages, hb, err);
            };
            const int64_t ps = sh.page_size, hd = sh.head_dim;
            if (dst.kv_hybrid) {
                if (!unpack_h(dst.host.k_q, s0.host.k_q, s1.host.k_q, ps * hd) ||
                    !unpack_h(dst.host.k_scale, s0.host.k_scale, s1.host.k_scale, ps * (hd / 64) * 2) ||
                    !unpack_h(dst.host.v_q4, s0.host.v_q4, s1.host.v_q4, ps * (hd / 32) * 18))
                    return false;
            } else if (dst.kv_q4) {
                const int64_t hb = ps * (hd / 32) * 18;
                if (!unpack_h(dst.host.k_q4, s0.host.k_q4, s1.host.k_q4, hb) ||
                    !unpack_h(dst.host.v_q4, s0.host.v_q4, s1.host.v_q4, hb))
                    return false;
            } else if (dst.kv_int8) {
                const int64_t hb = ps * hd;
                const int64_t sb = ps * (hd / 64) * 2;
                if (!unpack_h(dst.host.k_q, s0.host.k_q, s1.host.k_q, hb) ||
                    !unpack_h(dst.host.v_q, s0.host.v_q, s1.host.v_q, hb) ||
                    !unpack_h(dst.host.k_scale, s0.host.k_scale, s1.host.k_scale, sb) ||
                    !unpack_h(dst.host.v_scale, s0.host.v_scale, s1.host.v_scale, sb))
                    return false;
            } else {
                const int64_t hb = ps * hd * 2;
                if (!unpack_h(dst.host.k_pool, s0.host.k_pool, s1.host.k_pool, hb) ||
                    !unpack_h(dst.host.v_pool, s0.host.v_pool, s1.host.v_pool, hb))
                    return false;
            }
            { OnDevice on0(d0); strata::kernels::kv_stream_reset(dst.map, r_[0].cs); }
        } else if (!dst.kv_external) {
            auto unpack_plane = [&](void* dst_dual, const void* src0, const void* src1, int64_t head_stride_b) -> bool {
                return ep2_kv_unpack_plane(d0, d1, p2p_active_, r_[0].cs, dst_dual, src0, src1, 0, used_pages,
                                           head_stride_b, err);
            };
            const int64_t ps = sh.page_size, hd = sh.head_dim;
            if (dst.kv_hybrid) {
                if (!unpack_plane(dst.k_q, s0.k_q, s1.k_q, ps * hd) ||
                    !unpack_plane(dst.k_scale, s0.k_scale, s1.k_scale, ps * (hd / 64) * 2) ||
                    !unpack_plane(dst.v_q4, s0.v_q4, s1.v_q4, ps * (hd / 32) * 18))
                    return false;
            } else if (dst.kv_q4) {
                const int64_t hb = ps * (hd / 32) * 18;
                if (!unpack_plane(dst.k_q4, s0.k_q4, s1.k_q4, hb) ||
                    !unpack_plane(dst.v_q4, s0.v_q4, s1.v_q4, hb))
                    return false;
            } else if (dst.kv_int8) {
                const int64_t hb = ps * hd;
                const int64_t sb = ps * (hd / 64) * 2;
                if (!unpack_plane(dst.k_q, s0.k_q, s1.k_q, hb) ||
                    !unpack_plane(dst.v_q, s0.v_q, s1.v_q, hb) ||
                    !unpack_plane(dst.k_scale, s0.k_scale, s1.k_scale, sb) ||
                    !unpack_plane(dst.v_scale, s0.v_scale, s1.v_scale, sb))
                    return false;
            } else {
                const int64_t hb = ps * hd * 2;
                if (!unpack_plane(dst.k_pool, s0.k_pool, s1.k_pool, hb) ||
                    !unpack_plane(dst.v_pool, s0.v_pool, s1.v_pool, hb))
                    return false;
            }
        }

        OnDevice on0(d0);
        if (!ck(cudaMemcpyAsync(dst.idx_tail, s0.idx_tail, (size_t) tail_floats * sizeof(float), cudaMemcpyDeviceToDevice, r_[0].cs), "back idx_tail", err) ||
            !ck(cudaMemcpyAsync(dst.idx_dead, s0.idx_dead, (size_t) sh.idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, r_[0].cs), "back idx_dead", err) ||
            (used_blocks > 0 && dst.idx_pooled != s0.idx_pooled &&
             !ck(cudaMemcpyAsync(dst.idx_pooled, s0.idx_pooled, (size_t) used_blocks * (size_t) sh.idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, r_[0].cs), "back idx_pooled", err)) ||
            !ck(cudaMemcpyAsync(dst.idx_block_pos, s0.idx_block_pos, qsc.idx_block_pos_bytes, cudaMemcpyDeviceToDevice, r_[0].cs), "back idx_bpos", err))
            return false;
    }

    if (ple_enabled_) {
        OnDevice on0(d0);
        const size_t hb = (size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
        if (!ck(cudaMemcpyAsync(ss0.ple.hist, r_[0].ple_hist, hb, cudaMemcpyDeviceToDevice, r_[0].cs), "back ple_hist", err))
            return false;
    }
    {
        OnDevice on0(d0);
        if (!ck(cudaStreamSynchronize(r_[0].cs), "sync_to_prefill", err)) return false;
    }
    return true;
}

void Ep2Decode::record_prologue(int rk, int T, cudaStream_t cs, unsigned long long* stamps) {
    using namespace strata::kernels;
    RankState& R = r_[rk];
    const ModelGeometry& g = g_;
    const ModelGeometry& gh = g_half_;
    const int64_t N = g.n_embd, HC = g.hc;
    const int64_t NH = gh.n_head, NKV = gh.n_head_kv, IQ = gh.idx_q_heads;

    const int miss_rk = miss_r1_ ? 1 : 0;
    ep2_prologue_copy(R.d_win_gen, rk == miss_rk ? R.d_miss_seq : nullptr, rk == miss_rk ? R.d_has_miss : nullptr,
                      R.tok, R.m_tok, T, R.step, R.m_step, (int) ((int64_t) T * kStepCount),
                      R.pos, R.m_pos, (int) ((int64_t) T * (NH + NKV + IQ)), cs,
                      stamps ? (stamps + kEp2StampWinIn) : nullptr);
    if (is_first_stage_) {
        native_embed()->gather_dev(R.tok, T, R.emb, cs);
        broadcast_streams(R.emb, R.R, N, (int) HC, T, cs);
    } else if (stage_in_ != nullptr) {
        ep2_stage_wait_f32(R.R, (int) ((int64_t) T * HC * N),
                           stage_in_->d_in_R[rk], stage_in_->d_in_flags[rk],
                           R.m_err, R.d_win_gen, 0u, timeout_cycles_, cs);
#if defined(STRATA_HAVE_DFLASH2)
        if (rk == 0 && df2_landing_ != nullptr && df2_n_taps_ > 0 &&
            stage_in_->n_s0_taps > 0 && stage_in_->d_in_taps[0] != nullptr) {
            for (int i = 0; i < stage_in_->n_s0_taps; ++i) {
                const float* src = stage_in_->d_in_taps[0] + (size_t) i * (size_t) stage_in_->tap_floats;
                float* dst = df2_landing_ + (size_t) stage_in_->s0_tap_slots[i] * (size_t) N;
                df2_tap_rows(src, dst, (int64_t) df2_n_taps_ * N, N, 1, T, cs);
            }
        }
#endif
    }
}

void Ep2Decode::record_layer_mixer(int rk, int T, int64_t l, int64_t gi, int64_t qi, uint32_t& ar_step,
                                   bool self_commit, cudaStream_t cs, const ProfileHooks* prof,
                                   unsigned long long* stamps) {
    using namespace strata::kernels;
    RankState& R = r_[rk];
    const ModelGeometry& g = g_;
    const ModelGeometry& gh = g_half_;
    const QsaShapes sh = qsa_shapes(gh);
    const int64_t N = g.n_embd, HC = g.hc;
    const ModelGeometry& gr = g_rank_[rk];
    const int64_t C = gr.ssm_conv_channels, ZV = gr.ssm_value_dim, HK = gr.ssm_k_heads, HV = gr.ssm_v_heads;
    const int64_t NH = gh.n_head, NKV = gh.n_head_kv, HD = gh.head_dim;
    const int64_t IQ = gh.idx_q_heads, ID = gh.idx_key_dim;
    const int64_t MT = max_t_;
    const float EPS = (float) g.rms_eps;
    const uint64_t gdn_floats = (uint64_t) gr.ssm_state_size * HV * gr.ssm_state_size +
                                (uint64_t) C * (gr.ssm_d_conv - 1);
    const int64_t TS = (sh.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int ar_stride = (int) (max_t_ * N);
    int32_t* const pos_k = R.pos + (size_t) T * NH;
    int32_t* const pos_i = pos_k + (size_t) T * NKV;
    auto Rt = [&](int t) { return R.R + (size_t) t * HC * N; };
    const GrShapes gs{N, HC, g.hc_lr};
    const LayerShard& ls = R.layers[(size_t) l];
    bool pending = (l > layer_begin_);

    if (l == 1 && ple_enabled_) {
        if (stamps != nullptr) {
            wait_flag_ge_stamped(R.m_ple_ready, 1u, stamps + kEp2StampPleWaitIn, stamps + kEp2StampPleWaitOut, cs);
        } else {
            wait_flag_ge(R.m_ple_ready, 1u, cs);
        }
        copy_from_mapped(R.ple, R.m_ple, (int64_t) T * N, cs);
        float* normalized = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(R.ple_scratch) + ple_block_scratch_bytes());
        for (int t = 0; t < T; ++t) {
            if (pending) gr_write(Rt(t), R.bo + (size_t) t * N, R.inj2 + (size_t) t * HC, gs, Rt(t), cs);
            PleOut po;
            po.normalized = normalized;
            po.result = Rt(t);
            ple_block(R.ple + (size_t) t * N, Rt(t), R.ple_hist, R.ple_w, po, R.ple_scratch, cs);
            ple_history_advance(R.ple_hist, normalized, cs);
            if (!self_commit) copy_from_mapped(R.hist_snap + (size_t) t * HS, R.ple_hist, HS, cs);
        }
        pending = false;
    }

    bool q8_mix = false;
    if (hc_split_active_) {
        ep2_hc_q8_split_multi(R.R, R.bo, R.inj2, pending, ls.hc_norm[0], ls.hc_q8_down[0], ls.hc_q8_up[0],
                              rk == 0 ? (int) N : (int) (N / 2), ls.hc_q8_inj[0], ls.hc_inj[0], EPS, T,
                              R.xn, R.rs, R.lo, R.inj, R.mixed, R.xq,
                              R.mbox_peer_buf, R.mbox_local_buf, ar_stride,
                              R.mbox_peer_flag, R.mbox_local_flag, R.m_err, R.d_win_gen, ar_step, rk,
                              timeout_cycles_, cs);
        q8_mix = true;
    } else if (hc_fast_active_) {
        ep2_hc_q8_pascal_multi(R.R, R.bo, R.inj2, pending, ls.hc_norm[0], ls.hc_q8_down[0], ls.hc_q8_up[0],
                               ls.hc_q8_inj[0], ls.hc_inj[0], EPS, T, R.xn, R.rs, R.inj, R.mixed, R.xq, cs);
        q8_mix = true;
    } else {
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& a = fa[t];
            a.R = Rt(t); a.R_out = Rt(t); a.apply = pending;
            a.bo_prev = R.bo + (size_t) t * N; a.inj_prev = R.inj2 + (size_t) t * HC;
            a.w_norm = ls.hc_norm[0];
            a.w_down = ls.hc_down[0]; a.w_up = ls.hc_up[0]; a.w_inject = ls.hc_inj[0];
            a.q8_down = ls.hc_q8_down[0]; a.q8_up = ls.hc_q8_up[0]; a.q8_inject = ls.hc_q8_inj[0];
            a.s_down = ls.hc_s_down[0]; a.s_up = ls.hc_s_up[0];
            a.eps = EPS;
            a.lo = R.lo + (size_t) t * g.hc_lr;
            a.rs = R.rs + (size_t) t * HC;
            a.inject_out = R.inj + (size_t) t * HC;
            a.mixed = R.mixed + (size_t) t * N;
            a.q8_cnt = R.qcnt;
            a.q8_mixed = R.xq + (size_t) t * (size_t) (N / 32) * 36;
        }
        q8_mix = fused_gr_read_multi(fa, T, R.xn, cs);
    }
    if (prof && prof->ev) cudaEventRecord(prof->ev[0], cs);
#if defined(STRATA_HAVE_DFLASH2)
    if (rk == 0) {
        if (stage_out_ != nullptr && stage_out_->n_s0_taps > 0 && stage_out_->d_out_taps != nullptr) {
            for (int i = 0; i < stage_out_->n_s0_taps; ++i) {
                if (stage_out_->s0_tap_layers[i] == (int) l) {
                    float* dst = stage_out_->d_out_taps + (size_t) i * (size_t) stage_out_->tap_floats;
                    df2_tap_rows(R.mixed, dst, N, N, 1, T, cs);
                }
            }
        }
        if (df2_landing_ != nullptr && df2_n_taps_ > 0 && l >= 0 && l < (int64_t) df2_tap_slot_.size() &&
            df2_tap_slot_[(size_t) l] >= 0) {
            float* dst = df2_landing_ + (size_t) df2_tap_slot_[(size_t) l] * (size_t) N;
            df2_tap_rows(R.mixed, dst, (int64_t) df2_n_taps_ * N, N, 1, T, cs);
        }
    }
#endif

    bool il_ready = false;
    auto mm = [&](const NativeSlice& w, float* out, int n_in, int n_out) {
        if (ep2_mmvq_il_on() && native_mmvq_il_supported(w.type, T, n_out)) {
            if (!il_ready && T >= 2) {
                native_q8_1_interleave(R.xq, R.xil, n_in, T, cs);
                il_ready = true;
            }
            native_mmvq_il(w.type, w.data, R.xq, R.xil, out, n_in, n_out, T, cs);
        } else {
            native_mmvq(w.type, w.data, R.xq, out, n_in, n_out, T, cs);
        }
    };

    if (!is_qsa_layer(g, l)) {
        float* state = R.gdn_state + (size_t) gi * gdn_floats;
        float* conv = state + (uint64_t) gh.ssm_state_size * HV * gh.ssm_state_size;
        float* qkv = R.qkv_L + (size_t) gi * MT * C;
        float* hb = R.h_L + (size_t) gi * MT * C;
        float* gate = R.gate_L + (size_t) gi * MT * HV;
        float* beta = R.beta_L + (size_t) gi * MT * HV;

        if (!q8_mix) native_quantize_q8_1(R.mixed, R.xq, (int) N, T, cs);
        mm(ls.gdn_qkv, qkv, (int) N, (int) C);
        gdn_conv_ab_multi(conv, qkv, ls.gdn_conv, hb, (int) C, (int) (2 * HK), EPS, T, 0, self_commit,
                          R.mixed, ls.gdn_alpha, ls.gdn_beta, ls.gdn_dt, ls.gdn_a, gate, beta, (int) N, (int) HV, cs);
        mm(ls.gdn_gate, R.z, (int) N, (int) ZV);
        gdn_step_norm_multi(state, hb, (int) C, gate, beta, R.z, ls.gdn_norm, EPS, R.y,
                            (int) HK, (int) HV, T, self_commit ? R.one : nullptr, cs, 0, R.xq);
        il_ready = false;
        mm(ls.gdn_out, R.bo, (int) ZV, (int) N);
    } else {
        QsaState& st = R.qsa_states[(size_t) qi];
        float* idx_raw = R.idx_raw_L + (size_t) qi * MT * ID;
        if (!q8_mix) native_quantize_q8_1(R.mixed, R.xq, (int) N, T, cs);

        const bool idx_early_r1 = (idx_r1_ && rk == 1 && R.m_sel_buf != nullptr && R.m_sel_flag != nullptr);
        if (!self_commit) copy_from_mapped(R.tail_snap + (size_t) qi * TS, st.idx_tail, TS, cs);
        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
        bf16_gemv_fp32_mmvf_multi(R.mixed, N, ls.idx_k, idx_raw, ID, N, ID, T, cs);
        if (idx_early_r1) {
            native_qsa_indexer_append_steps(idx_raw, R.step + kStepPos, kStepCount, T, 0,
                                            ls.idx_k_norm, EPS, ib, sh, st.max_cells, rope_scaling(), cs);
            bf16_gemv_fp32_mmvf_multi(R.mixed, N, ls.idx_q, R.qidx, IQ * ID, N, IQ * ID, T, cs);
            native_qsa_rms_norm_rope(R.qidx, (int) ID, ls.idx_q_norm, R.qidx, (int) (T * IQ), (int) ID,
                                     (int) sh.n_rot, EPS, rope_scaling(), pos_i, cs);
            qsa_block_scores(st.idx_pooled, st.idx_dead, R.qidx, R.step, T, max_blocks_, sh, R.scores, cs);
            qsa_block_topk(R.scores, R.step, T, max_blocks_, cap_, sh, R.sel, cs);
            ep2_stage_push_f32(reinterpret_cast<const float*>(R.sel), (int) (T * cap_),
                               reinterpret_cast<float*>(R.m_sel_buf + (size_t) qi * (size_t) max_t_ * (size_t) cap_),
                               R.m_sel_flag, R.d_win_gen, (uint32_t) qi, cs);
        }
        mm(ls.qsa_k, R.kcur, (int) N, (int) (NKV * HD));
        mm(ls.qsa_v, R.vcur, (int) N, (int) (NKV * HD));
        native_qsa_rms_norm_rope(R.kcur, (int) HD, ls.qsa_k_norm, R.kcur, (int) (T * NKV), (int) HD,
                                 (int) sh.n_rot, EPS, rope_scaling(), pos_k, cs);
        if (st.kv_rot) {
            fwht256_inplace_cuda(R.kcur, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(R.vcur, (int64_t) T * NKV, cs);
        } else if (st.kv_hybrid) {
            fwht256_inplace_cuda(R.vcur, (int64_t) T * NKV, cs);
        }

        const bool mirror = st.host.present();
        if (st.kv_hybrid) {
            const KvHostPools hk = kv_hybrid_k_half(st.host);
            const KvHostPools hv = kv_hybrid_v_half(st.host);
            kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, R.step, kStepCount,
                               R.kcur, R.kcur, (int) (NKV * HD), T, sh, cs, mirror ? &hk : nullptr);
            kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, R.step, kStepCount, T, R.vcur, R.vcur, sh, cs,
                               mirror ? &hv : nullptr);
        } else if (st.kv_q4) {
            kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, R.step, kStepCount, T, R.kcur, R.vcur, sh, cs,
                               mirror ? &st.host : nullptr);
        } else if (st.kv_int8) {
            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, R.step, kStepCount,
                               R.kcur, R.vcur, (int) (NKV * HD), T, sh, cs, mirror ? &st.host : nullptr);
        } else {
            kv_append_steps(st.k_pool, st.v_pool, st.page_table, R.step, kStepCount,
                            R.kcur, R.vcur, (int) (NKV * HD), T, sh, cs, mirror ? &st.host : nullptr);
        }
        if (!idx_early_r1) {
            native_qsa_indexer_append_steps(idx_raw, R.step + kStepPos, kStepCount, T, 0,
                                            ls.idx_k_norm, EPS, ib, sh, st.max_cells, rope_scaling(), cs);
        }

        mm(ls.qsa_q, R.qfull, (int) N, (int) (NH * 2 * HD));
        native_qsa_rms_norm_rope(R.qfull, (int) (2 * HD), ls.qsa_q_norm, R.qcur, (int) (T * NH), (int) HD,
                                 (int) sh.n_rot, EPS, rope_scaling(), R.pos, cs);
        if (st.kv_rot) fwht256_inplace_cuda(R.qcur, (int64_t) T * NH, cs);

        if (idx_r1_ && R.m_sel_buf != nullptr && R.m_sel_flag != nullptr) {
            if (rk == 0) {
                ep2_stage_wait_f32(reinterpret_cast<float*>(R.sel), (int) (T * cap_),
                                   reinterpret_cast<const float*>(R.m_sel_buf + (size_t) qi * (size_t) max_t_ * (size_t) cap_),
                                   R.m_sel_flag, R.m_err, R.d_win_gen, (uint32_t) qi, timeout_cycles_, cs);
            }
        } else {
            bf16_gemv_fp32_mmvf_multi(R.mixed, N, ls.idx_q, R.qidx, IQ * ID, N, IQ * ID, T, cs);
            native_qsa_rms_norm_rope(R.qidx, (int) ID, ls.idx_q_norm, R.qidx, (int) (T * IQ), (int) ID,
                                     (int) sh.n_rot, EPS, rope_scaling(), pos_i, cs);
            qsa_block_scores(st.idx_pooled, st.idx_dead, R.qidx, R.step, T, max_blocks_, sh, R.scores, cs);
            qsa_block_topk(R.scores, R.step, T, max_blocks_, cap_, sh, R.sel, cs);
        }
        qsa_kv_resolve(st, gh, R.sel, R.step, T, cap_, cs);

        const QsaAttnPools pools = qsa_attn_pools(st);
        qsa_decode_attn_batch(R.qcur, pools, R.sel, R.step, cap_, sh, R.attn_scratch, R.attn, T, cs);
        if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(R.attn, (int64_t) T * NH, cs);
        ep2_qsa_gate_quantize_q8_1(R.attn, R.qfull, R.xq, T, (int) NH, (int) HD, cs);
        il_ready = false;
        mm(ls.qsa_o, R.bo, (int) (NH * HD), (int) N);
    }
    if (prof && prof->ev) cudaEventRecord(prof->ev[1], cs);

    ep2_allreduce_f32(R.bo, (int) (T * N), R.mbox_peer_buf, R.mbox_local_buf, ar_stride,
                      R.mbox_peer_flag, R.mbox_local_flag, R.m_err, R.d_win_gen, ar_step++, rk,
                      timeout_cycles_, cs, prof ? (prof->spin_ns ? prof->spin_ns + 0 : nullptr) : nullptr,
                      stamps ? (stamps + ep2_stamp_layer_off(l) + kEp2StampMixArIn) : nullptr);
    if (prof && prof->ev) cudaEventRecord(prof->ev[2], cs);
}

bool Ep2Decode::record_layer_ffn_local(int rk, int T, int64_t l, uint32_t& ar_step, cudaStream_t cs,
                                       const ProfileHooks* prof, unsigned long long* stamps) {
    using namespace strata::kernels;
    RankState& R = r_[rk];
    const ModelGeometry& g = g_;
    const int64_t N = g.n_embd, HC = g.hc, K = g.n_expert_used, NE = g.n_expert;
    const int ar_stride = (int) (max_t_ * N);
    const float EPS = (float) g.rms_eps;
    const auto& lay = strata::kernels::cpu::expert_layout();
    auto Rt = [&](int t) { return R.R + (size_t) t * HC * N; };
    const LayerShard& ls = R.layers[(size_t) l];

    bool q8_ffn = false;
    if (hc_split_active_) {
        ep2_hc_q8_split_multi(R.R, R.bo, R.inj, true, ls.hc_norm[1], ls.hc_q8_down[1], ls.hc_q8_up[1],
                              rk == 0 ? (int) N : (int) (N / 2), ls.hc_q8_inj[1], ls.hc_inj[1], EPS, T,
                              R.xn, R.rs, R.lo, R.inj2, R.mixed, R.nat_xq,
                              R.mbox_peer_buf, R.mbox_local_buf, ar_stride,
                              R.mbox_peer_flag, R.mbox_local_flag, R.m_err, R.d_win_gen, ar_step, rk,
                              timeout_cycles_, cs);
        q8_ffn = true;
    } else if (hc_fast_active_) {
        ep2_hc_q8_pascal_multi(R.R, R.bo, R.inj, true, ls.hc_norm[1], ls.hc_q8_down[1], ls.hc_q8_up[1],
                               ls.hc_q8_inj[1], ls.hc_inj[1], EPS, T, R.xn, R.rs, R.inj2, R.mixed, R.nat_xq, cs);
        q8_ffn = true;
    } else {
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& a = fa[t];
            a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
            a.bo_prev = R.bo + (size_t) t * N; a.inj_prev = R.inj + (size_t) t * HC;
            a.w_norm = ls.hc_norm[1];
            a.w_down = ls.hc_down[1]; a.w_up = ls.hc_up[1]; a.w_inject = ls.hc_inj[1];
            a.q8_down = ls.hc_q8_down[1]; a.q8_up = ls.hc_q8_up[1]; a.q8_inject = ls.hc_q8_inj[1];
            a.s_down = ls.hc_s_down[1]; a.s_up = ls.hc_s_up[1];
            a.eps = EPS;
            a.lo = R.lo + (size_t) t * g.hc_lr;
            a.rs = R.rs + (size_t) t * HC;
            a.inject_out = R.inj2 + (size_t) t * HC;
            a.mixed = R.mixed + (size_t) t * N;
            a.q8_cnt = R.qcnt;
            a.q8_mixed = R.nat_xq + (size_t) t * (size_t) (N / 32) * 36;
        }
        q8_ffn = fused_gr_read_multi(fa, T, R.xn, cs);
    }
    if (prof && prof->ev) cudaEventRecord(prof->ev[3], cs);

    const bool run_shexp = !(rk == 0 && shexp_r1_);
    bool sg_ready = false;
    if (run_shexp && shared_expert_native_bf16_enabled()) {
        sg_ready = bf16_gemv_fp32_mmvf_multi_aux(R.mixed, N, ls.router, R.router_logits, NE, N, NE, T,
                                                 ls.shexp_gate_inp, R.sh_g, 1, cs);
    }
    if (!sg_ready) {
        bf16_gemv_fp32_mmvf_multi(R.mixed, N, ls.router, R.router_logits, NE, N, NE, T, cs);
    }

    const int64_t capx = (int64_t) max_t_ * K;
    const int64_t cap_t = std::min<int64_t>(capx, (int64_t) T * K);
    const int miss_rk = miss_r1_ ? 1 : 0;
    const bool is_miss_rk = (rk == miss_rk);
    ep2_route_plan_publish_256x8(R.router_logits, R.ids, R.w, T,
                                 R.d_res + l * NE, R.cache_base, R.slot_off_d, (long long) R.blob_max,
                                 R.plan, (long long) capx,
                                 R.mixed, is_miss_rk ? (R.d_res_union + l * NE) : nullptr, (int) N, (int) l,
                                 is_miss_rk ? R.m_x : nullptr, is_miss_rk ? R.m_ids : nullptr,
                                 is_miss_rk ? R.m_miss_layer : nullptr, is_miss_rk ? R.m_miss_seq : nullptr,
                                 is_miss_rk ? R.d_miss_seq : nullptr, is_miss_rk ? R.d_has_miss : nullptr,
                                 is_miss_rk ? R.d_miss_layers : nullptr, cs,
                                 (is_miss_rk && adapt_enabled_) ? R.m_all_ids : nullptr,
                                 R.d_group_count,
                                 stamps ? (stamps + ep2_stamp_layer_off(l) + kEp2StampRouteIn) : nullptr);
    if (prof && prof->ev) cudaEventRecord(prof->ev[4], cs);

    if (!q8_ffn) {
        quantize_q8_1_rows(R.mixed, T, N, R.nat_xq, cs);
    }
    if (run_shexp) {
        NativeSharedWeights nsw;
        nsw.gate_type = ls.shexp_gate.type; nsw.gate_data = ls.shexp_gate.data;
        nsw.up_type = ls.shexp_up.type; nsw.up_data = ls.shexp_up.data;
        nsw.down_type = ls.shexp_down.type; nsw.down_data = ls.shexp_down.data;
        nsw.q8_1 = R.xq;
        nsw.q8_1_il = ep2_mmvq_il_on() ? R.xil : nullptr;
        if (!shared_expert_native_bf16_enabled()) f32_to_bf16_bulk(R.mixed, R.sh_bf16, (int64_t) T * N, cs);
        const int lfuse = (sg_ready ? 1 : 0) | (T >= 2 ? 2 : 0);
        shared_expert_multi(T, R.mixed, R.sh_bf16, nsw, ls.shexp_gate_inp,
                            R.sh_gate, R.sh_up, R.sh_g, R.shared, N, shexp_ff_[rk], cs, R.nat_xq, lfuse);
    }
    if (prof && prof->ev) cudaEventRecord(prof->ev[5], cs);

    const auto& f = lay.fmt[(size_t) l];
    if (f.had_gu) {
        hadamard_rows(R.mixed, R.nat_xr, T, N, f.had_block, R.had_sx, cs);
        quantize_q8_1_rows(R.nat_xr, T, N, R.nat_xq, cs);
    }

    const int32_t* p_counts = R.plan;
    const int32_t* p_start = R.plan + 4;
    const int32_t* p_dst = p_start + capx + 1;
    const int32_t* p_tok = p_dst + capx;
    const unsigned long long* p_ptr = reinterpret_cast<const unsigned long long*>(R.plan + plan_ptr_off_);
    auto L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
    if (f.had_d) { L.had_block = f.had_block; L.d_signs = R.had_sh; }
    native_expert_grouped(L, p_ptr, p_start, p_counts, p_dst, p_tok, cap_t, cap_t,
                          R.nat_xq, R.hit_scratch, R.hit_out, cs);
    if (prof && prof->ev) {
        cudaEventRecord(prof->ev[6], cs);
        cudaEventRecord(prof->ev[7], cs);
    }
    return sg_ready;
}

void Ep2Decode::record_layer_ffn_ar(int rk, int T, int64_t l, uint32_t& ar_step, bool sg_deferred,
                                    cudaStream_t cs, const ProfileHooks* prof, unsigned long long* stamps) {
    using namespace strata::kernels;
    RankState& R = r_[rk];
    const int64_t N = g_.n_embd, K = g_.n_expert_used, NE = g_.n_expert;
    const int64_t capx = (int64_t) max_t_ * K;
    const int32_t* p_counts = R.plan;
    const int32_t* p_dst = R.plan + 4 + capx + 1;
    const int ar_stride = (int) (max_t_ * N);
    const bool has_shexp = !(rk == 0 && shexp_r1_);
    const bool is_miss_rk = (rk == (miss_r1_ ? 1 : 0));
    ep2_moe_combine_allreduce(R.hit_out, p_dst, p_counts + 1, R.w, has_shexp ? R.shared : nullptr,
                              (has_shexp && sg_deferred) ? R.sh_g : nullptr,
                              R.bo, T, (int) N, (int) K,
                              is_miss_rk ? R.m_ymiss : nullptr, R.ids,
                              is_miss_rk ? (R.d_res_union + l * NE) : nullptr, (int) NE,
                              is_miss_rk ? R.d_has_miss : nullptr,
                              is_miss_rk ? R.m_miss_ack : nullptr,
                              R.d_hit_count,
                              R.mbox_peer_buf, R.mbox_local_buf, ar_stride,
                              R.mbox_peer_flag, R.mbox_local_flag, R.m_err,
                              R.d_win_gen, ar_step++, rk, timeout_cycles_, cs,
                              (is_miss_rk && prof && prof->spin_ns) ? (prof->spin_ns + 1) : nullptr,
                              (prof && prof->spin_ns) ? (prof->spin_ns + 2) : nullptr,
                              stamps ? (stamps + ep2_stamp_layer_off(l) + kEp2StampCombIn) : nullptr);
    if (prof && prof->ev) cudaEventRecord(prof->ev[8], cs);
}

void Ep2Decode::record_head(int rk, int T, uint32_t& ar_step, cudaStream_t cs, const ProfileHooks* prof,
                            unsigned long long* stamps) {
    using namespace strata::kernels;
    RankState& R = r_[rk];
    const ModelGeometry& g = g_;
    const int64_t N = g.n_embd, HC = g.hc;
    const int ar_stride = (int) (max_t_ * N);
    const float EPS = (float) g.rms_eps;
    auto Rt = [&](int t) { return R.R + (size_t) t * HC * N; };

    bool q8_head = false;
    if (hc_split_active_) {
        ep2_hc_q8_split_multi(R.R, R.bo, R.inj2, true, R.head.hc_norm, R.head.hc_q8_down, R.head.hc_q8_up,
                              rk == 0 ? (int) N : (int) (N / 2), nullptr, nullptr, EPS, T,
                              R.xn, R.rs, R.lo, nullptr, R.head_mixed, R.xq,
                              R.mbox_peer_buf, R.mbox_local_buf, ar_stride,
                              R.mbox_peer_flag, R.mbox_local_flag, R.m_err, R.d_win_gen, ar_step, rk,
                              timeout_cycles_, cs);
        q8_head = true;
    } else if (hc_fast_active_) {
        ep2_hc_q8_pascal_multi(R.R, R.bo, R.inj2, true, R.head.hc_norm, R.head.hc_q8_down, R.head.hc_q8_up,
                               nullptr, nullptr, EPS, T, R.xn, R.rs, nullptr, R.head_mixed, R.xq, cs);
        q8_head = true;
    } else {
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& a = fa[t];
            a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
            a.bo_prev = R.bo + (size_t) t * N; a.inj_prev = R.inj2 + (size_t) t * HC;
            a.w_norm = R.head.hc_norm;
            a.w_down = R.head.hc_down; a.w_up = R.head.hc_up; a.w_inject = nullptr;
            a.q8_down = R.head.hc_q8_down; a.q8_up = R.head.hc_q8_up; a.q8_inject = nullptr;
            a.s_down = R.head.hc_s_down; a.s_up = R.head.hc_s_up;
            a.eps = EPS;
            a.lo = R.lo + (size_t) t * g.hc_lr;
            a.rs = R.rs + (size_t) t * HC;
            a.mixed = R.head_mixed + (size_t) t * N;
            a.q8_cnt = R.qcnt;
            a.q8_mixed = R.xq + (size_t) t * (size_t) (N / 32) * 36;
        }
        q8_head = fused_gr_read_multi(fa, T, R.xn, cs);
    }
    if (prof && prof->ev) cudaEventRecord(prof->ev[0], cs);
    if (!q8_head) native_quantize_q8_1(R.head_mixed, R.xq, (int) N, T, cs);
    if (ep2_mmvq_il_on() && native_mmvq_il_supported(R.head.type, T, R.head.rows)) {
        if (T >= 2) native_q8_1_interleave(R.xq, R.xil, (int) N, T, cs);
        native_mmvq_il(R.head.type, R.head.w, R.xq, R.xil, R.head_logits, (int) N, R.head.rows, T, cs);
    } else {
        native_mmvq(R.head.type, R.head.w, R.xq, R.head_logits, (int) N, R.head.rows, T, cs);
    }
    argmax_rows_val_idx(R.head_logits, T, R.head.rows, R.head.row_offset, R.arg_scratch,
                        R.max_val, R.max_idx, cs);
    if (rk == 1) {
        ep2_head_push_argmax(R.max_val, R.max_idx, T, R.head_peer_val, R.head_peer_idx,
                             R.head_peer_flag, R.d_win_gen, cs,
                             stamps ? (stamps + kEp2StampHeadSyncIn) : nullptr);
    } else {
        ep2_head_wait_merge_done(R.max_val, R.max_idx, R.head_local_val, R.head_local_idx,
                                 T, R.m_out, R.m_win_done, R.head_local_flag, R.m_err,
                                 R.d_win_gen, timeout_cycles_, cs,
                                 prof ? (prof->spin_ns ? prof->spin_ns + 3 : nullptr) : nullptr,
                                 stamps ? (stamps + kEp2StampHeadSyncIn) : nullptr);
    }
    if (prof && prof->ev) cudaEventRecord(prof->ev[1], cs);
}

bool Ep2Decode::record_rank(int rk, int T, cudaStream_t cs, std::string& err) {
    (void) err;
    using namespace strata::kernels;
    const bool self_commit = (T == 1);
    unsigned long long* const st = r_[rk].d_stamps;
    record_prologue(rk, T, cs, st);
    int64_t gi = 0, qi = 0;
    uint32_t ar_step = 0;
    for (int64_t l = layer_begin_; l < layer_end_; ++l) {
        record_layer_mixer(rk, T, l, gi, qi, ar_step, self_commit, cs, nullptr, st);
        if (!is_qsa_layer(g_, l)) ++gi;
        else ++qi;
        const bool sg_def = record_layer_ffn_local(rk, T, l, ar_step, cs, nullptr, st);
        record_layer_ffn_ar(rk, T, l, ar_step, sg_def, cs, nullptr, st);
    }
    if (is_last_stage_) {
        record_head(rk, T, ar_step, cs, nullptr, st);
    } else {
        RankState& R = r_[rk];
        const int64_t N = g_.n_embd, HC = g_.hc;
        const GrShapes gs{N, HC, g_.hc_lr};
        for (int t = 0; t < T; ++t) {
            float* Rt = R.R + (size_t) t * HC * N;
            gr_write(Rt, R.bo + (size_t) t * N, R.inj2 + (size_t) t * HC, gs, Rt, cs);
        }
        if (rk == 0) {
            if (stage_out_ != nullptr) {
                ep2_stage_push_f32(R.R, (int) ((int64_t) T * HC * N),
                                   stage_out_->d_out_R, stage_out_->d_out_flags,
                                   R.d_win_gen, 0u, cs);
            }
            ep2_signal_done(R.m_win_done, cs);
        }
    }
    return true;
}

bool Ep2Decode::run_check_first_token(int32_t token, int64_t pos0, ExpertDispatch& cpu_dispatch, std::string& err) {
    if (!wt0_ || !head0_ || !ss0_) return true;
    using namespace strata::kernels;
    const int d0 = r_[0].dev, d1 = r_[1].dev;
    const ModelGeometry& g = g_;
    const QsaShapes sh = qsa_shapes(g);
    const int64_t N = g.n_embd, HC = g.hc, K = g.n_expert_used, NE = g.n_expert;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const int64_t NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const float EPS = (float) g.rms_eps;
    const uint64_t gdn_full_floats =
        (uint64_t) g.ssm_state_size * HV * g.ssm_state_size + (uint64_t) C * (g.ssm_d_conv - 1);
    const int64_t ref_cap = qsa_selection_width(kTopkMaxCells, sh);
    const int64_t ref_max_blocks = (ss0_->max_cells + sh.idx_block - 1) / sh.idx_block + 2;
    const int64_t ref_attn_scr = (int64_t) qsa_decode_attn_scratch_floats(ref_cap, sh);
    const uint64_t max_in = std::max<uint64_t>(N, std::max<uint64_t>(ZV, NH * HD));
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (sh.idx_block - 1) * ID;

    unsigned long long saved_h0 = 0, saved_h1 = 0, saved_g0 = 0, saved_g1 = 0, saved_ml = 0;
    const int miss_rk_chk = miss_r1_ ? 1 : 0;
    { OnDevice on0(d0); cudaMemcpy(&saved_h0, r_[0].d_hit_count, sizeof(saved_h0), cudaMemcpyDeviceToHost); cudaMemcpy(&saved_g0, r_[0].d_group_count, sizeof(saved_g0), cudaMemcpyDeviceToHost); }
    { OnDevice on1(d1); cudaMemcpy(&saved_h1, r_[1].d_hit_count, sizeof(saved_h1), cudaMemcpyDeviceToHost); cudaMemcpy(&saved_g1, r_[1].d_group_count, sizeof(saved_g1), cudaMemcpyDeviceToHost); }
    { OnDevice onm(r_[miss_rk_chk].dev); cudaMemcpy(&saved_ml, r_[miss_rk_chk].d_miss_layers, sizeof(saved_ml), cudaMemcpyDeviceToHost); }

    std::vector<float> saved_ple_hist;
    if (ple_enabled_) {
        saved_ple_hist.resize((size_t) HS);
        OnDevice on0(d0);
        cudaMemcpy(saved_ple_hist.data(), ss0_->ple.hist, (size_t) HS * sizeof(float), cudaMemcpyDeviceToHost);
    }

    struct RefWs {
        int dev = -1;
        void* arena = nullptr;
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr, *sel = nullptr, *ids = nullptr;
        float *emb = nullptr, *R = nullptr, *bo = nullptr, *inj = nullptr, *inj2 = nullptr;
        float *lo = nullptr, *rs = nullptr, *mixed = nullptr, *xn = nullptr, *ple = nullptr, *ple_hist = nullptr;
        float *qkv = nullptr, *hb = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *y = nullptr;
        float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr;
        float *idx_raw = nullptr, *qidx = nullptr, *scores = nullptr, *attn = nullptr, *attn32 = nullptr, *attn_scr = nullptr;
        float *router_logits = nullptr, *w = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr, *shared = nullptr;
        float *head_mixed = nullptr, *logits = nullptr;
        uint16_t* sh_bf16 = nullptr;
        uint8_t* xq = nullptr;
        ~RefWs() {
            if (arena && dev >= 0) {
                OnDevice on(dev);
                cudaFree(arena);
            }
        }
    } ref;
    ref.dev = d0;

    {
        OnDevice on0(d0);
        auto carve = [&](Bump& b) {
            ref.tok = b.take<int32_t>(1);
            ref.step = b.take<int32_t>(kStepCount);
            ref.pos = b.take<int32_t>(NH + NKV + IQ);
            ref.emb = b.take<float>(N);
            ref.R = b.take<float>(HC * N);
            ref.bo = b.take<float>(N);
            ref.inj = b.take<float>(HC);
            ref.inj2 = b.take<float>(HC);
            ref.lo = b.take<float>((uint64_t) g.hc_lr);
            ref.rs = b.take<float>(HC);
            ref.mixed = b.take<float>(N);
            ref.xn = b.take<float>(HC * N);
            ref.ple = b.take<float>(N);
            ref.ple_hist = b.take<float>(HS);
            ref.xq = b.take<uint8_t>(native_q8_1_bytes((int) max_in, 1));
            ref.qkv = b.take<float>(C);
            ref.hb = b.take<float>(C);
            ref.gate = b.take<float>(HV);
            ref.beta = b.take<float>(HV);
            ref.z = b.take<float>(ZV);
            ref.y = b.take<float>(ZV);
            ref.qfull = b.take<float>(NH * 2 * HD);
            ref.qcur = b.take<float>(NH * HD);
            ref.kcur = b.take<float>(NKV * HD);
            ref.vcur = b.take<float>(NKV * HD);
            ref.idx_raw = b.take<float>(ID);
            ref.qidx = b.take<float>(IQ * ID);
            ref.scores = b.take<float>((uint64_t) ref_max_blocks);
            ref.sel = b.take<int32_t>((uint64_t) ref_cap);
            ref.attn = b.take<float>(NH * HD);
            ref.attn32 = b.take<float>(NH * HD);
            ref.attn_scr = b.take<float>((uint64_t) ref_attn_scr);
            ref.router_logits = b.take<float>(NE);
            ref.ids = b.take<int32_t>(K);
            ref.w = b.take<float>(K);
            ref.sh_bf16 = b.take<uint16_t>(N);
            ref.sh_gate = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_up = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_g = b.take<float>(1);
            ref.shared = b.take<float>(N);
            ref.head_mixed = b.take<float>(N);
            ref.logits = b.take<float>((uint64_t) n_vocab_);
        };
        Bump sz{};
        carve(sz);
        if (!ck(cudaMalloc(&ref.arena, (size_t) sz.off), "check ref arena", err) ||
            !ck(cudaMemset(ref.arena, 0, (size_t) sz.off), "check zero ref arena", err))
            return false;
        Bump b{static_cast<uint8_t*>(ref.arena), 0};
        carve(b);
    }

    auto restore_all = [&]() {
        if (ple_enabled_) {
            { OnDevice on0(d0); cudaMemcpy(ss0_->ple.hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice); cudaMemcpy(r_[0].ple_hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice); }
            { OnDevice on1(d1); cudaMemcpy(r_[1].ple_hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice); }
        }
        { OnDevice on0(d0); cudaMemcpy(r_[0].d_hit_count, &saved_h0, sizeof(saved_h0), cudaMemcpyHostToDevice); cudaMemcpy(r_[0].d_group_count, &saved_g0, sizeof(saved_g0), cudaMemcpyHostToDevice); }
        { OnDevice on1(d1); cudaMemcpy(r_[1].d_hit_count, &saved_h1, sizeof(saved_h1), cudaMemcpyHostToDevice); cudaMemcpy(r_[1].d_group_count, &saved_g1, sizeof(saved_g1), cudaMemcpyHostToDevice); }
        { OnDevice onm(r_[miss_rk_chk].dev); cudaMemcpy(r_[miss_rk_chk].d_miss_layers, &saved_ml, sizeof(saved_ml), cudaMemcpyHostToDevice); }
    };

    // Stage inputs for both EP2 and 1-card reference.
    stage_inputs(1, &token, pos0);
    if (ple_enabled_) {
        uint32_t ple_rows[PLE_N_HEADS];
        int32_t pv[2] = {ss0_->ple_prev[0], ss0_->ple_prev[1]};
        ngram_rows(&token, pv, 1, ss0_->ple.consts, ple_rows);
        std::string perr;
        if (!ss0_->ple.table->gather_batch(ple_rows, 1, h_ple_, perr)) {
            restore_all();
            err = "ep2 check: PLE gather failed: " + perr;
            return false;
        }
        store_fence();
        *(volatile uint32_t*) h_ple_ready_ = 1u;
        store_fence();
        OnDevice on0(d0);
        cudaMemcpy(ref.ple, h_ple_, (size_t) N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(ref.ple_hist, saved_ple_hist.data(), (size_t) HS * sizeof(float), cudaMemcpyHostToDevice);
    }
    {
        int32_t hstep[kStepCount];
        qsa_step_fill(hstep, pos0, sh);
        std::vector<int32_t> hpos((size_t) (NH + NKV + IQ), (int32_t) pos0);
        OnDevice on0(d0);
        cudaMemcpy(ref.tok, &token, sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(ref.step, hstep, sizeof(hstep), cudaMemcpyHostToDevice);
        cudaMemcpy(ref.pos, hpos.data(), hpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        native_embed()->gather_dev(ref.tok, 1, ref.emb, r_[0].cs);
        broadcast_streams(ref.emb, ref.R, N, (int) HC, 1, r_[0].cs);
        if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref prologue", err)) { restore_all(); return false; }
    }
    { OnDevice on0(d0); record_prologue(0, 1, r_[0].cs); }
    { OnDevice on1(d1); record_prologue(1, 1, r_[1].cs); }
    { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 prologue0", err)) { restore_all(); return false; } }
    { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 prologue1", err)) { restore_all(); return false; } }

    auto vec_err = [](const std::vector<float>& a, const std::vector<float>& b, float& max_abs, float& rel_l2) {
        double d2 = 0.0, n2 = 0.0;
        float ma = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > ma) ma = d;
            d2 += (double) d * (double) d;
            n2 += (double) a[i] * (double) a[i];
        }
        max_abs = ma;
        rel_l2 = (float) (std::sqrt(d2) / std::max(std::sqrt(n2), 1e-12));
    };

    const std::vector<int32_t> all_miss((size_t) (g.n_layers * NE), -1);
    std::vector<float> ref_R(HC * N), ep2_R(HC * N);
    std::vector<float> ref_attn(N), ep2_attn(N);
    std::vector<float> ref_sh(N), ep2_sh0(N), ep2_sh1(N), ep2_sh(N);
    std::vector<float> ref_moe(N), ep2_moe(N), ref_ffn(N), ep2_ffn(N);
    std::vector<float> ref_x_h(N), ref_exp_out(K * N);
    std::vector<int32_t> ref_ids_h(K), ep2_ids_h(K);
    std::vector<float> ref_w_h(K);

    struct IdxSnap {
        std::vector<float> tail, dead, pooled;
        int32_t bpos = 0;
        int64_t b0 = 0, nb = 0;
    };
    auto save_idx = [&](int dev, const QsaState& st) -> IdxSnap {
        IdxSnap sn;
        sn.tail.resize((size_t) TS);
        sn.dead.resize((size_t) ID);
        sn.b0 = pos0 / sh.idx_block;
        sn.nb = std::max<int64_t>(0, std::min<int64_t>(2, st.idx_pooled_rows - sn.b0));
        if (sn.nb > 0) sn.pooled.resize((size_t) (sn.nb * ID));
        OnDevice on(dev);
        cudaMemcpy(sn.tail.data(), st.idx_tail, (size_t) TS * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(sn.dead.data(), st.idx_dead, (size_t) ID * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&sn.bpos, st.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (sn.nb > 0)
            cudaMemcpy(sn.pooled.data(), st.idx_pooled + sn.b0 * ID, (size_t) (sn.nb * ID) * sizeof(float), cudaMemcpyDeviceToHost);
        return sn;
    };
    auto restore_idx = [&](int dev, QsaState& st, const IdxSnap& sn) {
        OnDevice on(dev);
        cudaMemcpy(st.idx_tail, sn.tail.data(), (size_t) TS * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(st.idx_dead, sn.dead.data(), (size_t) ID * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(st.idx_block_pos, &sn.bpos, sizeof(int32_t), cudaMemcpyHostToDevice);
        if (sn.nb > 0)
            cudaMemcpy(st.idx_pooled + sn.b0 * ID, sn.pooled.data(), (size_t) (sn.nb * ID) * sizeof(float), cudaMemcpyHostToDevice);
    };

    const int64_t saved_layers = cpu_dispatch.layers;
    const int32_t* saved_host_res = cpu_dispatch.host_res;
    GpuPlanSink* saved_plan = cpu_dispatch.plan;
    const int saved_pcie = cpu_dispatch.pcie_num;
    PeerExperts* saved_peer = cpu_dispatch.peer;
    const bool saved_sparse = cpu_dispatch.ep2_sparse_miss;
    auto* saved_lookahead = cpu_dispatch.lookahead;
    auto restore_dispatch = [&]() {
        cpu_dispatch.layers = saved_layers;
        cpu_dispatch.host_res = saved_host_res;
        cpu_dispatch.plan = saved_plan;
        cpu_dispatch.pcie_num = saved_pcie;
        cpu_dispatch.peer = saved_peer;
        cpu_dispatch.ep2_sparse_miss = saved_sparse;
        cpu_dispatch.lookahead = saved_lookahead;
    };

    std::fprintf(stderr, "strata ep2 check: comparing 1-card REF vs EP2 on token=%d pos=%lld (hc=%s, gdn=%s)\n",
                 (int) token, (long long) pos0, hc_q8_active_ ? "Q8_0" : "BF16", gdn_grouped_ ? "grouped" : "tiled");

    int64_t gi = 0, qi = 0;
    uint32_t ar0 = 0, ar1 = 0;
    uint32_t served = 0;
    const GrShapes gs{N, HC, g.hc_lr};
    int32_t* const ref_pos_k = ref.pos + NH;
    int32_t* const ref_pos_i = ref_pos_k + NKV;

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const bool is_qsa = is_qsa_layer(g, l);
        IdxSnap sn_ref, sn_r0, sn_r1;
        if (is_qsa) {
            sn_ref = save_idx(d0, ss0_->qsa_states[(size_t) qi]);
            sn_r0 = save_idx(d0, r_[0].qsa_states[(size_t) qi]);
            sn_r1 = save_idx(d1, r_[1].qsa_states[(size_t) qi]);
        }

        // --- A. EP2 mixer ---
        { OnDevice on0(d0); record_layer_mixer(0, 1, l, gi, qi, ar0, false, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
        { OnDevice on1(d1); record_layer_mixer(1, 1, l, gi, qi, ar1, false, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
        { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 mix0", err)) { if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); } restore_dispatch(); restore_all(); return false; } }
        { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 mix1", err)) { if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); } restore_dispatch(); restore_all(); return false; } }
        if (*(volatile const uint32_t*) h_err_ != 0u) {
            if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); }
            restore_dispatch(); restore_all();
            err = "ep2 check: device error/timeout code " + std::to_string(*(volatile const uint32_t*) h_err_);
            return false;
        }
        {
            OnDevice on0(d0);
            cudaMemcpy(ep2_R.data(), r_[0].R, (size_t) (HC * N) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ep2_attn.data(), r_[0].bo, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
        }

        // --- B. 1-card REF mixer ---
        {
            OnDevice on0(d0);
            const LayerView v(*wt0_, l);
            bool pending = (l > 0);
            if (l == 1 && ple_enabled_) {
                float* normalized = reinterpret_cast<float*>(
                    reinterpret_cast<uint8_t*>(r_[0].ple_scratch) + ple_block_scratch_bytes());
                if (pending) gr_write(ref.R, ref.bo, ref.inj2, gs, ref.R, r_[0].cs);
                PleOut po;
                po.normalized = normalized;
                po.result = ref.R;
                ple_block(ref.ple, ref.R, ref.ple_hist, ss0_->ple.w, po, r_[0].ple_scratch, r_[0].cs);
                ple_history_advance(ref.ple_hist, normalized, r_[0].cs);
                pending = false;
            }
            const WeightRef* wn = v.get("hc_attn_norm.weight");
            const WeightRef* wd = v.get("hc_attn_down.weight");
            const WeightRef* wu = v.get("hc_attn_up.weight");
            const WeightRef* wi = v.get("hc_attn_inject.weight");
            FusedGrArgs a{};
            a.R = ref.R; a.R_out = ref.R; a.apply = pending;
            a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
            a.w_norm = static_cast<const float*>(wn->data);
            const bool uq8 = (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr);
            if (uq8) {
                a.q8_down = static_cast<const uint8_t*>(wd->hc_q8);
                a.q8_up = static_cast<const uint8_t*>(wu->hc_q8);
                if (wi->hc_q8 != nullptr) a.q8_inject = static_cast<const uint8_t*>(wi->hc_q8);
                else a.w_inject = static_cast<const uint16_t*>(wi->data);
            } else {
                a.w_down = static_cast<const uint16_t*>(wd->data);
                a.w_up = static_cast<const uint16_t*>(wu->data);
                a.w_inject = static_cast<const uint16_t*>(wi->data);
                a.s_down = wd->q8_scale;
                a.s_up = wu->q8_scale;
            }
            a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.inject_out = ref.inj; a.mixed = ref.mixed;
            fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);

            if (!is_qsa) {
                const WeightRef* wqkv = v.get("attn_qkv.weight");
                const WeightRef* wg = v.get("attn_gate.weight");
                const WeightRef* wout = v.get("ssm_out.weight");
                const WeightRef* wa = v.get("ssm_alpha.weight");
                const WeightRef* wb = v.get("ssm_beta.weight");
                const WeightRef* wc = v.get("ssm_conv1d.weight");
                const WeightRef* wnm = v.get("ssm_norm.weight");
                const WeightRef* wdt = v.get("ssm_dt.bias");
                const WeightRef* wsa = v.get("ssm_a");
                float* st = ss0_->gdn_state + (size_t) (gi - ss0_->gdn_ord0) * gdn_full_floats;
                float* cv = st + (uint64_t) g.ssm_state_size * HV * g.ssm_state_size;
                native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                native_mmvq(wqkv->native_type, wqkv->native_data, ref.xq, ref.qkv, (int) N, (int) C, 1, r_[0].cs);
                gdn_conv_l2_multi(cv, ref.qkv, static_cast<const float*>(wc->data), ref.hb, (int) C, (int) (2 * HK), EPS, 1, r_[0].cs, 0, false);
                gdn_ab_multi(ref.mixed, static_cast<const uint16_t*>(wa->data), static_cast<const uint16_t*>(wb->data),
                             static_cast<const float*>(wdt->data), static_cast<const float*>(wsa->data),
                             ref.gate, ref.beta, (int) N, (int) HV, 1, r_[0].cs);
                native_mmvq(wg->native_type, wg->native_data, ref.xq, ref.z, (int) N, (int) ZV, 1, r_[0].cs);
                gdn_step_norm_multi(st, ref.hb, (int) C, ref.gate, ref.beta, ref.z, static_cast<const float*>(wnm->data),
                                    EPS, ref.y, (int) HK, (int) HV, 1, nullptr, r_[0].cs, 0, nullptr);
                native_quantize_q8_1(ref.y, ref.xq, (int) ZV, 1, r_[0].cs);
                native_mmvq(wout->native_type, wout->native_data, ref.xq, ref.bo, (int) ZV, (int) N, 1, r_[0].cs);
            } else {
                QsaState& st = ss0_->qsa_states[(size_t) qi];
                const WeightRef* wq = v.get("attn_q.weight");
                const WeightRef* wk = v.get("attn_k.weight");
                const WeightRef* wv = v.get("attn_v.weight");
                const WeightRef* wo = v.get("attn_output.weight");
                const WeightRef* wqn = v.get("attn_q_norm.weight");
                const WeightRef* wkn = v.get("attn_k_norm.weight");
                const WeightRef* wik = v.get("indexer.k_proj.weight");
                const WeightRef* wikn = v.get("indexer.k_norm.weight");
                const WeightRef* wiq = v.get("indexer.q_proj.weight");
                const WeightRef* wiqn = v.get("indexer.q_norm.weight");
                native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wik->data), ref.idx_raw, ID, N, ID, 1, r_[0].cs);
                native_mmvq(wk->native_type, wk->native_data, ref.xq, ref.kcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                native_mmvq(wv->native_type, wv->native_data, ref.xq, ref.vcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                native_qsa_rms_norm_rope(ref.kcur, (int) HD, static_cast<const float*>(wkn->data), ref.kcur, (int) NKV, (int) HD,
                                         (int) sh.n_rot, EPS, rope_scaling(), ref_pos_k, r_[0].cs);
                if (st.kv_rot) { fwht256_inplace_cuda(ref.kcur, NKV, r_[0].cs); fwht256_inplace_cuda(ref.vcur, NKV, r_[0].cs); }
                else if (st.kv_hybrid) fwht256_inplace_cuda(ref.vcur, NKV, r_[0].cs);
                const bool mirror = st.host.present();
                if (st.kv_hybrid) {
                    const KvHostPools hk = kv_hybrid_k_half(st.host);
                    const KvHostPools hv = kv_hybrid_v_half(st.host);
                    kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, ref.step, kStepCount,
                                       ref.kcur, ref.kcur, (int) (NKV * HD), 1, sh, r_[0].cs, mirror ? &hk : nullptr);
                    kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, ref.step, kStepCount, 1, ref.vcur, ref.vcur, sh, r_[0].cs,
                                       mirror ? &hv : nullptr);
                } else if (st.kv_q4) {
                    kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, ref.step, kStepCount, 1, ref.kcur, ref.vcur, sh, r_[0].cs,
                                       mirror ? &st.host : nullptr);
                } else if (st.kv_int8) {
                    kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, ref.step, kStepCount,
                                       ref.kcur, ref.vcur, (int) (NKV * HD), 1, sh, r_[0].cs, mirror ? &st.host : nullptr);
                } else {
                    kv_append_steps(st.k_pool, st.v_pool, st.page_table, ref.step, kStepCount,
                                    ref.kcur, ref.vcur, (int) (NKV * HD), 1, sh, r_[0].cs, mirror ? &st.host : nullptr);
                }
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                native_qsa_indexer_append_steps(ref.idx_raw, ref.step + kStepPos, kStepCount, 1, 0,
                                                static_cast<const float*>(wikn->data), EPS, ib, sh, st.max_cells, rope_scaling(), r_[0].cs);
                native_mmvq(wq->native_type, wq->native_data, ref.xq, ref.qfull, (int) N, (int) (NH * 2 * HD), 1, r_[0].cs);
                native_qsa_rms_norm_rope(ref.qfull, (int) (2 * HD), static_cast<const float*>(wqn->data), ref.qcur, (int) NH, (int) HD,
                                         (int) sh.n_rot, EPS, rope_scaling(), ref.pos, r_[0].cs);
                if (st.kv_rot) fwht256_inplace_cuda(ref.qcur, NH, r_[0].cs);
                bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wiq->data), ref.qidx, IQ * ID, N, IQ * ID, 1, r_[0].cs);
                native_qsa_rms_norm_rope(ref.qidx, (int) ID, static_cast<const float*>(wiqn->data), ref.qidx, (int) IQ, (int) ID,
                                         (int) sh.n_rot, EPS, rope_scaling(), ref_pos_i, r_[0].cs);
                qsa_block_scores(st.idx_pooled, st.idx_dead, ref.qidx, ref.step, 1, ref_max_blocks, sh, ref.scores, r_[0].cs);
                qsa_block_topk(ref.scores, ref.step, 1, ref_max_blocks, ref_cap, sh, ref.sel, r_[0].cs);
                qsa_kv_resolve(st, g, ref.sel, ref.step, 1, ref_cap, r_[0].cs);
                const QsaAttnPools pools = qsa_attn_pools(st);
                qsa_decode_attn_batch(ref.qcur, pools, ref.sel, ref.step, ref_cap, sh, ref.attn_scr, ref.attn, 1, r_[0].cs);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(ref.attn, NH, r_[0].cs);
                native_qsa_gate_apply(ref.attn, ref.qfull, ref.attn32, (int) NH, (int) HD, r_[0].cs);
                native_quantize_q8_1(ref.attn32, ref.xq, (int) (NH * HD), 1, r_[0].cs);
                native_mmvq(wo->native_type, wo->native_data, ref.xq, ref.bo, (int) (NH * HD), (int) N, 1, r_[0].cs);
            }
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref mix", err)) {
                if (is_qsa) { restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref); restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0); restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1); }
                restore_dispatch(); restore_all(); return false;
            }
            cudaMemcpy(ref_R.data(), ref.R, (size_t) (HC * N) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_attn.data(), ref.bo, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
        }

        if (is_qsa) {
            restore_idx(d0, ss0_->qsa_states[(size_t) qi], sn_ref);
            restore_idx(d0, r_[0].qsa_states[(size_t) qi], sn_r0);
            restore_idx(d1, r_[1].qsa_states[(size_t) qi], sn_r1);
            ++qi;
        } else {
            ++gi;
        }

        // --- C. EP2 FFN (local + miss loop + AR) ---
        cpu_dispatch.host_res = host_res_union_.data();
        cpu_dispatch.plan = nullptr;
        cpu_dispatch.pcie_num = 0;
        cpu_dispatch.peer = nullptr;
        cpu_dispatch.ep2_sparse_miss = true;
        cpu_dispatch.lookahead = nullptr;
        bool sg_def0 = false, sg_def1 = false;
        { OnDevice on0(d0); sg_def0 = record_layer_ffn_local(0, 1, l, ar0, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
        { OnDevice on1(d1); sg_def1 = record_layer_ffn_local(1, 1, l, ar1, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
        float ep2_sh_scale0 = 1.0f, ep2_sh_scale1 = 1.0f;
        {
            OnDevice on0(d0);
            for (;;) {
                const uint32_t seq = *(volatile const uint32_t*) h_miss_seq_;
                if (seq > served) {
                    ++served;
                    const int32_t layer = *(volatile const int32_t*) h_miss_layer_;
                    cpu_dispatch.layers = layer;
                    expert_pool_dispatch_multi(cpu_dispatch, h_x_, h_ids_, 1, K, h_ymiss_);
                    if (cpu_dispatch.failed) { *(volatile uint32_t*) h_err_ = 5u; store_fence(); break; }
                    store_fence();
                    *(volatile uint32_t*) h_miss_ack_ = served;
                    store_fence();
                    continue;
                }
                if (*(volatile const uint32_t*) h_err_ != 0u) break;
                const cudaError_t q = cudaStreamQuery(r_[0].cs);
                if (q != cudaErrorNotReady && *(volatile const uint32_t*) h_miss_seq_ == served) break;
                cpu_pause();
            }
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 ffn0", err)) { restore_dispatch(); restore_all(); return false; }
            cudaMemcpy(ep2_sh0.data(), r_[0].shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ep2_ids_h.data(), r_[0].ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (sg_def0) {
                float g0 = 0.0f;
                cudaMemcpy(&g0, r_[0].sh_g, sizeof(float), cudaMemcpyDeviceToHost);
                ep2_sh_scale0 = 1.0f / (1.0f + std::exp(-g0));
            }
        }
        {
            OnDevice on1(d1);
            if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 ffn1", err)) { restore_dispatch(); restore_all(); return false; }
            cudaMemcpy(ep2_sh1.data(), r_[1].shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            if (sg_def1) {
                float g1 = 0.0f;
                cudaMemcpy(&g1, r_[1].sh_g, sizeof(float), cudaMemcpyDeviceToHost);
                ep2_sh_scale1 = 1.0f / (1.0f + std::exp(-g1));
            }
        }
        { OnDevice on0(d0); record_layer_ffn_ar(0, 1, l, ar0, sg_def0, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
        { OnDevice on1(d1); record_layer_ffn_ar(1, 1, l, ar1, sg_def1, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
        { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 ffn ar0", err)) { restore_dispatch(); restore_all(); return false; } cudaMemcpy(ep2_ffn.data(), r_[0].bo, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost); }
        { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 ffn ar1", err)) { restore_dispatch(); restore_all(); return false; } }
        for (int64_t i = 0; i < N; ++i) {
            ep2_sh[(size_t) i] = ep2_sh0[(size_t) i] * ep2_sh_scale0 + ep2_sh1[(size_t) i] * ep2_sh_scale1;
            ep2_moe[(size_t) i] = ep2_ffn[(size_t) i] - ep2_sh[(size_t) i];
        }

        // --- D. 1-card REF FFN (HC read + router + full shared expert + full CPU routed experts) ---
        {
            OnDevice on0(d0);
            const LayerView v(*wt0_, l);
            const WeightRef* wn = v.get("hc_ffn_norm.weight");
            const WeightRef* wd = v.get("hc_ffn_down.weight");
            const WeightRef* wu = v.get("hc_ffn_up.weight");
            const WeightRef* wi = v.get("hc_ffn_inject.weight");
            const WeightRef* wr = v.get("ffn_gate_inp.weight");
            const WeightRef* wgi = v.get("ffn_gate_inp_shexp.weight");
            const WeightRef* wsg = v.get("ffn_gate_shexp.weight");
            const WeightRef* wsu = v.get("ffn_up_shexp.weight");
            const WeightRef* wsd = v.get("ffn_down_shexp.weight");
            FusedGrArgs a{};
            a.R = ref.R; a.R_out = ref.R; a.apply = true;
            a.bo_prev = ref.bo; a.inj_prev = ref.inj;
            a.w_norm = static_cast<const float*>(wn->data);
            const bool uq8 = (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr);
            if (uq8) {
                a.q8_down = static_cast<const uint8_t*>(wd->hc_q8);
                a.q8_up = static_cast<const uint8_t*>(wu->hc_q8);
                if (wi->hc_q8 != nullptr) a.q8_inject = static_cast<const uint8_t*>(wi->hc_q8);
                else a.w_inject = static_cast<const uint16_t*>(wi->data);
            } else {
                a.w_down = static_cast<const uint16_t*>(wd->data);
                a.w_up = static_cast<const uint16_t*>(wu->data);
                a.w_inject = static_cast<const uint16_t*>(wi->data);
                a.s_down = wd->q8_scale;
                a.s_up = wu->q8_scale;
            }
            a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.inject_out = ref.inj2; a.mixed = ref.mixed;
            fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);
            bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wr->data), ref.router_logits, NE, N, NE, 1, r_[0].cs);
#ifdef STRATA_Q4_OPT
            native_router_topk_logits(ref.router_logits, ref.ids, ref.w, 1, r_[0].cs);
#else
            native_router_topk(ref.router_logits, ref.ids, ref.w, (int) NE, (int) K, 1, r_[0].cs);
#endif
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = ref.xq;
            if (!shared_expert_native_bf16_enabled()) f32_to_bf16_bulk(ref.mixed, ref.sh_bf16, N, r_[0].cs);
            shared_expert_multi(1, ref.mixed, ref.sh_bf16, nsw, static_cast<const uint16_t*>(wgi->data),
                                ref.sh_gate, ref.sh_up, ref.sh_g, ref.shared, N, g.n_ff_shexp, r_[0].cs);
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref ffn", err)) { restore_dispatch(); restore_all(); return false; }
            cudaMemcpy(ref_x_h.data(), ref.mixed, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_ids_h.data(), ref.ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_w_h.data(), ref.w, (size_t) K * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_sh.data(), ref.shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
        }
        cpu_dispatch.host_res = all_miss.data();
        cpu_dispatch.layers = l;
        cpu_dispatch.ep2_sparse_miss = false;
        expert_pool_dispatch_multi(cpu_dispatch, ref_x_h.data(), ref_ids_h.data(), 1, K, ref_exp_out.data());
        if (cpu_dispatch.failed) {
            restore_dispatch(); restore_all();
            err = "ep2 check: ref expert dispatch failed";
            return false;
        }
        std::fill(ref_moe.begin(), ref_moe.end(), 0.0f);
        for (int64_t j = 0; j < K; ++j) {
            const float wj = ref_w_h[(size_t) j];
            const float* yj = ref_exp_out.data() + (size_t) j * (size_t) N;
            for (int64_t i = 0; i < N; ++i) ref_moe[(size_t) i] += wj * yj[(size_t) i];
        }
        for (int64_t i = 0; i < N; ++i) ref_ffn[(size_t) i] = ref_sh[(size_t) i] + ref_moe[(size_t) i];
        {
            OnDevice on0(d0);
            cudaMemcpy(ref.bo, ref_ffn.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice);
        }

        float ma_R = 0, rl_R = 0, ma_a = 0, rl_a = 0, ma_s = 0, rl_s = 0, ma_m = 0, rl_m = 0;
        vec_err(ref_R, ep2_R, ma_R, rl_R);
        vec_err(ref_attn, ep2_attn, ma_a, rl_a);
        vec_err(ref_sh, ep2_sh, ma_s, rl_s);
        vec_err(ref_moe, ep2_moe, ma_m, rl_m);
        int id_match = 0;
        for (int64_t j = 0; j < K; ++j) if (ref_ids_h[(size_t) j] == ep2_ids_h[(size_t) j]) ++id_match;
        std::fprintf(stderr,
                     "  L%02lld (%s): R max=%.3e rel=%.3e | %s max=%.3e rel=%.3e | sh max=%.3e rel=%.3e | moe max=%.3e rel=%.3e | ids=%d/%lld\n",
                     (long long) l, is_qsa ? "QSA" : "GDN", ma_R, rl_R,
                     is_qsa ? "qsa" : "gdn", ma_a, rl_a, ma_s, rl_s, ma_m, rl_m, id_match, (long long) K);
    }

    restore_dispatch();

    // --- E. Output HC + LM Head comparison ---
    { OnDevice on0(d0); record_head(0, 1, ar0, r_[0].cs); (void) cudaStreamQuery(r_[0].cs); }
    { OnDevice on1(d1); record_head(1, 1, ar1, r_[1].cs); (void) cudaStreamQuery(r_[1].cs); }
    { OnDevice on0(d0); if (!ck(cudaStreamSynchronize(r_[0].cs), "check ep2 head0", err)) { restore_all(); return false; } }
    { OnDevice on1(d1); if (!ck(cudaStreamSynchronize(r_[1].cs), "check ep2 head1", err)) { restore_all(); return false; } }
    std::vector<float> ep2_logits((size_t) n_vocab_), ref_logits((size_t) n_vocab_);
    { OnDevice on0(d0); cudaMemcpy(ep2_logits.data(), r_[0].head_logits, (size_t) r_[0].head.rows * sizeof(float), cudaMemcpyDeviceToHost); }
    { OnDevice on1(d1); cudaMemcpy(ep2_logits.data() + r_[0].head.rows, r_[1].head_logits, (size_t) r_[1].head.rows * sizeof(float), cudaMemcpyDeviceToHost); }

    {
        OnDevice on0(d0);
        const WeightRef* hn = wt0_->find("output_hc_norm.weight");
        const WeightRef* hd = wt0_->find("output_hc_down.weight");
        const WeightRef* hu = wt0_->find("output_hc_up.weight");
        FusedGrArgs a{};
        a.R = ref.R; a.R_out = ref.R; a.apply = true;
        a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
        a.w_norm = static_cast<const float*>(hn->data);
        const bool uq8 = (hd->hc_q8 != nullptr && hu->hc_q8 != nullptr);
        if (uq8) {
            a.q8_down = static_cast<const uint8_t*>(hd->hc_q8);
            a.q8_up = static_cast<const uint8_t*>(hu->hc_q8);
        } else {
            a.w_down = static_cast<const uint16_t*>(hd->data);
            a.w_up = static_cast<const uint16_t*>(hu->data);
            a.s_down = hd->q8_scale;
            a.s_up = hu->q8_scale;
        }
        a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.mixed = ref.head_mixed;
        fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);
        native_quantize_q8_1(ref.head_mixed, ref.xq, (int) N, 1, r_[0].cs);
        if (head0_->is_split()) head0_->run_logits_split(ref.xq, ref.logits, 1, r_[0].cs);
        else native_mmvq(head0_->type(), head0_->weights(), ref.xq, ref.logits, (int) N, (int) n_vocab_, 1, r_[0].cs);
        if (!ck(cudaStreamSynchronize(r_[0].cs), "check ref head", err)) { restore_all(); return false; }
        cudaMemcpy(ref_logits.data(), ref.logits, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost);
    }

    float ma_l = 0, rl_l = 0;
    vec_err(ref_logits, ep2_logits, ma_l, rl_l);
    auto top5 = [](const std::vector<float>& lg) {
        std::vector<std::pair<float, int>> best(5, {-1e30f, -1});
        for (int i = 0; i < (int) lg.size(); ++i) {
            const float v = lg[(size_t) i];
            if (v > best[4].first) {
                best[4] = {v, i};
                for (int k = 4; k > 0 && best[(size_t) k].first > best[(size_t) (k - 1)].first; --k)
                    std::swap(best[(size_t) k], best[(size_t) (k - 1)]);
            }
        }
        return best;
    };
    const auto t_ref = top5(ref_logits);
    const auto t_ep2 = top5(ep2_logits);
    std::fprintf(stderr, "strata ep2 check: logits max=%.3e rel=%.3e\n", ma_l, rl_l);
    std::fprintf(stderr, "  REF top5:");
    for (const auto& pr : t_ref) std::fprintf(stderr, " %d(%.4f)", pr.second, pr.first);
    std::fprintf(stderr, "\n  EP2 top5:");
    for (const auto& pr : t_ep2) std::fprintf(stderr, " %d(%.4f)", pr.second, pr.first);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);

    restore_all();
    return true;
}

bool Ep2Decode::prepare_check_window(int T, const int32_t* tokens, int64_t pos0, ExpertDispatch& cpu_dispatch,
                                     std::string& err) {
    multi_chk_ = MultiCheckState{};
    if (!wt0_ || !head0_ || !ss0_ || T <= 1) return true;
    using namespace strata::kernels;
    if (!sync_to_prefill(*ss0_, pos0, err)) return false;

    const int d0 = r_[0].dev;
    const ModelGeometry& g = g_;
    const QsaShapes sh = qsa_shapes(g);
    const int64_t N = g.n_embd, HC = g.hc, K = g.n_expert_used, NE = g.n_expert;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const int64_t NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim;
    const int64_t nG = g.n_gdn_layers();
    const float EPS = (float) g.rms_eps;
    const uint64_t gdn_full_floats =
        (uint64_t) g.ssm_state_size * HV * g.ssm_state_size + (uint64_t) C * (g.ssm_d_conv - 1);
    const int64_t ref_cap = qsa_selection_width(kTopkMaxCells, sh);
    const int64_t ref_max_blocks = (ss0_->max_cells + sh.idx_block - 1) / sh.idx_block + 2;
    const int64_t ref_attn_scr = (int64_t) qsa_decode_attn_scratch_floats(ref_cap, sh);
    const uint64_t max_in = std::max<uint64_t>(N, std::max<uint64_t>(ZV, NH * HD));
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (sh.idx_block - 1) * ID;
    const GrShapes gs{N, HC, g.hc_lr};

    struct RefWs {
        int dev = -1;
        void* arena = nullptr;
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr, *sel = nullptr, *ids = nullptr;
        float *emb = nullptr, *R = nullptr, *bo = nullptr, *inj = nullptr, *inj2 = nullptr;
        float *lo = nullptr, *rs = nullptr, *mixed = nullptr, *xn = nullptr, *ple = nullptr, *ple_hist = nullptr;
        float *qkv = nullptr, *hb = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *y = nullptr;
        float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr;
        float *idx_raw = nullptr, *qidx = nullptr, *scores = nullptr, *attn = nullptr, *attn32 = nullptr, *attn_scr = nullptr;
        float *router_logits = nullptr, *w = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr, *shared = nullptr;
        float *head_mixed = nullptr, *logits = nullptr;
        uint16_t* sh_bf16 = nullptr;
        uint8_t* xq = nullptr;
        ~RefWs() {
            if (arena && dev >= 0) {
                OnDevice on(dev);
                cudaFree(arena);
            }
        }
    } ref;
    ref.dev = d0;
    {
        OnDevice on0(d0);
        auto carve = [&](Bump& b) {
            ref.tok = b.take<int32_t>(1);
            ref.step = b.take<int32_t>(kStepCount);
            ref.pos = b.take<int32_t>(NH + NKV + IQ);
            ref.emb = b.take<float>(N);
            ref.R = b.take<float>(HC * N);
            ref.bo = b.take<float>(N);
            ref.inj = b.take<float>(HC);
            ref.inj2 = b.take<float>(HC);
            ref.lo = b.take<float>((uint64_t) g.hc_lr);
            ref.rs = b.take<float>(HC);
            ref.mixed = b.take<float>(N);
            ref.xn = b.take<float>(HC * N);
            ref.ple = b.take<float>(N);
            ref.ple_hist = b.take<float>(HS);
            ref.xq = b.take<uint8_t>(native_q8_1_bytes((int) max_in, 1));
            ref.qkv = b.take<float>(C);
            ref.hb = b.take<float>(C);
            ref.gate = b.take<float>(HV);
            ref.beta = b.take<float>(HV);
            ref.z = b.take<float>(ZV);
            ref.y = b.take<float>(ZV);
            ref.qfull = b.take<float>(NH * 2 * HD);
            ref.qcur = b.take<float>(NH * HD);
            ref.kcur = b.take<float>(NKV * HD);
            ref.vcur = b.take<float>(NKV * HD);
            ref.idx_raw = b.take<float>(ID);
            ref.qidx = b.take<float>(IQ * ID);
            ref.scores = b.take<float>((uint64_t) ref_max_blocks);
            ref.sel = b.take<int32_t>((uint64_t) ref_cap);
            ref.attn = b.take<float>(NH * HD);
            ref.attn32 = b.take<float>(NH * HD);
            ref.attn_scr = b.take<float>((uint64_t) ref_attn_scr);
            ref.router_logits = b.take<float>(NE);
            ref.ids = b.take<int32_t>(K);
            ref.w = b.take<float>(K);
            ref.sh_bf16 = b.take<uint16_t>(N);
            ref.sh_gate = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_up = b.take<float>((uint64_t) g.n_ff_shexp);
            ref.sh_g = b.take<float>(1);
            ref.shared = b.take<float>(N);
            ref.head_mixed = b.take<float>(N);
            ref.logits = b.take<float>((uint64_t) n_vocab_);
        };
        Bump sz{};
        carve(sz);
        if (!ck(cudaMalloc(&ref.arena, (size_t) sz.off), "check win ref arena", err) ||
            !ck(cudaMemset(ref.arena, 0, (size_t) sz.off), "check win zero ref arena", err))
            return false;
        Bump b{static_cast<uint8_t*>(ref.arena), 0};
        carve(b);
        if (ple_enabled_) {
            if (!ck(cudaMemcpy(ref.ple_hist, ss0_->ple.hist, (size_t) HS * sizeof(float), cudaMemcpyDeviceToDevice),
                    "check win ple_hist", err))
                return false;
        }
    }

    const std::vector<int32_t> all_miss((size_t) (g.n_layers * NE), -1);
    std::vector<float> ref_x_h((size_t) N), ref_exp_out((size_t) (K * N));
    std::vector<float> ref_sh((size_t) N), ref_ffn((size_t) N), ref_w_h((size_t) K), ref_ple_h((size_t) N);
    std::vector<int32_t> ref_ids_h((size_t) K);
    int32_t pv[2] = {ple_enabled_ ? ss0_->ple_prev[0] : 0, ple_enabled_ ? ss0_->ple_prev[1] : 0};

    const int64_t saved_layers = cpu_dispatch.layers;
    const int32_t* saved_host_res = cpu_dispatch.host_res;
    GpuPlanSink* saved_plan = cpu_dispatch.plan;
    const int saved_pcie = cpu_dispatch.pcie_num;
    PeerExperts* saved_peer = cpu_dispatch.peer;
    const bool saved_sparse = cpu_dispatch.ep2_sparse_miss;
    auto* saved_lookahead = cpu_dispatch.lookahead;
    auto restore_dispatch = [&]() {
        cpu_dispatch.layers = saved_layers;
        cpu_dispatch.host_res = saved_host_res;
        cpu_dispatch.plan = saved_plan;
        cpu_dispatch.pcie_num = saved_pcie;
        cpu_dispatch.peer = saved_peer;
        cpu_dispatch.ep2_sparse_miss = saved_sparse;
        cpu_dispatch.lookahead = saved_lookahead;
    };

    multi_chk_.T = T;
    multi_chk_.pos0 = pos0;
    multi_chk_.tokens.assign(tokens, tokens + T);
    multi_chk_.ref_R.resize((size_t) T);
    multi_chk_.ref_logits.resize((size_t) T);
    multi_chk_.ref_gdn0.resize((size_t) T);
    multi_chk_.ref_gdn_last.resize((size_t) T);
    multi_chk_.ref_qsa0_tail.resize((size_t) T);
    if (ple_enabled_) multi_chk_.ref_ple_hist.resize((size_t) T);

    int32_t* const ref_pos_k = ref.pos + NH;
    int32_t* const ref_pos_i = ref_pos_k + NKV;

    for (int t = 0; t < T; ++t) {
        const int32_t tok_t = tokens[t];
        const int64_t pos_t = pos0 + t;
        if (ple_enabled_) {
            uint32_t ple_rows[PLE_N_HEADS];
            ngram_rows(&tok_t, pv, 1, ss0_->ple.consts, ple_rows);
            pv[0] = pv[1];
            pv[1] = tok_t;
            std::string perr;
            if (!ss0_->ple.table->gather_batch(ple_rows, 1, ref_ple_h.data(), perr)) {
                restore_dispatch();
                err = "ep2 check win: PLE gather failed: " + perr;
                return false;
            }
            OnDevice on0(d0);
            if (!ck(cudaMemcpy(ref.ple, ref_ple_h.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice),
                    "check win ple h2d", err)) {
                restore_dispatch();
                return false;
            }
        }
        {
            int32_t hstep[kStepCount];
            qsa_step_fill(hstep, pos_t, sh);
            std::vector<int32_t> hpos((size_t) (NH + NKV + IQ), (int32_t) pos_t);
            OnDevice on0(d0);
            cudaMemcpy(ref.tok, &tok_t, sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(ref.step, hstep, sizeof(hstep), cudaMemcpyHostToDevice);
            cudaMemcpy(ref.pos, hpos.data(), hpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            native_embed()->gather_dev(ref.tok, 1, ref.emb, r_[0].cs);
            broadcast_streams(ref.emb, ref.R, N, (int) HC, 1, r_[0].cs);
        }

        int64_t gi = 0, qi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const bool is_qsa = is_qsa_layer(g, l);
            {
                OnDevice on0(d0);
                const LayerView v(*wt0_, l);
                bool pending = (l > 0);
                if (l == 1 && ple_enabled_) {
                    float* normalized = reinterpret_cast<float*>(
                        reinterpret_cast<uint8_t*>(r_[0].ple_scratch) + ple_block_scratch_bytes());
                    if (pending) gr_write(ref.R, ref.bo, ref.inj2, gs, ref.R, r_[0].cs);
                    PleOut po;
                    po.normalized = normalized;
                    po.result = ref.R;
                    ple_block(ref.ple, ref.R, ref.ple_hist, ss0_->ple.w, po, r_[0].ple_scratch, r_[0].cs);
                    ple_history_advance(ref.ple_hist, normalized, r_[0].cs);
                    pending = false;
                }
                const WeightRef* wn = v.get("hc_attn_norm.weight");
                const WeightRef* wd = v.get("hc_attn_down.weight");
                const WeightRef* wu = v.get("hc_attn_up.weight");
                const WeightRef* wi = v.get("hc_attn_inject.weight");
                FusedGrArgs a{};
                a.R = ref.R; a.R_out = ref.R; a.apply = pending;
                a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
                a.w_norm = static_cast<const float*>(wn->data);
                const bool uq8 = (wd->hc_q8 != nullptr && wu->hc_q8 != nullptr);
                if (uq8) {
                    a.q8_down = static_cast<const uint8_t*>(wd->hc_q8);
                    a.q8_up = static_cast<const uint8_t*>(wu->hc_q8);
                    if (wi->hc_q8 != nullptr) a.q8_inject = static_cast<const uint8_t*>(wi->hc_q8);
                    else a.w_inject = static_cast<const uint16_t*>(wi->data);
                } else {
                    a.w_down = static_cast<const uint16_t*>(wd->data);
                    a.w_up = static_cast<const uint16_t*>(wu->data);
                    a.w_inject = static_cast<const uint16_t*>(wi->data);
                    a.s_down = wd->q8_scale;
                    a.s_up = wu->q8_scale;
                }
                a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.inject_out = ref.inj; a.mixed = ref.mixed;
                fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);

                if (!is_qsa) {
                    const WeightRef* wqkv = v.get("attn_qkv.weight");
                    const WeightRef* wg = v.get("attn_gate.weight");
                    const WeightRef* wout = v.get("ssm_out.weight");
                    const WeightRef* wa = v.get("ssm_alpha.weight");
                    const WeightRef* wb = v.get("ssm_beta.weight");
                    const WeightRef* wc = v.get("ssm_conv1d.weight");
                    const WeightRef* wnm = v.get("ssm_norm.weight");
                    const WeightRef* wdt = v.get("ssm_dt.bias");
                    const WeightRef* wsa = v.get("ssm_a");
                    float* st = ss0_->gdn_state + (size_t) (gi - ss0_->gdn_ord0) * gdn_full_floats;
                    float* cv = st + (uint64_t) g.ssm_state_size * HV * g.ssm_state_size;
                    native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                    native_mmvq(wqkv->native_type, wqkv->native_data, ref.xq, ref.qkv, (int) N, (int) C, 1, r_[0].cs);
                    gdn_conv_l2_multi(cv, ref.qkv, static_cast<const float*>(wc->data), ref.hb, (int) C, (int) (2 * HK), EPS, 1, r_[0].cs, 0, true);
                    gdn_ab_multi(ref.mixed, static_cast<const uint16_t*>(wa->data), static_cast<const uint16_t*>(wb->data),
                                 static_cast<const float*>(wdt->data), static_cast<const float*>(wsa->data),
                                 ref.gate, ref.beta, (int) N, (int) HV, 1, r_[0].cs);
                    native_mmvq(wg->native_type, wg->native_data, ref.xq, ref.z, (int) N, (int) ZV, 1, r_[0].cs);
                    gdn_step_norm_multi(st, ref.hb, (int) C, ref.gate, ref.beta, ref.z, static_cast<const float*>(wnm->data),
                                        EPS, ref.y, (int) HK, (int) HV, 1, r_[0].one, r_[0].cs, 0, nullptr);
                    native_quantize_q8_1(ref.y, ref.xq, (int) ZV, 1, r_[0].cs);
                    native_mmvq(wout->native_type, wout->native_data, ref.xq, ref.bo, (int) ZV, (int) N, 1, r_[0].cs);
                    ++gi;
                } else {
                    QsaState& st = ss0_->qsa_states[(size_t) qi];
                    const WeightRef* wq = v.get("attn_q.weight");
                    const WeightRef* wk = v.get("attn_k.weight");
                    const WeightRef* wv = v.get("attn_v.weight");
                    const WeightRef* wo = v.get("attn_output.weight");
                    const WeightRef* wqn = v.get("attn_q_norm.weight");
                    const WeightRef* wkn = v.get("attn_k_norm.weight");
                    const WeightRef* wik = v.get("indexer.k_proj.weight");
                    const WeightRef* wikn = v.get("indexer.k_norm.weight");
                    const WeightRef* wiq = v.get("indexer.q_proj.weight");
                    const WeightRef* wiqn = v.get("indexer.q_norm.weight");
                    native_quantize_q8_1(ref.mixed, ref.xq, (int) N, 1, r_[0].cs);
                    bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wik->data), ref.idx_raw, ID, N, ID, 1, r_[0].cs);
                    native_mmvq(wk->native_type, wk->native_data, ref.xq, ref.kcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                    native_mmvq(wv->native_type, wv->native_data, ref.xq, ref.vcur, (int) N, (int) (NKV * HD), 1, r_[0].cs);
                    native_qsa_rms_norm_rope(ref.kcur, (int) HD, static_cast<const float*>(wkn->data), ref.kcur, (int) NKV, (int) HD,
                                             (int) sh.n_rot, EPS, rope_scaling(), ref_pos_k, r_[0].cs);
                    if (st.kv_rot) { fwht256_inplace_cuda(ref.kcur, NKV, r_[0].cs); fwht256_inplace_cuda(ref.vcur, NKV, r_[0].cs); }
                    else if (st.kv_hybrid) fwht256_inplace_cuda(ref.vcur, NKV, r_[0].cs);
                    const bool mirror = st.host.present();
                    if (st.kv_hybrid) {
                        const KvHostPools hk = kv_hybrid_k_half(st.host);
                        const KvHostPools hv = kv_hybrid_v_half(st.host);
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, ref.step, kStepCount,
                                           ref.kcur, ref.kcur, (int) (NKV * HD), 1, sh, r_[0].cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, ref.step, kStepCount, 1, ref.vcur, ref.vcur, sh, r_[0].cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4) {
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, ref.step, kStepCount, 1, ref.kcur, ref.vcur, sh, r_[0].cs,
                                           mirror ? &st.host : nullptr);
                    } else if (st.kv_int8) {
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, ref.step, kStepCount,
                                           ref.kcur, ref.vcur, (int) (NKV * HD), 1, sh, r_[0].cs, mirror ? &st.host : nullptr);
                    } else {
                        kv_append_steps(st.k_pool, st.v_pool, st.page_table, ref.step, kStepCount,
                                        ref.kcur, ref.vcur, (int) (NKV * HD), 1, sh, r_[0].cs, mirror ? &st.host : nullptr);
                    }
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    native_qsa_indexer_append_steps(ref.idx_raw, ref.step + kStepPos, kStepCount, 1, 0,
                                                    static_cast<const float*>(wikn->data), EPS, ib, sh, st.max_cells, rope_scaling(), r_[0].cs);
                    native_mmvq(wq->native_type, wq->native_data, ref.xq, ref.qfull, (int) N, (int) (NH * 2 * HD), 1, r_[0].cs);
                    native_qsa_rms_norm_rope(ref.qfull, (int) (2 * HD), static_cast<const float*>(wqn->data), ref.qcur, (int) NH, (int) HD,
                                             (int) sh.n_rot, EPS, rope_scaling(), ref.pos, r_[0].cs);
                    if (st.kv_rot) fwht256_inplace_cuda(ref.qcur, NH, r_[0].cs);
                    bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wiq->data), ref.qidx, IQ * ID, N, IQ * ID, 1, r_[0].cs);
                    native_qsa_rms_norm_rope(ref.qidx, (int) ID, static_cast<const float*>(wiqn->data), ref.qidx, (int) IQ, (int) ID,
                                             (int) sh.n_rot, EPS, rope_scaling(), ref_pos_i, r_[0].cs);
                    qsa_block_scores(st.idx_pooled, st.idx_dead, ref.qidx, ref.step, 1, ref_max_blocks, sh, ref.scores, r_[0].cs);
                    qsa_block_topk(ref.scores, ref.step, 1, ref_max_blocks, ref_cap, sh, ref.sel, r_[0].cs);
                    qsa_kv_resolve(st, g, ref.sel, ref.step, 1, ref_cap, r_[0].cs);
                    const QsaAttnPools pools = qsa_attn_pools(st);
                    qsa_decode_attn_batch(ref.qcur, pools, ref.sel, ref.step, ref_cap, sh, ref.attn_scr, ref.attn, 1, r_[0].cs);
                    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(ref.attn, NH, r_[0].cs);
                    native_qsa_gate_apply(ref.attn, ref.qfull, ref.attn32, (int) NH, (int) HD, r_[0].cs);
                    native_quantize_q8_1(ref.attn32, ref.xq, (int) (NH * HD), 1, r_[0].cs);
                    native_mmvq(wo->native_type, wo->native_data, ref.xq, ref.bo, (int) (NH * HD), (int) N, 1, r_[0].cs);
                    ++qi;
                }

                const WeightRef* wn2 = v.get("hc_ffn_norm.weight");
                const WeightRef* wd2 = v.get("hc_ffn_down.weight");
                const WeightRef* wu2 = v.get("hc_ffn_up.weight");
                const WeightRef* wi2 = v.get("hc_ffn_inject.weight");
                const WeightRef* wr = v.get("ffn_gate_inp.weight");
                const WeightRef* wgi = v.get("ffn_gate_inp_shexp.weight");
                const WeightRef* wsg = v.get("ffn_gate_shexp.weight");
                const WeightRef* wsu = v.get("ffn_up_shexp.weight");
                const WeightRef* wsd = v.get("ffn_down_shexp.weight");
                FusedGrArgs af{};
                af.R = ref.R; af.R_out = ref.R; af.apply = true;
                af.bo_prev = ref.bo; af.inj_prev = ref.inj;
                af.w_norm = static_cast<const float*>(wn2->data);
                const bool uq8_2 = (wd2->hc_q8 != nullptr && wu2->hc_q8 != nullptr);
                if (uq8_2) {
                    af.q8_down = static_cast<const uint8_t*>(wd2->hc_q8);
                    af.q8_up = static_cast<const uint8_t*>(wu2->hc_q8);
                    if (wi2->hc_q8 != nullptr) af.q8_inject = static_cast<const uint8_t*>(wi2->hc_q8);
                    else af.w_inject = static_cast<const uint16_t*>(wi2->data);
                } else {
                    af.w_down = static_cast<const uint16_t*>(wd2->data);
                    af.w_up = static_cast<const uint16_t*>(wu2->data);
                    af.w_inject = static_cast<const uint16_t*>(wi2->data);
                    af.s_down = wd2->q8_scale;
                    af.s_up = wu2->q8_scale;
                }
                af.eps = EPS; af.lo = ref.lo; af.rs = ref.rs; af.inject_out = ref.inj2; af.mixed = ref.mixed;
                fused_gr_read_multi(&af, 1, ref.xn, r_[0].cs);
                bf16_gemv_fp32_mmvf_multi(ref.mixed, N, static_cast<const uint16_t*>(wr->data), ref.router_logits, NE, N, NE, 1, r_[0].cs);
#ifdef STRATA_Q4_OPT
                native_router_topk_logits(ref.router_logits, ref.ids, ref.w, 1, r_[0].cs);
#else
                native_router_topk(ref.router_logits, ref.ids, ref.w, (int) NE, (int) K, 1, r_[0].cs);
#endif
                NativeSharedWeights nsw;
                nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
                nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
                nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
                nsw.q8_1 = ref.xq;
                if (!shared_expert_native_bf16_enabled()) f32_to_bf16_bulk(ref.mixed, ref.sh_bf16, N, r_[0].cs);
                shared_expert_multi(1, ref.mixed, ref.sh_bf16, nsw, static_cast<const uint16_t*>(wgi->data),
                                    ref.sh_gate, ref.sh_up, ref.sh_g, ref.shared, N, g.n_ff_shexp, r_[0].cs);
                if (!ck(cudaStreamSynchronize(r_[0].cs), "check win ref ffn", err)) { restore_dispatch(); return false; }
                cudaMemcpy(ref_x_h.data(), ref.mixed, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_ids_h.data(), ref.ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_w_h.data(), ref.w, (size_t) K * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_sh.data(), ref.shared, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            }
            cpu_dispatch.host_res = all_miss.data();
            cpu_dispatch.plan = nullptr;
            cpu_dispatch.pcie_num = 0;
            cpu_dispatch.peer = nullptr;
            cpu_dispatch.layers = l;
            expert_pool_dispatch_multi(cpu_dispatch, ref_x_h.data(), ref_ids_h.data(), 1, K, ref_exp_out.data());
            if (cpu_dispatch.failed) {
                restore_dispatch();
                err = "ep2 check win: ref expert dispatch failed";
                return false;
            }
            for (int64_t i = 0; i < N; ++i) ref_ffn[(size_t) i] = ref_sh[(size_t) i];
            for (int64_t j = 0; j < K; ++j) {
                const float wj = ref_w_h[(size_t) j];
                const float* yj = ref_exp_out.data() + (size_t) j * (size_t) N;
                for (int64_t i = 0; i < N; ++i) ref_ffn[(size_t) i] += wj * yj[(size_t) i];
            }
            OnDevice on0(d0);
            cudaMemcpy(ref.bo, ref_ffn.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice);
        }

        {
            OnDevice on0(d0);
            const WeightRef* hn = wt0_->find("output_hc_norm.weight");
            const WeightRef* hd = wt0_->find("output_hc_down.weight");
            const WeightRef* hu = wt0_->find("output_hc_up.weight");
            FusedGrArgs a{};
            a.R = ref.R; a.R_out = ref.R; a.apply = true;
            a.bo_prev = ref.bo; a.inj_prev = ref.inj2;
            a.w_norm = static_cast<const float*>(hn->data);
            const bool uq8 = (hd->hc_q8 != nullptr && hu->hc_q8 != nullptr);
            if (uq8) {
                a.q8_down = static_cast<const uint8_t*>(hd->hc_q8);
                a.q8_up = static_cast<const uint8_t*>(hu->hc_q8);
            } else {
                a.w_down = static_cast<const uint16_t*>(hd->data);
                a.w_up = static_cast<const uint16_t*>(hu->data);
                a.s_down = hd->q8_scale;
                a.s_up = hu->q8_scale;
            }
            a.eps = EPS; a.lo = ref.lo; a.rs = ref.rs; a.mixed = ref.head_mixed;
            fused_gr_read_multi(&a, 1, ref.xn, r_[0].cs);
            native_quantize_q8_1(ref.head_mixed, ref.xq, (int) N, 1, r_[0].cs);
            if (head0_->is_split()) head0_->run_logits_split(ref.xq, ref.logits, 1, r_[0].cs);
            else native_mmvq(head0_->type(), head0_->weights(), ref.xq, ref.logits, (int) N, (int) n_vocab_, 1, r_[0].cs);
            if (!ck(cudaStreamSynchronize(r_[0].cs), "check win ref head", err)) { restore_dispatch(); return false; }

            multi_chk_.ref_R[(size_t) t].resize((size_t) (HC * N));
            multi_chk_.ref_logits[(size_t) t].resize((size_t) n_vocab_);
            multi_chk_.ref_gdn0[(size_t) t].resize((size_t) gdn_full_floats);
            multi_chk_.ref_gdn_last[(size_t) t].resize((size_t) gdn_full_floats);
            multi_chk_.ref_qsa0_tail[(size_t) t].resize((size_t) TS);
            cudaMemcpy(multi_chk_.ref_R[(size_t) t].data(), ref.R, (size_t) (HC * N) * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_logits[(size_t) t].data(), ref.logits, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_gdn0[(size_t) t].data(), ss0_->gdn_state, (size_t) gdn_full_floats * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_gdn_last[(size_t) t].data(),
                       ss0_->gdn_state + (size_t) (nG - 1 - ss0_->gdn_ord0) * gdn_full_floats,
                       (size_t) gdn_full_floats * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(multi_chk_.ref_qsa0_tail[(size_t) t].data(), ss0_->qsa_states[0].idx_tail, (size_t) TS * sizeof(float), cudaMemcpyDeviceToHost);
            if (ple_enabled_) {
                multi_chk_.ref_ple_hist[(size_t) t].resize((size_t) HS);
                cudaMemcpy(multi_chk_.ref_ple_hist[(size_t) t].data(), ref.ple_hist, (size_t) HS * sizeof(float), cudaMemcpyDeviceToHost);
            }
        }
    }

    restore_dispatch();
    multi_chk_.pending = true;
    return true;
}

void Ep2Decode::report_check_window_forward(const int32_t* out) {
    if (!multi_chk_.pending) return;
    const int T = multi_chk_.T;
    const int64_t HCN = g_.hc * g_.n_embd;
    std::vector<float> ep2_R((size_t) (T * HCN));
    {
        OnDevice on0(r_[0].dev);
        cudaMemcpy(ep2_R.data(), r_[0].R, ep2_R.size() * sizeof(float), cudaMemcpyDeviceToHost);
    }
    auto vec_err = [](const float* a, const float* b, size_t n, float& max_abs, float& rel_l2) {
        double d2 = 0.0, n2 = 0.0;
        float ma = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > ma) ma = d;
            d2 += (double) d * (double) d;
            n2 += (double) a[i] * (double) a[i];
        }
        max_abs = ma;
        rel_l2 = (float) (std::sqrt(d2) / std::max(std::sqrt(n2), 1e-12));
    };
    auto argmax = [](const std::vector<float>& v, float& best_val) -> int {
        int bi = 0;
        float bv = v.empty() ? -1e30f : v[0];
        for (size_t i = 1; i < v.size(); ++i) {
            if (v[i] > bv) { bv = v[i]; bi = (int) i; }
        }
        best_val = bv;
        return bi;
    };

    std::fprintf(stderr, "strata ep2 check (MTP verify T=%d, pos=%lld, hc=%s, gdn=%s):\n",
                 T, (long long) multi_chk_.pos0, hc_q8_active_ ? "Q8_0" : "BF16",
                 gdn_grouped_ ? "grouped" : "tiled");
    std::vector<float> ep2_lg((size_t) n_vocab_);
    for (int t = 0; t < T; ++t) {
        copy_logits(t, ep2_lg.data());
        float ma_r = 0, rl_r = 0, ma_l = 0, rl_l = 0;
        vec_err(multi_chk_.ref_R[(size_t) t].data(), ep2_R.data() + (size_t) t * (size_t) HCN, (size_t) HCN, ma_r, rl_r);
        vec_err(multi_chk_.ref_logits[(size_t) t].data(), ep2_lg.data(), (size_t) n_vocab_, ma_l, rl_l);
        float rv = 0, ev = 0;
        const int r_id = argmax(multi_chk_.ref_logits[(size_t) t], rv);
        const int e_id = argmax(ep2_lg, ev);
        std::fprintf(stderr,
                     "  row %d tok=%d: final_R max=%.3e rel=%.3e | logits max=%.3e rel=%.3e | REF top1=%d(%.4f) EP2 top1=%d(%.4f) out=%d [%s]\n",
                     t, (int) multi_chk_.tokens[(size_t) t], ma_r, rl_r, ma_l, rl_l,
                     r_id, rv, e_id, ev, (int) out[t], r_id == e_id ? "MATCH" : "DIFF");
    }
    std::fflush(stderr);
    multi_chk_.ref_R.clear();
    multi_chk_.ref_logits.clear();
}

void Ep2Decode::report_check_window_commit(int n_keep) {
    if (!multi_chk_.pending) return;
    const int k = std::max(0, std::min(n_keep - 1, multi_chk_.T - 1));
    const int64_t S = g_.ssm_state_size, HV = g_.ssm_v_heads;
    const int64_t C = g_.ssm_conv_channels;
    const int64_t DC = g_.ssm_d_conv - 1;
    const int64_t nG = g_.n_gdn_layers();
    const uint64_t gdn_full_floats = (uint64_t) S * HV * S + (uint64_t) C * DC;
    const uint64_t full_conv_off = (uint64_t) S * HV * S;
    const strata::kernels::QsaShapes sh = qsa_shapes(g_half_);
    const int64_t TS = (sh.idx_block - 1) * sh.idx_dim;
    const int64_t HS = (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        float ma = 0.0f;
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > ma) ma = d;
        }
        return ma;
    };

    auto check_gdn_layer = [&](int64_t gi, const std::vector<float>& ref_full) -> float {
        const uint64_t gf0 = (uint64_t) S * g_rank_[0].ssm_v_heads * S + (uint64_t) g_rank_[0].ssm_conv_channels * DC;
        const uint64_t gf1 = (uint64_t) S * g_rank_[1].ssm_v_heads * S + (uint64_t) g_rank_[1].ssm_conv_channels * DC;
        std::vector<float> h0((size_t) gf0), h1((size_t) gf1);
        { OnDevice on0(r_[0].dev); cudaMemcpy(h0.data(), r_[0].gdn_state + (size_t) gi * gf0, h0.size() * 4, cudaMemcpyDeviceToHost); }
        { OnDevice on1(r_[1].dev); cudaMemcpy(h1.data(), r_[1].gdn_state + (size_t) gi * gf1, h1.size() * 4, cudaMemcpyDeviceToHost); }
        std::vector<float> merged((size_t) gdn_full_floats, 0.0f);
        const std::vector<float>* hr[2] = {&h0, &h1};
        for (int rk = 0; rk < 2; ++rk) {
            const int64_t HVH = g_rank_[rk].ssm_v_heads;
            const uint64_t half_conv_off = (uint64_t) S * HVH * S;
            const Ep2GdnSlices sl = ep2_gdn_slices(rk, gdn_grouped_, gdn_k0_);
            int64_t sv = 0;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                const size_t wf = (size_t) sl.v[vi].count * (size_t) S;
                for (int64_t row = 0; row < S; ++row) {
                    const float* sp = hr[rk]->data() + (size_t) (row * HVH + sv) * (size_t) S;
                    float* dp = merged.data() + (size_t) (row * HV + sl.v[vi].begin) * (size_t) S;
                    std::copy(sp, sp + wf, dp);
                }
                sv += sl.v[vi].count;
            }
            const float* scv = hr[rk]->data() + half_conv_off;
            float* dcv = merged.data() + full_conv_off;
            auto copy_cv = [&](int64_t dst_ch, int64_t src_ch, int64_t cnt) {
                std::copy(scv + (size_t) src_ch * (size_t) DC,
                          scv + (size_t) (src_ch + cnt) * (size_t) DC,
                          dcv + (size_t) dst_ch * (size_t) DC);
            };
            int64_t sc = 0;
            copy_cv(sl.q.begin * S, sc, sl.q.count * S);
            sc += sl.q.count * S;
            copy_cv(g_.ssm_k_heads * S + sl.k.begin * S, sc, sl.k.count * S);
            sc += sl.k.count * S;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                copy_cv(2 * g_.ssm_k_heads * S + sl.v[vi].begin * S, sc, sl.v[vi].count * S);
                sc += sl.v[vi].count * S;
            }
        }
        return max_diff(ref_full, merged);
    };

    const float gdn0_err = check_gdn_layer(0, multi_chk_.ref_gdn0[(size_t) k]);
    const float gdnL_err = check_gdn_layer(nG - 1, multi_chk_.ref_gdn_last[(size_t) k]);

    std::vector<float> q0((size_t) TS), q1((size_t) TS);
    { OnDevice on0(r_[0].dev); cudaMemcpy(q0.data(), r_[0].qsa_states[0].idx_tail, q0.size() * 4, cudaMemcpyDeviceToHost); }
    { OnDevice on1(r_[1].dev); cudaMemcpy(q1.data(), r_[1].qsa_states[0].idx_tail, q1.size() * 4, cudaMemcpyDeviceToHost); }
    const float q0_err = max_diff(multi_chk_.ref_qsa0_tail[(size_t) k], q0);
    const float q1_err = max_diff(multi_chk_.ref_qsa0_tail[(size_t) k], q1);

    float ple0_err = 0.0f, ple1_err = 0.0f;
    if (ple_enabled_) {
        std::vector<float> p0((size_t) HS), p1((size_t) HS);
        { OnDevice on0(r_[0].dev); cudaMemcpy(p0.data(), r_[0].ple_hist, p0.size() * 4, cudaMemcpyDeviceToHost); }
        { OnDevice on1(r_[1].dev); cudaMemcpy(p1.data(), r_[1].ple_hist, p1.size() * 4, cudaMemcpyDeviceToHost); }
        ple0_err = max_diff(multi_chk_.ref_ple_hist[(size_t) k], p0);
        ple1_err = max_diff(multi_chk_.ref_ple_hist[(size_t) k], p1);
    }

    std::fprintf(stderr,
                 "strata ep2 check commit (T=%d, n_keep=%d, pos=%lld): gdn0 max=%.3e | gdn%lld max=%.3e | qsa0_tail r0=%.3e r1=%.3e | ple r0=%.3e r1=%.3e\n",
                 multi_chk_.T, n_keep, (long long) multi_chk_.pos0, gdn0_err, (long long) (nG - 1), gdnL_err,
                 q0_err, q1_err, ple0_err, ple1_err);
    std::fflush(stderr);
    multi_chk_ = MultiCheckState{};
}

bool Ep2Decode::capture_rank(int rk, int T, std::string& err) {
    if (r_[rk].exec[T] != nullptr) return true;
    OnDevice on(r_[rk].dev);
    (void) strata::core::take_pending_cuda_error("ep2 decode capture");
    if (!ck(cudaStreamBeginCapture(r_[rk].cs, cudaStreamCaptureModeThreadLocal), "begin capture", err)) return false;
    std::string rerr;
    const bool ok = record_rank(rk, T, r_[rk].cs, rerr);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(r_[rk].cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (!ck(ce, "end capture", err)) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    size_t nn = 0;
    (void) cudaGraphGetNodes(graph, nullptr, &nn);
    if (profile_every_ > 0) {
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "T=%d", T);
        dump_graph_nodes(graph, r_[rk].dev, lbl);
    }
    cudaGraphExec_t ex = nullptr;
    const cudaError_t ie = cudaGraphInstantiate(&ex, graph, 0);
    cudaGraphDestroy(graph);
    if (!ck(ie, "instantiate graph", err)) return false;
    r_[rk].exec[T] = ex;
    r_[rk].exec_nodes[T] = nn;
    (void) cudaGraphUpload(ex, r_[rk].cs);
    (void) cudaStreamSynchronize(r_[rk].cs);
    (void) cudaGetLastError();
    return true;
}

bool Ep2Decode::capture_commit_rank(int rk, std::string& err) {
    if (r_[rk].commit_exec != nullptr) return true;
    OnDevice on(r_[rk].dev);
    using namespace strata::kernels;
    RankState& R = r_[rk];
    const ModelGeometry& gh = g_half_;
    const ModelGeometry& gr = g_rank_[rk];
    const QsaShapes sh = qsa_shapes(gh);
    const int64_t C = gr.ssm_conv_channels, HV = gr.ssm_v_heads, ID = gh.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) gr.ssm_state_size * HV * gr.ssm_state_size +
                                (uint64_t) C * (gr.ssm_d_conv - 1);
    const int64_t TS = (sh.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const float EPS = (float) g_.rms_eps;

    (void) strata::core::take_pending_cuda_error("ep2 commit capture");
    if (!ck(cudaStreamBeginCapture(R.cs, cudaStreamCaptureModeThreadLocal), "begin commit capture", err)) return false;
    copy_i32_from_mapped(R.commit_buf, R.m_commit, 2 + MT, R.cs);
    const bool gdn_batched = gdn_commit_layers(
        R.gdn_state, (int64_t) gdn_floats,
        (int64_t) gr.ssm_state_size * HV * gr.ssm_state_size,
        R.qkv_L, MT * C, R.h_L, MT * C, R.gate_L, R.beta_L, MT * HV,
        (int) C, (int) gr.ssm_k_heads, (int) HV, (int) MT,
        (int) nG_local_, R.commit_buf, R.cs);
    if (!gdn_batched) {
        for (int64_t l = layer_begin_, gi = 0; l < layer_end_; ++l) {
            if (is_qsa_layer(g_, l)) continue;
            float* state = R.gdn_state + (size_t) gi * gdn_floats;
            float* conv = state + (uint64_t) gr.ssm_state_size * HV * gr.ssm_state_size;
            gdn_conv_commit(conv, R.qkv_L + (size_t) gi * MT * C, (int) C, R.commit_buf, R.cs);
            gdn_step_norm_multi(state, R.h_L + (size_t) gi * MT * C, (int) C,
                                R.gate_L + (size_t) gi * MT * HV, R.beta_L + (size_t) gi * MT * HV,
                                R.z, R.layers[(size_t) l].gdn_norm, EPS, R.y,
                                (int) gr.ssm_k_heads, (int) HV, (int) MT, R.commit_buf, R.cs, (int) MT);
            ++gi;
        }
    }

    QsaIndexerLayers il{};
    int nq = 0;
    for (int64_t l = layer_begin_, qi = 0; l < layer_end_; ++l) {
        if (!is_qsa_layer(g_, l)) continue;
        const QsaState& st = R.qsa_states[(size_t) qi];
        il.gamma[nq] = R.layers[(size_t) l].idx_k_norm;
        il.tail_src[nq] = R.tail_snap + (size_t) qi * TS;
        il.tail[nq] = st.idx_tail;
        il.dead[nq] = st.idx_dead;
        il.pooled[nq] = st.idx_pooled;
        il.block_pos[nq] = st.idx_block_pos;
        ++nq;
        ++qi;
    }
    native_qsa_indexer_append_steps_layers(R.idx_raw_L, MT * ID, R.commit_buf + 2, 1,
                                           (int) MT, 0, EPS, il, nq, sh,
                                           R.qsa_states[0].max_cells, rope_scaling(), R.cs);
    if (ple_enabled_) {
        copy_indexed(R.ple_hist, R.hist_snap, HS, R.commit_buf + 1, HS, R.cs);
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(R.cs, &graph);
    if (!ck(ce, "end commit capture", err)) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (profile_every_ > 0) {
        dump_graph_nodes(graph, r_[rk].dev, "commit");
    }
    cudaGraphExec_t ex = nullptr;
    const cudaError_t ie = cudaGraphInstantiate(&ex, graph, 0);
    cudaGraphDestroy(graph);
    if (!ck(ie, "instantiate commit graph", err)) return false;
    R.commit_exec = ex;
    (void) cudaGraphUpload(ex, R.cs);
    (void) cudaStreamSynchronize(R.cs);
    (void) cudaGetLastError();
    return true;
}

void Ep2Decode::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    const strata::kernels::QsaShapes sh = qsa_shapes(g_half_);
    int32_t* const pk = h_pos_ + (size_t) T * g_half_.n_head;
    int32_t* const pi = pk + (size_t) T * g_half_.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        last_tokens_[t] = tokens[t];
        strata::kernels::qsa_step_fill(h_step_ + t * strata::kernels::kStepCount, pos0 + t, sh);
        const int32_t pos_t = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g_half_.n_head; ++h) h_pos_[t * g_half_.n_head + h] = pos_t;
        for (int64_t h = 0; h < g_half_.n_head_kv; ++h) pk[t * g_half_.n_head_kv + h] = pos_t;
        for (int64_t h = 0; h < g_half_.idx_q_heads; ++h) pi[t * g_half_.idx_q_heads + h] = pos_t;
    }
    *(volatile uint32_t*) h_ple_ready_ = 0u;
    *(volatile uint32_t*) h_miss_seq_ = 0u;
    *(volatile uint32_t*) h_miss_ack_ = 0u;
    *(volatile uint32_t*) h_win_done_ = 0u;
    *(volatile uint32_t*) h_err_ = 0u;
    store_fence();
    last_t_ = T;
    last_pos0_ = pos0;
}

bool Ep2Decode::run(int T, const int32_t* tokens, int64_t pos0, ExpertDispatch& cpu_dispatch,
                    int32_t* out, std::string& err) {
    if (!active_) { err = "ep2: not active"; return false; }
    if (T < 1 || T > max_t_) { err = "ep2: window size T out of range"; return false; }
    if (pos0 + T > r_[0].qsa_states[0].max_cells) { err = "ep2: window runs past context"; return false; }

    if (multi_chk_.pending) multi_chk_ = MultiCheckState{};

    if (check_mode_ > 0 && !check_done_) {
        if (!wait_commit(err)) return false;
        check_done_ = true;
        if (!run_check_first_token(tokens[0], pos0, cpu_dispatch, err)) return false;
    }
    if (check_mode_ > 0 && T > 1 && !check_multi_done_) {
        if (!wait_commit(err)) return false;
        check_multi_done_ = true;
        if (!prepare_check_window(T, tokens, pos0, cpu_dispatch, err)) return false;
    }

    const bool first_cap = (r_[0].exec[T] == nullptr || r_[1].exec[T] == nullptr);
    if (first_cap && !wait_commit(err)) return false;
    if (!capture_rank(0, T, err) || !capture_rank(1, T, err)) return false;
    if (T > 1 && (!capture_commit_rank(0, err) || !capture_commit_rank(1, err))) return false;
    if (first_cap) {
        std::fprintf(stderr, "strata ep2: captured T=%d decode graphs: GPU%d=%zu nodes, GPU%d=%zu nodes\n",
                     T, r_[0].dev, r_[0].exec_nodes[T], r_[1].dev, r_[1].exec_nodes[T]);
    }

    uint32_t ple_rows[strata::kernels::kVerifyNarrowT * strata::kernels::PLE_N_HEADS];
    if (ple_enabled_) {
        int32_t pv[2] = {ss0_->ple_prev[0], ss0_->ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            strata::kernels::ngram_rows(tokens + t, pv, 1, ss0_->ple.consts,
                                        ple_rows + (size_t) t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tokens[t];
        }
        for (int t = 0; t < T; ++t) {
            ss0_->ple.table->prefetch_rows(ple_rows + (size_t) t * strata::kernels::PLE_N_HEADS);
        }
    }

    stage_inputs(T, tokens, pos0);

    const bool do_prof = ep2_should_profile_window(stat_windows_, profile_every_);
    const bool do_stamp_read = !do_prof && ep2_should_stamp_window(stat_windows_, stamps_every_);
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool need_host_sync = !commit_async_ || sampled || hist_d_ != nullptr ||
                                sampling_.logit_bias != nullptr || multi_chk_.pending || do_stamp_read;
    if (do_prof) {
        if (!wait_commit(err) || !wait_adapt(err)) return false;
        if (!run_profiled_replay(T, T == 1, cpu_dispatch, ple_enabled_ ? ple_rows : nullptr, err)) return false;
    } else {
        // Launch both GPUs' independent graphs back-to-back and flush both streams immediately.
        {
            OnDevice on0(r_[0].dev);
            if (adapt_pending_[0]) {
                if (!ck(cudaStreamWaitEvent(r_[0].cs, r_[0].adapt_done, 0), "wait adapt GPU0", err)) return false;
            }
            if (!ck(cudaGraphLaunch(r_[0].exec[T], r_[0].cs), "launch graph GPU0", err)) return false;
            (void) cudaStreamQuery(r_[0].cs);
        }
        {
            OnDevice on1(r_[1].dev);
            if (adapt_pending_[1]) {
                if (!ck(cudaStreamWaitEvent(r_[1].cs, r_[1].adapt_done, 0), "wait adapt GPU1", err)) return false;
            }
            if (!ck(cudaGraphLaunch(r_[1].exec[T], r_[1].cs), "launch graph GPU1", err)) return false;
            (void) cudaStreamQuery(r_[1].cs);
        }

        // Gather Layer 1 PLE while Layer 0 runs on both GPUs.
        if (ple_enabled_) {
            std::string perr;
            if (!ss0_->ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, perr)) {
                *(volatile uint32_t*) h_err_ = 4u;
                store_fence();
                err = "ep2: PLE gather failed: " + perr;
                return false;
            }
            store_fence();
            *(volatile uint32_t*) h_ple_ready_ = 1u;
            store_fence();
        }

        // Sparse CPU miss loop: only executes on layers where an expert is in neither GPU 0 nor GPU 1 VRAM.
        const int64_t saved_layers = cpu_dispatch.layers;
        const int32_t* saved_host_res = cpu_dispatch.host_res;
        GpuPlanSink* saved_plan = cpu_dispatch.plan;
        const int saved_pcie = cpu_dispatch.pcie_num;
        PeerExperts* saved_peer = cpu_dispatch.peer;
        const bool saved_sparse = cpu_dispatch.ep2_sparse_miss;
        auto* saved_lookahead = cpu_dispatch.lookahead;
        cpu_dispatch.host_res = host_res_union_.data();
        cpu_dispatch.plan = nullptr;
        cpu_dispatch.pcie_num = 0;
        cpu_dispatch.peer = nullptr;
        cpu_dispatch.ep2_sparse_miss = true;
        cpu_dispatch.lookahead = nullptr;

        uint32_t served = 0;
        for (;;) {
            const uint32_t seq = *(volatile const uint32_t*) h_miss_seq_;
            if (seq > served) {
                ++served;
                ++stat_cpu_miss_layers_;
                const int32_t layer = *(volatile const int32_t*) h_miss_layer_;
                cpu_dispatch.layers = layer;
                expert_pool_dispatch_multi(cpu_dispatch, h_x_, h_ids_, T, g_.n_expert_used, h_ymiss_);
                if (cpu_dispatch.failed) {
                    *(volatile uint32_t*) h_err_ = 5u;
                    store_fence();
                    break;
                }
                store_fence();
                *(volatile uint32_t*) h_miss_ack_ = served;
                store_fence();
                continue;
            }
            if (*(volatile const uint32_t*) h_win_done_ != 0u || *(volatile const uint32_t*) h_err_ != 0u) break;
            cpu_pause();
        }

        cpu_dispatch.layers = saved_layers;
        cpu_dispatch.host_res = saved_host_res;
        cpu_dispatch.plan = saved_plan;
        cpu_dispatch.pcie_num = saved_pcie;
        cpu_dispatch.peer = saved_peer;
        cpu_dispatch.ep2_sparse_miss = saved_sparse;
        cpu_dispatch.lookahead = saved_lookahead;

        // By the time h_win_done_ == 1, any prior async commit on r_[0].cs / r_[1].cs has already finished.
        commit_pending_ = false;

        const uint32_t err_code = *(volatile const uint32_t*) h_err_;
        if (need_host_sync || err_code != 0u) {
            cudaError_t s0 = cudaSuccess, s1 = cudaSuccess;
            { OnDevice on0(r_[0].dev); s0 = cudaStreamSynchronize(r_[0].cs); }
            { OnDevice on1(r_[1].dev); s1 = cudaStreamSynchronize(r_[1].cs); }
            if (s0 != cudaSuccess || s1 != cudaSuccess) {
                err = std::string("ep2: stream sync failed (GPU0=") + cudaGetErrorString(s0) + ", GPU1=" + cudaGetErrorString(s1) + ")";
                return false;
            }
        } else {
            cudaError_t q0 = cudaSuccess, q1 = cudaSuccess;
            { OnDevice on0(r_[0].dev); q0 = cudaStreamQuery(r_[0].cs); }
            { OnDevice on1(r_[1].dev); q1 = cudaStreamQuery(r_[1].cs); }
            if ((q0 != cudaSuccess && q0 != cudaErrorNotReady) || (q1 != cudaSuccess && q1 != cudaErrorNotReady)) {
                err = std::string("ep2: stream error (GPU0=") + cudaGetErrorString(q0) + ", GPU1=" + cudaGetErrorString(q1) + ")";
                return false;
            }
        }
        if (err_code != 0u) {
            err = "ep2: device error/timeout code " + std::to_string(err_code);
            return false;
        }
        if (do_stamp_read) {
            accumulate_stamps(T);
            if (stamp_acc_.windows > 0 && (stamp_acc_.windows % 16) == 0) {
                print_stamps("periodic");
            }
        }
    }

    if (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr) {
        OnDevice on0(r_[0].dev);
        const size_t full_b = (size_t) max_t_ * (size_t) n_vocab_ * sizeof(float);
        if (full_logits_dev0_ == nullptr && !ck(cudaMalloc((void**) &full_logits_dev0_, full_b), "full_logits_dev0", err))
            return false;
        for (int t = 0; t < T; ++t) {
            if (!ck(cudaMemcpyAsync(full_logits_dev0_ + (size_t) t * (size_t) n_vocab_,
                                    r_[0].head_logits + (size_t) t * (size_t) r_[0].head.rows,
                                    (size_t) r_[0].head.rows * sizeof(float), cudaMemcpyDeviceToDevice, r_[0].cs),
                    "gather logits0", err))
                return false;
            if (p2p_active_) {
                if (!ck(cudaMemcpyAsync(full_logits_dev0_ + (size_t) t * (size_t) n_vocab_ + (size_t) r_[0].head.rows,
                                        r_[1].head_logits + (size_t) t * (size_t) r_[1].head.rows,
                                        (size_t) r_[1].head.rows * sizeof(float), cudaMemcpyDefault, r_[0].cs),
                        "gather logits1 p2p", err))
                    return false;
            } else {
                const size_t need = (size_t) max_t_ * (size_t) r_[1].head.rows;
                if (h_logits1_ == nullptr || h_logits1_floats_ < need) {
                    if (h_logits1_) cudaFreeHost(h_logits1_);
                    if (!ck(cudaHostAlloc((void**) &h_logits1_, need * sizeof(float), cudaHostAllocPortable), "h_logits1", err))
                        return false;
                    h_logits1_floats_ = need;
                }
                const size_t n1 = (size_t) T * (size_t) r_[1].head.rows;
                {
                    OnDevice on1(r_[1].dev);
                    if (!ck(cudaMemcpy(h_logits1_, r_[1].head_logits, n1 * sizeof(float), cudaMemcpyDeviceToHost),
                            "gather logits1 d2h", err))
                        return false;
                }
                if (!ck(cudaMemcpy2DAsync(full_logits_dev0_ + (size_t) r_[0].head.rows,
                                          (size_t) n_vocab_ * sizeof(float),
                                          h_logits1_,
                                          (size_t) r_[1].head.rows * sizeof(float),
                                          (size_t) r_[1].head.rows * sizeof(float),
                                          (size_t) T, cudaMemcpyHostToDevice, r_[0].cs),
                        "gather logits1 h2d", err))
                    return false;
                break;
            }
        }
        strata::kernels::SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        strata::kernels::sample_tokens(full_logits_dev0_, T, (int) n_vocab_, hist_d_, hist_len_, sp, r_[0].m_out, r_[0].cs);
        if (!ck(cudaStreamSynchronize(r_[0].cs), "sample_tokens sync", err)) return false;
    }

    for (int t = 0; t < T; ++t) out[t] = h_out_[t];
    if (multi_chk_.pending) report_check_window_forward(out);
    if (!maybe_adapt(T, err)) return false;
    ++stat_windows_;
    return true;
}

bool Ep2Decode::run_two_stage(Ep2Decode& s0, Ep2Decode& s1, int T, const int32_t* tokens, int64_t pos0,
                              ExpertDispatch& cpu_dispatch, int32_t* out, std::string& err) {
    if (!s0.active_ || !s1.active_) { err = "ep2pp2: stage not active"; return false; }
    if (T < 1 || T > s0.max_t_ || T > s1.max_t_) { err = "ep2pp2: window size T out of range"; return false; }
    if (pos0 + T > s0.r_[0].qsa_states[0].max_cells || pos0 + T > s1.r_[0].qsa_states[0].max_cells) {
        err = "ep2pp2: window runs past context";
        return false;
    }

    Ep2Decode* const st[2] = {&s0, &s1};
    for (int s = 0; s < 2; ++s) {
        Ep2Decode& E = *st[s];
        const bool first_cap = (E.r_[0].exec[T] == nullptr || E.r_[1].exec[T] == nullptr);
        if (first_cap && !E.wait_commit(err)) return false;
        if (!E.capture_rank(0, T, err) || !E.capture_rank(1, T, err)) return false;
        if (T > 1 && (!E.capture_commit_rank(0, err) || !E.capture_commit_rank(1, err))) return false;
        if (first_cap) {
            std::fprintf(stderr, "strata ep2pp2: S%d L[%lld,%lld) captured T=%d graphs: GPU%d=%zu nodes, GPU%d=%zu nodes\n",
                         s, (long long) E.layer_begin_, (long long) E.layer_end_,
                         T, E.r_[0].dev, E.r_[0].exec_nodes[T], E.r_[1].dev, E.r_[1].exec_nodes[T]);
        }
    }

    uint32_t ple_rows[strata::kernels::kVerifyNarrowT * strata::kernels::PLE_N_HEADS];
    if (s0.ple_enabled_) {
        int32_t pv[2] = {s0.ss0_->ple_prev[0], s0.ss0_->ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            strata::kernels::ngram_rows(tokens + t, pv, 1, s0.ss0_->ple.consts,
                                        ple_rows + (size_t) t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tokens[t];
        }
        for (int t = 0; t < T; ++t) {
            s0.ss0_->ple.table->prefetch_rows(ple_rows + (size_t) t * strata::kernels::PLE_N_HEADS);
        }
    }

    static const bool pp2_timing = ep2_env_on(std::getenv("STRATA_EP2_PP2_TIMING"));
    struct Pp2TimingAcc {
        int64_t wins = 0, toks = 0, miss_s0 = 0, miss_s1 = 0;
        double launch = 0, ple = 0, cpu_s0 = 0, cpu_s1 = 0, wait = 0, copy_log = 0, sample = 0, adapt = 0, total = 0;
    };
    static Pp2TimingAcc tm;
    const auto tw_start = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    s0.stage_inputs(T, tokens, pos0);
    s1.stage_inputs(T, tokens, pos0);

    // Launch ALL 4 GPUs' graphs back-to-back and flush all 4 streams immediately.
    for (int s = 0; s < 2; ++s) {
        Ep2Decode& E = *st[s];
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(E.r_[rk].dev);
            if (E.adapt_pending_[rk]) {
                if (!ck(cudaStreamWaitEvent(E.r_[rk].cs, E.r_[rk].adapt_done, 0), "ep2pp2 wait adapt", err)) return false;
            }
            if (!ck(cudaGraphLaunch(E.r_[rk].exec[T], E.r_[rk].cs), "ep2pp2 launch graph", err)) return false;
            (void) cudaStreamQuery(E.r_[rk].cs);
        }
    }
    const auto tw_launch = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (s0.ple_enabled_) {
        std::string perr;
        if (!s0.ss0_->ple.table->gather_batch(ple_rows, (size_t) T, s0.h_ple_, perr)) {
            *(volatile uint32_t*) s0.h_err_ = 4u;
            *(volatile uint32_t*) s1.h_err_ = 4u;
            store_fence();
            err = "ep2pp2: PLE gather failed: " + perr;
            return false;
        }
        store_fence();
        *(volatile uint32_t*) s0.h_ple_ready_ = 1u;
        store_fence();
    }
    const auto tw_ple = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Interleaved sparse CPU miss loop across both stages on the single host thread.
    const int64_t saved_layers = cpu_dispatch.layers;
    const int32_t* saved_host_res = cpu_dispatch.host_res;
    GpuPlanSink* saved_plan = cpu_dispatch.plan;
    const int saved_pcie = cpu_dispatch.pcie_num;
    PeerExperts* saved_peer = cpu_dispatch.peer;
    const bool saved_sparse = cpu_dispatch.ep2_sparse_miss;
    auto* saved_lookahead = cpu_dispatch.lookahead;
    cpu_dispatch.plan = nullptr;
    cpu_dispatch.pcie_num = 0;
    cpu_dispatch.peer = nullptr;
    cpu_dispatch.ep2_sparse_miss = true;
    cpu_dispatch.lookahead = nullptr;

    uint32_t served[2] = {0u, 0u};
    bool done[2] = {false, false};
    double w_cpu0 = 0.0, w_cpu1 = 0.0;
    int64_t w_m0 = 0, w_m1 = 0;
    for (;;) {
        bool did = false;
        for (int s = 0; s < 2; ++s) {
            Ep2Decode& E = *st[s];
            const uint32_t seq = *(volatile const uint32_t*) E.h_miss_seq_;
            if (seq > served[s]) {
                did = true;
                ++served[s];
                ++E.stat_cpu_miss_layers_;
                const int32_t layer = *(volatile const int32_t*) E.h_miss_layer_;
                cpu_dispatch.host_res = E.host_res_union_.data();
                cpu_dispatch.layers = layer;
                const auto tc0 = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                expert_pool_dispatch_multi(cpu_dispatch, E.h_x_, E.h_ids_, T, E.g_.n_expert_used, E.h_ymiss_);
                if (pp2_timing) {
                    const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                    if (s == 0) { w_cpu0 += dms; ++w_m0; } else { w_cpu1 += dms; ++w_m1; }
                }
                if (cpu_dispatch.failed) {
                    *(volatile uint32_t*) s0.h_err_ = 5u;
                    *(volatile uint32_t*) s1.h_err_ = 5u;
                    store_fence();
                    done[0] = done[1] = true;
                    break;
                }
                store_fence();
                *(volatile uint32_t*) E.h_miss_ack_ = served[s];
                store_fence();
            }
            if (*(volatile const uint32_t*) E.h_err_ != 0u) {
                *(volatile uint32_t*) s0.h_err_ = 1u;
                *(volatile uint32_t*) s1.h_err_ = 1u;
                store_fence();
                done[0] = done[1] = true;
                break;
            }
            if (*(volatile const uint32_t*) E.h_win_done_ != 0u) done[s] = true;
        }
        if (done[0] && done[1]) break;
        if (!did) cpu_pause();
    }

    cpu_dispatch.layers = saved_layers;
    cpu_dispatch.host_res = saved_host_res;
    cpu_dispatch.plan = saved_plan;
    cpu_dispatch.pcie_num = saved_pcie;
    cpu_dispatch.peer = saved_peer;
    cpu_dispatch.ep2_sparse_miss = saved_sparse;
    cpu_dispatch.lookahead = saved_lookahead;

    s0.commit_pending_ = false;
    s1.commit_pending_ = false;

    const bool sampled = !s1.sampling_.greedy && s1.sampling_.temperature > 0.0f;
    const bool need_host_sync = !s1.commit_async_ || sampled || s1.hist_d_ != nullptr || s1.sampling_.logit_bias != nullptr;
    const uint32_t err0 = *(volatile const uint32_t*) s0.h_err_;
    const uint32_t err1 = *(volatile const uint32_t*) s1.h_err_;
    if (err0 != 0u || err1 != 0u) {
        err = "ep2pp2: device error/timeout code S0=" + std::to_string(err0) + " S1=" + std::to_string(err1);
        return false;
    }
    if (need_host_sync) {
        for (int s = 0; s < 2; ++s) {
            for (int rk = 0; rk < 2; ++rk) {
                OnDevice on(st[s]->r_[rk].dev);
                if (!ck(cudaStreamSynchronize(st[s]->r_[rk].cs), "ep2pp2 sync", err)) return false;
            }
        }
    }

    const auto tw_loop = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto tw_copy = tw_loop, tw_samp = tw_loop;
    if (sampled || s1.hist_d_ != nullptr || s1.sampling_.logit_bias != nullptr) {
        strata::kernels::SamplerParams sp = s1.sampling_;
        sp.counter = (uint64_t) pos0;
        const bool fast_split_sample =
            sampled && s1.hist_d_ == nullptr && s1.sampling_.logit_bias == nullptr &&
            s1.sampling_.penalty_last_n <= 0 && !s1.sampling_.greedy &&
            s1.sampling_.temperature > 0.0f && s1.sampling_.top_k >= 1 && s1.sampling_.top_k <= 64 &&
            !ep2_env_on(std::getenv("STRATA_EP2_OLD_SAMPLE"));
        bool did_fast = false;
        if (fast_split_sample) {
            const size_t pair_bytes = (size_t) s1.max_t_ * 64u * 2u * sizeof(int32_t);
            if (s1.d_topk0_ == nullptr) {
                void* p0 = nullptr;
                if (alloc_owned(s1.r_[0].dev, s1.r_[0].owned_allocs, pair_bytes, &p0, "d_topk0", err)) {
                    s1.d_topk0_ = static_cast<int32_t*>(p0);
                }
            }
            if (s1.h_topk1_ == nullptr) {
                void* hp = nullptr;
                void *m0 = nullptr, *m1 = nullptr;
                if (alloc_mapped_portable(pair_bytes, s1.r_[0].dev, s1.r_[1].dev, &hp, &m0, &m1, "h_topk1", err)) {
                    s1.h_topk1_ = static_cast<int32_t*>(hp);
                    s1.d_topk1_mapped0_ = static_cast<int32_t*>(m0);
                    s1.d_topk1_mapped1_ = static_cast<int32_t*>(m1);
                }
            }
            if (s1.d_topk0_ != nullptr && s1.d_topk1_mapped0_ != nullptr && s1.d_topk1_mapped1_ != nullptr) {
                bool ok0 = false, ok1 = false;
                {
                    OnDevice on1(s1.r_[1].dev);
                    ok1 = strata::kernels::sample_shard_topk(
                        s1.r_[1].head_logits, T, s1.r_[1].head.rows, s1.r_[1].head.row_offset,
                        (int) s1.n_vocab_, sp, s1.d_topk1_mapped1_, s1.r_[1].cs);
                }
                {
                    OnDevice on0(s1.r_[0].dev);
                    ok0 = strata::kernels::sample_shard_topk(
                        s1.r_[0].head_logits, T, s1.r_[0].head.rows, s1.r_[0].head.row_offset,
                        (int) s1.n_vocab_, sp, s1.d_topk0_, s1.r_[0].cs);
                }
                if (ok0 && ok1) {
                    {
                        OnDevice on1(s1.r_[1].dev);
                        if (!ck(cudaStreamSynchronize(s1.r_[1].cs), "ep2pp2 topk1 sync", err)) return false;
                    }
                    tw_copy = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    {
                        OnDevice on0(s1.r_[0].dev);
                        strata::kernels::sample_merge_two_topk(
                            s1.d_topk0_, s1.d_topk1_mapped0_, T, (int) s1.n_vocab_, sp, s1.r_[0].m_out, s1.r_[0].cs);
                        if (!ck(cudaStreamSynchronize(s1.r_[0].cs), "ep2pp2 topk merge sync", err)) return false;
                    }
                    tw_samp = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    did_fast = true;
                }
            }
        }
        if (!did_fast) {
            OnDevice on0(s1.r_[0].dev);
            const size_t full_b = (size_t) s1.max_t_ * (size_t) s1.n_vocab_ * sizeof(float);
            if (s1.full_logits_dev0_ == nullptr && !ck(cudaMalloc((void**) &s1.full_logits_dev0_, full_b), "full_logits_dev0", err))
                return false;
            if (!ck(cudaMemcpy2DAsync(s1.full_logits_dev0_, (size_t) s1.n_vocab_ * sizeof(float),
                                      s1.r_[0].head_logits, (size_t) s1.r_[0].head.rows * sizeof(float),
                                      (size_t) s1.r_[0].head.rows * sizeof(float), (size_t) T,
                                      cudaMemcpyDeviceToDevice, s1.r_[0].cs), "ep2pp2 gather logits0", err))
                return false;
            if (s1.p2p_active_) {
                if (!ck(cudaMemcpy2DAsync(s1.full_logits_dev0_ + (size_t) s1.r_[0].head.rows,
                                          (size_t) s1.n_vocab_ * sizeof(float),
                                          s1.r_[1].head_logits, (size_t) s1.r_[1].head.rows * sizeof(float),
                                          (size_t) s1.r_[1].head.rows * sizeof(float), (size_t) T,
                                          cudaMemcpyDefault, s1.r_[0].cs), "ep2pp2 gather logits1 p2p", err))
                    return false;
            } else {
                const size_t need = (size_t) s1.max_t_ * (size_t) s1.r_[1].head.rows;
                if (s1.h_logits1_ == nullptr || s1.h_logits1_floats_ < need) {
                    if (s1.h_logits1_) cudaFreeHost(s1.h_logits1_);
                    if (!ck(cudaHostAlloc((void**) &s1.h_logits1_, need * sizeof(float), cudaHostAllocPortable), "h_logits1", err))
                        return false;
                    s1.h_logits1_floats_ = need;
                }
                const size_t n1 = (size_t) T * (size_t) s1.r_[1].head.rows;
                {
                    OnDevice on1(s1.r_[1].dev);
                    if (!ck(cudaMemcpy(s1.h_logits1_, s1.r_[1].head_logits, n1 * sizeof(float), cudaMemcpyDeviceToHost),
                            "ep2pp2 gather logits1 d2h", err))
                        return false;
                }
                if (!ck(cudaMemcpy2DAsync(s1.full_logits_dev0_ + (size_t) s1.r_[0].head.rows,
                                          (size_t) s1.n_vocab_ * sizeof(float),
                                          s1.h_logits1_, (size_t) s1.r_[1].head.rows * sizeof(float),
                                          (size_t) s1.r_[1].head.rows * sizeof(float), (size_t) T,
                                          cudaMemcpyHostToDevice, s1.r_[0].cs), "ep2pp2 gather logits1 h2d", err))
                    return false;
            }
            tw_copy = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            strata::kernels::sample_tokens(s1.full_logits_dev0_, T, (int) s1.n_vocab_, s1.hist_d_, s1.hist_len_, sp, s1.r_[0].m_out, s1.r_[0].cs);
            if (!ck(cudaStreamSynchronize(s1.r_[0].cs), "ep2pp2 sample sync", err)) return false;
            tw_samp = pp2_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        }
    }

    for (int t = 0; t < T; ++t) out[t] = s1.h_out_[t];
    if (ep2_should_stamp_window(s0.stat_windows_, s0.stamps_every_)) {
        s0.accumulate_stamps(T);
        s1.accumulate_stamps(T);
    }
    if (!s0.maybe_adapt(T, err) || !s1.maybe_adapt(T, err)) return false;
    if (pp2_timing) {
        const auto tw_end = std::chrono::steady_clock::now();
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        tm.wins += 1; tm.toks += T; tm.miss_s0 += w_m0; tm.miss_s1 += w_m1;
        tm.launch += ms(tw_start, tw_launch);
        tm.ple += ms(tw_launch, tw_ple);
        tm.cpu_s0 += w_cpu0; tm.cpu_s1 += w_cpu1;
        tm.wait += ms(tw_ple, tw_loop) - w_cpu0 - w_cpu1;
        tm.copy_log += ms(tw_loop, tw_copy);
        tm.sample += ms(tw_copy, tw_samp);
        tm.adapt += ms(tw_samp, tw_end);
        tm.total += ms(tw_start, tw_end);
        if ((tm.wins % 100) == 0) {
            const double nw = (double) tm.wins;
            std::fprintf(stderr,
                         "strata ep2pp2 timing (w=%lld avgT=%.2f): total=%.2fms | launch=%.2f ple=%.2f cpu0=%.2f(%.1fL) cpu1=%.2f(%.1fL) wait=%.2f copyLog=%.2f samp=%.2f adapt=%.2f\n",
                         (long long) tm.wins, (double) tm.toks / nw, tm.total / nw,
                         tm.launch / nw, tm.ple / nw,
                         tm.cpu_s0 / nw, (double) tm.miss_s0 / nw,
                         tm.cpu_s1 / nw, (double) tm.miss_s1 / nw,
                         tm.wait / nw, tm.copy_log / nw, tm.sample / nw, tm.adapt / nw);
            tm = Pp2TimingAcc{};
        }
    }
    ++s0.stat_windows_;
    ++s1.stat_windows_;
    return true;
}

bool Ep2Decode::commit(int n_keep, std::string& err) {
    if (!active_) { err = "ep2: commit when not active"; return false; }
    if (n_keep < 1 || n_keep > last_t_) { err = "ep2: commit n_keep out of range"; return false; }
    if (ple_enabled_ && n_keep > 0) {
        for (int t = 0; t < n_keep; ++t) {
            ss0_->ple_prev[0] = ss0_->ple_prev[1];
            ss0_->ple_prev[1] = last_tokens_[t];
        }
    }
    stat_tokens_ += n_keep;
    if (last_t_ == 1 && n_keep == 1) return true;   // self-committed inside T=1 graph
    if (commit_pending_ && !wait_commit(err)) return false;
    ep2_fill_commit_buf(last_pos0_, n_keep, max_t_, h_commit_);
    store_fence();
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaGraphLaunch(r_[rk].commit_exec, r_[rk].cs), "launch commit", err)) return false;
    }
    if (!commit_async_ || multi_chk_.pending) {
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(r_[rk].dev);
            if (!ck(cudaStreamSynchronize(r_[rk].cs), "sync commit", err)) return false;
        }
    } else {
        // Overlap both ranks' commit graphs with host token emission and rank-0 MTP drafting (which reads only R).
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(r_[rk].dev);
            if (!ck(cudaEventRecord(r_[rk].commit_done, r_[rk].cs), "record commit event", err)) return false;
            (void) cudaStreamQuery(r_[rk].cs);
        }
        commit_pending_ = true;
    }
    if (multi_chk_.pending) report_check_window_commit(n_keep);
    return true;
}

bool Ep2Decode::wait_commit(std::string& err) {
    if (!commit_pending_) return true;
    commit_pending_ = false;
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (!ck(cudaEventSynchronize(r_[rk].commit_done), "wait commit", err)) return false;
    }
    return true;
}

bool Ep2Decode::wait_adapt(std::string& err) {
    for (int rk = 0; rk < 2; ++rk) {
        if (!adapt_pending_[rk]) continue;
        adapt_pending_[rk] = false;
        OnDevice on(r_[rk].dev);
        if (!ck(cudaEventSynchronize(r_[rk].adapt_done), "wait adapt", err)) return false;
    }
    return true;
}

bool Ep2Decode::maybe_adapt(int T, std::string& err) {
    if (!adapt_enabled_ || src_ == nullptr || cache0_ == nullptr || h_all_ids_ == nullptr) return true;
    const int64_t NL = g_.n_layers, NE = g_.n_expert, K = g_.n_expert_used;
    const int64_t per_layer = (int64_t) T * K;
    std::fill(adapt_active_.begin(), adapt_active_.end(), (uint8_t) 0);
    for (int64_t l = 0; l < NL; ++l) {
        const int32_t* row = h_all_ids_ + (size_t) (l * per_layer);
        const size_t base = (size_t) (l * NE);
        for (int64_t i = 0; i < per_layer; ++i) {
            const int32_t e = row[i];
            if (e < 0 || e >= NE) continue;
            const size_t idx = base + (size_t) e;
            const bool first_in_win = (adapt_active_[idx] == 0);
            adapt_usage_[idx] += 1.0f;
            adapt_active_[idx] = 1;
            if (first_in_win) {
                if (host_res_[0][idx] >= 0) adapt_load_[0][(size_t) l] += 1.0f;
                else if (host_res_[1][idx] >= 0) adapt_load_[1][(size_t) l] += 1.0f;
            }
        }
    }
    const int64_t req_win = adapt_req_windows_;
    ++adapt_windows_;
    ++adapt_req_windows_;
    const Ep2AdaptWindowParams wp =
        ep2_adapt_window_params(req_win, adapt_every_env_, adapt_swaps_env_, adapt_min_gain_env_);
    if ((adapt_req_windows_ % wp.every) != 0) return true;

    if (!wait_adapt(err)) return false;
    const std::vector<Ep2AdaptSwap> swaps = ep2_plan_adaptive_swaps(
        NL, NE, adapt_usage_, host_res_[0], host_res_[1], profile_rank_, adapt_active_,
        adapt_load_[0], adapt_load_[1], card_cost_[0], card_cost_[1], wp.min_usage, wp.min_gain, wp.max_swaps);
    for (float& v : adapt_usage_) v *= adapt_decay_;
    for (float& v : adapt_load_[0]) v *= adapt_decay_;
    for (float& v : adapt_load_[1]) v *= adapt_decay_;
    if (swaps.empty()) return true;

    const auto& lay = strata::kernels::cpu::expert_layout();
    bool dirty[2] = {false, false};
    int applied = 0;
    for (const Ep2AdaptSwap& s : swaps) {
        const size_t nb = (size_t) lay.blob_bytes(s.layer);
        const int dst_rk = s.rank;
        const size_t idx_out = (size_t) s.layer * (size_t) NE + (size_t) s.out_expert;
        const size_t idx_in = (size_t) s.layer * (size_t) NE + (size_t) s.in_expert;
        if (s.peer_slot >= 0) {
            const int src_rk = 1 - dst_rk;
            const uint8_t* blob_in = src_->blob_stable(s.layer, s.in_expert);
            const uint8_t* blob_out = src_->blob_stable(s.layer, s.out_expert);
            if (blob_in == nullptr || blob_out == nullptr) continue;
            ExpertCache& ec_dst = (dst_rk == 0) ? *cache0_ : cache1_;
            ExpertCache& ec_src = (src_rk == 0) ? *cache0_ : cache1_;
            uint8_t* dst_ptr = ec_dst.device_slot(s.slot);
            uint8_t* src_ptr = ec_src.device_slot(s.peer_slot);
            if (dst_ptr == nullptr || src_ptr == nullptr) continue;
            {
                OnDevice on(r_[dst_rk].dev);
                if (!ck(cudaMemcpyAsync(dst_ptr, blob_in, nb, cudaMemcpyHostToDevice, r_[dst_rk].adapt_cs),
                        "adapt xcard in h2d", err))
                    return false;
            }
            {
                OnDevice on(r_[src_rk].dev);
                if (!ck(cudaMemcpyAsync(src_ptr, blob_out, nb, cudaMemcpyHostToDevice, r_[src_rk].adapt_cs),
                        "adapt xcard out h2d", err))
                    return false;
            }
            src_->note_async_read(blob_in, nullptr);
            src_->note_async_read(blob_out, nullptr);
            ec_dst.replace(s.layer, s.out_expert, s.in_expert);
            ec_src.replace(s.layer, s.in_expert, s.out_expert);
            host_res_[dst_rk][idx_out] = kNotResident;
            host_res_[dst_rk][idx_in] = s.slot;
            host_res_[src_rk][idx_in] = kNotResident;
            host_res_[src_rk][idx_out] = s.peer_slot;
            const float du = std::max(0.0f, adapt_usage_[idx_in] - adapt_usage_[idx_out]);
            adapt_load_[src_rk][(size_t) s.layer] = std::max(0.0f, adapt_load_[src_rk][(size_t) s.layer] - du);
            adapt_load_[dst_rk][(size_t) s.layer] += du;
            dirty[0] = true;
            dirty[1] = true;
            ++applied;
        } else {
            const uint8_t* blob = src_->blob_stable(s.layer, s.in_expert);
            if (blob == nullptr) continue;
            ExpertCache& ec = (dst_rk == 0) ? *cache0_ : cache1_;
            uint8_t* dst = ec.device_slot(s.slot);
            if (dst == nullptr) continue;
            {
                OnDevice on(r_[dst_rk].dev);
                if (!ck(cudaMemcpyAsync(dst, blob, nb, cudaMemcpyHostToDevice, r_[dst_rk].adapt_cs), "adapt slot h2d", err))
                    return false;
            }
            src_->note_async_read(blob, nullptr);
            ec.replace(s.layer, s.out_expert, s.in_expert);
            host_res_[dst_rk][idx_out] = kNotResident;
            host_res_[dst_rk][idx_in] = s.slot;
            host_res_union_[idx_out] = kNotResident;
            host_res_union_[idx_in] = 1;
            const float du = std::max(0.0f, adapt_usage_[idx_in] - adapt_usage_[idx_out]);
            adapt_load_[dst_rk][(size_t) s.layer] += du;
            dirty[dst_rk] = true;
            ++applied;
        }
    }
    if (applied == 0) return true;

    const size_t res_bytes = (size_t) (NL * NE) * sizeof(int32_t);
    const int miss_rk = miss_r1_ ? 1 : 0;
    const bool union_dirty = dirty[0] || dirty[1];
    if (union_dirty) std::memcpy(h_res_union_stage_, host_res_union_.data(), res_bytes);
    if (dirty[0] || (union_dirty && miss_rk == 0)) {
        if (dirty[0]) std::memcpy(h_res_stage_[0], host_res_[0].data(), res_bytes);
        OnDevice on0(r_[0].dev);
        if (dirty[0] &&
            !ck(cudaMemcpyAsync(r_[0].d_res, h_res_stage_[0], res_bytes, cudaMemcpyHostToDevice, r_[0].adapt_cs),
                "adapt d_res0", err))
            return false;
        if (union_dirty && miss_rk == 0 &&
            !ck(cudaMemcpyAsync(r_[0].d_res_union, h_res_union_stage_, res_bytes, cudaMemcpyHostToDevice, r_[0].adapt_cs),
                "adapt d_res_union", err))
            return false;
        if (!ck(cudaEventRecord(r_[0].adapt_done, r_[0].adapt_cs), "adapt event0", err))
            return false;
        (void) cudaStreamQuery(r_[0].adapt_cs);
        adapt_pending_[0] = true;
    }
    if (dirty[1] || (union_dirty && miss_rk == 1)) {
        if (dirty[1]) std::memcpy(h_res_stage_[1], host_res_[1].data(), res_bytes);
        OnDevice on1(r_[1].dev);
        if (dirty[1] &&
            !ck(cudaMemcpyAsync(r_[1].d_res, h_res_stage_[1], res_bytes, cudaMemcpyHostToDevice, r_[1].adapt_cs),
                "adapt d_res1", err))
            return false;
        if (union_dirty && miss_rk == 1 &&
            !ck(cudaMemcpyAsync(r_[1].d_res_union, h_res_union_stage_, res_bytes, cudaMemcpyHostToDevice, r_[1].adapt_cs),
                "adapt d_res_union1", err))
            return false;
        if (!ck(cudaEventRecord(r_[1].adapt_done, r_[1].adapt_cs), "adapt event1", err))
            return false;
        (void) cudaStreamQuery(r_[1].adapt_cs);
        adapt_pending_[1] = true;
    }
    stat_adapt_swaps_ += applied;
    return true;
}

bool Ep2Decode::copy_logits(int row, float* host_dst) const {
    if (!active_ || host_dst == nullptr || row < 0 || row >= last_t_) return false;
    {
        OnDevice on0(r_[0].dev);
        if (cudaStreamSynchronize(r_[0].cs) != cudaSuccess ||
            cudaMemcpy(host_dst, r_[0].head_logits + (size_t) row * (size_t) r_[0].head.rows,
                       (size_t) r_[0].head.rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
    }
    {
        OnDevice on1(r_[1].dev);
        if (cudaStreamSynchronize(r_[1].cs) != cudaSuccess ||
            cudaMemcpy(host_dst + (size_t) r_[0].head.rows,
                       r_[1].head_logits + (size_t) row * (size_t) r_[1].head.rows,
                       (size_t) r_[1].head.rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
    }
    return true;
}

void Ep2Decode::observe_commit_ms(double ms) {
    if (profile_every_ > 0) {
        prof_acc_.commit_ms += ms;
        ++prof_acc_.commit_n;
    }
    if (stamps_every_ > 0) {
        stamp_acc_.commit_ms += ms;
        ++stamp_acc_.commit_n;
    }
}

void Ep2Decode::observe_draft_ms(double ms) {
    if (profile_every_ > 0) {
        prof_acc_.draft_ms += ms;
        ++prof_acc_.draft_n;
    }
    if (stamps_every_ > 0) {
        stamp_acc_.draft_ms += ms;
        ++stamp_acc_.draft_n;
    }
}

bool Ep2Decode::run_profiled_replay(int T, bool self_commit, ExpertDispatch& cpu_dispatch,
                                    const uint32_t* ple_rows, std::string& err) {
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (r_[rk].d_prof_ns) {
            if (!ck(cudaMemsetAsync(r_[rk].d_prof_ns, 0, 4 * sizeof(unsigned long long), r_[rk].cs),
                    "zero prof ns", err))
                return false;
        }
    }

    // Park both ranks on a host-opened gate while the whole window is queued, and sleep until
    // enqueue finishes so the enqueue thread never races the host miss-spin on the pinned host core.
    *(volatile uint32_t*) h_prof_go_ = 0u;
    store_fence();
    std::atomic<bool> enq_done{false};
    std::thread enq([&]() {
        uint32_t ar[2] = {0u, 0u};
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(r_[rk].dev);
            strata::kernels::wait_flag_ge(r_[rk].m_prof_go, 1u, r_[rk].cs);
            cudaEventRecord(r_[rk].prof_ev[0], r_[rk].cs);
            record_prologue(rk, T, r_[rk].cs);
            cudaEventRecord(r_[rk].prof_ev[1], r_[rk].cs);
            (void) cudaStreamQuery(r_[rk].cs);
        }
        int64_t gi = 0, qi = 0;
        for (int64_t l = 0; l < g_.n_layers; ++l) {
            const size_t base = 2u + (size_t) l * kProfLayerEvents;
            for (int rk = 0; rk < 2; ++rk) {
                OnDevice on(r_[rk].dev);
                ProfileHooks ph{r_[rk].prof_ev.data() + base, r_[rk].d_prof_ns};
                record_layer_mixer(rk, T, l, gi, qi, ar[rk], self_commit, r_[rk].cs, &ph);
                (void) cudaStreamQuery(r_[rk].cs);
            }
            bool sg_def[2] = {false, false};
            for (int rk = 0; rk < 2; ++rk) {
                OnDevice on(r_[rk].dev);
                ProfileHooks ph{r_[rk].prof_ev.data() + base, r_[rk].d_prof_ns};
                sg_def[rk] = record_layer_ffn_local(rk, T, l, ar[rk], r_[rk].cs, &ph);
                record_layer_ffn_ar(rk, T, l, ar[rk], sg_def[rk], r_[rk].cs, &ph);
                (void) cudaStreamQuery(r_[rk].cs);
            }
            if (!is_qsa_layer(g_, l)) ++gi;
            else ++qi;
        }
        const size_t hbase = 2u + (size_t) g_.n_layers * kProfLayerEvents;
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(r_[rk].dev);
            ProfileHooks ph{r_[rk].prof_ev.data() + hbase, r_[rk].d_prof_ns};
            record_head(rk, T, ar[rk], r_[rk].cs, &ph);
            (void) cudaStreamQuery(r_[rk].cs);
        }
        enq_done.store(true, std::memory_order_release);
    });
    auto open_gate = [&]() {
        *(volatile uint32_t*) h_prof_go_ = 1u;
        store_fence();
    };

    if (ple_enabled_ && ple_rows != nullptr) {
        std::string perr;
        if (!ss0_->ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, perr)) {
            *(volatile uint32_t*) h_err_ = 4u;
            store_fence();
            open_gate();
            enq.join();
            err = "ep2: PLE gather failed: " + perr;
            return false;
        }
        store_fence();
        *(volatile uint32_t*) h_ple_ready_ = 1u;
        store_fence();
    }

    {
        // Sleep, never spin: the enqueue thread shares the host core. If a launch ever blocks on a
        // full channel, open the gate after 250 ms and flag the window.
        const auto gate_t0 = std::chrono::steady_clock::now();
        bool prequeued = true;
        while (!enq_done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() - gate_t0 > std::chrono::milliseconds(250)) {
                prequeued = false;
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        if (!prequeued) {
            std::fprintf(stderr, "strata ep2 profile: the replay was not fully queued when its gate opened; "
                                 "this window's segments include host launch gaps\n");
        }
        open_gate();
    }

    const int64_t saved_layers = cpu_dispatch.layers;
    const int32_t* saved_host_res = cpu_dispatch.host_res;
    GpuPlanSink* saved_plan = cpu_dispatch.plan;
    const int saved_pcie = cpu_dispatch.pcie_num;
    PeerExperts* saved_peer = cpu_dispatch.peer;
    const bool saved_sparse = cpu_dispatch.ep2_sparse_miss;
    auto* saved_lookahead = cpu_dispatch.lookahead;
    cpu_dispatch.host_res = host_res_union_.data();
    cpu_dispatch.plan = nullptr;
    cpu_dispatch.pcie_num = 0;
    cpu_dispatch.peer = nullptr;
    cpu_dispatch.ep2_sparse_miss = true;
    cpu_dispatch.lookahead = nullptr;

    uint32_t served = 0;
    for (;;) {
        const uint32_t seq = *(volatile const uint32_t*) h_miss_seq_;
        if (seq > served) {
            ++served;
            ++stat_cpu_miss_layers_;
            const int32_t layer = *(volatile const int32_t*) h_miss_layer_;
            cpu_dispatch.layers = layer;
            expert_pool_dispatch_multi(cpu_dispatch, h_x_, h_ids_, T, g_.n_expert_used, h_ymiss_);
            if (cpu_dispatch.failed) {
                *(volatile uint32_t*) h_err_ = 5u;
                store_fence();
                break;
            }
            store_fence();
            *(volatile uint32_t*) h_miss_ack_ = served;
            store_fence();
            continue;
        }
        if (*(volatile const uint32_t*) h_win_done_ != 0u || *(volatile const uint32_t*) h_err_ != 0u) break;
        cpu_pause();
    }

    cpu_dispatch.layers = saved_layers;
    cpu_dispatch.host_res = saved_host_res;
    cpu_dispatch.plan = saved_plan;
    cpu_dispatch.pcie_num = saved_pcie;
    cpu_dispatch.peer = saved_peer;
    cpu_dispatch.ep2_sparse_miss = saved_sparse;
    cpu_dispatch.lookahead = saved_lookahead;

    enq.join();

    cudaError_t s0 = cudaSuccess, s1 = cudaSuccess;
    { OnDevice on0(r_[0].dev); s0 = cudaStreamSynchronize(r_[0].cs); }
    { OnDevice on1(r_[1].dev); s1 = cudaStreamSynchronize(r_[1].cs); }
    if (s0 != cudaSuccess || s1 != cudaSuccess) {
        err = std::string("ep2: profiled stream sync failed (GPU0=") + cudaGetErrorString(s0) + ", GPU1=" + cudaGetErrorString(s1) + ")";
        return false;
    }
    const uint32_t err_code = *(volatile const uint32_t*) h_err_;
    if (err_code != 0u) {
        err = "ep2: device error/timeout code " + std::to_string(err_code);
        return false;
    }

    accumulate_profile(T);
    if (prof_acc_.windows > 0 && (prof_acc_.windows % profile_every_) == 0) {
        print_profile("periodic");
    }
    return true;
}

void Ep2Decode::accumulate_profile(int T) {
    auto dt = [](cudaEvent_t a, cudaEvent_t b) -> double {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0.0;
        }
        return (double) ms;
    };
    const size_t hbase = 2u + (size_t) g_.n_layers * kProfLayerEvents;
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        const auto& ev = r_[rk].prof_ev;
        prof_acc_.prologue_ms[rk] += dt(ev[0], ev[1]);
        for (int64_t l = 0; l < g_.n_layers; ++l) {
            const size_t base = 2u + (size_t) l * kProfLayerEvents;
            const size_t prev = (l == 0) ? 1u : (2u + (size_t) (l - 1) * kProfLayerEvents + 8u);
            prof_acc_.hc_ple_ms[rk] += dt(ev[prev], ev[base + 0]) + dt(ev[base + 2], ev[base + 3]);
            if (!is_qsa_layer(g_, l)) prof_acc_.mixer_gdn_ms[rk] += dt(ev[base + 0], ev[base + 1]);
            else prof_acc_.mixer_qsa_ms[rk] += dt(ev[base + 0], ev[base + 1]);
            prof_acc_.mixer_ar_ms[rk] += dt(ev[base + 1], ev[base + 2]);
            prof_acc_.router_plan_ms[rk] += dt(ev[base + 3], ev[base + 4]);
            prof_acc_.shared_exp_ms[rk] += dt(ev[base + 4], ev[base + 5]);
            prof_acc_.moe_gpu_ms[rk] += dt(ev[base + 5], ev[base + 6]);
            prof_acc_.miss_join_ms[rk] += dt(ev[base + 6], ev[base + 7]);
            prof_acc_.ffn_comb_ar_ms[rk] += dt(ev[base + 7], ev[base + 8]);
        }
        const size_t last_end = 2u + (size_t) (g_.n_layers - 1) * kProfLayerEvents + 8u;
        prof_acc_.hc_ple_ms[rk] += dt(ev[last_end], ev[hbase + 0]);
        prof_acc_.head_logits_ms[rk] += dt(ev[hbase + 0], ev[hbase + 1]);
        prof_acc_.total_gpu_ms[rk] += dt(ev[0], ev[hbase + 1]);

        unsigned long long wait_ns[4] = {};
        if (r_[rk].d_prof_ns &&
            cudaMemcpy(wait_ns, r_[rk].d_prof_ns, sizeof(wait_ns), cudaMemcpyDeviceToHost) == cudaSuccess) {
            prof_acc_.mixer_ar_wait_ms[rk] += (double) wait_ns[0] * 1e-6;
            prof_acc_.miss_join_spin_ms[rk] += (double) wait_ns[1] * 1e-6;
            prof_acc_.ffn_ar_wait_ms[rk] += (double) wait_ns[2] * 1e-6;
            prof_acc_.head_wait_ms[rk] += (double) wait_ns[3] * 1e-6;
        }
    }
    ++prof_acc_.windows;
    prof_acc_.tokens_t += T;
}

void Ep2Decode::print_profile(const char* tag) const {
    if (profile_every_ <= 0 || prof_acc_.windows == 0) return;
    const double n = (double) prof_acc_.windows;
    const double avg_t = (double) prof_acc_.tokens_t / n;
    const double avg_commit = prof_acc_.commit_n > 0 ? (prof_acc_.commit_ms / (double) prof_acc_.commit_n) : 0.0;
    const double avg_draft = prof_acc_.draft_n > 0 ? (prof_acc_.draft_ms / (double) prof_acc_.draft_n) : 0.0;
    std::fprintf(stderr,
                 "strata ep2 profile (%s, %lld profiled windows, every=%d, avg T=%.2f):\n"
                 "  segment                 GPU%d (ms)               GPU%d (ms)\n"
                 "  prologue                %7.3f                 %7.3f\n"
                 "  hc/ple (81x)            %7.3f                 %7.3f\n"
                 "  mixer_gdn (30L)         %7.3f                 %7.3f\n"
                 "  mixer_qsa (10L)         %7.3f                 %7.3f\n"
                 "  mixer_ar (40L)          %7.3f (wait %6.3f)  %7.3f (wait %6.3f)\n"
                 "  router+plan (40L)       %7.3f                 %7.3f\n"
                 "  shared_exp (40L)        %7.3f                 %7.3f\n"
                 "  moe_gpu (40L)           %7.3f                 %7.3f\n"
                 "  miss_join (40L)         %7.3f (spin %6.3f)  %7.3f\n"
                 "  ffn_comb+ar (40L)       %7.3f (wait %6.3f)  %7.3f (wait %6.3f)\n"
                 "  head/logits             %7.3f (wait %6.3f)  %7.3f\n"
                 "  total_gpu               %7.3f                 %7.3f\n"
                 "  host commit / mtp_draft %7.3f / %7.3f ms (n=%lld/%lld)\n",
                 tag ? tag : "decode", (long long) prof_acc_.windows, profile_every_, avg_t,
                 r_[0].dev, r_[1].dev,
                 prof_acc_.prologue_ms[0] / n, prof_acc_.prologue_ms[1] / n,
                 prof_acc_.hc_ple_ms[0] / n, prof_acc_.hc_ple_ms[1] / n,
                 prof_acc_.mixer_gdn_ms[0] / n, prof_acc_.mixer_gdn_ms[1] / n,
                 prof_acc_.mixer_qsa_ms[0] / n, prof_acc_.mixer_qsa_ms[1] / n,
                 prof_acc_.mixer_ar_ms[0] / n, prof_acc_.mixer_ar_wait_ms[0] / n,
                 prof_acc_.mixer_ar_ms[1] / n, prof_acc_.mixer_ar_wait_ms[1] / n,
                 prof_acc_.router_plan_ms[0] / n, prof_acc_.router_plan_ms[1] / n,
                 prof_acc_.shared_exp_ms[0] / n, prof_acc_.shared_exp_ms[1] / n,
                 prof_acc_.moe_gpu_ms[0] / n, prof_acc_.moe_gpu_ms[1] / n,
                 prof_acc_.miss_join_ms[0] / n, prof_acc_.miss_join_spin_ms[0] / n,
                 prof_acc_.miss_join_ms[1] / n,
                 prof_acc_.ffn_comb_ar_ms[0] / n, prof_acc_.ffn_ar_wait_ms[0] / n,
                 prof_acc_.ffn_comb_ar_ms[1] / n, prof_acc_.ffn_ar_wait_ms[1] / n,
                 prof_acc_.head_logits_ms[0] / n, prof_acc_.head_wait_ms[0] / n,
                 prof_acc_.head_logits_ms[1] / n,
                 prof_acc_.total_gpu_ms[0] / n, prof_acc_.total_gpu_ms[1] / n,
                 avg_commit, avg_draft, (long long) prof_acc_.commit_n, (long long) prof_acc_.draft_n);
    std::fflush(stderr);
}

void Ep2Decode::accumulate_stamps(int T) {
    if (stamps_every_ <= 0 || h_stamps_scratch_.empty()) return;
    const size_t n_slots = (size_t) ep2_stamp_total_slots(g_.n_layers);
    if (h_stamps_scratch_.size() < 2 * n_slots) return;
    const size_t bytes = n_slots * sizeof(unsigned long long);
    for (int rk = 0; rk < 2; ++rk) {
        if (r_[rk].d_stamps == nullptr) return;
        OnDevice on(r_[rk].dev);
        if (cudaMemcpy(h_stamps_scratch_.data() + (size_t) rk * n_slots, r_[rk].d_stamps, bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    for (int rk = 0; rk < 2; ++rk) {
        ep2_accumulate_rank_stamps(stamp_acc_, rk, g_.n_layers, layer_is_qsa_.data(),
                                   ple_enabled_, h_stamps_scratch_.data() + (size_t) rk * n_slots,
                                   layer_begin_, layer_end_, is_last_stage_);
    }
    ++stamp_acc_.windows;
    stamp_acc_.tokens_t += T;
}

void Ep2Decode::print_stamps(const char* tag) const {
    if (stamps_every_ <= 0 || stamp_acc_.windows == 0) return;
    const double n = (double) stamp_acc_.windows;
    const double avg_t = (double) stamp_acc_.tokens_t / n;
    const double avg_commit = stamp_acc_.commit_n > 0 ? (stamp_acc_.commit_ms / (double) stamp_acc_.commit_n) : 0.0;
    const double avg_draft = stamp_acc_.draft_n > 0 ? (stamp_acc_.draft_ms / (double) stamp_acc_.draft_n) : 0.0;
    const long long nl = (long long) g_.n_layers;
    const long long ng = (long long) g_.n_gdn_layers();
    const long long nq = (long long) g_.n_qsa_layers();
    const double ar0 = (stamp_acc_.mixer_ar_wait_ms[0] + stamp_acc_.ffn_ar_wait_ms[0]) / n;
    const double ar1 = (stamp_acc_.mixer_ar_wait_ms[1] + stamp_acc_.ffn_ar_wait_ms[1]) / n;
    const double miss0 = stamp_acc_.miss_wait_ms[0] / n;
    const double hd0 = stamp_acc_.head_wait_ms[0] / n;
    const double sum_w0 = ar0 + miss0 + hd0;
    const double sum_w1 = ar1;
    std::fprintf(stderr,
                 "strata ep2 stamps (%s, %lld windows, every=%d, avg T=%.2f, in-graph %%globaltimer):\n"
                 "  segment                 GPU%d (ms)                         GPU%d (ms)\n"
                 "  hc/ple+gdn (%2lldL)        %7.3f (ple_wait %6.3f)         %7.3f (ple_wait %6.3f)\n"
                 "  hc+qsa (%2lldL)            %7.3f                           %7.3f\n"
                 "  mixer_ar (%2lldL)          %7.3f (wait %6.3f)             %7.3f (wait %6.3f)\n"
                 "  hc_ffn+router (%2lldL)     %7.3f                           %7.3f\n"
                 "  route_plan (%2lldL)        %7.3f                           %7.3f\n"
                 "  shexp+moe_gpu (%2lldL)     %7.3f                           %7.3f\n"
                 "  ffn_comb+ar (%2lldL)       %7.3f (miss %6.3f, ar %6.3f)  %7.3f (ar %6.3f)\n"
                 "  head_hc+logits          %7.3f                           %7.3f\n"
                 "  head_sync               %7.3f (wait %6.3f)             %7.3f\n"
                 "  total_gpu               %7.3f                           %7.3f\n"
                 "  sum_waits (ar+miss+hd)  %7.3f (ar %6.3f, miss %6.3f)   %7.3f (ar %6.3f)\n"
                 "  host commit / mtp_draft %7.3f / %7.3f ms (n=%lld/%lld)\n",
                 tag ? tag : "decode", (long long) stamp_acc_.windows, stamps_every_, avg_t,
                 r_[0].dev, r_[1].dev,
                 ng, stamp_acc_.hc_ple_gdn_ms[0] / n, stamp_acc_.ple_wait_ms[0] / n,
                 stamp_acc_.hc_ple_gdn_ms[1] / n, stamp_acc_.ple_wait_ms[1] / n,
                 nq, stamp_acc_.hc_qsa_ms[0] / n, stamp_acc_.hc_qsa_ms[1] / n,
                 nl, stamp_acc_.mixer_ar_ms[0] / n, stamp_acc_.mixer_ar_wait_ms[0] / n,
                 stamp_acc_.mixer_ar_ms[1] / n, stamp_acc_.mixer_ar_wait_ms[1] / n,
                 nl, stamp_acc_.hc_ffn_router_ms[0] / n, stamp_acc_.hc_ffn_router_ms[1] / n,
                 nl, stamp_acc_.route_plan_ms[0] / n, stamp_acc_.route_plan_ms[1] / n,
                 nl, stamp_acc_.shexp_moe_gpu_ms[0] / n, stamp_acc_.shexp_moe_gpu_ms[1] / n,
                 nl, stamp_acc_.ffn_comb_ar_ms[0] / n, miss0, stamp_acc_.ffn_ar_wait_ms[0] / n,
                 stamp_acc_.ffn_comb_ar_ms[1] / n, stamp_acc_.ffn_ar_wait_ms[1] / n,
                 stamp_acc_.head_hc_logits_ms[0] / n, stamp_acc_.head_hc_logits_ms[1] / n,
                 stamp_acc_.head_sync_ms[0] / n, hd0, stamp_acc_.head_sync_ms[1] / n,
                 stamp_acc_.total_gpu_ms[0] / n, stamp_acc_.total_gpu_ms[1] / n,
                 sum_w0, ar0, miss0, sum_w1, ar1,
                 avg_commit, avg_draft, (long long) stamp_acc_.commit_n, (long long) stamp_acc_.draft_n);
    std::fflush(stderr);
}

void Ep2Decode::print_stats(const char* tag) const {
    if (!active_ || stat_windows_ == 0) return;
    unsigned long long h0 = 0, h1 = 0, g0 = 0, g1 = 0, ml = 0;
    const int miss_rk = miss_r1_ ? 1 : 0;
    { OnDevice on0(r_[0].dev); cudaMemcpy(&h0, r_[0].d_hit_count, sizeof(h0), cudaMemcpyDeviceToHost); cudaMemcpy(&g0, r_[0].d_group_count, sizeof(g0), cudaMemcpyDeviceToHost); }
    { OnDevice on1(r_[1].dev); cudaMemcpy(&h1, r_[1].d_hit_count, sizeof(h1), cudaMemcpyDeviceToHost); cudaMemcpy(&g1, r_[1].d_group_count, sizeof(g1), cudaMemcpyDeviceToHost); }
    { OnDevice onm(r_[miss_rk].dev); cudaMemcpy(&ml, r_[miss_rk].d_miss_layers, sizeof(ml), cudaMemcpyDeviceToHost); }
    const int64_t ars = stat_windows_ * g_.n_layers * 2;
    std::fprintf(stderr,
                 "strata ep2 stats (%s): windows=%lld tokens=%lld GPU%d_expert_hits=%llu (groups=%llu) "
                 "GPU%d_expert_hits=%llu (groups=%llu) cpu_miss_layers=%llu adapt_swaps=%lld allreduces=%lld (transport=%s)\n",
                 tag ? tag : "decode", (long long) stat_windows_, (long long) stat_tokens_,
                 r_[0].dev, h0, g0, r_[1].dev, h1, g1, ml, (long long) stat_adapt_swaps_, (long long) ars,
                 p2p_active_ ? "P2P" : "mapped-host");
    if (kv_streamed_ && !r_[0].qsa_states.empty() && !r_[1].qsa_states.empty()) {
        const strata::kernels::QsaShapes sh = qsa_shapes(g_half_);
        const uint64_t blk_b = strata::kernels::kv_block_bytes(sh, qsa_kv_format(r_[0].qsa_states[0]));
        uint64_t lk[2] = {0, 0}, ms[2] = {0, 0}, ov[2] = {0, 0};
        for (int rk = 0; rk < 2; ++rk) {
            OnDevice on(r_[rk].dev);
            for (const QsaState& qs : r_[rk].qsa_states) {
                const strata::kernels::KvStreamCounters c = strata::kernels::kv_stream_counters(qs.map);
                lk[rk] += c.lookups;
                ms[rk] += c.misses;
                ov[rk] += c.overflow_count;
            }
        }
        const double hit0 = lk[0] > 0 ? 100.0 * (double) (lk[0] - ms[0]) / (double) lk[0] : 100.0;
        const double hit1 = lk[1] > 0 ? 100.0 * (double) (lk[1] - ms[1]) / (double) lk[1] : 100.0;
        std::fprintf(stderr,
                     "strata ep2 kv_stream (%s): GPU%d lookups=%llu misses=%llu (hit=%.1f%%, %.1f MiB PCIe, ovf=%llu) "
                     "GPU%d lookups=%llu misses=%llu (hit=%.1f%%, %.1f MiB PCIe, ovf=%llu)\n",
                     tag ? tag : "decode",
                     r_[0].dev, (unsigned long long) lk[0], (unsigned long long) ms[0], hit0,
                     (double) (ms[0] * blk_b) / (1024.0 * 1024.0), (unsigned long long) ov[0],
                     r_[1].dev, (unsigned long long) lk[1], (unsigned long long) ms[1], hit1,
                     (double) (ms[1] * blk_b) / (1024.0 * 1024.0), (unsigned long long) ov[1]);
    }
    print_profile(tag);
    print_stamps(tag);
}

void Ep2Decode::print_vram_budget(const char* tag) const {
    if (!active_) return;
    size_t fb[2] = {0, 0}, tb[2] = {0, 0};
    for (int rk = 0; rk < 2; ++rk) {
        OnDevice on(r_[rk].dev);
        if (cudaMemGetInfo(&fb[rk], &tb[rk]) != cudaSuccess) {
            (void) cudaGetLastError();
            fb[rk] = 0;
            tb[rk] = (size_t) r_[rk].vram_total;
        }
    }
    auto mib = [](uint64_t b) -> long long { return (long long) (b >> 20); };
    const uint64_t pre0 = r_[0].vram_total > r_[0].vram_free_before ? (r_[0].vram_total - r_[0].vram_free_before) : 0ull;
    const uint64_t pre1 = r_[1].vram_total > r_[1].vram_free_before ? (r_[1].vram_total - r_[1].vram_free_before) : 0ull;
    const uint64_t kv0_tot = vram_ss0_qsa_ + r_[0].vram_qsa;
    const uint64_t kv1_tot = r_[1].vram_qsa;
    char kv_mode_buf[128] = "";
    if (kv_streamed_) {
        std::snprintf(kv_mode_buf, sizeof(kv_mode_buf), "%s streamed(res=%lld host=%lld+%lld=%lld MiB)",
                      ss0_split_kv_ ? " split-kv" : "",
                      (long long) kv_resident_cells_,
                      mib(r_[0].host_kv_bytes), mib(r_[1].host_kv_bytes),
                      mib(r_[0].host_kv_bytes + r_[1].host_kv_bytes));
    } else if (ss0_split_kv_) {
        std::snprintf(kv_mode_buf, sizeof(kv_mode_buf), " split-kv");
    }
    std::fprintf(stderr,
                 "strata ep2: VRAM (%s, ctx=%lld kv=%s%s) GPU%d: total=%lld MiB pre=%lld (ss0_qsa=%lld) ep2_wt=%lld "
                 "state=%lld (gdn=%lld ep2_kv=%lld) kv_total=%lld ws=%lld cache=%lld (%lld slots) free=%lld (keep=%lld) | "
                 "GPU%d: total=%lld MiB pre=%lld ep2_wt=%lld state=%lld (gdn=%lld ep2_kv=%lld) kv_total=%lld ws=%lld "
                 "cache=%lld (%lld slots) free=%lld (keep=%lld) | union=%lld/%lld dup=%lld%s\n",
                 tag ? tag : "init", (long long) max_cells_, kv_fmt_ ? kv_fmt_ : "fp16",
                 kv_mode_buf,
                 r_[0].dev, mib(tb[0]), mib(pre0), mib(vram_ss0_qsa_), mib(r_[0].vram_weights),
                 mib(r_[0].vram_state), mib(r_[0].vram_gdn), mib(r_[0].vram_qsa), mib(kv0_tot),
                 mib(r_[0].vram_ws), mib(r_[0].vram_cache), (long long) slots0_, mib(fb[0]), mib(r_[0].vram_keep),
                 r_[1].dev, mib(tb[1]), mib(pre1), mib(r_[1].vram_weights),
                 mib(r_[1].vram_state), mib(r_[1].vram_gdn), mib(r_[1].vram_qsa), mib(kv1_tot),
                 mib(r_[1].vram_ws), mib(r_[1].vram_cache), (long long) slots1_, mib(fb[1]), mib(r_[1].vram_keep),
                 (long long) union_resident_, (long long) (g_.n_layers * g_.n_expert), (long long) dup_resident_,
                 dropped_native_dense_ ? " [1-card dense dropped]" : "");
}

}  // namespace strata::core

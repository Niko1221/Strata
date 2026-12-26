#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cstring>

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int K = static_cast<int>(kCompiledGeometry.n_expert_used), MAXT = strata::kernels::kWindowMaxT, CAP = MAXT * K;   // (a window's rows)
struct ReduceMeta { int32_t row[CAP]; float weight[CAP]; };

bool check(cudaError_t status, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("remote expert decode optimization: ") + cudaGetErrorString(status);
    return false;
}

__global__ void reduce_experts(const float* parts, const ReduceMeta* meta, float* sum) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    float v = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int i = t * K + j, r = meta->row[i];
        if (r >= 0) v += parts[(int64_t) r * H + c] * meta->weight[i];
    }
    sum[(int64_t) t * H + c] = v;
}

// Like the upstream mapped-row copy, also skip rows returned in the remote sum.
__global__ void copy_cpu_rows(float4* dst, const volatile float4* src, const int32_t* mask,
                              const int32_t* hit_rows, const int32_t* count) {
    const int row = blockIdx.x;
    __shared__ int skip;
    if (threadIdx.x == 0) {
        int s = mask[row];
        for (int i = 0; i < *count; ++i) s |= hit_rows[i] == row;
        skip = s;
    }
    __syncthreads();
    const int64_t start = (int64_t) row * (H / 4);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x)
        dst[start + i] = skip ? make_float4(0, 0, 0, 0) : const_cast<const float4*>(src)[start + i];
}
} // namespace

void RemoteExpertOpt::attach(RemoteExperts& remote) {
    remote.remote_opt_ = this;
    peers_.push_back({&remote});
}

bool RemoteExpertOpt::init(std::string& err) {
    void* mapped = nullptr;
    if (!check(cudaHostAlloc((void**) &h_sum_, MAXT * (H + K) * sizeof(float),
                             cudaHostAllocPortable | cudaHostAllocMapped), err) ||
        !check(cudaHostGetDevicePointer(&mapped, h_sum_, 0), err)) return false;
    m_sum_ = (float*) mapped;
    h_mask_ = reinterpret_cast<int32_t*>(h_sum_ + MAXT * H);
    m_mask_ = reinterpret_cast<int32_t*>(m_sum_ + MAXT * H);
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (!check(cudaMalloc((void**) &p.sum, MAXT * H * sizeof(float)), err)) return false;
    }
    return true;
}

RemoteExpertOpt::~RemoteExpertOpt() {
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (p.remote->stream_) cudaStreamSynchronize(p.remote->stream_);
        if (p.sum) cudaFree(p.sum);
        p.remote->remote_opt_ = nullptr;
    }
    if (h_sum_) cudaFreeHost(h_sum_);
}

size_t RemoteExpertOpt::metadata_bytes() { return sizeof(ReduceMeta); }

void RemoteExpertOpt::begin(const float* weights, int token_begin, int tokens) {
    weights_ = weights;
    token_begin_ = token_begin;
    tokens_ = tokens;
    std::memset(h_sum_ + token_begin * H, 0, tokens * H * sizeof(float));
    std::memset(h_mask_ + token_begin * K, 0, tokens * K * sizeof(int32_t));
}

void RemoteExpertOpt::prepare(const RemoteExperts& remote, void* metadata) const {
    auto* m = (ReduceMeta*) metadata;
    std::fill(m->row, m->row + tokens_ * K, -1);
    for (size_t i = 0; i < remote.original_row_.size(); ++i)
        m->row[remote.original_row_[i]] = (int32_t) i;
    std::memcpy(m->weight, weights_, tokens_ * K * sizeof(float));
}

bool RemoteExpertOpt::reduce(RemoteExperts& remote, const void* metadata, std::string& err) {
    const auto& p = *std::find_if(peers_.begin(), peers_.end(), [&](const Peer& p) { return p.remote == &remote; });
    // finish() synchronizes this stream before the host reads h_out_. When mapped output is available,
    // write the reduced rows there directly, avoiding a separate device-to-host copy for every layer.
    float* sum = remote.zero_copy_ ? remote.z_out_ : p.sum;
    reduce_experts<<<dim3((H + 255) / 256, tokens_), 256, 0, remote.stream_>>>(
        remote.d_out_, (const ReduceMeta*) metadata, sum);
    if (remote.zero_copy_) return check(cudaGetLastError(), err);
    return check(cudaMemcpyAsync(remote.h_out_, p.sum, tokens_ * H * sizeof(float),
                                  cudaMemcpyDeviceToHost, remote.stream_), err);
}

void RemoteExpertOpt::accumulate(const RemoteExperts& remote) {
    for (int64_t i = 0; i < tokens_ * H; ++i) h_sum_[token_begin_ * H + i] += remote.h_out_[i];
    for (int i = 0; i < tokens_ * K; ++i)
        h_mask_[token_begin_ * K + i] |= remote.owned_[(size_t) i] != 0;
}

void RemoteExpertOpt::copy_rows(float* dst, const float* src, int token_begin, int tokens,
                         const int32_t* hit_rows, const int32_t* count, void* stream) const {
    copy_cpu_rows<<<tokens * K, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, m_mask_ + token_begin * K, hit_rows, count);
}

void RemoteExpertOpt::combine(float* dst, float* scratch, int token_begin, int tokens,
                       const uint32_t* skip, uint32_t ring, void* stream) const {
    const float* sum = m_sum_ + token_begin * H;
    if (skip) {
        // An all-primary device-planned group bypasses the host: ignore its stale sum.
        strata::kernels::copy_or_zero_from_mapped(scratch, sum, tokens * H, skip, ring, stream);
        sum = scratch;
    }
    strata::kernels::add_inplace(dst, sum, tokens * H, stream);
}

bool RemoteExpertOpt::owns(int64_t layer, int32_t expert) const {
    for (const auto& p : peers_)
        if (p.remote->cache_.slot_of(layer, expert) >= 0) return true;
    return false;
}

bool RemoteExpertOpt::adapt(const std::vector<float>& usage, const std::vector<int32_t>& primary,
                     const std::vector<std::pair<int32_t, int32_t>>& pending, int max_swaps,
                     ExpertSource& source) {
    if (max_swaps <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<uint8_t> resident(primary.size(), 0);
    for (size_t i = 0; i < primary.size(); ++i) resident[i] = primary[i] >= 0;
    for (const auto& [i, slot] : pending) resident[(size_t) i] = 1;
    for (const auto& p : peers_) {
        const auto& r = *p.remote;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l)
            for (int32_t e = 0; e < r.n_expert_; ++e)
                if (r.cache_.slot_of(l, e) >= 0) resident[(size_t) l * r.n_expert_ + e] = 1;
    }
    struct Swap { float gain; int32_t layer, in, out; };
    std::string err;
    for (auto& p : peers_) {
        auto& r = *p.remote;
        std::vector<Swap> swaps;
        std::vector<std::pair<float, int32_t>> candidates, victims;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l) {
            candidates.clear(); victims.clear();
            const size_t base = (size_t) l * r.n_expert_;
            float primary_cold = 1.0e30f;
            for (int32_t e = 0; e < r.n_expert_; ++e) {
                const float u = usage[base + e];
                if (primary[base + e] >= 0) primary_cold = std::min(primary_cold, u);
                if (r.cache_.slot_of(l, e) >= 0) victims.emplace_back(u, e);
                else if (!resident[base + e] && u >= 2.0f) candidates.emplace_back(u, e);
            }
            const size_t n = std::min(candidates.size(), victims.size());
            if (!n) continue;
            std::sort(candidates.begin(), candidates.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::partial_sort(victims.begin(), victims.begin() + n, victims.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                if (victims[i].first > primary_cold) break;
                if (candidates[i].first < victims[i].first + 1.5f) break;
                swaps.push_back({candidates[i].first - victims[i].first, l, candidates[i].second, victims[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](auto& a, auto& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        if (swaps.empty()) continue;
        const OnDevice on(r.device_);
        for (const auto& s : swaps) {
            const uint8_t* in_blob = source.blob(s.layer, s.in);
            if (!r.cache_.fill_slot(r.cache_.slot_of(s.layer, s.out), in_blob,
                                    r.stream_, err, (int64_t) lay.blob_bytes(s.layer))) return false;
            source.note_async_read(in_blob, r.stream_);   // #1237
        }
        if (!check(cudaStreamSynchronize(r.stream_), err)) return false;
        for (const auto& s : swaps) {
            r.cache_.replace(s.layer, s.out, s.in);
            const size_t base = (size_t) s.layer * r.n_expert_;
            resident[base + s.out] = 0;
            resident[base + s.in] = 1;
        }
    }
    return true;
}
} // namespace strata::core

// --remote-expert-shm (remote_shm.hpp): the helper's last step of a job, in its stream: publish `v` on a line of the shared block
// (mapped host memory) once the kernels before it are done, so neither process waits on a stream query
namespace strata::core::rshm {
namespace {
__global__ void k_rshm_signal(uint32_t* flag, uint32_t v) {
    __threadfence_system();
#if defined(STRATA_USE_HIP)
    __hip_atomic_store(flag, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(flag), "r"(v) : "memory");
#endif
}
}  // namespace
__device__ __forceinline__ uint32_t sys_load(const uint32_t* p) {
#if defined(STRATA_USE_HIP)
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}
// a plain read of mapped host memory inside a kernel that is already running can be served from a stale cache line (the job
// block is rewritten at the same addresses every layer): every read of the block bypasses the caches at system scope
__device__ __forceinline__ int32_t sys_read(const int32_t* p) {
#if defined(STRATA_USE_HIP)
    return __hip_atomic_load(const_cast<int32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    int32_t v;
    asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}
__device__ __forceinline__ void sys_store(uint32_t* p, uint32_t v) {
#if defined(STRATA_USE_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ void pipe_pause() {
#if defined(STRATA_USE_HIP)
    __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}
// skip values: 0 compute + done, 1 redo on the host, 2 cancelled (nothing published but passed)
__global__ void __launch_bounds__(256) k_rshm_take(PipeView v, uint32_t n, int32_t want_class, int32_t cap_groups,
                                                   const unsigned long long* __restrict__ slot_ptr, const int32_t* __restrict__ class_of,
                                                   int32_t n_expert, PipeMeta meta, uint32_t* skip) {
    __shared__ int st, layer, groups, rows;
    if (threadIdx.x == 0) {
        st = 0;
        for (;;) {
            if ((int32_t) (sys_load(v.job_seq) - n) >= 0) break;
            if (sys_load(v.cancel) != 0) { st = 2; break; }
            pipe_pause();
        }
        __threadfence_system();
        if (st == 0) {
            const int32_t r = sys_read(v.ring + (n & kRingMask));
            if (r < 0) { st = 3; layer = -r - 1; groups = rows = 0; }
            else {
                layer = r; groups = sys_read(&v.job->groups); rows = sys_read(&v.job->rows);
                const int32_t jl = sys_read(&v.job->layer);
                if (jl != r) st = 1 | (1 << 8);
                else if (want_class >= 0 && class_of[r] != want_class) st = 1 | (2 << 8);
                else if (groups < 1 || groups > cap_groups) st = 1 | (3 << 8);
                else if (rows < groups || rows > (int) v.cap) st = 1 | (4 << 8);
            }
        }
    }
    __syncthreads();
    if (st == 0) {
        const int32_t* ge = v.groups;
        const int32_t* gs = v.groups + v.cap;
        const int32_t* gd = v.groups + 2 * v.cap + 1;
        const int32_t* gt = v.groups + 3 * v.cap + 1;
        __shared__ int bad;
        if (threadIdx.x == 0) bad = 0;
        __syncthreads();
        for (int g = threadIdx.x; g < groups; g += blockDim.x) {
            const int32_t e = sys_read(ge + g);
            const unsigned long long p = (e >= 0 && e < n_expert) ? slot_ptr[(size_t) layer * (size_t) n_expert + (size_t) e] : 0ull;
            if (p == 0ull) bad = 1;
            meta.ptr[g] = p;
        }
        for (int i = threadIdx.x; i <= groups; i += blockDim.x) meta.start[i] = sys_read(gs + i);
        for (int i = threadIdx.x; i < rows; i += blockDim.x) { meta.dst[i] = sys_read(gd + i); meta.tok[i] = sys_read(gt + i); }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (bad) st = 1 | (5 << 8);
            *meta.count = bad ? 0 : groups;
        }
    } else if (threadIdx.x == 0) {
        *meta.count = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *skip = st == 3 ? 0u : (uint32_t) st;
    }
}
__global__ void k_rshm_give(PipeView v, uint32_t n, const uint32_t* skip) {
    __threadfence_system();
    const uint32_t k = *skip & 0xffu;
    if (k == 0) sys_store(v.done, n);
    else if (k == 1) sys_store(v.redo, n);   // not in the take: a host that sees it waits for `passed`, so this kernel must be queued
    sys_store(v.passed, n);
}
cudaError_t take_async(const PipeView& v, uint32_t n, int32_t want_class, int32_t cap_groups, const unsigned long long* slot_ptr,
                       const int32_t* class_of, int32_t n_expert, PipeMeta meta, uint32_t* skip, cudaStream_t s) {
    k_rshm_take<<<1, 256, 0, s>>>(v, n, want_class, cap_groups, slot_ptr, class_of, n_expert, meta, skip);
    return cudaGetLastError();
}
cudaError_t give_async(const PipeView& v, uint32_t n, const uint32_t* skip, cudaStream_t s) {
    k_rshm_give<<<1, 1, 0, s>>>(v, n, skip);
    return cudaGetLastError();
}
cudaError_t signal_async(uint32_t* dev_flag, uint32_t v, cudaStream_t s) {
    k_rshm_signal<<<1, 1, 0, s>>>(dev_flag, v);
    return cudaGetLastError();
}
}  // namespace strata::core::rshm


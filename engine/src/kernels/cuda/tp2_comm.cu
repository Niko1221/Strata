// src/kernels/cuda/tp2_comm.cu - Cleanroom 2-GPU Tensor Parallelism (TP=2) communicator & EP-2 combine kernels for q4_lite.
// Compiled ONLY when STRATA_Q4_LITE is active on CUDA.
#include "strata/core/tp2_comm.hpp"
#include "strata/core/p2p_safe.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strata::core {
namespace {

struct ScopedDev {
    int prev = -1;
    bool switched = false;
    explicit ScopedDev(int d) {
        if (d >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != d) {
            (void) cudaSetDevice(d);
            switched = true;
        }
    }
    ~ScopedDev() {
        if (switched) (void) cudaSetDevice(prev);
    }
};

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
#else
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

static constexpr int kRowFlagStrideU32 = 16;  // 64B cache line per row flag

// Multi-CTA (1 CTA per row, 256 threads/CTA) fused graph-capturable AllReduce for n_rows <= 32, cols <= 2048.
// 1) Vectorized float4 copy local row -> peer_mail[slot][row]
// 2) __syncthreads() + __threadfence_system() + st.release.sys -> peer_flag[slot][row] = seq
// 3) Thread 0 polls my_flag[slot][row] >= seq with nanosleep backoff on pinned host-bridge + 10s watchdog
// 4) __syncthreads() + commutative __fadd_rn(d_buf, my_mail[slot][row]) -> bit-identical on both GPUs!
// 5) Thread 0 advances d_seq[row] = seq + 1 and (blockIdx.x == 0) increments *d_hits.
__global__ void __launch_bounds__(256) tp2_allreduce_graph_kernel(
    float* __restrict__ d_buf,
    int cols,
    float* __restrict__ my_mail0, float* __restrict__ my_mail1,
    float* __restrict__ peer_mail0, float* __restrict__ peer_mail1,
    uint32_t* __restrict__ my_flag0, uint32_t* __restrict__ my_flag1,
    uint32_t* __restrict__ peer_flag0, uint32_t* __restrict__ peer_flag1,
    uint32_t* __restrict__ d_seq,
    uint32_t* __restrict__ d_timeout,
    unsigned long long* __restrict__ d_hits,
    uint64_t timeout_cycles,
    int backoff_ns) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_timed_out;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        s_seq = d_seq[row];
        s_timed_out = *d_timeout;
    }
    __syncthreads();
    if (s_timed_out != 0u) return;

    const uint32_t seq = s_seq;
    const int slot = (int) (seq & 1u);
    const size_t row_off = (size_t) row * (size_t) Tp2Comm::kMaxGraphCols;
    const size_t flg_off = (size_t) row * (size_t) kRowFlagStrideU32;
    float* const p_mail = (slot == 0 ? peer_mail0 : peer_mail1) + row_off;
    const float* const m_mail = (slot == 0 ? my_mail0 : my_mail1) + row_off;
    uint32_t* const p_flag = (slot == 0 ? peer_flag0 : peer_flag1) + flg_off;
    const uint32_t* const m_flag = (slot == 0 ? my_flag0 : my_flag1) + flg_off;
    float* const r_buf = d_buf + (size_t) row * (size_t) cols;

    const int n4 = cols >> 2;
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(r_buf);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(p_mail);
    for (int i = tid; i < n4; i += 256) {
        __stwt(&dst4[i], src4[i]);
    }
    const int tail_base = n4 << 2;
    for (int i = tail_base + tid; i < cols; i += 256) {
        __stwt(&p_mail[i], r_buf[i]);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys_u32(p_flag, seq);
        const uint64_t t0 = clock64();
        uint32_t iters = 0u;
        while (ld_acq_sys_u32(m_flag) < seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (backoff_ns > 0) __nanosleep((unsigned) backoff_ns);
#endif
            if ((++iters & 1023u) == 0u) {
                if ((uint64_t) (clock64() - t0) > timeout_cycles) {
                    s_timed_out = 1u;
                    atomicOr(d_timeout, 1u);
                    break;
                }
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    if (s_timed_out == 0u) {
        float4* __restrict__ buf4 = reinterpret_cast<float4*>(r_buf);
        const float4* __restrict__ rcv4 = reinterpret_cast<const float4*>(m_mail);
        for (int i = tid; i < n4; i += 256) {
            const float4 a = buf4[i];
            const float4 b = __ldcv(&rcv4[i]);
            buf4[i] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                                  __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
        for (int i = tail_base + tid; i < cols; i += 256) {
            r_buf[i] = __fadd_rn(r_buf[i], __ldcv(&m_mail[i]));
        }
    }

    __syncthreads();
    if (tid == 0) {
        d_seq[row] = seq + 1u;
        if (row == 0 && d_hits != nullptr) *d_hits = (*d_hits) + 1ull;
    }
}

// Pure local VRAM-to-VRAM commutative IEEE-754 FP32 in-place add (bit-identical on both GPUs!).
__global__ void tp2_add_dev_f32_kernel(float* __restrict__ dst, const float* __restrict__ peer, int n_elems) {
    const int n4 = n_elems >> 2;
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n4) {
        float4* const d4 = reinterpret_cast<float4*>(dst);
        const float4 a = d4[idx];
        const float4 b = reinterpret_cast<const float4*>(peer)[idx];
        d4[idx] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                              __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
    }
    const int tail_i = (n4 << 2) + idx;
    if (tail_i < n_elems) dst[tail_i] = __fadd_rn(dst[tail_i], peer[tail_i]);
}

struct BulkSyncState {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    uint64_t gen = 0;
    uint64_t seq[2] = {0, 0};
    std::atomic<uint64_t> hits{0};
    std::atomic<bool> timed_out{false};
    float* h_stage[2][2] = {};

    bool barrier_wait(int timeout_sec = 10) {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my_gen = gen;
        if (++arrived == 2) {
            arrived = 0;
            ++gen;
            cv.notify_all();
            return true;
        }
        const bool ok = cv.wait_for(lk, std::chrono::seconds(timeout_sec), [&] { return gen != my_gen; });
        if (!ok) timed_out.store(true, std::memory_order_release);
        return ok;
    }
};

}  // namespace

bool tp2_gpus_matched(int dev0, int dev1, std::string& reason) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || dev0 < 0 || dev1 < 0 || dev0 >= nd || dev1 >= nd || dev0 == dev1) {
        (void) cudaGetLastError();
        reason = "fewer than 2 distinct CUDA GPUs visible";
        return false;
    }
    cudaDeviceProp p0{}, p1{};
    if (cudaGetDeviceProperties(&p0, dev0) != cudaSuccess || cudaGetDeviceProperties(&p1, dev1) != cudaSuccess) {
        (void) cudaGetLastError();
        reason = "failed to query CUDA device properties";
        return false;
    }
    if (p0.integrated || p1.integrated) {
        reason = "integrated/UMA GPU detected (TP=2 requires discrete dual-GPU CUDA)";
        return false;
    }
    if (p0.major != p1.major || p0.minor != p1.minor) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "mixed GPU architectures (GPU%d sm_%d%d vs GPU%d sm_%d%d)",
                      dev0, p0.major, p0.minor, dev1, p1.major, p1.minor);
        reason = buf;
        return false;
    }
    const double v0 = (double) p0.totalGlobalMem;
    const double v1 = (double) p1.totalGlobalMem;
    const double ratio = (v0 > 0.0 && v1 > 0.0) ? ((v0 < v1 ? v0 : v1) / (v0 > v1 ? v0 : v1)) : 0.0;
    if (ratio < 0.85) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "asymmetric VRAM (GPU%d %.1f GiB vs GPU%d %.1f GiB, ratio %.2f < 0.85)",
                      dev0, v0 / 1073741824.0, dev1, v1 / 1073741824.0, ratio);
        reason = buf;
        return false;
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "matched 2x sm_%d%d (%s, %.1f + %.1f GiB)",
                  p0.major, p0.minor, p0.name, v0 / 1073741824.0, v1 / 1073741824.0);
    reason = buf;
    return true;
}

bool tp2_auto_eligible(int dev0, int dev1, std::string& reason) {
    if (!tp2_gpus_matched(dev0, dev1, reason)) return false;
    cudaDeviceProp p0{};
    if (cudaGetDeviceProperties(&p0, dev0) != cudaSuccess) {
        (void) cudaGetLastError();
        reason = "failed to query CUDA device properties";
        return false;
    }
    if (p0.major < 7) {
        char buf[180];
        std::snprintf(buf, sizeof buf, "sm_%d%d (%s) lacks P2P atomics/Tensor Cores for auto TP=2 (use --tp 2 to force)",
                      p0.major, p0.minor, p0.name);
        reason = buf;
        return false;
    }
    int p01 = 0, p10 = 0;
    if (cudaDeviceCanAccessPeer(&p01, dev0, dev1) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&p10, dev1, dev0) != cudaSuccess ||
        !p01 || !p10 || !p2p_topology_safe(dev0, dev1)) {
        (void) cudaGetLastError();
        reason = "no direct P2P link between GPUs (Pinned-host-bridge regresses vs layer-split; use --tp 2 to force)";
        return false;
    }
    int atom01 = 0, atom10 = 0;
    if (cudaDeviceGetP2PAttribute(&atom01, cudaDevP2PAttrNativeAtomicSupported, dev0, dev1) != cudaSuccess ||
        cudaDeviceGetP2PAttribute(&atom10, cudaDevP2PAttrNativeAtomicSupported, dev1, dev0) != cudaSuccess ||
        !atom01 || !atom10) {
        (void) cudaGetLastError();
        reason = "PCIe P2P without NVLink native atomics (layer-split beats 80 PCIe AllReduces/step; use --tp 2 to force)";
        return false;
    }
    reason += " [NVLink P2P]";
    return true;
}

Tp2Comm::~Tp2Comm() {
    release();
}

void Tp2Comm::free_buffers() {
    for (int r = 0; r < 2; ++r) {
        if (dev_[r] < 0) continue;
        ScopedDev on(dev_[r]);
        if (transport_ == Transport::Peer) {
            for (int s = 0; s < 2; ++s) {
                if (d_mail_[r][s]) cudaFree(d_mail_[r][s]);
                if (d_flag_[r][s]) cudaFree(d_flag_[r][s]);
                if (d_bmail_[r][s]) cudaFree(d_bmail_[r][s]);
                if (d_bflag_[r][s]) cudaFree(d_bflag_[r][s]);
            }
        } else if (transport_ == Transport::Pinned) {
            if (d_bmail_[r][0]) cudaFree(d_bmail_[r][0]);
        }
        if (d_seq_[r]) cudaFree(d_seq_[r]);
        if (d_bseq_[r]) cudaFree(d_bseq_[r]);
        if (d_timeout_[r]) cudaFree(d_timeout_[r]);
        if (d_hits_[r]) cudaFree(d_hits_[r]);
        if (d_bhits_[r]) cudaFree(d_bhits_[r]);
        d_seq_[r] = d_bseq_[r] = d_timeout_[r] = nullptr;
        d_hits_[r] = d_bhits_[r] = nullptr;
        for (int s = 0; s < 2; ++s) {
            d_mail_[r][s] = peer_mail_[r][s] = nullptr;
            d_flag_[r][s] = peer_flag_[r][s] = nullptr;
            d_bmail_[r][s] = peer_bmail_[r][s] = nullptr;
            d_bflag_[r][s] = peer_bflag_[r][s] = nullptr;
        }
        (void) cudaGetLastError();
    }
    if (h_mail_raw_) { cudaFreeHost(h_mail_raw_); h_mail_raw_ = nullptr; }
    if (h_flag_raw_) { cudaFreeHost(h_flag_raw_); h_flag_raw_ = nullptr; }
    if (h_bmail_raw_) { cudaFreeHost(h_bmail_raw_); h_bmail_raw_ = nullptr; }
    if (h_bflag_raw_) { delete static_cast<BulkSyncState*>(h_bflag_raw_); h_bflag_raw_ = nullptr; }
    transport_ = Transport::None;
}

void Tp2Comm::release() {
    free_buffers();
    dev_[0] = dev_[1] = -1;
}

bool Tp2Comm::init_peer(std::string& err) {
    int p01 = 0, p10 = 0;
    if (cudaDeviceCanAccessPeer(&p01, dev_[0], dev_[1]) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&p10, dev_[1], dev_[0]) != cudaSuccess ||
        !p01 || !p10 || !p2p_topology_safe(dev_[0], dev_[1])) {
        (void) cudaGetLastError();
        err = "P2P unavailable or unsafe between GPUs";
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        ScopedDev on(dev_[r]);
        cudaError_t e = cudaDeviceEnablePeerAccess(dev_[1 - r], 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e = cudaSuccess; }
        if (e != cudaSuccess) {
            err = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(e);
            return false;
        }
    }
    const size_t mail_bytes = (size_t) kMaxGraphRows * (size_t) kMaxGraphCols * sizeof(float);
    const size_t bmail_bytes = (size_t) kBulkSliceRows * (size_t) kBulkMaxCols * sizeof(float);
    const size_t rflag_bytes = (size_t) kMaxGraphRows * (size_t) kRowFlagStrideU32 * sizeof(uint32_t);
    for (int r = 0; r < 2; ++r) {
        ScopedDev on(dev_[r]);
        for (int s = 0; s < 2; ++s) {
            if (cudaMalloc(&d_mail_[r][s], mail_bytes) != cudaSuccess ||
                cudaMalloc(&d_flag_[r][s], rflag_bytes) != cudaSuccess ||
                cudaMemset(d_flag_[r][s], 0, rflag_bytes) != cudaSuccess ||
                cudaMalloc(&d_bmail_[r][s], bmail_bytes) != cudaSuccess ||
                cudaMalloc(&d_bflag_[r][s], sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(d_bflag_[r][s], 0, sizeof(uint32_t)) != cudaSuccess) {
                err = std::string("TP2 P2P buffer alloc failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        std::vector<uint32_t> ones((size_t) kMaxGraphRows, 1u);
        const uint32_t one = 1u;
        if (cudaMalloc(&d_seq_[r], (size_t) kMaxGraphRows * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemcpy(d_seq_[r], ones.data(), (size_t) kMaxGraphRows * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMalloc(&d_bseq_[r], sizeof(uint32_t)) != cudaSuccess ||
            cudaMemcpy(d_bseq_[r], &one, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMalloc(&d_timeout_[r], sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(d_timeout_[r], 0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_hits_[r], sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(d_hits_[r], 0, sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&d_bhits_[r], sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(d_bhits_[r], 0, sizeof(unsigned long long)) != cudaSuccess) {
            err = std::string("TP2 state alloc failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    for (int r = 0; r < 2; ++r) {
        for (int s = 0; s < 2; ++s) {
            peer_mail_[r][s] = d_mail_[1 - r][s];
            peer_flag_[r][s] = d_flag_[1 - r][s];
            peer_bmail_[r][s] = d_bmail_[1 - r][s];
            peer_bflag_[r][s] = d_bflag_[1 - r][s];
        }
    }
    h_bflag_raw_ = new BulkSyncState();
    transport_ = Transport::Peer;
    return true;
}

bool Tp2Comm::init_pinned(std::string& err) {
    const size_t mail_elems = (size_t) kMaxGraphRows * (size_t) kMaxGraphCols;
    const size_t bmail_elems = (size_t) kBulkSliceRows * (size_t) kBulkMaxCols;
    const size_t rflag_bytes = (size_t) kMaxGraphRows * (size_t) kRowFlagStrideU32 * sizeof(uint32_t);
    const size_t mail_total_b = 4u * mail_elems * sizeof(float);
    const size_t bmail_total_b = 4u * bmail_elems * sizeof(float);
    const size_t flag_total_b = 4u * rflag_bytes;
    {
        ScopedDev on0(dev_[0]);
        const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
        if (cudaHostAlloc(&h_mail_raw_, mail_total_b, flags) != cudaSuccess ||
            cudaHostAlloc(&h_flag_raw_, flag_total_b, flags) != cudaSuccess ||
            cudaHostAlloc(&h_bmail_raw_, bmail_total_b, cudaHostAllocPortable) != cudaSuccess) {
            err = std::string("TP2 pinned mailbox alloc failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        std::memset(h_flag_raw_, 0, flag_total_b);
    }
    auto* bs = new BulkSyncState();
    h_bflag_raw_ = bs;
    for (int own = 0; own < 2; ++own) {
        for (int s = 0; s < 2; ++s) {
            bs->h_stage[own][s] = reinterpret_cast<float*>(h_bmail_raw_) + (size_t) (own * 2 + s) * bmail_elems;
        }
    }
    // Map graph mailbox pointers on each GPU context (supports both UVA and non-UVA drivers cleanly)
    // and allocate a local VRAM landing buffer d_bmail_[vr][0] for hardware DMA bulk AllReduce.
    float* dm[2][2][2] = {};      // [viewing_rank][owner_rank][slot]
    uint32_t* df[2][2][2] = {};
    for (int vr = 0; vr < 2; ++vr) {
        ScopedDev on(dev_[vr]);
        void* p_mail = nullptr; void* p_flag = nullptr;
        if (cudaHostGetDevicePointer(&p_mail, h_mail_raw_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&p_flag, h_flag_raw_, 0) != cudaSuccess) {
            err = std::string("TP2 cudaHostGetDevicePointer failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int own = 0; own < 2; ++own) {
            for (int s = 0; s < 2; ++s) {
                const size_t idx = (size_t) (own * 2 + s);
                dm[vr][own][s] = reinterpret_cast<float*>(p_mail) + idx * mail_elems;
                df[vr][own][s] = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(p_flag) + idx * rflag_bytes);
            }
        }
        std::vector<uint32_t> ones((size_t) kMaxGraphRows, 1u);
        const uint32_t one = 1u;
        if (cudaMalloc(&d_bmail_[vr][0], bmail_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_seq_[vr], (size_t) kMaxGraphRows * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemcpy(d_seq_[vr], ones.data(), (size_t) kMaxGraphRows * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMalloc(&d_bseq_[vr], sizeof(uint32_t)) != cudaSuccess ||
            cudaMemcpy(d_bseq_[vr], &one, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMalloc(&d_timeout_[vr], sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(d_timeout_[vr], 0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_hits_[vr], sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(d_hits_[vr], 0, sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&d_bhits_[vr], sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(d_bhits_[vr], 0, sizeof(unsigned long long)) != cudaSuccess) {
            err = std::string("TP2 pinned state alloc failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    for (int r = 0; r < 2; ++r) {
        for (int s = 0; s < 2; ++s) {
            d_mail_[r][s] = dm[r][r][s];
            d_flag_[r][s] = df[r][r][s];
            peer_mail_[r][s] = dm[r][1 - r][s];
            peer_flag_[r][s] = df[r][1 - r][s];
        }
    }
    transport_ = Transport::Pinned;
    return true;
}

bool Tp2Comm::verify_loopback(std::string& err) {
    constexpr int kN = 2048;
    std::vector<float> h0(kN), h1(kN), o0(kN), o1(kN);
    for (int i = 0; i < kN; ++i) {
        h0[(size_t) i] = 0.25f * (float) ((i % 17) + 1);
        h1[(size_t) i] = 0.50f * (float) ((i % 13) + 1);
    }
    float* d0 = nullptr; float* d1 = nullptr;
    cudaStream_t s0 = nullptr, s1 = nullptr;
    {
        ScopedDev on0(dev_[0]);
        if (cudaMalloc(&d0, kN * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d0, h0.data(), kN * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking) != cudaSuccess) {
            if (d0) cudaFree(d0);
            if (s0) cudaStreamDestroy(s0);
            err = "TP2 loopback alloc failed on rank 0";
            return false;
        }
    }
    {
        ScopedDev on1(dev_[1]);
        if (cudaMalloc(&d1, kN * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d1, h1.data(), kN * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) != cudaSuccess) {
            if (d1) cudaFree(d1);
            if (s1) cudaStreamDestroy(s1);
            ScopedDev on0(dev_[0]);
            cudaFree(d0); cudaStreamDestroy(s0);
            err = "TP2 loopback alloc failed on rank 1";
            return false;
        }
    }
    // Launch concurrently on both GPUs (must flush on WDDM so neither starves the other!)
    {
        ScopedDev on0(dev_[0]);
        allreduce_f32_inplace(0, d0, 1, kN, s0);
        (void) cudaStreamQuery(s0);
    }
    {
        ScopedDev on1(dev_[1]);
        allreduce_f32_inplace(1, d1, 1, kN, s1);
        (void) cudaStreamQuery(s1);
    }
    bool ok = true;
    {
        ScopedDev on0(dev_[0]);
        ok = ok && (cudaStreamSynchronize(s0) == cudaSuccess) &&
             (cudaMemcpy(o0.data(), d0, kN * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        cudaFree(d0); cudaStreamDestroy(s0);
    }
    {
        ScopedDev on1(dev_[1]);
        ok = ok && (cudaStreamSynchronize(s1) == cudaSuccess) &&
             (cudaMemcpy(o1.data(), d1, kN * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        cudaFree(d1); cudaStreamDestroy(s1);
    }
    if (!ok || timed_out()) {
        err = timed_out() ? "TP2 loopback timed out" : "TP2 loopback sync failed";
        return false;
    }
    for (int i = 0; i < kN; ++i) {
        const float want = h0[(size_t) i] + h1[(size_t) i];
        if (o0[(size_t) i] != want || o1[(size_t) i] != want) {
            err = "TP2 loopback numerical mismatch";
            return false;
        }
    }
    // Reset hit counter after loopback test so telemetry reflects only real model AllReduces!
    for (int r = 0; r < 2; ++r) {
        ScopedDev on(dev_[r]);
        (void) cudaMemset(d_hits_[r], 0, sizeof(unsigned long long));
    }
    return true;
}

bool Tp2Comm::init(int dev0, int dev1, bool force_staged, std::string& err) {
    release();
    dev_[0] = dev0;
    dev_[1] = dev1;
    for (int r = 0; r < 2; ++r) {
        int khz = 1500000;
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev_[r]) == cudaSuccess && khz > 0) {
            clock_khz_[r] = (uint64_t) khz;
        } else {
            (void) cudaGetLastError();
        }
    }
    const char* env_staged = std::getenv("STRATA_TP_STAGED");
    const bool want_staged = force_staged || (env_staged != nullptr && std::atoi(env_staged) != 0);
    if (!want_staged) {
        std::string perr;
        if (init_peer(perr)) {
            if (verify_loopback(perr)) return true;
            std::fprintf(stderr, "[strata-tp2] P2P loopback verification failed (%s); falling back to Pinned-host-bridge\n",
                         perr.c_str());
            free_buffers();
        }
    }
    if (!init_pinned(err)) {
        free_buffers();
        return false;
    }
    if (!verify_loopback(err)) {
        free_buffers();
        return false;
    }
    return true;
}

void Tp2Comm::allreduce_f32_inplace(int rank, float* d_buf, int n_rows, int cols, void* stream) const {
    if (!active() || (rank != 0 && rank != 1) || d_buf == nullptr || n_rows <= 0 || cols <= 0) return;
    if (n_rows > kMaxGraphRows || cols > kMaxGraphCols) {
        allreduce_f32_bulk(rank, d_buf, n_rows, cols, stream);
        return;
    }
    const uint64_t timeout_cycles = clock_khz_[rank] * 10000ull;  // 10s hardware watchdog
    const int backoff_ns = (transport_ == Transport::Pinned) ? 64 : 0;
    tp2_allreduce_graph_kernel<<<(unsigned) n_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_buf, cols,
        d_mail_[rank][0], d_mail_[rank][1],
        peer_mail_[rank][0], peer_mail_[rank][1],
        d_flag_[rank][0], d_flag_[rank][1],
        peer_flag_[rank][0], peer_flag_[rank][1],
        d_seq_[rank], d_timeout_[rank], d_hits_[rank], timeout_cycles, backoff_ns);
}

void Tp2Comm::allreduce_f32_bulk(int rank, float* d_buf, int n_rows, int cols, void* stream) const {
    if (!active() || (rank != 0 && rank != 1) || d_buf == nullptr || n_rows <= 0 || cols <= 0) return;
    auto* bs = static_cast<BulkSyncState*>(h_bflag_raw_);
    if (!bs || bs->timed_out.load(std::memory_order_acquire)) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    for (int r0 = 0; r0 < n_rows; r0 += kBulkSliceRows) {
        const int nr = (n_rows - r0) < kBulkSliceRows ? (n_rows - r0) : kBulkSliceRows;
        const int n_elems = nr * cols;
        const size_t bytes = (size_t) n_elems * sizeof(float);
        float* ptr = d_buf + (size_t) r0 * (size_t) cols;
        const int slot = (int) (bs->seq[rank] & 1u);
        const int n4 = n_elems >> 2;
        const int threads = 256;
        const int blocks = (n4 + threads - 1) / threads;
        if (transport_ == Transport::Peer) {
            (void) cudaMemcpyPeerAsync(d_bmail_[1 - rank][slot], dev_[1 - rank], ptr, dev_[rank], bytes, st);
            (void) cudaStreamSynchronize(st);
            if (!bs->barrier_wait()) return;
            tp2_add_dev_f32_kernel<<<blocks > 0 ? blocks : 1, threads, 0, st>>>(ptr, d_bmail_[rank][slot], n_elems);
        } else {
            (void) cudaMemcpyAsync(bs->h_stage[rank][slot], ptr, bytes, cudaMemcpyDeviceToHost, st);
            (void) cudaStreamSynchronize(st);
            if (!bs->barrier_wait()) return;
            (void) cudaMemcpyAsync(d_bmail_[rank][0], bs->h_stage[1 - rank][slot], bytes, cudaMemcpyHostToDevice, st);
            tp2_add_dev_f32_kernel<<<blocks > 0 ? blocks : 1, threads, 0, st>>>(ptr, d_bmail_[rank][0], n_elems);
        }
        ++bs->seq[rank];
        if (rank == 0) bs->hits.fetch_add(1, std::memory_order_relaxed);
    }
}

bool Tp2Comm::timed_out() const {
    if (!active()) return false;
    if (auto* bs = static_cast<BulkSyncState*>(h_bflag_raw_)) {
        if (bs->timed_out.load(std::memory_order_acquire)) return true;
    }
    for (int r = 0; r < 2; ++r) {
        ScopedDev on(dev_[r]);
        uint32_t v = 0;
        if (d_timeout_[r] && cudaMemcpy(&v, d_timeout_[r], sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess && v != 0)
            return true;
    }
    return false;
}

uint64_t Tp2Comm::gpu_allreduce_hits() const {
    if (!active() || !d_hits_[0]) return 0;
    ScopedDev on0(dev_[0]);
    unsigned long long v = 0;
    (void) cudaMemcpy(&v, d_hits_[0], sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    return (uint64_t) v;
}

uint64_t Tp2Comm::gpu_bulk_hits() const {
    if (!active()) return 0;
    if (auto* bs = static_cast<BulkSyncState*>(h_bflag_raw_)) {
        return bs->hits.load(std::memory_order_acquire);
    }
    return 0;
}

void Tp2Comm::print_startup_banner(const char* mode_reason) const {
    std::fprintf(stderr,
                 "[strata-tp2] ACTIVE: 2-GPU Tensor Parallelism (GPU %d + GPU %d, transport=%s, reason=%s)\n",
                 dev_[0], dev_[1], transport_name(), mode_reason ? mode_reason : "matched-2gpu");
}

void Tp2Comm::print_summary() const {
    if (!active()) return;
    const uint64_t g_hits = gpu_allreduce_hits();
    const uint64_t b_hits = gpu_bulk_hits();
    std::fprintf(stderr,
                 "[strata-tp2] DISPATCH_SUMMARY: active=1 transport=%s graph_allreduce_hits=%llu bulk_allreduce_hits=%llu total_hits=%llu timeout=%d\n",
                 transport_name(), (unsigned long long) g_hits, (unsigned long long) b_hits,
                 (unsigned long long) (g_hits + b_hits), timed_out() ? 1 : 0);
}

// ================================ Tp2Worker ================================

struct Tp2Worker::Impl {
    int dev = -1;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void()> fn;
    bool has_work = false;
    bool stop = false;
    std::thread th;

    explicit Impl(int d) : dev(d) {
        th = std::thread([this] {
            (void) cudaSetDevice(dev);
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv_work.wait(lk, [&] { return has_work || stop; });
                if (stop && !has_work) break;
                auto job = std::move(fn);
                lk.unlock();
                if (job) job();
                lk.lock();
                has_work = false;
                cv_done.notify_all();
            }
        });
    }
    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        if (th.joinable()) th.join();
    }
};

Tp2Worker::Tp2Worker(int device) : impl_(std::make_unique<Impl>(device)), dev_(device) {}
Tp2Worker::~Tp2Worker() = default;

void Tp2Worker::submit(std::function<void()> fn) {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return !impl_->has_work; });
    impl_->fn = std::move(fn);
    impl_->has_work = true;
    lk.unlock();
    impl_->cv_work.notify_one();
}

void Tp2Worker::wait() {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return !impl_->has_work; });
}

}  // namespace strata::core

namespace strata::kernels {
namespace {

template <bool WITH_CPU_PARTS>
__global__ void tp2_moe_combine_kernel(
    const float4* __restrict__ cpu_parts4,
    const float4* __restrict__ hits4,
    const int32_t* __restrict__ dst,
    const int32_t* __restrict__ count,
    const float* __restrict__ weights,
    const float4* __restrict__ shared4,
    const float* __restrict__ sh_g,
    float4* __restrict__ output4,
    int64_t n4,
    int k,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ combined_res,
    int64_t n_expert) {
    const int tk = (int) blockIdx.y;
    __shared__ uint32_t hit_mask;
    __shared__ uint32_t miss_mask;
    if (threadIdx.x == 0) {
        hit_mask = 0u;
        miss_mask = 0u;
    }
    __syncthreads();
    const int nh = *count;
    for (int h = (int) threadIdx.x; h < nh; h += (int) blockDim.x) {
        const int r = dst[h];
        if (r / k == tk) atomicOr(&hit_mask, 1u << (r % k));
    }
    if constexpr (WITH_CPU_PARTS) {
        if ((int) threadIdx.x < k) {
            const int j = (int) threadIdx.x;
            bool is_global_miss = true;
            if (ids != nullptr && combined_res != nullptr && n_expert > 0) {
                const int32_t id = ids[(int64_t) tk * k + j];
                is_global_miss = (id >= 0 && (int64_t) id < n_expert && combined_res[id] < 0);
            }
            if (is_global_miss) atomicOr(&miss_mask, 1u << j);
        }
    }
    __syncthreads();
    const uint32_t mask = hit_mask;
    const uint32_t mmask = miss_mask;
    const int64_t c4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;

    const float4* h_tok = hits4 + (int64_t) tk * k * n4;
    const float4* p_tok = WITH_CPU_PARTS ? (cpu_parts4 + (int64_t) tk * k * n4) : nullptr;
    const float* w_tok = weights + (int64_t) tk * k;

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < k; ++j) {
        const float w = w_tok[j];
        if ((mask >> j) & 1u) {
            const float4 v = h_tok[(int64_t) j * n4 + c4];
            sum.x = fmaf(v.x, w, sum.x);
            sum.y = fmaf(v.y, w, sum.y);
            sum.z = fmaf(v.z, w, sum.z);
            sum.w = fmaf(v.w, w, sum.w);
        } else if constexpr (WITH_CPU_PARTS) {
            if ((mmask >> j) & 1u) {
                const float4 v = p_tok[(int64_t) j * n4 + c4];
                sum.x = fmaf(v.x, w, sum.x);
                sum.y = fmaf(v.y, w, sum.y);
                sum.z = fmaf(v.z, w, sum.z);
                sum.w = fmaf(v.w, w, sum.w);
            }
        }
    }
    if (shared4 != nullptr) {
        const float4 sh = shared4[(int64_t) tk * n4 + c4];
        if (sh_g != nullptr) {
            const float g = __fdividef(1.0f, 1.0f + __expf(-sh_g[tk]));
            sum.x = __fadd_rn(sum.x, __fmul_rn(sh.x, g));
            sum.y = __fadd_rn(sum.y, __fmul_rn(sh.y, g));
            sum.z = __fadd_rn(sum.z, __fmul_rn(sh.z, g));
            sum.w = __fadd_rn(sum.w, __fmul_rn(sh.w, g));
        } else {
            sum.x = __fadd_rn(sum.x, sh.x);
            sum.y = __fadd_rn(sum.y, sh.y);
            sum.z = __fadd_rn(sum.z, sh.z);
            sum.w = __fadd_rn(sum.w, sh.w);
        }
    }
    output4[(int64_t) tk * n4 + c4] = sum;
}

}  // namespace

void tp2_moe_combine_hits_only(const float* hits, const int32_t* dst, const int32_t* count,
                               const float* weights, const float* shared, const float* sh_g,
                               float* output, int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || !hits || !dst || !count || !weights || !output || n_embd <= 0 || (n_embd & 3) != 0 || k < 1 || k > 16 || n_tok < 1)
        throw std::invalid_argument("tp2_moe_combine_hits_only: invalid arguments");
    const int64_t n4 = n_embd >> 2;
    tp2_moe_combine_kernel<false><<<dim3((unsigned) ((n4 + 127) / 128), (unsigned) n_tok), 128, 0,
                                    static_cast<cudaStream_t>(stream)>>>(
        nullptr, reinterpret_cast<const float4*>(hits), dst, count, weights,
        reinterpret_cast<const float4*>(shared), sh_g, reinterpret_cast<float4*>(output), n4, (int) k,
        nullptr, nullptr, 0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void tp2_moe_combine_rank0_partial(const float* cpu_parts, const float* hits, const int32_t* dst,
                                   const int32_t* count, const float* weights, const float* shared,
                                   const float* sh_g, float* output, int64_t n_embd, int64_t k,
                                   int n_tok, void* stream,
                                   const int32_t* ids, const int32_t* combined_res, int64_t n_expert) {
    if (!stream || !cpu_parts || !hits || !dst || !count || !weights || !output || n_embd <= 0 || (n_embd & 3) != 0 || k < 1 || k > 16 || n_tok < 1)
        throw std::invalid_argument("tp2_moe_combine_rank0_partial: invalid arguments");
    const int64_t n4 = n_embd >> 2;
    tp2_moe_combine_kernel<true><<<dim3((unsigned) ((n4 + 127) / 128), (unsigned) n_tok), 128, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(cpu_parts), reinterpret_cast<const float4*>(hits), dst, count, weights,
        reinterpret_cast<const float4*>(shared), sh_g, reinterpret_cast<float4*>(output), n4, (int) k,
        ids, combined_res, n_expert);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace strata::kernels

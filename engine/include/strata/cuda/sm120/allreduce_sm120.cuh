#pragma once
// allreduce_sm120.cuh — tensor parallelism over two Blackwell GPUs: one kernel per GPU and synchronisation point that
//   sends this rank's partial sum, receives the other rank's, adds both (and the residual), applies RMSNorm and writes the
//   Q8_1 activations for the next matrix product.
//
// Usage (one Channel for the whole model, one call per rank and synchronisation point):
//     Channel ch;
//     create_channel(&ch, 0, 1, Transport::kPinned, 8);
//     const SyncConfig cfg = default_config(ch);
//     launch_allreduce(ch, 0, job0, cfg, stream0, true);     // stream0 belongs to device 0
//     launch_allreduce(ch, 1, job1, cfg, stream1, true);     // stream1 belongs to device 1
//     ...
//     read_status(ch, &status);                              // once per token, after both streams are done
// Both launches may be captured, each rank into its own graph. The epoch lives in device memory, so a graph can be replayed as it is.
//
// Protocol. The mailbox is an array of 16-byte packets: 12 bytes of payload and the epoch of this synchronisation. A receiver
// accepts a packet only if it carries the epoch that it expects.
//   Proto::kPacket  Every thread polls its own packets. A naturally aligned 16-byte load or store on mapped host memory is atomic
//                   at system scope (CUDA memory model, "Atomicity"), so a packet is either old or complete, and the packets need no
//                   order among each other: no fence and no flag, one trip over the bus.
//   Proto::kFlag    Packets, __threadfence_system(), then one flag in mapped host memory that a single thread polls. This is the
//                   order the CUDA documentation guarantees for any memory, also for peer memory over PCIe. The packets' epochs
//                   are checked all the same.
//   Proto::kDense   Like kFlag, but all 16 bytes are payload: 25% fewer bytes, for large messages or a narrow bus. The flag alone
//                   protects the data.
//   Proto::kLocal   No transport: the other half is already in this GPU's memory (copied by cudaMemcpyPeerAsync, for example).
// The mailbox is double-buffered by epoch parity. That is enough: a rank sends epoch s + 2 only after it has received all of s + 1,
// and the peer sends s + 1 only after its kernel for s has completed (the PDL wait comes before the send).
//
// Errors. A receiver that waits longer than SyncConfig::timeout_cycles gives up: it records the row and the epoch in its Status, writes
// NaN scales and zero activations (the contents of hidden are undefined then), and every later synchronisation of this rank fails at once until reset_channel(). Read BOTH
// ranks' status: if one rank is an epoch behind, it can still find the previous packets and only the other one times out.
//
// PDL. The kernel waits before it touches anything but gamma. Default order: wait, fence, trigger, read, so the next kernel can load its weights
// while this one waits for the bus. SyncConfig::late_trigger: fence and trigger only after the other rank's half has arrived. Both are safe for later
// readers of the producer's output; there is no trigger before the wait. If both ranks share one GPU (tests), use the late one: the next kernel of
// one rank could otherwise take the SMs that the other rank's kernel needs, and both would wait until the timeout.
//
// Rules for the caller
//   * The two kernels of one synchronisation wait for each other, so both have to be running. On two GPUs that holds if every launch
//     (or graph) of rank 0 is followed by the matching one of rank 1 before the host blocks on anything.
//   * Both ranks run the same sequence of synchronisations with the same D and the same number of rows.
//   * p0 + p1 is commutative in IEEE arithmetic and the residual is added afterwards, so both ranks compute identical bits as long as
//     their residual and gamma are identical.

#include "act_quant_sm120.cuh"
#include "sm120_common.cuh"

#include <cuda_bf16.h>

#include <cstring>

namespace strata::cuda::sm120::tp {

constexpr int kThreads = 1024;     // one CTA per row
constexpr int kMaxD = 6144;        // multiple of 32
constexpr int kMaxPackets = 2048;  // per row: kMaxD FP32 values, three per packet
constexpr int kFlagStride = 32;    // words: every flag has a cache line of its own
constexpr int kChunksPerWarp = 2;  // chunks of 128 elements: 2 * 32 warps cover 8192 elements

enum class Transport : unsigned char {
    kPinned,    // mailboxes in mapped host memory
    kPinnedWC,  // the same, write-combined
    kPeer,      // mailboxes in the receiver's GPU memory, flags in mapped host memory; needs peer access
    kPeerAll    // flags in the receiver's GPU memory too. Experimental: without native atomics between the GPUs the CUDA memory model
                // does not promise that a flag or a packet in peer memory arrives in one piece
};
constexpr bool uses_peer(Transport t) { return t == Transport::kPeer || t == Transport::kPeerAll; }
enum class Proto : unsigned char { kPacket, kFlag, kDense, kLocal };
enum class Elem : unsigned char { kF32, kF16, kBF16 };  // data type of the partial sums

enum StatusCode : std::uint32_t { kOk = 0, kTimeout = 1, kStaleEpoch = 2 };
struct Status {
    std::uint32_t code, row, epoch, reserved;
};

struct SyncArgs {
    const void* part;       // M x D, this rank's partial sum
    const void* peer_part;  // Proto::kLocal only: M x D, the other rank's
    const float* residual;  // M x D or nullptr
    const float* gamma;     // D RMSNorm weights or nullptr (ones). Read before the PDL wait: no kernel in flight may write it
    float* hidden;          // M x D or nullptr: residual + p0 + p1. May be the same array as residual
    std::int8_t* q;         // M x D
    Q81Meta* meta;          // M x D / 32
    uint4* out;             // mailbox of the other rank: [row][epoch & 1][kMaxPackets]
    const uint4* in;        // mailbox of this rank
    std::uint32_t* out_flag;
    const std::uint32_t* in_flag;
    std::uint32_t* seq;  // next epoch per row, device memory
    Status* status;      // device memory
    Status* status_host;
    long long timeout;
    float eps;
    int D;
    std::uint32_t poll_pause_ns;  // see SyncConfig
    bool leader_polls;
    bool late_trigger;  // see SyncConfig
};

// ============================================================================
// Device: system-scope accesses
// ============================================================================
__device__ __forceinline__ void store_packet(uint4* p, std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t epoch) {
    const std::uint64_t lo = a | static_cast<std::uint64_t>(b) << 32, hi = c | static_cast<std::uint64_t>(epoch) << 32;
    asm volatile("{ .reg .b128 v; mov.b128 v, {%1, %2}; st.relaxed.sys.global.b128 [%0], v; }" ::"l"(p), "l"(lo), "l"(hi) : "memory");
}
__device__ __forceinline__ uint4 load_packet(const uint4* p) {
    std::uint64_t lo, hi;
    asm volatile("{ .reg .b128 v; ld.relaxed.sys.global.b128 v, [%2]; mov.b128 {%0, %1}, v; }" : "=l"(lo), "=l"(hi) : "l"(p) : "memory");
    return make_uint4(static_cast<std::uint32_t>(lo), static_cast<std::uint32_t>(lo >> 32), static_cast<std::uint32_t>(hi),
                      static_cast<std::uint32_t>(hi >> 32));
}
__device__ __forceinline__ void store_flag(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ std::uint32_t load_flag(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

template <typename T> struct Word;  // partial sums travel as 32-bit words
template <> struct Word<float> {
    static constexpr int kElems = 1;
    __device__ __forceinline__ static float get(std::uint32_t w, int) { return __uint_as_float(w); }
};
template <> struct Word<__half> {
    static constexpr int kElems = 2;
    __device__ __forceinline__ static float get(std::uint32_t w, int i) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(i ? w >> 16 : w & 0xFFFFu)));
    }
};
template <> struct Word<__nv_bfloat16> {
    static constexpr int kElems = 2;
    __device__ __forceinline__ static float get(std::uint32_t w, int i) { return __uint_as_float(i ? w & 0xFFFF0000u : w << 16); }
};

// ============================================================================
// Device: the fused kernel body
// ============================================================================
// The sum of squares is reduced per chunk of 128 elements and then over the chunks in a fixed order. The quantiser is the shared one
// of act_quant_sm120.cuh.
// kCheckEpoch = false exists only so that a test can show what the check is good for.
template <typename T, Proto kProto, bool kCheckEpoch>
__device__ __forceinline__ void allreduce_body(const SyncArgs& a) {
    __shared__ alignas(16) float h[kMaxD];
    __shared__ float chunk_sum[64];
    constexpr int kE = Word<T>::kElems;
    constexpr bool kFlagged = kProto == Proto::kFlag || kProto == Proto::kDense, kEpochInPacket = kProto == Proto::kPacket || kProto == Proto::kFlag;
    constexpr int kW = kEpochInPacket ? 3 : 4;                                    // payload words per packet
    constexpr int kJ = (kMaxD / kE / kW + kThreads - 1) / kThreads;  // packets per thread
    const int t = threadIdx.x, m = blockIdx.x;
    const int words = a.D / kE, packets = (words + kW - 1) / kW;
    const std::size_t row = static_cast<std::size_t>(m) * a.D;

    // gamma is a weight: nobody writes it, so it may be read before the wait. Everything else has to come after it. The global loads are
    // issued before the bus is waited for, which hides their latency.
    const int warp = t >> 5, lane = t & 31;
    int k[kChunksPerWarp];
    float4 g[kChunksPerWarp];
#pragma unroll
    for (int c = 0; c < kChunksPerWarp; ++c) {
        k[c] = (warp + 32 * c) * 128 + lane * 4;
        g[c] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (a.gamma && k[c] < a.D) g[c] = *reinterpret_cast<const float4*>(a.gamma + k[c]);
    }

    pdl_wait();
    if (!a.late_trigger && warp == 31) {  // one warp per block is enough, and up to D = 3968 this one has no loads under way that the fence would wait for
        __threadfence();
        pdl_trigger();
    }

    // ---- send ----
    const std::uint32_t* own = reinterpret_cast<const std::uint32_t*>(static_cast<const T*>(a.part) + row);
    std::uint32_t mine[kJ][4] = {};
    float res[kJ][kW][kE];
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
#pragma unroll
        for (int i = 0; i < kW; ++i) {
            const int w = kW * (t + j * kThreads) + i;
            if (w < words) mine[j][i] = own[w];
#pragma unroll
            for (int e = 0; e < kE; ++e) {
                res[j][i][e] = 0.0f;
                if (a.residual && w < words) res[j][i][e] = a.residual[row + w * kE + e];
            }
        }
    }
    std::uint32_t seq = 0, fail = kOk;
    std::size_t box = 0;
    if constexpr (kProto != Proto::kLocal) {
        seq = a.seq[m];
        fail = a.status->code;  // sticky
        const int slot = 2 * m + static_cast<int>(seq & 1u);
        box = static_cast<std::size_t>(slot) * kMaxPackets;
#pragma unroll
        for (int j = 0; j < kJ; ++j) {
            const int p = t + j * kThreads;
            if (p >= packets) continue;
            if constexpr (kFlagged) {  // the flag orders the data, so ordinary stores do, and the hardware may combine them
                a.out[box + p] = make_uint4(mine[j][0], mine[j][1], mine[j][2], kEpochInPacket ? seq : mine[j][3]);
            } else {
                store_packet(a.out + box + p, mine[j][0], mine[j][1], mine[j][2], seq);
            }
        }
        if constexpr (kFlagged) {
            __syncthreads();
            if (t == 0) {
                __threadfence_system();
                store_flag(a.out_flag + slot * kFlagStride, seq);
                const long long t0 = clock64();
                while (fail == kOk && load_flag(a.in_flag + slot * kFlagStride) != seq) {
                    if (clock64() - t0 > a.timeout) fail = kTimeout;
                }
                __threadfence_system();
            }
            fail = __syncthreads_or(static_cast<int>(fail));
        }
    }

    // ---- receive ----
    uint4 v[kJ];
    if constexpr (kProto == Proto::kLocal) {
        const std::uint32_t* peer = reinterpret_cast<const std::uint32_t*>(static_cast<const T*>(a.peer_part) + row);
#pragma unroll
        for (int j = 0; j < kJ; ++j) {
            const int w = kW * (t + j * kThreads);
            v[j] = make_uint4(0u, 0u, 0u, 0u);
            if (w < words) v[j].x = peer[w];
            if (w + 1 < words) v[j].y = peer[w + 1];
            if (w + 2 < words) v[j].z = peer[w + 2];
            if (w + 3 < words) v[j].w = peer[w + 3];
        }
    } else {
        const long long t0 = clock64();
        if constexpr (kProto == Proto::kPacket && kCheckEpoch) {
            if (a.leader_polls) {  // one lane per warp watches the bus, the others ask once it has its packet
                if ((t & 31) == 0 && t < packets) {
                    while (load_packet(a.in + box + t).w != seq && fail == kOk) {
                        if (clock64() - t0 > a.timeout) fail = kTimeout;
                    }
                }
                fail = __shfl_sync(0xFFFFFFFFu, fail, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < kJ; ++j) {  // all requests first
            v[j] = make_uint4(0u, 0u, 0u, seq);
            if (t + j * kThreads >= packets) continue;
            if constexpr (kFlagged) v[j] = a.in[box + t + j * kThreads];
            else v[j] = load_packet(a.in + box + t + j * kThreads);
        }
        if constexpr (kCheckEpoch && kEpochInPacket) {
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
                while (v[j].w != seq && fail == kOk) {
                    if constexpr (kProto == Proto::kFlag) {
                        fail = kStaleEpoch;  // the flag said that everything is here
                    } else {
                        if (clock64() - t0 > a.timeout) fail = kTimeout;
                        if (a.poll_pause_ns) __nanosleep(a.poll_pause_ns);
                        v[j] = load_packet(a.in + box + t + j * kThreads);
                    }
                }
            }
        }
    }

    // ---- add ----
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
        const std::uint32_t peer[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int i = 0; i < kW; ++i) {
            const int w = kW * (t + j * kThreads) + i;
            if (w >= words) continue;
#pragma unroll
            for (int e = 0; e < kE; ++e) {
                const int n = w * kE + e;
                float s = __fadd_rn(Word<T>::get(mine[j][i], e), Word<T>::get(peer[i], e));
                if (a.residual) s = __fadd_rn(res[j][i][e], s);
                h[n] = s;
                if (a.hidden) a.hidden[row + n] = s;
            }
        }
    }
    if constexpr (kProto == Proto::kLocal) {
        __syncthreads();
    } else {
        fail = __syncthreads_or(static_cast<int>(fail));
    }
    if (a.late_trigger && warp == 31) {  // behind the barrier: the whole row has arrived
        __threadfence();
        pdl_trigger();
    }

    // ---- RMSNorm ----
    float4 x[kChunksPerWarp];
    float ss[kChunksPerWarp];
#pragma unroll
    for (int c = 0; c < kChunksPerWarp; ++c) {
        x[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (k[c] - lane * 4 >= a.D) continue;  // 1024 threads on one SM are limited by instruction issue, so idle warps do nothing
        if (k[c] < a.D) x[c] = *reinterpret_cast<const float4*>(h + k[c]);
        float s = __fmul_rn(x[c].x, x[c].x);
        s = __fmaf_rn(x[c].y, x[c].y, s);
        s = __fmaf_rn(x[c].z, x[c].z, s);
        ss[c] = __fmaf_rn(x[c].w, x[c].w, s);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[c] += __shfl_down_sync(0xFFFFFFFFu, ss[c], o);
        if (lane == 0) chunk_sum[warp + 32 * c] = ss[c];
    }
    __syncthreads();
    const int chunks = (a.D + 127) / 128;
    float total = lane < chunks ? chunk_sum[lane] : 0.0f;
    if (lane + 32 < chunks) total += chunk_sum[lane + 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, o);
    total = __shfl_sync(0xFFFFFFFFu, total, 0);
    const float rinv = 1.0f / sqrtf(total / static_cast<float>(a.D) + a.eps);

    // ---- Q8_1 ----
#pragma unroll
    for (int c = 0; c < kChunksPerWarp; ++c) {
        if (k[c] - lane * 4 >= a.D) continue;
        const float4 y = make_float4(__fmul_rn(__fmul_rn(x[c].x, rinv), g[c].x), __fmul_rn(__fmul_rn(x[c].y, rinv), g[c].y),
                                     __fmul_rn(__fmul_rn(x[c].z, rinv), g[c].z), __fmul_rn(__fmul_rn(x[c].w, rinv), g[c].w));
        Q81Meta mt;
        std::uint32_t packed = act::quantize_lanes<std::int8_t>(y, mt);
        if (fail != kOk) {  // poison: nobody can use a failed synchronisation by accident
            packed = 0u;
            mt = Q81Meta{__uint_as_float(0x7FC00000u), 0};
        }
        if (k[c] < a.D) {
            *reinterpret_cast<std::uint32_t*>(a.q + row + k[c]) = packed;
            if ((lane & 7) == 0) a.meta[(row + k[c]) >> 5] = mt;
        }
    }

    if constexpr (kProto != Proto::kLocal) {
        if (t == 0) {
            if (fail == kOk) {
                a.seq[m] = seq + 1u;
            } else if (atomicCAS(&a.status->code, 0u, fail) == 0u) {
                a.status->row = static_cast<std::uint32_t>(m);
                a.status->epoch = seq;
                a.status_host->row = static_cast<std::uint32_t>(m);
                a.status_host->epoch = seq;
                __threadfence_system();
                store_flag(&a.status_host->code, fail);
            }
        }
    }
}

template <typename T, Proto kProto>
__global__ __launch_bounds__(kThreads) void allreduce_rmsnorm_q81_kernel(SyncArgs a) { allreduce_body<T, kProto, true>(a); }

// ============================================================================
// Host
// ============================================================================
class DeviceScope {  // makes a device current and restores the caller's
  public:
    explicit DeviceScope(int device) {
        error_ = cudaGetDevice(&saved_);
        if (error_ == cudaSuccess && saved_ != device) error_ = cudaSetDevice(device);
    }
    ~DeviceScope() {
        if (saved_ >= 0) (void)cudaSetDevice(saved_);
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    cudaError_t error() const { return error_; }

  private:
    int saved_ = -1;
    cudaError_t error_ = cudaSuccess;
};

struct Channel {
    Transport transport = Transport::kPinned;
    int device[2] = {0, 0};
    int max_rows = 0;
    uint4* box[2] = {};           // box[r] is read by rank r
    std::uint32_t* flag[2] = {};  // in mapped host memory, except with kPeerAll
    std::uint32_t* seq[2] = {};
    Status* status[2] = {};
    Status* host_status[2] = {};
};

// What the driver says about direct access in both directions. A device can always reach itself (both ranks on one GPU, for tests).
inline cudaError_t query_peer_access(int d0, int d1, bool* ok) {
    int a = 1, b = 1;
    if (d0 != d1) {
        cudaError_t e = cudaDeviceCanAccessPeer(&a, d0, d1);
        if (e == cudaSuccess) e = cudaDeviceCanAccessPeer(&b, d1, d0);
        if (e != cudaSuccess) return e;
    }
    *ok = a && b;
    return cudaSuccess;
}

// Back to epoch 1 with empty mailboxes. Neither rank may have work in flight on this channel.
inline cudaError_t reset_channel(const Channel& c) {
    const std::size_t packets = static_cast<std::size_t>(c.max_rows) * 2 * kMaxPackets;
    for (int r = 0; r < 2; ++r) {
        const DeviceScope on(c.device[r]);
        cudaError_t e = on.error();
        if (e == cudaSuccess) {
            if (uses_peer(c.transport)) {
                e = cudaMemset(c.box[r], 0, packets * sizeof(uint4));
            } else {
                std::memset(static_cast<void*>(c.box[r]), 0, packets * sizeof(uint4));
            }
        }
        const std::size_t flag_bytes = static_cast<std::size_t>(c.max_rows) * 2 * kFlagStride * sizeof(std::uint32_t);
        if (c.transport != Transport::kPeerAll) std::memset(c.flag[r], 0, flag_bytes);
        else if (e == cudaSuccess) e = cudaMemset(c.flag[r], 0, flag_bytes);
        std::memset(c.host_status[r], 0, sizeof(Status));
        if (e == cudaSuccess) e = cudaMemset(c.status[r], 0, sizeof(Status));
        for (int m = 0; m < c.max_rows && e == cudaSuccess; ++m) {
            const std::uint32_t one = 1u;
            e = cudaMemcpy(c.seq[r] + m, &one, sizeof(one), cudaMemcpyHostToDevice);
        }
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

inline void keep_first(cudaError_t* first, cudaError_t e) {
    if (*first == cudaSuccess) *first = e;
}

inline cudaError_t destroy_channel(Channel* c) {
    cudaError_t first = cudaSuccess;
    for (int r = 0; r < 2; ++r) {
        const DeviceScope on(c->device[r]);
        keep_first(&first, on.error());
        if (c->box[r]) keep_first(&first, uses_peer(c->transport) ? cudaFree(c->box[r]) : cudaFreeHost(c->box[r]));
        if (c->flag[r]) keep_first(&first, c->transport == Transport::kPeerAll ? cudaFree(c->flag[r]) : cudaFreeHost(c->flag[r]));
        if (c->host_status[r]) keep_first(&first, cudaFreeHost(c->host_status[r]));
        if (c->seq[r]) keep_first(&first, cudaFree(c->seq[r]));
        if (c->status[r]) keep_first(&first, cudaFree(c->status[r]));
    }
    *c = Channel{};
    return first;
}

// The peer transports return cudaErrorPeerAccessUnsupported if the driver does not allow it; use kPinned then.
inline cudaError_t create_channel(Channel* c, int device0, int device1, Transport transport, int max_rows) {
    *c = Channel{};
    c->transport = transport;
    c->device[0] = device0;
    c->device[1] = device1;
    c->max_rows = max_rows;
    if (max_rows < 1) return cudaErrorInvalidValue;
    if (uses_peer(transport)) {
        bool ok = false;
        cudaError_t e = query_peer_access(device0, device1, &ok);
        if (e != cudaSuccess) return e;
        if (!ok) return cudaErrorPeerAccessUnsupported;
        for (int r = 0; r < 2 && device0 != device1; ++r) {
            const DeviceScope on(c->device[r]);
            e = on.error();
            if (e == cudaSuccess) e = cudaDeviceEnablePeerAccess(c->device[1 - r], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return e;
        }
    }
    const std::size_t box_bytes = static_cast<std::size_t>(max_rows) * 2 * kMaxPackets * sizeof(uint4);
    const unsigned int mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    for (int r = 0; r < 2; ++r) {
        const DeviceScope on(c->device[r]);
        cudaError_t e = on.error();
        if (e == cudaSuccess) {
            e = uses_peer(transport) ? cudaMalloc(&c->box[r], box_bytes)
                : cudaHostAlloc(&c->box[r], box_bytes, transport == Transport::kPinnedWC ? mapped | cudaHostAllocWriteCombined : mapped);
        }
        const std::size_t flag_bytes = static_cast<std::size_t>(max_rows) * 2 * kFlagStride * sizeof(std::uint32_t);
        if (e == cudaSuccess) e = transport == Transport::kPeerAll ? cudaMalloc(&c->flag[r], flag_bytes) : cudaHostAlloc(&c->flag[r], flag_bytes, mapped);
        if (e == cudaSuccess) e = cudaHostAlloc(&c->host_status[r], sizeof(Status), mapped);
        if (e == cudaSuccess) e = cudaMalloc(&c->seq[r], static_cast<std::size_t>(max_rows) * sizeof(std::uint32_t));
        if (e == cudaSuccess) e = cudaMalloc(&c->status[r], sizeof(Status));
        if (e != cudaSuccess) {
            (void)destroy_channel(c);
            return e;
        }
    }
    return reset_channel(*c);
}

// The first error of either rank since the last reset; kOk if there is none. Plain host reads: call it after the ranks' work is done.
inline StatusCode read_status(const Channel& c, Status* out = nullptr, int* rank = nullptr) {
    for (int r = 0; r < 2; ++r) {
        const volatile Status* s = c.host_status[r];
        const std::uint32_t code = s->code;
        if (code != kOk) {
            if (out) *out = Status{code, s->row, s->epoch, 0u};
            if (rank) *rank = r;
            return static_cast<StatusCode>(code);
        }
    }
    return kOk;
}

struct SyncJob {
    const void* part = nullptr;
    Elem elem = Elem::kF32;
    const float* residual = nullptr;
    const float* gamma = nullptr;
    float* hidden = nullptr;
    std::int8_t* q = nullptr;
    Q81Meta* meta = nullptr;
    float eps = 1e-5f;
    int M = 1, D = 0;
};

struct SyncConfig {
    Proto proto = Proto::kPacket;
    bool late_trigger = false;  // see "PDL" at the top
    bool leader_polls = false;  // Proto::kPacket: one lane per warp polls first; less traffic on the bus, one more round trip
    std::uint32_t poll_pause_ns = 0;  // Proto::kPacket: pause between two polls of a thread
    long long timeout_cycles = 2000000000LL;  // about 0.8 s
};

// Peer memory over PCIe has no native atomics, so only the flag protocol has NVIDIA's guarantee there.
inline SyncConfig default_config(const Channel& c) {
    SyncConfig s;
    s.proto = uses_peer(c.transport) ? Proto::kFlag : Proto::kPacket;
    s.late_trigger = c.device[0] == c.device[1];
    return s;
}

using SyncKernel = void (*)(SyncArgs);
template <Proto kProto>
inline SyncKernel sync_kernel(Elem e) {
    return e == Elem::kF32 ? allreduce_rmsnorm_q81_kernel<float, kProto>
         : e == Elem::kF16 ? allreduce_rmsnorm_q81_kernel<__half, kProto> : allreduce_rmsnorm_q81_kernel<__nv_bfloat16, kProto>;
}
inline SyncKernel sync_kernel(Elem e, Proto p) {
    return p == Proto::kPacket ? sync_kernel<Proto::kPacket>(e) : p == Proto::kFlag ? sync_kernel<Proto::kFlag>(e)
         : p == Proto::kDense ? sync_kernel<Proto::kDense>(e) : sync_kernel<Proto::kLocal>(e);
}

inline bool valid_job(const SyncJob& j) {
    return j.part && j.q && j.meta && j.M >= 1 && j.D >= 32 && j.D <= kMaxD && j.D % 32 == 0;
}
inline SyncArgs job_args(const SyncJob& j) {
    SyncArgs a{};
    a.part = j.part;
    a.residual = j.residual;
    a.gamma = j.gamma;
    a.hidden = j.hidden;
    a.q = j.q;
    a.meta = j.meta;
    a.eps = j.eps;
    a.D = j.D;
    return a;
}
inline SyncArgs channel_args(const Channel& c, int rank, const SyncJob& j, const SyncConfig& cfg) {
    SyncArgs a = job_args(j);
    a.out = c.box[1 - rank];
    a.in = c.box[rank];
    a.out_flag = c.flag[1 - rank];
    a.in_flag = c.flag[rank];
    a.seq = c.seq[rank];
    a.status = c.status[rank];
    a.status_host = c.host_status[rank];
    a.timeout = cfg.timeout_cycles;
    a.late_trigger = cfg.late_trigger;
    a.leader_polls = cfg.leader_polls;
    a.poll_pause_ns = cfg.poll_pause_ns;
    return a;
}

// pdl: the kernel in front has a trigger. This kernel always executes the wait and always triggers.
inline cudaError_t launch_allreduce(const Channel& c, int rank, const SyncJob& j, const SyncConfig& cfg, cudaStream_t stream, bool pdl) {
    if (!valid_job(j) || j.M > c.max_rows || rank < 0 || rank > 1 || cfg.proto == Proto::kLocal) return cudaErrorInvalidValue;
    const DeviceScope on(c.device[rank]);
    if (on.error() != cudaSuccess) return on.error();
    return launch(sync_kernel(j.elem, cfg.proto), dim3(j.M), dim3(kThreads), 0, stream, pdl, channel_args(c, rank, j, cfg));
}

// Add + RMSNorm + Q8_1 when both halves are in this GPU's memory. The stream's device must be current.
inline cudaError_t launch_local(const SyncJob& j, const void* peer_part, bool late_trigger, cudaStream_t stream, bool pdl) {
    if (!valid_job(j) || !peer_part) return cudaErrorInvalidValue;
    SyncArgs a = job_args(j);
    a.peer_part = peer_part;
    a.late_trigger = late_trigger;
    return launch(sync_kernel(j.elem, Proto::kLocal), dim3(j.M), dim3(kThreads), 0, stream, pdl, a);
}

}  // namespace strata::cuda::sm120::tp

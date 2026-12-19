// The prompt path's chunk sum over peer islands (CUDA, opt-in: -DSTRATA_SPLIT_PEER_ISLANDS=ON defines FNX_PF_ISLANDS; included by prefill.cu after
// pf_common.cuh). The only file under src/split that enables CUDA peer access (tests/split/test_split_engine.py allows exactly this one); it runs only
// after a start probe of every directed pair, FNX_PF_ISLANDS=0 keeps the host ring, and a build without the option has none of it.
//
// An island is a set of cards that reach each other by peer access (NVLink pairs: CUDA does not give GeForce/TITAN cards peer access over PCIe). The
// ring (pf_ring_run) sends every card's share through host memory; here a sum takes three phases, so the host links carry only what crosses islands:
//   A  inside each island: the cards' f16 addends of a member's slice of the rows go to that member by kernel stores into its device memory; the
//      member adds them in card order (its island sum of the slice);
//   B  between islands: for each row segment, the members that hold it in the other islands send their island sums through host memory (copy
//      engines, as the ring), and every holder adds the islands in island order, so every holder gets the same bits;
//   C  inside each island: every member's finished slice to the others by kernel stores.
// Three TITAN RTX with one NVLink pair (islands {0, 2} and {1}): card 1 sends and receives one chunk's worth through PCIe instead of 4/3 of it,
// cards 0 and 2 half of one. Kernel stores only, no peer copies (cudaMemcpyPeer*), as the AMD peer path (hip/peer.h). The sums differ from the
// ring's in the last bits (another order of the same f16 addends).
#pragma once

#if FNX_PF_ISLANDS && !FNX_HIP

#include <cuda.h>
#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace fnx {

struct PfIslands {
    bool on = false;
    int n = 0;               // islands
    int isl[NCARD] = {};     // a card's island
    int pos[NCARD] = {};     // its place there
    int size[NCARD] = {};    // an island's members
    int member[NCARD][NCARD] = {};
};

namespace isl_detail {
__global__ void k_fill(unsigned* p, size_t n, unsigned seed) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) p[e] = seed ^ (unsigned) (e * 2654435761u);
    __threadfence_system();
}
__global__ void k_cmp(const unsigned* p, size_t n, unsigned seed, unsigned* bad) {
    unsigned b = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) b += p[e] != (seed ^ (unsigned) (e * 2654435761u));
    if (b) atomicAdd(bad, b);
}
}  // namespace isl_detail

// The islands of the cards devs[0..NCARD): peer access asked and enabled between every mutually capable pair, then each directed pair of an
// island probed (kernel stores of 4 MiB into the peer's memory, compared there in full). A pair that fails leaves its cards in islands of
// their own. line: one plain line for the log. Off when no island has two cards, or FNX_PF_ISLANDS=0.
inline PfIslands pf_islands_probe(const int* devs, std::string& line) {
    PfIslands t;
    const long long want = env_int("FNX_PF_ISLANDS", 1);
    bool cap[NCARD][NCARD] = {};
    for (int a = 0; a < NCARD; ++a)
        for (int b = 0; b < NCARD; ++b)
            if (a != b) {
                int c = 0;
                cap[a][b] = cudaDeviceCanAccessPeer(&c, devs[a], devs[b]) == cudaSuccess && c;
            }
    bool ok[NCARD][NCARD] = {};
    const size_t n = (4u << 20) / 4;
    for (int a = 0; a < NCARD && want != 0; ++a)
        for (int b = 0; b < NCARD; ++b) {
            if (a == b || !cap[a][b] || !cap[b][a]) continue;
            ckc(cudaSetDevice(devs[a]), "set");
            const cudaError_t e = cudaDeviceEnablePeerAccess(devs[b], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); continue; }
            cudaGetLastError();
            unsigned *buf = nullptr, *bad = nullptr;
            ckc(cudaSetDevice(devs[b]), "set");
            if (cudaMalloc(&buf, n * 4) != cudaSuccess || cudaMalloc(&bad, 4) != cudaSuccess) { cudaGetLastError(); continue; }
            cudaMemset(bad, 0, 4);
            cudaDeviceSynchronize();
            ckc(cudaSetDevice(devs[a]), "set");
            isl_detail::k_fill<<<256, 256>>>(buf, n, 0x5f3759dfu + (unsigned) (a * NCARD + b));
            const bool filled = cudaDeviceSynchronize() == cudaSuccess;
            ckc(cudaSetDevice(devs[b]), "set");
            isl_detail::k_cmp<<<256, 256>>>(buf, n, 0x5f3759dfu + (unsigned) (a * NCARD + b), bad);
            unsigned nb = 1;
            const bool cmp = cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(&nb, bad, 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            ok[a][b] = filled && cmp && nb == 0;
            cudaFree(buf);
            cudaFree(bad);
            cudaGetLastError();
        }
    // islands: greedy, in card order; a card joins the first island all of whose members it reaches both ways
    int assigned[NCARD];
    for (int c = 0; c < NCARD; ++c) assigned[c] = -1;
    for (int c = 0; c < NCARD; ++c) {
        int i = 0;
        for (; i < t.n; ++i) {
            bool all = true;
            for (int k = 0; k < t.size[i]; ++k) all = all && ok[c][t.member[i][k]] && ok[t.member[i][k]][c];
            if (all) break;
        }
        if (i == t.n) ++t.n;
        t.isl[c] = i;
        t.pos[c] = t.size[i];
        t.member[i][t.size[i]++] = c;
        assigned[c] = i;
    }
    bool any = false;
    for (int i = 0; i < t.n; ++i) any = any || t.size[i] > 1;
    t.on = want != 0 && any;
    line = "prompt path: peer islands ";
    for (int i = 0; i < t.n; ++i) {
        line += i ? " " : "";
        line += "{";
        for (int k = 0; k < t.size[i]; ++k) line += (k ? "," : "") + std::to_string(t.member[i][k]);
        line += "}";
    }
    line += t.on ? ": the chunk sums go inside the islands by peer stores, between them through host memory" :
                   want == 0 ? ": off (FNX_PF_ISLANDS=0), the host ring" : ": no two cards reach each other, the host ring";
    return t;
}

// rows [k C / m, (k + 1) C / m): member k's slice of an island of m
__host__ __device__ inline int isl_r0(int k, int m, int C) { return (int) ((long) k * C / m); }

// a card's island-sum, cross-island and output buffers (two sets by the sum's parity) and the other cards' places it writes to
struct PfIslandBufs {
    __half* own = nullptr;                    // this card's addend as f16 [C N]
    __half* in[2][NCARD] = {};                // device: island mate d's addend of this card's slice (rows as in the chunk)
    __half* sum = nullptr;                    // device: this card's island sum (rows of its slice)
    __half* hin[2][NCARD] = {};               // host: card d's island sum of the rows this card and d both hold
    __half* hdin[2][NCARD] = {};              // device copies of hin (the copy engine's)
    __half* fin[2] = {};                      // device: the finished rows [C N]
    unsigned* flags = nullptr;                // host: [2 sets][3 phases][NCARD senders]
    __half* p_in[2][NCARD] = {};              // card d's in[set][this card]
    __half* p_hin[2][NCARD] = {};             // card d's hin[set][this card]
    __half* p_fin[2][NCARD] = {};             // card d's fin[set]
    unsigned* p_flags[NCARD] = {};
};
inline unsigned* isl_flag(unsigned* f, int set, int phase, int sender) { return f + ((size_t) set * 3 + phase) * NCARD + sender; }

// dst[e] = src[e] by kernel stores (into a peer's device memory), visible system-wide when the kernel is done
static __global__ void k_isl_push(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n16; e += (size_t) gridDim.x * blockDim.x) dst[e] = src[e];
    __threadfence_system();
}
struct IslSrc {
    const __half2* p[NCARD];
    int n;
};
// out = f16(sum of the n sources in order, f32), the ring's range check on the result
static __global__ void k_isl_sum(IslSrc s, int n2, __half2* __restrict__ out, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        float2 v = make_float2(0.f, 0.f);
        for (int k = 0; k < s.n; ++k) {
            const float2 a = __half22float2(s.p[k][e]);
            v.x += a.x;
            v.y += a.y;
        }
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        out[e] = __floats2half2_rn(v.x, v.y);
    }
}

// the chunk sum of x (C rows of N, f32) on card g, the result back in x; seq: the sum's number (flags wait for it)
inline void pf_islands_run(const PfIslands& t, const PfIslandBufs& b, int g, float* x, int C, unsigned seq, unsigned* err, cudaStream_t s) {
    const int set = (int) (seq & 1u), I = t.isl[g], m = t.size[I], j = t.pos[g];
    const int a0 = isl_r0(j, m, C), a1 = isl_r0(j + 1, m, C);   // this card's slice
    CUstream cs = (CUstream) s;
    const size_t row = (size_t) N;
    auto signal = [&](int to, int phase) { cud(cuStreamWriteValue32(cs, (CUdeviceptr) isl_flag(b.p_flags[to], set, phase, g), seq, 0), "island flag"); };
    auto wait = [&](int from, int phase) {
        cud(cuStreamWaitValue32(cs, (CUdeviceptr) isl_flag(b.flags, set, phase, from), seq, CU_STREAM_WAIT_VALUE_GEQ), "island wait");
    };
    auto push = [&](const __half* src, __half* dst, int r0, int r1) {
        if (r1 > r0) k_isl_push<<<grid_for((r1 - r0) * row / 8), 256, 0, s>>>((const uint4*) (src + r0 * row), (uint4*) (dst + r0 * row), (r1 - r0) * row / 8);
    };
    k_pfr_pack<<<grid_for((size_t) C * row / 2), 256, 0, s>>>((const float2*) x, (int) (C * row / 2), (__half2*) b.own, err);
    // A: my addend of each mate's slice into its memory; then theirs of mine, added in card order
    for (int k = 0; k < m; ++k) {
        const int d = t.member[I][k];
        if (d == g) continue;
        push(b.own, b.p_in[set][d], isl_r0(k, m, C), isl_r0(k + 1, m, C));
        signal(d, 0);
    }
    IslSrc is{};
    for (int k = 0; k < m; ++k) {
        const int d = t.member[I][k];
        if (d != g) wait(d, 0);
        is.p[is.n++] = (const __half2*) ((d == g ? b.own : b.in[set][d]) + a0 * row);
    }
    if (a1 > a0) k_isl_sum<<<grid_for((a1 - a0) * row / 2), 256, 0, s>>>(is, (int) ((a1 - a0) * row / 2), (__half2*) (b.sum + a0 * row), err);
    // B: for every other island, the members whose slices meet mine: my island sum of the shared rows to their host slot, theirs to mine
    std::vector<int> partners;
    for (int J = 0; J < t.n; ++J) {
        if (J == I) continue;
        const int mj = t.size[J];
        for (int k = 0; k < mj; ++k) {
            const int d = t.member[J][k];
            // the slices meet as fractions of the chunk (so both cards name each other whatever C is): [j/m, (j+1)/m) and [k/mj, (k+1)/mj)
            if ((long) j * mj < (long) (k + 1) * m && (long) k * m < (long) (j + 1) * mj) {
                const int r0 = std::max(a0, isl_r0(k, mj, C)), r1 = std::min(a1, isl_r0(k + 1, mj, C));
                if (r1 > r0)
                    ckc(cudaMemcpyAsync(b.p_hin[set][d] + r0 * row, b.sum + r0 * row, (r1 - r0) * row * sizeof(__half), cudaMemcpyDefault, s),
                        "island send");   // device -> host, the copy engine
                signal(d, 1);
                partners.push_back(d);
            }
        }
    }
    for (int d : partners) {
        wait(d, 1);
        const int J = t.isl[d], mj = t.size[J], k = t.pos[d];
        const int r0 = std::max(a0, isl_r0(k, mj, C)), r1 = std::min(a1, isl_r0(k + 1, mj, C));
        if (r1 > r0)
            ckc(cudaMemcpyAsync(b.hdin[set][d] + r0 * row, b.hin[set][d] + r0 * row, (r1 - r0) * row * sizeof(__half), cudaMemcpyDefault, s),
                "island receive");   // host -> device, the copy engine
    }
    // the finished rows of my slice: every island's sum in island order, segment by segment (each segment has one partner per other island)
    {
        int r = a0;
        while (r < a1) {
            int e = a1;
            IslSrc fs{};
            for (int J = 0; J < t.n; ++J) {
                if (J == I) {
                    fs.p[fs.n++] = (const __half2*) (b.sum + r * row);
                    continue;
                }
                const int mj = t.size[J];
                int k = 0;
                while (k + 1 < mj && isl_r0(k + 1, mj, C) <= r) ++k;
                e = std::min(e, isl_r0(k + 1, mj, C));
                fs.p[fs.n++] = (const __half2*) (b.hdin[set][t.member[J][k]] + r * row);
            }
            if (e <= r) e = r + 1;
            k_isl_sum<<<grid_for((e - r) * row / 2), 256, 0, s>>>(fs, (int) ((e - r) * row / 2), (__half2*) (b.fin[set] + r * row), err);
            r = e;
        }
    }
    // C: my finished slice to the mates; theirs to me; then all rows back to f32
    for (int k = 0; k < m; ++k) {
        const int d = t.member[I][k];
        if (d == g) continue;
        push(b.fin[set], b.p_fin[set][d], a0, a1);
        signal(d, 2);
    }
    for (int k = 0; k < m; ++k) {
        const int d = t.member[I][k];
        if (d != g) wait(d, 2);
    }
    k_pfr_out<<<grid_for((size_t) C * row / 2), 256, 0, s>>>((const __half2*) b.fin[set], (float2*) x, (int) (C * row / 2));
    ckc(cudaGetLastError(), "island sum");
}

}  // namespace fnx

#endif  // FNX_PF_ISLANDS && !FNX_HIP

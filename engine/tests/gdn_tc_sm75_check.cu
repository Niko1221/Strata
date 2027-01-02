// tests/gdn_tc_sm75_check.cu - the sm_75 (Turing) GDN tensor-core scan against the existing serial recurrence, on
// synthetic inputs of Qwen4's real GDN shape.  Not a ctest: it needs an sm_75 GPU and no model.
//
//   nvcc -arch=sm_75 -std=c++17 -I engine/src -I engine/include -o gdn_tc_sm75_check \
//        engine/tests/gdn_tc_sm75_check.cu
//   ./gdn_tc_sm75_check            # lengths 1, 17, 512, 4096, 20480
//   ./gdn_tc_sm75_check 4096 20480 # explicit lengths
//
// It runs gdn_tc_scan_sm75_kernel (through gdn_tc_prep_kernel, exactly as gdn_rec_tc launches them) and the engine's
// serial recurrence gdn_rec_kernel on the same random inputs and start state, then prints the largest absolute and
// relative (to the largest reference magnitude) difference on the normalized output and on the final state.  PASS is
// max rel <= 2e-3 AND max abs <= 1e-2 (C-4).
//
// The shape is Qwen4's: ssm.state_size 128, ssm.group_count (key heads) 16, ssm.time_step_rank (value heads) 48,
// ssm.conv_channels 10240 = 2 * 128 * 16 + 128 * 48 (include/strata/core/geometry.hpp:31-35).  The chunk is 32 tokens
// and a super-block 2048, as src/prefill/kernels.cu (GCH / GSB).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int S = 128, HK = 16, HV = 48, C = 10240;   // as src/prefill/kernels.cu
constexpr int VPK = HV / HK;
constexpr int GCH = 32, GSB = 2048, GTP = GCH + 1;
constexpr int RG = 4, RPG = S / RG;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }

// A Turing build's copies (prefill/kernels.cu: STRATA_GDN_CP_ASYNC is 0 for __CUDA_ARCH__ < 800).
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) { *smem = *gmem; }
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
}
__device__ __forceinline__ void gdn_cp_commit() {}
__device__ __forceinline__ void gdn_cp_wait_all() {}

#include "prefill/gdn_tc.cuh"

// The engine's serial recurrence, copied verbatim from src/prefill/kernels.cu:938 (gdn_rec_kernel).  `z` and `gamma`
// make the normalized output; the state advances in the same order.
__global__ void __launch_bounds__(S * RG) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ beta, const float* __restrict__ z,
                                                         const float* __restrict__ gamma, float eps,
                                                         float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T,
                                                         int64_t ld16) {
    __shared__ float sk[S], sq[S], red[RG][S], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[t * HV * S + head * S + col]);
            y[t * HV * S + head * S + col] = v;
            y16[t * ld16 + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// gdn_out_norm_kernel (src/prefill/kernels.cu) with the FP32 normalized value also stored, so the scan's raw output
// can be compared to the serial kernel's normalized one.
__global__ void __launch_bounds__(S) test_norm_f32(const float* __restrict__ z, const float* __restrict__ gamma,
                                                    float eps, float* __restrict__ y) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    y[at] = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[at]);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (uint32_t) (s >> 32);
    }
    float u() { return (float) (next() >> 8) * (1.0f / 16777216.0f); }          // [0, 1)
    float n() { return (u() + u() + u() + u() - 2.0f) * 1.7320508f; }           // ~N(0, 1)
};

struct Err {
    double max_abs = 0.0, max_rel = 0.0, max_ref = 0.0;
};

Err diff(const std::vector<float>& ref, const std::vector<float>& got) {
    Err e;
    for (size_t i = 0; i < ref.size(); ++i) {
        e.max_abs = std::max(e.max_abs, (double) std::fabs(ref[i] - got[i]));
        e.max_ref = std::max(e.max_ref, (double) std::fabs(ref[i]));
    }
    e.max_rel = e.max_abs / std::max(e.max_ref, 1e-30);
    return e;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> cases = {1, 17, 512, 4096, 20480};
    if (argc > 1) {
        cases.clear();
        for (int i = 1; i < argc; ++i) cases.push_back(std::atoi(argv[i]));
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp pr{};
    ck(cudaGetDeviceProperties(&pr, dev), "cudaGetDeviceProperties");
    std::printf("card %s (sm_%d%d, %d SMs)\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    if (pr.major != 7 || pr.minor != 5) {
        std::fprintf(stderr, "gdn_tc_sm75_check: needs an sm_75 card (build and run this on the Quadro)\n");
        return 2;
    }
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "cudaStreamCreate");
    ck(cudaFuncSetAttribute(gdn_tc_prep_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcPrepSmem), "attr prep");
    ck(cudaFuncSetAttribute(gdn_tc_scan_sm75_kernel<3, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcScanSmemSm75<4>), "attr scan");
    std::printf("sm_75 plan: %d blocks of %d threads, %zu B shared memory a block\n", HV * 4, (GTC_CW8 / 4) * 32,
                kTcScanSmemSm75<4>);

    const float eps = 1e-5f;
    const size_t st = (size_t) S * HV * S;
    float* d_state_s = nullptr;
    float* d_state_t = nullptr;
    float* d_h = nullptr;
    float* d_gate = nullptr;
    float* d_beta = nullptr;
    float* d_z = nullptr;
    float* d_gamma = nullptr;
    float* d_y_s = nullptr;
    float* d_y_t = nullptr;
    uint16_t* d_y16 = nullptr;
    ck(cudaMalloc((void**) &d_state_s, st * sizeof(float)), "malloc state_s");
    ck(cudaMalloc((void**) &d_state_t, st * sizeof(float)), "malloc state_t");
    ck(cudaMalloc((void**) &d_gamma, (size_t) S * sizeof(float)), "malloc gamma");

    int fails = 0;
    for (int T : cases) {
        const size_t ntok = (size_t) T, nh = ntok * C, ny = ntok * HV * S;
        std::printf("\nT = %d\n", T);
        Rng rng(0x51a7c0deull + (uint64_t) T);
        std::vector<float> h(nh), z(ny), state(st), gate(ntok * HV), beta(ntok * HV), gamma(S);
        for (size_t i = 0; i < nh; ++i) h[i] = rng.n();
        // q and k rows L2-normalized per key head, as gdn_l2_kernel leaves them
        for (size_t t = 0; t < ntok; ++t) {
            for (int qh = 0; qh < HK; ++qh) {
                for (int pass = 0; pass < 2; ++pass) {
                    float* row = h.data() + t * C + (pass ? HK * S : 0) + (size_t) qh * S;
                    double ss = 0.0;
                    for (int i = 0; i < S; ++i) ss += (double) row[i] * row[i];
                    const float inv = (float) (1.0 / std::sqrt(std::max(ss, 1e-30)));
                    for (int i = 0; i < S; ++i) row[i] *= inv;
                }
            }
        }
        for (size_t i = 0; i < ntok * HV; ++i) {
            gate[i] = std::log(0.5f + 0.499f * rng.u());   // g = exp(gate) in (0.5, 0.999)
            beta[i] = 1.0f / (1.0f + std::exp(-2.0f * rng.n()));
        }
        for (size_t i = 0; i < ny; ++i) z[i] = 0.5f * rng.n();
        for (int i = 0; i < S; ++i) gamma[i] = 1.0f + 0.1f * rng.n();
        for (size_t i = 0; i < st; ++i) state[i] = 0.1f * rng.n();

        ck(cudaMalloc((void**) &d_h, nh * sizeof(float)), "malloc h");
        ck(cudaMalloc((void**) &d_z, ny * sizeof(float)), "malloc z");
        ck(cudaMalloc((void**) &d_gate, ntok * HV * sizeof(float)), "malloc gate");
        ck(cudaMalloc((void**) &d_beta, ntok * HV * sizeof(float)), "malloc beta");
        ck(cudaMalloc((void**) &d_y_s, ny * sizeof(float)), "malloc y_s");
        ck(cudaMalloc((void**) &d_y_t, ny * sizeof(float)), "malloc y_t");
        ck(cudaMalloc((void**) &d_y16, ny * sizeof(uint16_t)), "malloc y16");
        ck(cudaMemcpyAsync(d_h, h.data(), nh * sizeof(float), cudaMemcpyHostToDevice, stream), "copy h");
        ck(cudaMemcpyAsync(d_z, z.data(), ny * sizeof(float), cudaMemcpyHostToDevice, stream), "copy z");
        ck(cudaMemcpyAsync(d_gate, gate.data(), ntok * HV * sizeof(float), cudaMemcpyHostToDevice, stream), "copy gate");
        ck(cudaMemcpyAsync(d_beta, beta.data(), ntok * HV * sizeof(float), cudaMemcpyHostToDevice, stream), "copy beta");
        ck(cudaMemcpyAsync(d_gamma, gamma.data(), (size_t) S * sizeof(float), cudaMemcpyHostToDevice, stream), "copy gamma");
        ck(cudaMemcpyAsync(d_state_s, state.data(), st * sizeof(float), cudaMemcpyHostToDevice, stream), "copy state_s");
        ck(cudaMemcpyAsync(d_state_t, state.data(), st * sizeof(float), cudaMemcpyHostToDevice, stream), "copy state_t");

        // the serial recurrence (the reference)
        for (int64_t t0 = 0; t0 < T; t0 += GSB) {
            const int64_t nt = std::min<int64_t>(GSB, T - t0);
            gdn_rec_kernel<<<HV, dim3(S, RG), 0, stream>>>(d_state_s + 0, d_h + t0 * C, d_gate + t0 * HV, d_beta + t0 * HV,
                                                           d_z + t0 * HV * S, d_gamma, eps, d_y_s + t0 * HV * S,
                                                           d_y16 + t0 * HV * S, nt, HV * S);
        }
        // the sm_75 tensor-core scan: prep + scan a super-block, then the same output norm
        const GtcScratch sc = gdn_tc_scratch();
        if (sc.ti == nullptr) { std::fprintf(stderr, "tc scratch: out of memory\n"); return 2; }
        for (int64_t t0 = 0; t0 < T; t0 += GSB) {
            const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
            gdn_tc_prep_kernel<<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, stream>>>(d_h, d_gate, d_beta,
                                                                                        sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
            gdn_tc_scan_sm75_kernel<3, 4><<<HV * 4, (GTC_CW8 / 4) * 32, kTcScanSmemSm75<4>, stream>>>(
                d_state_t, d_h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, d_y_t, t0, nch, T);
        }
        test_norm_f32<<<dim3((unsigned) T, HV), S, 0, stream>>>(d_z, d_gamma, eps, d_y_t);
        ck(cudaGetLastError(), "launch");

        std::vector<float> y_s(ny), y_t(ny), state_s(st), state_t(st);
        ck(cudaMemcpyAsync(y_s.data(), d_y_s, ny * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy y_s");
        ck(cudaMemcpyAsync(y_t.data(), d_y_t, ny * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy y_t");
        ck(cudaMemcpyAsync(state_s.data(), d_state_s, st * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy state_s");
        ck(cudaMemcpyAsync(state_t.data(), d_state_t, st * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy state_t");
        ck(cudaStreamSynchronize(stream), "sync");

        const Err ey = diff(y_s, y_t), es = diff(state_s, state_t);
        const bool ok = ey.max_rel <= 2e-3 && ey.max_abs <= 1e-2 && es.max_rel <= 2e-3 && es.max_abs <= 1e-2;
        std::printf("  output: max_abs %.3e max_rel %.3e (|ref|max %.3e) %s\n", ey.max_abs, ey.max_rel, ey.max_ref,
                    (ey.max_rel <= 2e-3 && ey.max_abs <= 1e-2) ? "PASS" : "FAIL");
        std::printf("  state:  max_abs %.3e max_rel %.3e (|ref|max %.3e) %s\n", es.max_abs, es.max_rel, es.max_ref,
                    (es.max_rel <= 2e-3 && es.max_abs <= 1e-2) ? "PASS" : "FAIL");
        std::printf("  T = %d: %s\n", T, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;

        ck(cudaFree(d_h), "free h");
        ck(cudaFree(d_z), "free z");
        ck(cudaFree(d_gate), "free gate");
        ck(cudaFree(d_beta), "free beta");
        ck(cudaFree(d_y_s), "free y_s");
        ck(cudaFree(d_y_t), "free y_t");
        ck(cudaFree(d_y16), "free y16");
        d_h = d_z = d_gate = d_beta = d_y_s = d_y_t = nullptr;
        d_y16 = nullptr;
    }
    cudaFree(d_state_s);
    cudaFree(d_state_t);
    cudaFree(d_gamma);
    cudaStreamDestroy(stream);
    std::printf("\n%s (%d of %zu lengths failed)\n", fails ? "FAIL" : "PASS", fails, cases.size());
    return fails ? 1 : 0;
}

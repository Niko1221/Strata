// metal/src/engine/msl/loop.metal - the Looped Qwen3.8-Flash-Next recurrent-core adapter (--loop-adapter) on Metal: the
// FP32 math of include/strata/kernels/loop_adapter.hpp (the CUDA fork's loop_adapter.cu kernels, same arithmetic):
// LoRA deltas on the core / coda projections, the anchor-grounded 4-stream HCWorkspaceEntry and the per-step
// HCCrossPassMixer.  Every grid is threadgroups (Window's Dispatch.grid); one threadgroup of 256 threads.
#include <metal_stdlib>
using namespace metal;

constant uint LTG = 256;   // threads a threadgroup (every kernel here)

// sum over the threadgroup's 256 threads (8 simdgroups of 32)
static float tg_sum(float v, threadgroup float* sm, uint tid) {
    v = simd_sum(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (tid & 31) < (LTG >> 5) ? sm[tid & 31] : 0.0f;   // every simdgroup sums the partials: all threads get the total
    t = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

struct LoraArgs { uint in_dim, out_dim, rank, x_stride, y_stride; };

// tmp[t, r] = sum_k x[t, k] * A[r, k]                         grid (rank, n_tok)
kernel void loop_lora_a(device const float* x [[buffer(0)]], device const float* a [[buffer(1)]], device float* tmp [[buffer(2)]],
                        constant LoraArgs& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint r = tg.x, t = tg.y;
    device const float* xr = x + (size_t) t * p.x_stride;
    device const float* ar = a + (size_t) r * p.in_dim;
    float s = 0.0f;
    for (uint k = tid; k < p.in_dim; k += LTG) s += xr[k] * ar[k];
    s = tg_sum(s, sm, tid);
    if (tid == 0) tmp[t * p.rank + r] = s;
}

// y[t, o] += sum_r tmp[t, r] * B_eff[o, r]                    grid (ceil(out / 256), n_tok)
kernel void loop_lora_b(device const float* tmp [[buffer(0)]], device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
                        constant LoraArgs& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint o = tg.x * LTG + tid, t = tg.y;
    if (o >= p.out_dim) return;
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) o * p.rank;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * p.y_stride + o] += acc;
}

struct HcArgs { uint n_embd, hc, hc_dim, rank; float eps; };

// grouped RMSNorm per (token, stream): out = x * rsqrt(mean(x^2) + eps) * w; rms[t, c] = sqrt(mean + eps) (when has_rms)
//                                                                 grid (hc, n_tok)
kernel void loop_gnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* out [[buffer(2)]],
                       device float* rms [[buffer(3)]], constant HcArgs& p [[buffer(4)]], constant uint& has_rms [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint c = tg.x, t = tg.y;
    const size_t base = ((size_t) t * p.hc + c) * p.n_embd;
    device const float* wr = w + (size_t) c * p.n_embd;
    float s = 0.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) { const float v = x[base + i]; s += v * v; }
    s = tg_sum(s, sm, tid);
    const float ms = s / (float) p.n_embd + p.eps;
    const float inv = rsqrt(ms);
    if (tid == 0 && has_rms) rms[t * p.hc + c] = sqrt(ms);
    for (uint i = tid; i < p.n_embd; i += LTG) out[base + i] = x[base + i] * inv * wr[i];
}

// tmp[t, r] = ns[t] . A[r, :hc_dim] + na[t] . A[r, hc_dim:]     grid (rank, n_tok)
kernel void loop_ws_a(device const float* ns [[buffer(0)]], device const float* na [[buffer(1)]], device const float* a [[buffer(2)]],
                      device float* tmp [[buffer(3)]], constant HcArgs& p [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint r = tg.x, t = tg.y;
    device const float* nsr = ns + (size_t) t * p.hc_dim;
    device const float* nar = na + (size_t) t * p.hc_dim;
    device const float* ar = a + (size_t) r * 2 * p.hc_dim;
    float s = 0.0f;
    for (uint k = tid; k < p.hc_dim; k += LTG) s += nsr[k] * ar[k] + nar[k] * ar[p.hc_dim + k];
    s = tg_sum(s, sm, tid);
    if (tid == 0) tmp[t * p.rank + r] = s;
}

// R[t, j] = anchor + gs[j] * (ns * rms_a[t, j / n_embd] - anchor) + gm[j] * (tmp[t] . B[j])     grid (hc_dim / 256, n_tok)
kernel void loop_ws_comb(device const float* anchor [[buffer(0)]], device const float* ns [[buffer(1)]], device const float* rms [[buffer(2)]],
                         device const float* tmp [[buffer(3)]], device const float* b [[buffer(4)]], device const float* gs [[buffer(5)]],
                         device const float* gm [[buffer(6)]], device float* R [[buffer(7)]], constant HcArgs& p [[buffer(8)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    const size_t idx = (size_t) t * p.hc_dim + j;
    const float av = anchor[idx];
    const float s_hat = ns[idx] * rms[t * p.hc + j / p.n_embd];
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) j * p.rank;
    float d = 0.0f;
    for (uint r = 0; r < p.rank; ++r) d += tr[r] * br[r];
    R[idx] = av + gs[j] * (s_hat - av) + gm[j] * d;
}

// R[t, j] = x + dk[j] * x + g[j] * (tmp[t] . B[j])   (R may be x: each thread reads its own element first)
//                                                                 grid (hc_dim / 256, n_tok)
kernel void loop_mix_comb(device const float* x [[buffer(0)]], device const float* tmp [[buffer(1)]], device const float* b [[buffer(2)]],
                          device const float* g [[buffer(3)]], device const float* dk [[buffer(4)]], device float* R [[buffer(5)]],
                          constant HcArgs& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    const size_t idx = (size_t) t * p.hc_dim + j;
    const float xv = x[idx];
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) j * p.rank;
    float d = 0.0f;
    for (uint r = 0; r < p.rank; ++r) d += tr[r] * br[r];
    R[idx] = xv + dk[j] * xv + g[j] * d;
}

// ---- strata_dual_coda_loop_v1 (the owner's Qwen4-35B-A3B-Loop.safetensors; trainer 03_train_dual_coda_loop.py) ----
// the mixer's input: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * w1[j]   (ONE RMS over hc_dim, w1 = 1 + norm)
//                                                                 grid (1, n_tok)
kernel void loop_dual_norm(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]], device const float* w1 [[buffer(2)]],
                           device float* dn [[buffer(3)]], constant HcArgs& p [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint t = tg.y;
    const size_t base = (size_t) t * p.hc_dim;
    float s = 0.0f;
    for (uint k = tid; k < p.hc_dim; k += LTG) { const float d = m[base + k] - x[base + k]; s += d * d; }
    s = tg_sum(s, sm, tid);
    const float inv = rsqrt(s / (float) p.hc_dim + p.eps);
    for (uint k = tid; k < p.hc_dim; k += LTG) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

// v[i] = silu(v[i])                                                grid (ceil(n / 256))
kernel void loop_silu(device float* v [[buffer(0)]], constant uint& n [[buffer(1)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg * LTG + tid;
    if (i < n) { const float a = v[i]; v[i] = a / (1.0f + exp(-a)); }
}

// y[t, o] += s_t * sum_r tmp[t, r] * B_eff[o, r], s_t = (flag[t] > 0.5 ? cd : 1)  (the coda LoRA after </think>)
//                                                                 grid (ceil(out / 256), n_tok)
kernel void loop_lora_b_gated(device const float* tmp [[buffer(0)]], device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
                              constant LoraArgs& p [[buffer(3)]], device const float* flag [[buffer(4)]], constant float& cd [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint o = tg.x * LTG + tid, t = tg.y;
    if (o >= p.out_dim) return;
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) o * p.rank;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * p.y_stride + o] += acc * (flag[t] > 0.5f ? cd : 1.0f);
}

// dst[i] = src[i]                                                  grid (ceil(n / 256))
kernel void loop_copy(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg * LTG + tid;
    if (i < n) dst[i] = src[i];
}

// ---- delta_rms_match (Looped-Qwen4-35B-A3B v4 contract, jasontitus/loopedqwen-next docs/SUSHI_QWEN4_35B.md section 3) ----
// acc[t, j] = sum_r tmp[t, r] * B[j, r]                            grid (ceil(hc_dim / 256), n_tok)
kernel void loop_proj_b(device const float* tmp [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]],
                        constant LoraArgs& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint o = tg.x * LTG + tid, t = tg.y;
    if (o >= p.out_dim) return;
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) o * p.rank;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) acc += tr[r] * br[r];
    out[(size_t) t * p.y_stride + o] = acc;
}

// per (stream c, token t): s = rms_target / sqrt(mean(acc^2) + eps), then
//   mode 0 (entry):  R = base + g1 * (ns * rms[t, c] - base) + g2 * acc * s      rms_target = rms[t, c] (the anchor's)
//   mode 1 (mixer):  R = base + g2 * base + g1 * acc * s                         rms_target = sqrt(mean(base^2) + eps); R may be base
//                                                                 grid (hc, n_tok)
kernel void loop_rm_comb(device const float* base [[buffer(0)]], device const float* ns [[buffer(1)]], device const float* rms [[buffer(2)]],
                         device const float* acc [[buffer(3)]], device const float* g1 [[buffer(4)]], device const float* g2 [[buffer(5)]],
                         device float* R [[buffer(6)]], constant HcArgs& p [[buffer(7)]], constant uint& mode [[buffer(8)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint c = tg.x, t = tg.y;
    const size_t row = (size_t) t * p.hc_dim + (size_t) c * p.n_embd;
    const uint j0 = c * p.n_embd;
    float sa = 0.0f, sb = 0.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) { const float v = acc[row + i]; sa += v * v; if (mode == 1) { const float x = base[row + i]; sb += x * x; } }
    sa = tg_sum(sa, sm, tid);
    if (mode == 1) sb = tg_sum(sb, sm, tid);
    const float r_acc = sqrt(sa / (float) p.n_embd + p.eps);
    const float r_tgt = mode == 1 ? sqrt(sb / (float) p.n_embd + p.eps) : rms[t * p.hc + c];
    const float s = r_acc > 0.0f ? r_tgt / r_acc : 1.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) {
        const float bv = base[row + i], d = acc[row + i] * s;
        R[row + i] = mode == 1 ? bv + g2[j0 + i] * bv + g1[j0 + i] * d
                               : bv + g1[j0 + i] * (ns[row + i] * rms[t * p.hc + c] - bv) + g2[j0 + i] * d;
    }
}

// --loop-pullback: R[t, j] += c[j / n_embd] * (R[t, j] - m[t, j])     grid (ceil(hc_dim / 256), n_tok)
struct PullC { float c[4]; };
kernel void loop_pullback(device float* R [[buffer(0)]], device const float* m [[buffer(1)]], constant HcArgs& p [[buffer(2)]],
                          constant PullC& k [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    const size_t idx = (size_t) t * p.hc_dim + j;
    const float v = R[idx];
    R[idx] = v + k.c[j / p.n_embd] * (v - m[idx]);
}

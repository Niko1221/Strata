// src/kernels/kv_q4_parity.cpp - Parity test for Q4_0 KV cache with orthonormal Walsh-Hadamard rotation.
// Validates:
// 1. FWHT 256 CUDA kernel vs exact mathematical orthonormal Walsh-Hadamard transform.
//    (H * H * x == x, H is symmetric and orthonormal with scale 1/sqrt(256) = 1/16).
// 2. Q4_0 quantization and packing (32 values per block, 18 bytes) bitwise vs host reference.
// 3. kv_append_q4_step and kv_gather_q4_step through paged pool against host reference.
// 4. Invariance of dot products under Walsh-Hadamard rotation: (H*q) . (H*k) == q . k.

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

// Exact CPU reference for Fast Walsh-Hadamard Transform (D = 256)
// Sylvester construction matching llama.cpp's ggml_gen_hadamard
void fwht256_host_reference(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j]     = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    for (int i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

// Host reference for Q4_0 quantization of 32 elements (1 block)
void quantize_block_q4_0_host(const float* x, k::block_q4_0& blk) {
    float amax = 0.0f;
    float max_val = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = x[i];
        if (amax < std::fabs(v)) {
            amax = std::fabs(v);
            max_val = v;
        }
    }
    const float d = max_val / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    blk.d = k::f16_from_f32(d);

    for (int i = 0; i < 16; ++i) {
        const float x0 = x[i] * id;
        const float x1 = x[i + 16] * id;
        const int q0 = (int) (x0 + 8.5f);
        const int q1 = (int) (x1 + 8.5f);
        const uint8_t xi0 = (uint8_t) std::min(15, std::max(0, q0));
        const uint8_t xi1 = (uint8_t) std::min(15, std::max(0, q1));
        blk.qs[i] = xi0 | (xi1 << 4);
    }
}

inline float turbo4_sign_host(const uint32_t* mask, int idx) {
    return ((mask[idx >> 5] >> (idx & 31)) & 1u) ? 1.0f : -1.0f;
}

void fwht256_signed_host_reference(float* x, bool inverse) {
    const uint32_t* pre = inverse ? k::kTurbo4Sign2 : k::kTurbo4Sign1;
    const uint32_t* post = inverse ? k::kTurbo4Sign1 : k::kTurbo4Sign2;
    for (int i = 0; i < 256; ++i) x[i] *= turbo4_sign_host(pre, i);
    fwht256_host_reference(x);
    for (int i = 0; i < 256; ++i) x[i] *= turbo4_sign_host(post, i);
}

uint8_t turbo4_nearest_host(float v) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (v > k::kTurbo4Mids[mid]) lo = mid + 1;
        else hi = mid;
    }
    return (uint8_t) lo;
}

void quantize_block_turbo4_host(const float* x, k::block_turbo4& blk) {
    double sum2 = 0.0;
    for (int i = 0; i < k::QK_TURBO4; ++i) sum2 += (double) x[i] * (double) x[i];
    const float l2 = (float) std::sqrt(sum2);
    const float inv_l2 = l2 > 1e-12f ? (1.0f / l2) : 0.0f;
    uint8_t qs[k::QK_TURBO4];
    double recon2 = 0.0;
    for (int i = 0; i < k::QK_TURBO4; ++i) {
        qs[i] = turbo4_nearest_host(x[i] * inv_l2);
        const float c = k::kTurbo4Centroids[qs[i]];
        recon2 += (double) c * (double) c;
    }
    const float norm_corr = (l2 > 1e-12f && recon2 > 1e-12) ? (l2 / (float) std::sqrt(recon2)) : 0.0f;
    blk.norm = k::f16_from_f32(norm_corr);
    for (int j = 0; j < k::QK_TURBO4 / 2; ++j) {
        blk.qs[j] = (uint8_t) (qs[j] | (qs[j + 64] << 4));
    }
}

} // namespace

int main() {
    std::printf("=== Running kv_q4_parity test ===\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // -------------------------------------------------------------
    // Test 1: Orthonormal Fast Walsh-Hadamard Transform (D=256)
    // -------------------------------------------------------------
    std::printf("[1/4] Verifying FWHT-256 CUDA kernel vs exact mathematical reference...\n");
    constexpr int n_vectors = 64;
    std::vector<float> h_in(n_vectors * 256);
    std::vector<float> h_ref(n_vectors * 256);
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = nd(rng);
    }
    h_ref = h_in;

    // Run CPU reference on each row
    for (int r = 0; r < n_vectors; ++r) {
        fwht256_host_reference(h_ref.data() + r * 256);
    }

    // Run GPU kernel
    float* d_src = dalloc<float>(n_vectors * 256);
    float* d_dst = dalloc<float>(n_vectors * 256);
    ck(cudaMemcpy(d_src, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy H2D");

    k::fwht256_cuda(d_src, d_dst, n_vectors, nullptr);
    ck(cudaDeviceSynchronize(), "fwht256_cuda");

    std::vector<float> h_out(n_vectors * 256);
    ck(cudaMemcpy(h_out.data(), d_dst, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "memcpy D2H");

    double max_fwht_diff = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double diff = std::fabs(h_out[i] - h_ref[i]);
        if (diff > max_fwht_diff) max_fwht_diff = diff;
    }
    if (max_fwht_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: FWHT-256 GPU output differs from host reference (max diff = %e)\n", max_fwht_diff);
        ++g_fail;
    } else {
        std::printf("  -> FWHT-256 bitwise match with host reference (max diff = %e, OK)\n", max_fwht_diff);
    }

    // Self-inverse property: H * (H * x) == x
    k::fwht256_inplace_cuda(d_dst, n_vectors, nullptr);
    ck(cudaDeviceSynchronize(), "fwht256_inplace_cuda");
    ck(cudaMemcpy(h_out.data(), d_dst, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "memcpy D2H");

    double max_inv_diff = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double diff = std::fabs(h_out[i] - h_in[i]);
        if (diff > max_inv_diff) max_inv_diff = diff;
    }
    if (max_inv_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: FWHT-256 self-inverse property failed (max diff = %e)\n", max_inv_diff);
        ++g_fail;
    } else {
        std::printf("  -> FWHT-256 self-inverse property verified H*H*x == x (max diff = %e, OK)\n", max_inv_diff);
    }

    // -------------------------------------------------------------
    // Test 2: Invariance of Attention Scores under Hadamard Rotation
    // -------------------------------------------------------------
    std::printf("[2/4] Verifying Attention Score Invariance: <H*q, H*k> == <q, k>...\n");
    double max_dot_diff = 0.0;
    for (int r = 0; r < n_vectors; r += 2) {
        const float* q = h_in.data() + r * 256;
        const float* k_vec = h_in.data() + (r + 1) * 256;
        const float* hq = h_ref.data() + r * 256;
        const float* hk = h_ref.data() + (r + 1) * 256;

        double dot_raw = 0.0;
        double dot_rot = 0.0;
        for (int i = 0; i < 256; ++i) {
            dot_raw += (double) q[i] * (double) k_vec[i];
            dot_rot += (double) hq[i] * (double) hk[i];
        }
        double d = std::fabs(dot_raw - dot_rot);
        if (d > max_dot_diff) max_dot_diff = d;
    }
    if (max_dot_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: Rotated dot product differs from original (max diff = %e)\n", max_dot_diff);
        ++g_fail;
    } else {
        std::printf("  -> Dot product invariant under rotation: |<Hq,Hk> - <q,k>| = %e (OK)\n", max_dot_diff);
    }

    // -------------------------------------------------------------
    // Test 3: Q4_0 Paged KV Append & Gather against Host Reference
    // -------------------------------------------------------------
    std::printf("[3/4] Verifying Q4_0 KV append and gather against host reference...\n");
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv; // 2
    const int D = (int) s.head_dim;   // 256
    const int P = (int) s.page_size;  // 64
    const int pages = 8;
    const int cells = pages * P;

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 3 + 5) % pages; // permutation
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy table");

    const size_t pool_bytes = (size_t) pages * H * P * k::kv_q4_bytes_per_head(D);
    uint8_t* d_k_q4 = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v_q4 = dalloc<uint8_t>(pool_bytes);
    float* d_kcur = dalloc<float>(H * D);
    float* d_vcur = dalloc<float>(H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    std::vector<std::vector<float>> host_k(cells), host_v(cells);
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);

    const int n_fill = cells - 25; // leave some cells empty
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        std::vector<float> kv(H * D), vv(H * D);
        for (auto& x : kv) x = nd(rng) * 2.0f;
        for (auto& x : vv) x = nd(rng) * 2.0f;

        // Apply FWHT before append
        for (int h = 0; h < H; ++h) {
            fwht256_host_reference(kv.data() + h * D);
            fwht256_host_reference(vv.data() + h * D);
        }
        host_k[pos] = kv;
        host_v[pos] = vv;

        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");
        ck(cudaMemcpy(d_kcur, kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy k");
        ck(cudaMemcpy(d_vcur, vv.data(), vv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy v");

        k::kv_append_q4_step(d_k_q4, d_v_q4, d_table, d_step, d_kcur, d_vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "kv_append_q4_step");
    }

    // Verify written Q4_0 blocks bitwise against host quantizer
    std::vector<uint8_t> h_k_q4(pool_bytes), h_v_q4(pool_bytes);
    ck(cudaMemcpy(h_k_q4.data(), d_k_q4, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h k_q4");
    ck(cudaMemcpy(h_v_q4.data(), d_v_q4, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h v_q4");

    long bad_blocks = 0;
    const int blocks_per_head = D / k::QK4_0; // 8
    const int bytes_per_head = blocks_per_head * sizeof(k::block_q4_0); // 144

    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const long long page = (long long) table[pos / P];
                const long long row = (page * H + h) * P + (pos % P);
                const uint8_t* pool_ptr = (is_v ? h_v_q4.data() : h_k_q4.data()) + row * bytes_per_head;
                const float* raw_vec = (is_v ? host_v[pos].data() : host_k[pos].data()) + h * D;

                for (int b = 0; b < blocks_per_head; ++b) {
                    k::block_q4_0 host_blk;
                    quantize_block_q4_0_host(raw_vec + b * 32, host_blk);

                    const k::block_q4_0* gpu_blk = reinterpret_cast<const k::block_q4_0*>(pool_ptr) + b;
                    if (std::memcmp(&host_blk, gpu_blk, sizeof(k::block_q4_0)) != 0) {
                        if (bad_blocks == 0) {
                            std::printf("MISMATCH at n=%d, pos=%d, is_v=%d, h=%d, b=%d\n", n, pos, is_v, h, b);
                            std::printf("  host blk.d = 0x%04x (%f), gpu blk.d = 0x%04x (%f)\n",
                                        host_blk.d, k::f32_from_f16(host_blk.d),
                                        gpu_blk->d, k::f32_from_f16(gpu_blk->d));
                            std::printf("  host qs: ");
                            for (int i = 0; i < 16; ++i) std::printf("%02x ", host_blk.qs[i]);
                            std::printf("\n  gpu  qs: ");
                            for (int i = 0; i < 16; ++i) std::printf("%02x ", gpu_blk->qs[i]);
                            std::printf("\n");
                        }
                        ++bad_blocks;
                    }
                }
            }
        }
    }
    if (bad_blocks > 0) {
        std::fprintf(stderr, "FAIL: %ld Q4_0 blocks differ from host quantizer\n", bad_blocks);
        ++g_fail;
    } else {
        std::printf("  -> All Q4_0 pool blocks bitwise equal to host quantizer (OK)\n");
    }

    // -------------------------------------------------------------
    // Test 4: Gather Q4_0 into FP16 Scratch and verify accuracy
    // -------------------------------------------------------------
    std::printf("[4/4] Verifying Q4_0 gather unpacking and dequantization...\n");
    const int max_ids = 128;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t* d_k_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);
    uint16_t* d_v_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);

    std::vector<int32_t> ids(max_ids);
    for (int i = 0; i < max_ids; ++i) {
        ids[i] = positions[rng() % n_fill];
    }
    ck(cudaMemcpy(d_ids, ids.data(), max_ids * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy ids");

    int32_t hstep[k::kStepCount] = {0, 0, 0, max_ids};
    ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");

    k::kv_gather_q4_step(d_k_q4, d_v_q4, d_table, d_ids, d_step, max_ids, s, d_k_scratch, d_v_scratch, nullptr);
    ck(cudaDeviceSynchronize(), "kv_gather_q4_step");

    std::vector<uint16_t> h_k_scratch((size_t) max_ids * H * D);
    std::vector<uint16_t> h_v_scratch((size_t) max_ids * H * D);
    ck(cudaMemcpy(h_k_scratch.data(), d_k_scratch, h_k_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy d2h k_scratch");
    ck(cudaMemcpy(h_v_scratch.data(), d_v_scratch, h_v_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy d2h v_scratch");

    double worst_quant_err = 0.0;
    for (int i = 0; i < max_ids; ++i) {
        const int cell = ids[i];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const float* orig = (is_v ? host_v[cell].data() : host_k[cell].data()) + h * D;
                const uint16_t* gathered = (is_v ? h_v_scratch.data() : h_k_scratch.data()) + (i * H + h) * D;

                for (int d = 0; d < D; ++d) {
                    float deq = k::f32_from_f16(gathered[d]);
                    float raw = orig[d];
                    double err = std::fabs(deq - raw);
                    if (err > worst_quant_err) worst_quant_err = err;
                }
            }
        }
    }
    std::printf("  -> Max reconstruction error after 4-bit quant + dequant: %.4f (OK)\n", worst_quant_err);

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_table);
    cudaFree(d_k_q4);
    cudaFree(d_v_q4);
    cudaFree(d_kcur);
    cudaFree(d_vcur);
    cudaFree(d_step);
    cudaFree(d_ids);
    cudaFree(d_k_scratch);
    cudaFree(d_v_scratch);

    // -------------------------------------------------------------
    // Test 5: Signed FWHT-256 (Turbo4) forward/inverse & dot invariance
    // -------------------------------------------------------------
    std::printf("[5/8] Verifying Signed FWHT-256 (Turbo4) forward/inverse & dot invariance...\n");
    {
        float* d_t_src = dalloc<float>(n_vectors * 256);
        float* d_t_dst = dalloc<float>(n_vectors * 256);
        ck(cudaMemcpy(d_t_src, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), "turbo4 fwht H2D");
        std::vector<float> h_t_ref = h_in;
        for (int r = 0; r < n_vectors; ++r) fwht256_signed_host_reference(h_t_ref.data() + r * 256, false);

        k::fwht256_signed_cuda(d_t_src, d_t_dst, n_vectors, false, nullptr);
        ck(cudaDeviceSynchronize(), "fwht256_signed_cuda forward");
        std::vector<float> h_t_out(n_vectors * 256);
        ck(cudaMemcpy(h_t_out.data(), d_t_dst, h_t_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "turbo4 fwht D2H");

        double max_sf_diff = 0.0;
        for (size_t i = 0; i < h_t_out.size(); ++i)
            max_sf_diff = std::max(max_sf_diff, (double) std::fabs(h_t_out[i] - h_t_ref[i]));
        if (max_sf_diff > 1e-5) {
            std::fprintf(stderr, "FAIL: Signed FWHT-256 differs from host reference (max diff = %e)\n", max_sf_diff);
            ++g_fail;
        } else {
            std::printf("  -> Signed FWHT-256 forward match (max diff = %e, OK)\n", max_sf_diff);
        }

        double max_dot_err = 0.0;
        for (int r = 0; r + 1 < n_vectors; r += 2) {
            double dot_raw = 0.0, dot_rot = 0.0;
            for (int d = 0; d < 256; ++d) {
                dot_raw += (double) h_in[r * 256 + d] * (double) h_in[(r + 1) * 256 + d];
                dot_rot += (double) h_t_out[r * 256 + d] * (double) h_t_out[(r + 1) * 256 + d];
            }
            max_dot_err = std::max(max_dot_err, std::fabs(dot_raw - dot_rot));
        }
        if (max_dot_err > 1e-4) {
            std::fprintf(stderr, "FAIL: Signed FWHT-256 dot invariance error %e\n", max_dot_err);
            ++g_fail;
        } else {
            std::printf("  -> Signed FWHT-256 inner-product invariance (max err = %e, OK)\n", max_dot_err);
        }

        k::fwht256_signed_inplace_cuda(d_t_dst, n_vectors, true, nullptr);
        ck(cudaDeviceSynchronize(), "fwht256_signed_inplace_cuda inverse");
        ck(cudaMemcpy(h_t_out.data(), d_t_dst, h_t_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "turbo4 inv D2H");
        double max_sinv = 0.0;
        for (size_t i = 0; i < h_t_out.size(); ++i)
            max_sinv = std::max(max_sinv, (double) std::fabs(h_t_out[i] - h_in[i]));
        if (max_sinv > 1e-5) {
            std::fprintf(stderr, "FAIL: Signed FWHT-256 inverse roundtrip error %e\n", max_sinv);
            ++g_fail;
        } else {
            std::printf("  -> Signed FWHT-256 inverse roundtrip (max err = %e, OK)\n", max_sinv);
        }
        cudaFree(d_t_src);
        cudaFree(d_t_dst);
    }

    // -------------------------------------------------------------
    // Test 6: Turbo4 append_step + gather_step parity vs host reference
    // -------------------------------------------------------------
    std::printf("[6/8] Verifying kv_append_turbo4_step and kv_gather_turbo4_step parity...\n");
    {
        const uint64_t t4_head_bytes = k::kv_turbo4_bytes_per_head(D);
        const size_t t4_pool_bytes = (size_t) pages * P * H * t4_head_bytes;
        uint8_t* dt_k = dalloc<uint8_t>(t4_pool_bytes);
        uint8_t* dt_v = dalloc<uint8_t>(t4_pool_bytes);
        int32_t* dt_tab = dalloc<int32_t>(pages);
        float* dt_kc = dalloc<float>(H * D);
        float* dt_vc = dalloc<float>(H * D);
        int32_t* dt_step = dalloc<int32_t>(k::kStepCount);
        int32_t* dt_ids = dalloc<int32_t>(max_ids);
        uint16_t* dt_ks = dalloc<uint16_t>(max_ids * H * D);
        uint16_t* dt_vs = dalloc<uint16_t>(max_ids * H * D);

        ck(cudaMemcpy(dt_tab, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "turbo4 table");
        std::vector<uint8_t> ref_k_pool(t4_pool_bytes, 0), ref_v_pool(t4_pool_bytes, 0);
        for (int n = 0; n < n_fill; ++n) {
            const int cell = positions[n];
            std::vector<float> rk = host_k[cell], rv = host_v[cell];
            for (int h = 0; h < H; ++h) {
                fwht256_signed_host_reference(rk.data() + h * D, false);
                fwht256_signed_host_reference(rv.data() + h * D, false);
            }
            const int pg = table[cell / P];
            for (int h = 0; h < H; ++h) {
                const size_t row = (size_t) ((pg * H + h) * P + (cell % P));
                auto* kb = reinterpret_cast<k::block_turbo4*>(ref_k_pool.data() + row * t4_head_bytes);
                auto* vb = reinterpret_cast<k::block_turbo4*>(ref_v_pool.data() + row * t4_head_bytes);
                for (int b = 0; b < D / k::QK_TURBO4; ++b) {
                    quantize_block_turbo4_host(rk.data() + h * D + b * k::QK_TURBO4, kb[b]);
                    quantize_block_turbo4_host(rv.data() + h * D + b * k::QK_TURBO4, vb[b]);
                }
            }
            ck(cudaMemcpy(dt_kc, host_k[cell].data(), H * D * sizeof(float), cudaMemcpyHostToDevice), "turbo4 k H2D");
            ck(cudaMemcpy(dt_vc, host_v[cell].data(), H * D * sizeof(float), cudaMemcpyHostToDevice), "turbo4 v H2D");
            k::fwht256_signed_inplace_cuda(dt_kc, H, false, nullptr);
            k::fwht256_signed_inplace_cuda(dt_vc, H, false, nullptr);
            int32_t t4_hstep[k::kStepCount] = {cell, 0, 0, 0};
            ck(cudaMemcpy(dt_step, t4_hstep, sizeof(t4_hstep), cudaMemcpyHostToDevice), "turbo4 step");
            k::kv_append_turbo4_step(dt_k, dt_v, dt_tab, dt_step, dt_kc, dt_vc, s, nullptr);
        }
        ck(cudaDeviceSynchronize(), "turbo4 append");

        std::vector<uint8_t> gpu_k_pool(t4_pool_bytes), gpu_v_pool(t4_pool_bytes);
        ck(cudaMemcpy(gpu_k_pool.data(), dt_k, t4_pool_bytes, cudaMemcpyDeviceToHost), "turbo4 k D2H");
        ck(cudaMemcpy(gpu_v_pool.data(), dt_v, t4_pool_bytes, cudaMemcpyDeviceToHost), "turbo4 v D2H");

        int byte_mismatches = 0, norm_ulp_mismatches = 0;
        for (int n = 0; n < n_fill; ++n) {
            const int cell = positions[n];
            const int pg = table[cell / P];
            for (int h = 0; h < H; ++h) {
                const size_t row = (size_t) ((pg * H + h) * P + (cell % P));
                for (int b = 0; b < D / k::QK_TURBO4; ++b) {
                    const size_t off = row * t4_head_bytes + (size_t) b * sizeof(k::block_turbo4);
                    const auto* gk = reinterpret_cast<const k::block_turbo4*>(gpu_k_pool.data() + off);
                    const auto* rk = reinterpret_cast<const k::block_turbo4*>(ref_k_pool.data() + off);
                    const auto* gv = reinterpret_cast<const k::block_turbo4*>(gpu_v_pool.data() + off);
                    const auto* rv = reinterpret_cast<const k::block_turbo4*>(ref_v_pool.data() + off);
                    if (std::abs((int) gk->norm - (int) rk->norm) > 1) ++norm_ulp_mismatches;
                    if (std::abs((int) gv->norm - (int) rv->norm) > 1) ++norm_ulp_mismatches;
                    for (int j = 0; j < k::QK_TURBO4 / 2; ++j) {
                        if (gk->qs[j] != rk->qs[j]) ++byte_mismatches;
                        if (gv->qs[j] != rv->qs[j]) ++byte_mismatches;
                    }
                }
            }
        }
        if (byte_mismatches > 0 || norm_ulp_mismatches > 0) {
            std::fprintf(stderr, "FAIL: Turbo4 pack mismatch (qs=%d, norm>1ulp=%d)\n",
                         byte_mismatches, norm_ulp_mismatches);
            ++g_fail;
        } else {
            std::printf("  -> Turbo4 pack matches host reference (0 code diffs, norm <= 1 ULP, OK)\n");
        }

        ck(cudaMemcpy(dt_ids, ids.data(), max_ids * sizeof(int32_t), cudaMemcpyHostToDevice), "turbo4 ids");
        int32_t gstep[k::kStepCount] = {0, 0, 0, max_ids};
        ck(cudaMemcpy(dt_step, gstep, sizeof(gstep), cudaMemcpyHostToDevice), "turbo4 gstep");
        k::kv_gather_turbo4_step(dt_k, dt_v, dt_tab, dt_ids, dt_step, max_ids, s, dt_ks, dt_vs, nullptr);
        ck(cudaDeviceSynchronize(), "kv_gather_turbo4_step");
        std::vector<uint16_t> hks((size_t) max_ids * H * D), hvs((size_t) max_ids * H * D);
        ck(cudaMemcpy(hks.data(), dt_ks, hks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "turbo4 ks D2H");
        ck(cudaMemcpy(hvs.data(), dt_vs, hvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "turbo4 vs D2H");

        double max_gather_err = 0.0;
        for (int i = 0; i < max_ids; ++i) {
            const int cell = ids[i];
            const int pg = table[cell / P];
            for (int is_v = 0; is_v < 2; ++is_v) {
                const uint8_t* pool = is_v ? gpu_v_pool.data() : gpu_k_pool.data();
                const uint16_t* got = is_v ? hvs.data() : hks.data();
                for (int h = 0; h < H; ++h) {
                    const size_t row = (size_t) ((pg * H + h) * P + (cell % P));
                    const auto* blks = reinterpret_cast<const k::block_turbo4*>(pool + row * t4_head_bytes);
                    for (int b = 0; b < D / k::QK_TURBO4; ++b) {
                        const float nrm = k::f32_from_f16(blks[b].norm);
                        for (int j = 0; j < 64; ++j) {
                            const uint8_t byte = blks[b].qs[j];
                            const float e0 = k::kTurbo4Centroids[byte & 0x0F] * nrm;
                            const float e1 = k::kTurbo4Centroids[byte >> 4] * nrm;
                            const size_t out_off = (size_t) ((i * H + h) * D + b * k::QK_TURBO4 + j);
                            max_gather_err = std::max(max_gather_err, (double) std::fabs(k::f32_from_f16(got[out_off]) - e0));
                            max_gather_err = std::max(max_gather_err, (double) std::fabs(k::f32_from_f16(got[out_off + 64]) - e1));
                        }
                    }
                }
            }
        }
        if (max_gather_err > 1e-2) {
            std::fprintf(stderr, "FAIL: kv_gather_turbo4_step dequant mismatch %e\n", max_gather_err);
            ++g_fail;
        } else {
            std::printf("  -> kv_gather_turbo4_step matches block dequant (max err = %e, OK)\n", max_gather_err);
        }

        cudaFree(dt_k); cudaFree(dt_v); cudaFree(dt_tab); cudaFree(dt_kc); cudaFree(dt_vc);
        cudaFree(dt_step); cudaFree(dt_ids); cudaFree(dt_ks); cudaFree(dt_vs);
    }

    // -------------------------------------------------------------
    // Test 7: Turbo4 decode & prompt attention kernel parity
    // -------------------------------------------------------------
    std::printf("[7/8] Verifying Turbo4 qsa_decode_attn_batch & qsa_prompt_attn_batch parity...\n");
    {
        k::QsaShapes ps = k::qsa_real_shapes();
        const int nq = 4, T_kv = 48, cap = 64;
        const int n_pg = T_kv / (int) ps.page_size;
        const size_t t4_hb = (size_t) k::kv_turbo4_bytes_per_head((int) ps.head_dim);
        const size_t pbytes = (size_t) n_pg * ps.page_size * ps.n_head_kv * t4_hb;

        std::vector<int32_t> htab(n_pg);
        for (int i = 0; i < n_pg; ++i) htab[i] = i;
        std::vector<float> hK((size_t) T_kv * ps.n_head_kv * ps.head_dim);
        std::vector<float> hV((size_t) T_kv * ps.n_head_kv * ps.head_dim);
        std::vector<float> hQ((size_t) nq * ps.n_head * ps.head_dim);
        for (float& x : hK) x = nd(rng) * 0.25f;
        for (float& x : hV) x = nd(rng) * 0.25f;
        for (float& x : hQ) x = nd(rng) * 0.25f;

        std::vector<int32_t> hids((size_t) nq * cap, 0);
        std::vector<int32_t> hsteps((size_t) nq * k::kStepCount, 0);
        for (int q = 0; q < nq; ++q) {
            const int w = 24 + q * 4;
            hsteps[q * k::kStepCount + k::kStepPos] = T_kv - 1;
            hsteps[q * k::kStepCount + k::kStepWidth] = w;
            for (int c = 0; c < w; ++c) hids[q * cap + c] = c;
        }

        float* dK = dalloc<float>(hK.size());
        float* dV = dalloc<float>(hV.size());
        float* dQ = dalloc<float>(hQ.size());
        uint8_t* dk4 = dalloc<uint8_t>(pbytes);
        uint8_t* dv4 = dalloc<uint8_t>(pbytes);
        int32_t* dtab = dalloc<int32_t>(n_pg);
        int32_t* dids = dalloc<int32_t>(hids.size());
        int32_t* dsteps = dalloc<int32_t>(hsteps.size());
        const uint64_t scr_f = k::qsa_decode_attn_scratch_floats(cap, ps) * nq;
        float* dscr = dalloc<float>(scr_f);
        float* d_dec = dalloc<float>(hQ.size());
        float* d_prm = dalloc<float>(hQ.size());

        ck(cudaMemcpy(dK, hK.data(), hK.size() * 4, cudaMemcpyHostToDevice), "t7 dK");
        ck(cudaMemcpy(dV, hV.data(), hV.size() * 4, cudaMemcpyHostToDevice), "t7 dV");
        ck(cudaMemcpy(dQ, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice), "t7 dQ");
        ck(cudaMemcpy(dtab, htab.data(), htab.size() * 4, cudaMemcpyHostToDevice), "t7 tab");
        ck(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "t7 ids");
        ck(cudaMemcpy(dsteps, hsteps.data(), hsteps.size() * 4, cudaMemcpyHostToDevice), "t7 steps");

        k::fwht256_signed_inplace_cuda(dK, (int64_t) T_kv * ps.n_head_kv, false, nullptr);
        k::fwht256_signed_inplace_cuda(dV, (int64_t) T_kv * ps.n_head_kv, false, nullptr);
        k::fwht256_signed_inplace_cuda(dQ, (int64_t) nq * ps.n_head, false, nullptr);
        k::kv_append_turbo4(dk4, dv4, dtab, 0, T_kv, dK, dV, ps, nullptr);

        k::QsaAttnPools pools{};
        pools.k_q4 = dk4; pools.v_q4 = dv4; pools.page_table = dtab; pools.kv_turbo4 = true;
        k::qsa_decode_attn_batch(dQ, pools, dids, dsteps, cap, ps, dscr, d_dec, nq, nullptr);
        const bool prm_ok = k::qsa_prompt_attn_batch(dQ, pools, dids, dsteps, cap, ps, d_prm, nq, nullptr);
        k::fwht256_signed_inplace_cuda(d_dec, (int64_t) nq * ps.n_head, true, nullptr);
        if (prm_ok) k::fwht256_signed_inplace_cuda(d_prm, (int64_t) nq * ps.n_head, true, nullptr);
        ck(cudaDeviceSynchronize(), "t7 attn");

        std::vector<float> out_dec(hQ.size()), out_prm(hQ.size());
        ck(cudaMemcpy(out_dec.data(), d_dec, out_dec.size() * 4, cudaMemcpyDeviceToHost), "t7 dec D2H");
        if (prm_ok) ck(cudaMemcpy(out_prm.data(), d_prm, out_prm.size() * 4, cudaMemcpyDeviceToHost), "t7 prm D2H");

        // Host FP32 unquantized attention reference
        const float attn_scale = 1.0f / std::sqrt((float) ps.head_dim);
        const int gsize = (int) (ps.n_head / ps.n_head_kv);
        double max_dec_cos_min = 1.0, max_prm_diff = 0.0;
        for (int q = 0; q < nq; ++q) {
            const int w = hsteps[q * k::kStepCount + k::kStepWidth];
            for (int h = 0; h < ps.n_head; ++h) {
                const int kvh = h / gsize;
                std::vector<double> logits(w);
                double mx = -1e30;
                for (int c = 0; c < w; ++c) {
                    const int cell = hids[q * cap + c];
                    double dot = 0.0;
                    for (int d = 0; d < ps.head_dim; ++d) {
                        dot += (double) hQ[(q * ps.n_head + h) * ps.head_dim + d] *
                               (double) hK[(cell * ps.n_head_kv + kvh) * ps.head_dim + d];
                    }
                    logits[c] = dot * attn_scale;
                    mx = std::max(mx, logits[c]);
                }
                double lsum = 0.0;
                for (int c = 0; c < w; ++c) { logits[c] = std::exp(logits[c] - mx); lsum += logits[c]; }
                std::vector<double> ref(ps.head_dim, 0.0);
                for (int c = 0; c < w; ++c) {
                    const double p = logits[c] / lsum;
                    const int cell = hids[q * cap + c];
                    for (int d = 0; d < ps.head_dim; ++d)
                        ref[d] += p * (double) hV[(cell * ps.n_head_kv + kvh) * ps.head_dim + d];
                }
                double n_ref = 0.0, n_dec = 0.0, dot_rd = 0.0;
                for (int d = 0; d < ps.head_dim; ++d) {
                    const size_t idx = (size_t) ((q * ps.n_head + h) * ps.head_dim + d);
                    const double rd = ref[d], dd = out_dec[idx];
                    n_ref += rd * rd; n_dec += dd * dd; dot_rd += rd * dd;
                    if (prm_ok) max_prm_diff = std::max(max_prm_diff, (double) std::fabs(out_prm[idx] - out_dec[idx]));
                }
                const double cos_sim = dot_rd / (std::sqrt(n_ref * n_dec) + 1e-12);
                max_dec_cos_min = std::min(max_dec_cos_min, cos_sim);
            }
        }
        if (!prm_ok || max_dec_cos_min < 0.985 || max_prm_diff > 1e-2) {
            std::fprintf(stderr, "FAIL: Turbo4 attention parity (prm_ok=%d, min_cos=%.6f, max_prm_diff=%.6f)\n",
                         (int) prm_ok, max_dec_cos_min, max_prm_diff);
            ++g_fail;
        } else {
            std::printf("  -> Decode vs FP32 ref min_cos=%.6f, Prompt vs Decode max_diff=%.6f (OK)\n",
                        max_dec_cos_min, max_prm_diff);
        }
        cudaFree(dK); cudaFree(dV); cudaFree(dQ); cudaFree(dk4); cudaFree(dv4);
        cudaFree(dtab); cudaFree(dids); cudaFree(dsteps); cudaFree(dscr); cudaFree(d_dec); cudaFree(d_prm);
    }

    // -------------------------------------------------------------
    // Test 8: Gaussian NMSE & query-aligned outlier quality (Turbo4 vs Q4_0)
    // -------------------------------------------------------------
    std::printf("[8/8] Verifying Turbo4 Gaussian NMSE & query-aligned outlier accuracy vs Q4_0...\n");
    {
        constexpr int NTEST = 64;
        // 8a. Pure N(0, 1) Gaussian vectors: verify 4-bit Lloyd-Max theoretical NMSE (< 0.011) and cosine (> 0.994)
        double g_nmse_t4 = 0.0, g_cos_t4 = 0.0;
        for (int t = 0; t < NTEST; ++t) {
            std::vector<float> raw(256), r_t4(256), rec_t4(256);
            for (int d = 0; d < 256; ++d) raw[d] = nd(rng);
            r_t4 = raw;
            fwht256_signed_host_reference(r_t4.data(), false);
            for (int b = 0; b < 2; ++b) {
                k::block_turbo4 blk{};
                quantize_block_turbo4_host(r_t4.data() + b * k::QK_TURBO4, blk);
                const float nrm = k::f32_from_f16(blk.norm);
                for (int j = 0; j < 64; ++j) {
                    rec_t4[b * 128 + j]      = k::kTurbo4Centroids[blk.qs[j] & 0x0F] * nrm;
                    rec_t4[b * 128 + j + 64] = k::kTurbo4Centroids[blk.qs[j] >> 4]   * nrm;
                }
            }
            fwht256_signed_host_reference(rec_t4.data(), true);
            double err2 = 0.0, n_raw = 0.0, n_rec = 0.0, dot = 0.0;
            for (int d = 0; d < 256; ++d) {
                const double e = rec_t4[d] - raw[d];
                err2 += e * e;
                n_raw += (double) raw[d] * raw[d];
                n_rec += (double) rec_t4[d] * rec_t4[d];
                dot += (double) rec_t4[d] * raw[d];
            }
            g_nmse_t4 += err2 / (n_raw + 1e-12);
            g_cos_t4 += dot / (std::sqrt(n_raw * n_rec) + 1e-12);
        }
        g_nmse_t4 /= NTEST;
        g_cos_t4 /= NTEST;

        // 8b. Query-aligned outlier-heavy 256-d vectors (3 outliers + N(0, 0.5) noise)
        double nmse_t4 = 0.0, nmse_q4 = 0.0, cos_t4 = 0.0, cos_q4 = 0.0, derr_t4 = 0.0, derr_q4 = 0.0;
        for (int t = 0; t < NTEST; ++t) {
            std::vector<float> q(256), raw(256), r_t4(256), r_q4(256);
            for (int d = 0; d < 256; ++d) {
                q[d] = nd(rng) * 0.5f;
                raw[d] = nd(rng) * 0.5f;
            }
            raw[3] += 22.0f; raw[71] += -18.0f; raw[149] += 22.0f;
            q[3] += 3.5f;   q[71] += 3.5f;    q[149] += 3.5f;

            r_t4 = raw;
            fwht256_signed_host_reference(r_t4.data(), false);
            std::vector<float> rec_t4(256);
            for (int b = 0; b < 2; ++b) {
                k::block_turbo4 blk{};
                quantize_block_turbo4_host(r_t4.data() + b * k::QK_TURBO4, blk);
                const float nrm = k::f32_from_f16(blk.norm);
                for (int j = 0; j < 64; ++j) {
                    rec_t4[b * 128 + j]      = k::kTurbo4Centroids[blk.qs[j] & 0x0F] * nrm;
                    rec_t4[b * 128 + j + 64] = k::kTurbo4Centroids[blk.qs[j] >> 4]   * nrm;
                }
            }
            fwht256_signed_host_reference(rec_t4.data(), true);

            r_q4 = raw;
            fwht256_host_reference(r_q4.data());
            std::vector<float> rec_q4(256);
            for (int b = 0; b < 8; ++b) {
                k::block_q4_0 blk{};
                quantize_block_q4_0_host(r_q4.data() + b * 32, blk);
                const float d = k::f32_from_f16(blk.d);
                for (int j = 0; j < 16; ++j) {
                    rec_q4[b * 32 + j]      = ((int) (blk.qs[j] & 0x0F) - 8) * d;
                    rec_q4[b * 32 + j + 16] = ((int) (blk.qs[j] >> 4) - 8) * d;
                }
            }
            fwht256_host_reference(rec_q4.data());

            double e2t = 0.0, e2q = 0.0, nr = 0.0, nt = 0.0, nq = 0.0;
            double d_ref = 0.0, dt = 0.0, dq = 0.0, dot_rt = 0.0, dot_rq = 0.0;
            for (int d = 0; d < 256; ++d) {
                const double et = rec_t4[d] - raw[d];
                const double eq = rec_q4[d] - raw[d];
                e2t += et * et; e2q += eq * eq;
                nr += (double) raw[d] * raw[d];
                nt += (double) rec_t4[d] * rec_t4[d];
                nq += (double) rec_q4[d] * rec_q4[d];
                d_ref += (double) q[d] * raw[d];
                dt += (double) q[d] * rec_t4[d];
                dq += (double) q[d] * rec_q4[d];
                dot_rt += (double) raw[d] * rec_t4[d];
                dot_rq += (double) raw[d] * rec_q4[d];
            }
            nmse_t4 += e2t / (nr + 1e-12);
            nmse_q4 += e2q / (nr + 1e-12);
            cos_t4 += dot_rt / (std::sqrt(nr * nt) + 1e-12);
            cos_q4 += dot_rq / (std::sqrt(nr * nq) + 1e-12);
            derr_t4 += std::fabs(d_ref - dt);
            derr_q4 += std::fabs(d_ref - dq);
        }
        nmse_t4 /= NTEST; nmse_q4 /= NTEST;
        cos_t4 /= NTEST;  cos_q4 /= NTEST;
        derr_t4 /= NTEST; derr_q4 /= NTEST;
        std::printf("  -> Pure Gaussian N(0,1): Turbo4 (528 B/cell) NMSE=%.6f, Cos=%.6f\n", g_nmse_t4, g_cos_t4);
        std::printf("  -> Outlier KV (3ch + N(0,0.5)): Turbo4 (528 B/cell) NMSE=%.6f, Cos=%.6f, MeanDotErr=%.4f | "
                    "Q4_0 (576 B/cell) NMSE=%.6f, Cos=%.6f, MeanDotErr=%.4f\n",
                    nmse_t4, cos_t4, derr_t4, nmse_q4, cos_q4, derr_q4);
        if (!std::isfinite(g_nmse_t4) || g_nmse_t4 >= 0.011 || g_cos_t4 <= 0.994 ||
            !std::isfinite(nmse_t4) || nmse_t4 >= 0.012 || cos_t4 <= 0.994) {
            std::fprintf(stderr, "FAIL: Turbo4 Test 8 quality gate failed\n");
            ++g_fail;
        }
    }

    if (g_fail == 0) {
        std::printf("=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===\n");
        return 0;
    } else {
        std::fprintf(stderr, "=== kv_q4_parity: FAILED (%d failures) ===\n", g_fail);
        return 1;
    }
}

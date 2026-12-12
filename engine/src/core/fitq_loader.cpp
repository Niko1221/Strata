// src/core/fitq_loader.cpp - Loads Qwen4-35B-A3B FITQ weights into Strata's WeightTable, NativeHead, and NativeEmbed.
#include "strata/core/fitq_reader.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"

#ifdef STRATA_HAVE_FITQ
#include "strata/kernels/fitq_engine.hpp"
#include "strata/kernels/fitq_dense.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/vhead_bitplane.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

namespace {

bool fitq_hc_q8_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FITQ_HC_Q8");
        if (v != nullptr && (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N')) return false;
        return true;
    }();
    return on;
}

constexpr uint64_t kAlign = 256;
inline uint64_t align_up(uint64_t v, uint64_t a = kAlign) { return (v + a - 1u) & ~(a - 1u); }

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

inline uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

inline uint16_t f32_to_f16(float v) {
    uint32_t x = 0;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t frac = mant >> shift;
        if ((mant & ((1u << shift) - 1u)) > half_bit ||
            ((mant & ((1u << shift) - 1u)) == half_bit && (frac & 1u))) {
            ++frac;
        }
        return static_cast<uint16_t>(sign | frac);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t frac = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u))) {
        ++frac;
        if (frac == 0x400u) { frac = 0; ++exp; if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u); }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | frac);
}

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("FITQ load CUDA ") + what + ": " + cudaGetErrorString(e);
    return false;
}

inline uint64_t q8_0_bytes(int64_t n_rows, int64_t n_cols) {
    return static_cast<uint64_t>((n_rows * n_cols) / 32) * 34ull;
}

bool fitq_native_dense_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_FITQ_NATIVE_DENSE");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return on;
}

bool fitq_tensor_supports_native_dense(const FitqTensor* t, int64_t ne0, int64_t ne1) {
    static const std::string nd_skip = [] {
        const char* e = std::getenv("STRATA_FITQ_NATIVE_DENSE_SKIP");
        return e ? std::string(e) : std::string();
    }();
    if (t && !nd_skip.empty() && t->name.find(nd_skip) != std::string::npos) return false;
    if (!t || !fitq_native_dense_enabled()) return false;
    if (t->rot_out != 128) return false;
    if (t->rot_in != static_cast<uint32_t>(ne0) || (ne0 != 2048 && ne0 != 4096)) return false;
    if ((ne1 % 128) != 0) return false;
    if (t->kind == FitqKind::Packed && (t->code == FitqCode::T4 || t->code == FitqCode::T5 || t->code == FitqCode::T6) && t->streams.present() && t->s_row.present()) return true;
    if (t->kind == FitqKind::Plain8 && t->u8.present() && t->s_row.present()) return true;
    return false;
}

uint64_t fitq_native_dense_bytes(const FitqFile& file, const std::string& name, int64_t ne0, int64_t ne1) {
    const FitqTensor* t = file.find(name);
    if (!fitq_tensor_supports_native_dense(t, ne0, ne1)) return q8_0_bytes(ne1, ne0);
    const int code = (t->kind == FitqKind::Plain8) ? 7 : static_cast<int>(t->code);
    uint64_t sz = align_up(strata::kernels::fitq_dense_tile_bytes(static_cast<int>(ne1), static_cast<int>(ne0), code));
    sz += align_up(static_cast<uint64_t>(ne1) * 2ull);  // s_row fp16
    sz += align_up(static_cast<uint64_t>(ne0 / 8));     // isign bits (upper bound)
    if (t->out_signs.present()) sz += align_up(static_cast<uint64_t>(ne1 / 8)); // osign bits
    return sz;
}



bool read_exact_f32(const FitqFile& file, const std::string& name, int64_t expected_elems,
                    std::vector<float>& out, std::string& err) {
    const FitqTensor* t = file.find(name);
    if (!t || t->kind != FitqKind::Exact) { err = "FITQ: missing exact tensor '" + name + "'"; return false; }
    const uint8_t* ptr = file.part_ptr(t->data, err);
    if (!ptr) return false;
    out.resize(static_cast<size_t>(expected_elems));
    if (t->dtype == "BF16") {
        if (t->data.size != static_cast<uint64_t>(expected_elems) * 2u) {
            err = "FITQ: unexpected BF16 byte size for '" + name + "'"; return false;
        }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < expected_elems; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(src[i]);
        return true;
    }
    if (t->dtype == "F32") {
        if (t->data.size != static_cast<uint64_t>(expected_elems) * 4u) {
            err = "FITQ: unexpected F32 byte size for '" + name + "'"; return false;
        }
        std::memcpy(out.data(), ptr, static_cast<size_t>(expected_elems) * 4u);
        return true;
    }
    err = "FITQ: unsupported exact dtype '" + t->dtype + "' on '" + name + "'";
    return false;
}

bool read_exact_bf16(const FitqFile& file, const std::string& name, int64_t expected_elems,
                     std::vector<uint16_t>& out, std::string& err) {
    const FitqTensor* t = file.find(name);
    if (!t || t->kind != FitqKind::Exact) { err = "FITQ: missing exact tensor '" + name + "'"; return false; }
    const uint8_t* ptr = file.part_ptr(t->data, err);
    if (!ptr) return false;
    out.resize(static_cast<size_t>(expected_elems));
    if (t->dtype == "BF16") {
        if (t->data.size != static_cast<uint64_t>(expected_elems) * 2u) {
            err = "FITQ: unexpected BF16 byte size for '" + name + "'"; return false;
        }
        std::memcpy(out.data(), ptr, static_cast<size_t>(expected_elems) * 2u);
        return true;
    }
    if (t->dtype == "F32") {
        if (t->data.size != static_cast<uint64_t>(expected_elems) * 4u) {
            err = "FITQ: unexpected F32 byte size for '" + name + "'"; return false;
        }
        const float* src = reinterpret_cast<const float*>(ptr);
        for (int64_t i = 0; i < expected_elems; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(src[i]);
        return true;
    }
    err = "FITQ: unsupported exact dtype '" + t->dtype + "' on '" + name + "'";
    return false;
}

}  // namespace

bool WeightTable::fitq_pool_bytes(const FitqFile& file, int n_layers, uint64_t& out, std::string& err,
                                  int layer_lo, int layer_hi) {
    if (!file.is_open()) { err = "FITQ: file not open"; return false; }
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0 || layer_lo > layer_hi) { err = "FITQ: invalid layer range"; return false; }

    uint64_t pos = 0;
    auto add = [&](uint64_t bytes) { pos = align_up(pos) + bytes; };

    // Shared native_q8_1 scratch (for layer.cpp fallback if ever called; max_in = 8192)
    add(static_cast<uint64_t>(strata::kernels::native_q8_1_bytes(8192, 1)));

    // Top-level mixer_final
    add(8192ull * 4ull);          // output_hc_norm.weight (F32)
    add(256ull * 8192ull * 2ull); // output_hc_down.weight (BF16)
    add(8192ull * 256ull * 2ull); // output_hc_up.weight (BF16)

    for (int L = layer_lo; L < layer_hi; ++L) {
        // Common HC + router + shared expert
        add(8192ull * 4ull);          // hc_attn_norm (F32)
        add(4ull * 8192ull * 2ull);   // hc_attn_inject (BF16)
        const bool hc_q8 = fitq_hc_q8_enabled();
        add(hc_q8 ? q8_0_bytes(256, 8192) : (256ull * 8192ull * 2ull)); // hc_attn_down
        add(hc_q8 ? q8_0_bytes(8192, 256) : (8192ull * 256ull * 2ull)); // hc_attn_up
        add(8192ull * 4ull);          // hc_ffn_norm (F32)
        add(4ull * 8192ull * 2ull);   // hc_ffn_inject (BF16)
        add(hc_q8 ? q8_0_bytes(256, 8192) : (256ull * 8192ull * 2ull)); // hc_ffn_down
        add(hc_q8 ? q8_0_bytes(8192, 256) : (8192ull * 256ull * 2ull)); // hc_ffn_up
        add(256ull * 2048ull * 2ull); // ffn_gate_inp (BF16)
        add(2048ull * 2ull);          // ffn_gate_inp_shexp (BF16)
        add(q8_0_bytes(512, 2048));   // ffn_gate_shexp (Q8_0)
        add(q8_0_bytes(512, 2048));   // ffn_up_shexp (Q8_0)
        add(q8_0_bytes(2048, 512));   // ffn_down_shexp (Q8_0)

        if (L % 4 != 3) {
            // GDN layer
            add(32ull * 4ull);            // ssm_a (F32)
            add(32ull * 4ull);            // ssm_dt.bias (F32)
            add(128ull * 4ull);           // ssm_norm (F32)
            add(8192ull * 4ull * 4ull);   // ssm_conv1d (F32)
            add(32ull * 2048ull * 2ull);  // ssm_alpha (BF16)
            add(32ull * 2048ull * 2ull);  // ssm_beta (BF16)
            const std::string fp_p = "model.language_model.layers." + std::to_string(L) + ".";
            add(fitq_native_dense_bytes(file, fp_p + "linear_attn.in_proj_qkv.weight", 2048, 8192));
            add(fitq_native_dense_bytes(file, fp_p + "linear_attn.in_proj_z.weight", 2048, 4096));
            add(fitq_native_dense_bytes(file, fp_p + "linear_attn.out_proj.weight", 4096, 2048));
        } else {
            // QSA layer
            add(256ull * 4ull);           // attn_q_norm (F32)
            add(256ull * 4ull);           // attn_k_norm (F32)
            add(128ull * 4ull);           // indexer.q_norm (F32)
            add(128ull * 4ull);           // indexer.k_norm (F32)
            add(q8_0_bytes(512, 2048));   // attn_k (Q8_0)
            add(q8_0_bytes(512, 2048));   // attn_v (Q8_0)
            add(512ull * 2048ull * 2ull); // indexer.q_proj (BF16)
            add(128ull * 2048ull * 2ull); // indexer.k_proj (BF16)
            const std::string fp_p = "model.language_model.layers." + std::to_string(L) + ".";
            add(fitq_native_dense_bytes(file, fp_p + "self_attn.q_proj.weight", 2048, 8192));
            add(fitq_native_dense_bytes(file, fp_p + "self_attn.o_proj.weight", 4096, 2048));
        }
    }

    // Layer 1 PLE (always loaded when present in file, matching NativeDense stage behavior)
    if (file.find("model.language_model.layers.1.ple.conv1d.weight") != nullptr) {
        add(8192ull * 4ull * 2ull);       // blk.1.ple_conv1d.weight (F16)
        add(8192ull * 4ull);              // blk.1.ple_norm_conv.weight (F32)
        add(8192ull * 4ull);              // blk.1.ple_norm_key.weight (F32)
        add(8192ull * 4ull);              // blk.1.ple_norm_query.weight (F32)
        add(8192ull * 2048ull * 2ull);    // blk.1.ple_key.weight (BF16)
        add(2048ull * 2048ull * 2ull);    // blk.1.ple_value.weight (BF16)
    }

    out = align_up(pos);
    return true;
}

bool WeightTable::load_fitq(const FitqFile& file, void* arena_base, uint64_t arena_bytes, int n_layers,
                            std::string& err, int layer_lo, int layer_hi) {
    const auto t_start = std::chrono::steady_clock::now();
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    uint64_t need_bytes = 0;
    if (!fitq_pool_bytes(file, n_layers, need_bytes, err, layer_lo, layer_hi)) return false;
    if (arena_bytes < need_bytes) {
        err = "FITQ WeightTable: arena too small (" + std::to_string(arena_bytes) + " < " + std::to_string(need_bytes) + ")";
        return false;
    }

    table_.clear();
    report_ = LoadReport{};
    pack_dir_ = file.path();

    uint8_t* base = static_cast<uint8_t*>(arena_base);
    uint64_t pos = 0;
    auto alloc = [&](uint64_t bytes) -> void* {
        pos = align_up(pos);
        void* p = base + pos;
        pos += bytes;
        return p;
    };

    void* shared_q8_1 = alloc(static_cast<uint64_t>(strata::kernels::native_q8_1_bytes(8192, 1)));

    cudaStream_t cs = nullptr;
    if (!ck(cudaStreamCreate(&cs), "stream create", err)) return false;

    // Reusable GPU FP32 / BF16 scratch for dense decoding (max dense matrix: 8192 * 2048 = 16M floats = 64 MiB)
    float* d_f32_tmp = nullptr;
    uint16_t* d_bf16_tmp = nullptr;
    constexpr size_t kMaxDenseElems = 8192ull * 2048ull;
    if (!ck(cudaMalloc(&d_f32_tmp, kMaxDenseElems * sizeof(float)), "malloc d_f32_tmp", err) ||
        !ck(cudaMalloc(&d_bf16_tmp, kMaxDenseElems * sizeof(uint16_t)), "malloc d_bf16_tmp", err)) {
        if (d_f32_tmp) cudaFree(d_f32_tmp);
        if (d_bf16_tmp) cudaFree(d_bf16_tmp);
        cudaStreamDestroy(cs);
        return false;
    }
    auto cleanup = [&]() {
        cudaFree(d_f32_tmp);
        cudaFree(d_bf16_tmp);
        cudaStreamDestroy(cs);
    };

    auto put_f32 = [&](const std::string& gname, int64_t ne0, int64_t ne1, const std::vector<float>& h) -> bool {
        const uint64_t nb = static_cast<uint64_t>(h.size()) * 4u;
        void* dp = alloc(nb);
        if (!ck(cudaMemcpy(dp, h.data(), nb, cudaMemcpyHostToDevice), gname.c_str(), err)) return false;
        WeightRef r{};
        r.data = dp;
        r.bytes = nb;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = static_cast<int64_t>(h.size());
        r.kind = WeightKind::F32;
        r.resident = true;
        table_[gname] = r;
        return true;
    };

    auto put_bf16_host = [&](const std::string& gname, int64_t ne0, int64_t ne1, const std::vector<uint16_t>& h) -> bool {
        const uint64_t nb = static_cast<uint64_t>(h.size()) * 2u;
        void* dp = alloc(nb);
        if (!ck(cudaMemcpy(dp, h.data(), nb, cudaMemcpyHostToDevice), gname.c_str(), err)) return false;
        WeightRef r{};
        r.data = dp;
        r.bytes = nb;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = static_cast<int64_t>(h.size());
        r.kind = WeightKind::Bf16InF32;
        r.resident = true;
        table_[gname] = r;
        return true;
    };

    auto put_f16_host = [&](const std::string& gname, int64_t ne0, int64_t ne1, const std::vector<uint16_t>& h) -> bool {
        const uint64_t nb = static_cast<uint64_t>(h.size()) * 2u;
        void* dp = alloc(nb);
        if (!ck(cudaMemcpy(dp, h.data(), nb, cudaMemcpyHostToDevice), gname.c_str(), err)) return false;
        WeightRef r{};
        r.data = dp;
        r.bytes = nb;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = static_cast<int64_t>(h.size());
        r.kind = WeightKind::F16InF32;
        r.resident = true;
        table_[gname] = r;
        return true;
    };

    auto load_norm_f32 = [&](const std::string& fitq_name, const std::string& gname, int64_t n, bool add_one) -> bool {
        std::vector<float> h;
        if (!read_exact_f32(file, fitq_name, n, h, err)) return false;
        if (add_one) {
            for (float& v : h) v += 1.0f;
        }
        return put_f32(gname, n, 0, h);
    };

    auto load_exact_bf16 = [&](const std::string& fitq_name, const std::string& gname, int64_t ne0, int64_t ne1) -> bool {
        const int64_t elems = (ne1 > 0) ? (ne0 * ne1) : ne0;
        std::vector<uint16_t> h;
        if (!read_exact_bf16(file, fitq_name, elems, h, err)) return false;
        return put_bf16_host(gname, ne0, ne1, h);
    };

    auto load_decoded_bf16 = [&](const std::string& fitq_name, const std::string& gname,
                                 int64_t ne0, int64_t ne1, strata::kernels::FitqGdnPerm perm) -> bool {
        const FitqTensor* t = file.find(fitq_name);
        if (!t) { err = "FITQ: missing tensor '" + fitq_name + "'"; return false; }
        if (!strata::kernels::fitq_decode_dense_to_f32(file, *t, d_f32_tmp, perm, cs, err)) return false;
        const int64_t elems = ne0 * ne1;
        const uint64_t nb = static_cast<uint64_t>(elems) * 2u;
        uint16_t* dp = static_cast<uint16_t*>(alloc(nb));
        strata::kernels::fitq_f32_to_bf16(d_f32_tmp, dp, elems, cs);
        if (!ck(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        WeightRef r{};
        r.data = dp;
        r.bytes = nb;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = elems;
        r.kind = WeightKind::Bf16InF32;
        r.resident = true;
        table_[gname] = r;
        return true;
    };

    fitq_dense_descs_.clear();
    std::map<std::string, const uint32_t*> sign_cache;
    uint64_t native_dense_bytes_tot = 0, native_dense_q8_equiv = 0;
    int native_dense_count = 0;

    auto load_native_or_q8 = [&](const std::string& fitq_name, const std::string& gname,
                                 int64_t ne0, int64_t ne1, strata::kernels::FitqGdnPerm perm,
                                 auto&& fallback_q8) -> bool {
        const FitqTensor* t = file.find(fitq_name);
        if (!fitq_tensor_supports_native_dense(t, ne0, ne1)) {
            return fallback_q8(fitq_name, gname, ne0, ne1, perm);
        }
        const int N = static_cast<int>(ne1);
        const int K = static_cast<int>(ne0);
        const int code = (t->kind == FitqKind::Plain8) ? 7 : static_cast<int>(t->code);
        const size_t tile_bytes = strata::kernels::fitq_dense_tile_bytes(N, K, code);
        void* d_tiles = alloc(tile_bytes);
        uint16_t* d_srow = static_cast<uint16_t*>(alloc(static_cast<uint64_t>(N) * 2ull));

        // Upload & deduplicate sign_in inside arena so attn_qkv & attn_gate share identical pointer!
        const uint32_t* d_isign = nullptr;
        if (!t->sign_in.empty()) {
            auto it = sign_cache.find(t->sign_in);
            if (it != sign_cache.end()) {
                d_isign = it->second;
            } else {
                const FitqTensor* st = file.find(t->sign_in);
                if (!st || !st->bits.present()) { err = "FITQ dense: missing sign_in " + t->sign_in; return false; }
                const uint8_t* hs = file.part_ptr(st->bits, err);
                if (!hs) return false;
                void* ds = alloc(st->bits.size);
                if (!ck(cudaMemcpyAsync(ds, hs, static_cast<size_t>(st->bits.size), cudaMemcpyHostToDevice, cs), "sign_in", err)) return false;
                d_isign = static_cast<const uint32_t*>(ds);
                sign_cache[t->sign_in] = d_isign;
            }
        }

        // Upload s_row & pack tiles via fitq_dense_upload_tensor (uses d_f32_tmp as staging!)
        const uint8_t* h_sr = file.part_ptr(t->s_row, err);
        const uint8_t* h_raw = (code == 7) ? file.part_ptr(t->u8, err) : file.part_ptr(t->streams, err);
        const uint8_t* h_os = t->out_signs.present() ? file.part_ptr(t->out_signs, err) : nullptr;
        const size_t raw_bytes = static_cast<size_t>((code == 7) ? t->u8.size : t->streams.size);
        if (!h_sr || !h_raw || (t->out_signs.present() && !h_os)) return false;
        uint32_t* d_osign = h_os ? static_cast<uint32_t*>(alloc(static_cast<uint64_t>(N / 8))) : nullptr;
        const int out_perm = (perm == strata::kernels::FitqGdnPerm::QkvVRows) ? 1 :
                             (perm == strata::kernels::FitqGdnPerm::GateRows) ? 2 : 0;
        if (!strata::kernels::fitq_dense_upload_and_pack(
                h_raw, raw_bytes, h_sr, h_os, N, K, code, out_perm,
                d_tiles, d_srow, d_osign, d_f32_tmp, 64ull * 1024ull * 1024ull, cs, err)) {
            return false;
        }

        strata::kernels::FitqDenseTensor desc{};
        desc.w = d_tiles;
        desc.srow = d_srow;
        desc.isign = d_isign;
        desc.osign = d_osign;
        desc.N = N;
        desc.K = K;
        desc.code = code;
        desc.rot_in = static_cast<int>(t->rot_in);
        desc.rot_out = static_cast<int>(t->rot_out);
        desc.perm_in = (perm == strata::kernels::FitqGdnPerm::OutCols) ? 3 : 0;
        desc.g = static_cast<float>(t->unit / (127.0 * std::sqrt(static_cast<double>(t->rot_in)) * std::sqrt(static_cast<double>(t->rot_out))));
        desc.c = (code == 7) ? 128.0f : fitq_code_centre(t->code);
        fitq_dense_descs_.push_back(desc);

        WeightRef r{};
        r.data = nullptr;
        r.bytes = 0;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        r.kind = WeightKind::Verbatim;
        r.code_bits = (code == 7) ? 8 : (code == 6 ? 6 : (code == 5 ? 5 : 4));
        r.native_data = nullptr;
        r.native_type = 99;
        r.native_bytes = tile_bytes;
        r.fitq_dense = &fitq_dense_descs_.back();
        r.resident = false;
        table_[gname] = r;

        native_dense_bytes_tot += tile_bytes + static_cast<uint64_t>(N) * 2ull;
        native_dense_q8_equiv += q8_0_bytes(ne1, ne0);
        ++native_dense_count;
        return true;
    };

    auto load_decoded_q8 = [&](const std::string& fitq_name, const std::string& gname,
                               int64_t ne0, int64_t ne1, strata::kernels::FitqGdnPerm perm) -> bool {
        const FitqTensor* t = file.find(fitq_name);
        if (!t) { err = "FITQ: missing tensor '" + fitq_name + "'"; return false; }
        const uint64_t nb = q8_0_bytes(ne1, ne0);
        void* dp = alloc(nb);
        if (t->kind == FitqKind::Exact) {
            std::vector<uint16_t> h;
            if (!read_exact_bf16(file, fitq_name, ne0 * ne1, h, err)) return false;
            if (!ck(cudaMemcpyAsync(d_bf16_tmp, h.data(), h.size() * 2u, cudaMemcpyHostToDevice, cs), gname.c_str(), err)) return false;
            strata::kernels::fitq_bf16_to_q8_0(d_bf16_tmp, dp, ne1, ne0, cs);
            if (!ck(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        } else {
            if (!strata::kernels::fitq_decode_dense_to_f32(file, *t, d_f32_tmp, perm, cs, err)) return false;
            strata::kernels::fitq_f32_to_q8_0(d_f32_tmp, dp, ne1, ne0, cs);
            if (!ck(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        }
        WeightRef r{};
        r.data = nullptr;
        r.bytes = 0;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        r.kind = WeightKind::Verbatim;
        r.code_bits = 8;
        r.group_elems = 32;
        r.native_data = dp;
        r.native_q8_1 = shared_q8_1;
        r.native_type = 8;  // GGML_TYPE_Q8_0
        r.native_bytes = nb;
        r.resident = false;
        table_[gname] = r;
        return true;
    };

    const bool hc_q8 = fitq_hc_q8_enabled();
    if (native_dense_count > 0) {
        std::fprintf(stderr, "strata: FITQ native dense enabled (%d tensors, %.1f MiB vs %.1f MiB Q8_0, saved %.1f MiB; STRATA_FITQ_NATIVE_DENSE=0 disables)\n",
                     native_dense_count, static_cast<double>(native_dense_bytes_tot) / 1048576.0,
                     static_cast<double>(native_dense_q8_equiv) / 1048576.0,
                     static_cast<double>(native_dense_q8_equiv - native_dense_bytes_tot) / 1048576.0);
    }
    if (hc_q8) {
        if (!NativeDense::ensure_hc_q8_scratch(8192ull * 256ull, err)) {
            cleanup();
            return false;
        }
    }

    auto load_decoded_hc_q8 = [&](const std::string& fitq_name, const std::string& gname,
                                  int64_t ne0, int64_t ne1) -> bool {
        if (!hc_q8) return load_decoded_bf16(fitq_name, gname, ne0, ne1, strata::kernels::FitqGdnPerm::None);
        const FitqTensor* t = file.find(fitq_name);
        if (!t) { err = "FITQ: missing tensor '" + fitq_name + "'"; return false; }
        const uint64_t nb = q8_0_bytes(ne1, ne0);
        void* dp = alloc(nb);
        if (t->kind == FitqKind::Exact) {
            std::vector<uint16_t> h;
            if (!read_exact_bf16(file, fitq_name, ne0 * ne1, h, err)) return false;
            if (!ck(cudaMemcpyAsync(d_bf16_tmp, h.data(), h.size() * 2u, cudaMemcpyHostToDevice, cs), gname.c_str(), err)) return false;
            strata::kernels::fitq_bf16_to_q8_0(d_bf16_tmp, dp, ne1, ne0, cs);
            if (!ck(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        } else {
            if (!strata::kernels::fitq_decode_dense_to_f32(file, *t, d_f32_tmp, strata::kernels::FitqGdnPerm::None, cs, err)) return false;
            strata::kernels::fitq_f32_to_q8_0(d_f32_tmp, dp, ne1, ne0, cs);
            if (!ck(cudaStreamSynchronize(cs), gname.c_str(), err)) return false;
        }
        WeightRef r{};
        r.data = nullptr;
        r.bytes = 0;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        r.kind = WeightKind::Bf16InF32;
        r.hc_q8 = dp;
        r.resident = false;
        table_[gname] = r;
        return true;
    };

    // Metadata-only entries for output.weight (NativeHead) and token_embd.weight (NativeEmbed)
    {
        WeightRef r{};
        r.ne0 = 2048; r.ne1 = 248320; r.elements = 2048ll * 248320ll;
        r.kind = WeightKind::Verbatim; r.code_bits = 8; r.group_elems = 32; r.resident = false;
        table_["output.weight"] = r;
        WeightRef re{};
        re.ne0 = 2048; re.ne1 = 248320; re.elements = 2048ll * 248320ll;
        re.kind = WeightKind::Bf16InF32; re.resident = false;
        table_["token_embd.weight"] = re;
    }

    // Top-level hyper_connection_mixer
    if (!load_norm_f32("model.language_model.hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight", 8192, true) ||
        !load_exact_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_down.weight", 8192, 256) ||
        !load_exact_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight", 256, 8192)) {
        cleanup();
        return false;
    }

    // Per-layer weights
    for (int L = layer_lo; L < layer_hi; ++L) {
        const std::string fp = "model.language_model.layers." + std::to_string(L) + ".";
        const std::string gp = "blk." + std::to_string(L) + ".";

        if (!load_norm_f32(fp + "attn_hyper_connection.hc_norm.weight", gp + "hc_attn_norm.weight", 8192, true) ||
            !load_exact_bf16(fp + "attn_hyper_connection.block_inject_weight.weight", gp + "hc_attn_inject.weight", 8192, 4) ||
            !load_decoded_hc_q8(fp + "attn_hyper_connection.input_mix_weight_down.weight", gp + "hc_attn_down.weight", 8192, 256) ||
            !load_decoded_hc_q8(fp + "attn_hyper_connection.input_mix_weight_up.weight", gp + "hc_attn_up.weight", 256, 8192) ||
            !load_norm_f32(fp + "mlp_hyper_connection.hc_norm.weight", gp + "hc_ffn_norm.weight", 8192, true) ||
            !load_exact_bf16(fp + "mlp_hyper_connection.block_inject_weight.weight", gp + "hc_ffn_inject.weight", 8192, 4) ||
            !load_decoded_hc_q8(fp + "mlp_hyper_connection.input_mix_weight_down.weight", gp + "hc_ffn_down.weight", 8192, 256) ||
            !load_decoded_hc_q8(fp + "mlp_hyper_connection.input_mix_weight_up.weight", gp + "hc_ffn_up.weight", 256, 8192) ||
            !load_exact_bf16(fp + "mlp.gate.weight", gp + "ffn_gate_inp.weight", 2048, 256) ||
            !load_exact_bf16(fp + "mlp.shared_expert_gate.weight", gp + "ffn_gate_inp_shexp.weight", 2048, 0) ||
            !load_decoded_q8(fp + "mlp.shared_expert.gate_proj.weight", gp + "ffn_gate_shexp.weight", 2048, 512, strata::kernels::FitqGdnPerm::None) ||
            !load_decoded_q8(fp + "mlp.shared_expert.up_proj.weight", gp + "ffn_up_shexp.weight", 2048, 512, strata::kernels::FitqGdnPerm::None) ||
            !load_decoded_q8(fp + "mlp.shared_expert.down_proj.weight", gp + "ffn_down_shexp.weight", 512, 2048, strata::kernels::FitqGdnPerm::None)) {
            cleanup();
            return false;
        }

        if (L % 4 != 3) {
            // GDN layer with exact 32-head permutation
            std::vector<float> alog, ssm_a(32), dtb, dtb_p(32), conv, conv_p(8192 * 4);
            if (!read_exact_f32(file, fp + "linear_attn.A_log", 32, alog, err) ||
                !read_exact_f32(file, fp + "linear_attn.dt_bias", 32, dtb, err) ||
                !read_exact_f32(file, fp + "linear_attn.conv1d.weight", 8192 * 4, conv, err)) {
                cleanup(); return false;
            }
            for (int j = 0; j < 32; ++j) {
                const int pj = fitq_gdn_perm(j);
                ssm_a[static_cast<size_t>(j)] = -std::exp(alog[static_cast<size_t>(pj)]);
                dtb_p[static_cast<size_t>(j)] = dtb[static_cast<size_t>(pj)];
            }
            // conv1d [8192, 4]: Q/K rows [0..4096) unpermuted, V rows [4096..8192) permuted by 32 heads x 128
            std::memcpy(conv_p.data(), conv.data(), 4096u * 4u * sizeof(float));
            for (int j = 0; j < 32; ++j) {
                const int pj = fitq_gdn_perm(j);
                std::memcpy(conv_p.data() + (4096 + j * 128) * 4,
                            conv.data() + (4096 + pj * 128) * 4,
                            128u * 4u * sizeof(float));
            }
            std::vector<uint16_t> a_in, a_p(32 * 2048), b_in, b_p(32 * 2048);
            if (!read_exact_bf16(file, fp + "linear_attn.in_proj_a.weight", 32 * 2048, a_in, err) ||
                !read_exact_bf16(file, fp + "linear_attn.in_proj_b.weight", 32 * 2048, b_in, err)) {
                cleanup(); return false;
            }
            for (int j = 0; j < 32; ++j) {
                const int pj = fitq_gdn_perm(j);
                std::memcpy(a_p.data() + static_cast<size_t>(j) * 2048u, a_in.data() + static_cast<size_t>(pj) * 2048u, 2048u * 2u);
                std::memcpy(b_p.data() + static_cast<size_t>(j) * 2048u, b_in.data() + static_cast<size_t>(pj) * 2048u, 2048u * 2u);
            }

            if (!put_f32(gp + "ssm_a", 32, 0, ssm_a) ||
                !put_f32(gp + "ssm_dt.bias", 32, 0, dtb_p) ||
                !load_norm_f32(fp + "linear_attn.norm.weight", gp + "ssm_norm.weight", 128, false) ||
                !put_f32(gp + "ssm_conv1d.weight", 4, 8192, conv_p) ||
                !put_bf16_host(gp + "ssm_alpha.weight", 2048, 32, a_p) ||
                !put_bf16_host(gp + "ssm_beta.weight", 2048, 32, b_p) ||
                !load_native_or_q8(fp + "linear_attn.in_proj_qkv.weight", gp + "attn_qkv.weight", 2048, 8192, strata::kernels::FitqGdnPerm::QkvVRows, load_decoded_q8) ||
                !load_native_or_q8(fp + "linear_attn.in_proj_z.weight", gp + "attn_gate.weight", 2048, 4096, strata::kernels::FitqGdnPerm::GateRows, load_decoded_q8) ||
                !load_native_or_q8(fp + "linear_attn.out_proj.weight", gp + "ssm_out.weight", 4096, 2048, strata::kernels::FitqGdnPerm::OutCols, load_decoded_q8)) {
                cleanup(); return false;
            }
        } else {
            // QSA layer + indexer split
            std::vector<uint16_t> idx_qk;
            if (!read_exact_bf16(file, fp + "self_attn.indexer.index_qk_proj.weight", 640 * 2048, idx_qk, err)) {
                cleanup(); return false;
            }
            std::vector<uint16_t> idx_q(idx_qk.begin(), idx_qk.begin() + 512 * 2048);
            std::vector<uint16_t> idx_k(idx_qk.begin() + 512 * 2048, idx_qk.end());

            if (!load_norm_f32(fp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", 256, true) ||
                !load_norm_f32(fp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", 256, true) ||
                !load_norm_f32(fp + "self_attn.indexer.q_layernorm.weight", gp + "indexer.q_norm.weight", 128, true) ||
                !load_norm_f32(fp + "self_attn.indexer.k_layernorm.weight", gp + "indexer.k_norm.weight", 128, true) ||
                !load_decoded_q8(fp + "self_attn.k_proj.weight", gp + "attn_k.weight", 2048, 512, strata::kernels::FitqGdnPerm::None) ||
                !load_decoded_q8(fp + "self_attn.v_proj.weight", gp + "attn_v.weight", 2048, 512, strata::kernels::FitqGdnPerm::None) ||
                !put_bf16_host(gp + "indexer.q_proj.weight", 2048, 512, idx_q) ||
                !put_bf16_host(gp + "indexer.k_proj.weight", 2048, 128, idx_k) ||
                !load_native_or_q8(fp + "self_attn.q_proj.weight", gp + "attn_q.weight", 2048, 8192, strata::kernels::FitqGdnPerm::None, load_decoded_q8) ||
                !load_native_or_q8(fp + "self_attn.o_proj.weight", gp + "attn_output.weight", 4096, 2048, strata::kernels::FitqGdnPerm::None, load_decoded_q8)) {
                cleanup(); return false;
            }
        }
    }

    if (hc_q8) {
        std::fprintf(stderr, "strata: FITQ HC Q8_0 enabled (%d layers, %.1f MiB vs %.1f MiB BF16; STRATA_FITQ_HC_Q8=0 disables)\n",
                     layer_hi - layer_lo,
                     static_cast<double>(layer_hi - layer_lo) * 4.0 * static_cast<double>(q8_0_bytes(256, 8192)) / 1048576.0,
                     static_cast<double>(layer_hi - layer_lo) * 4.0 * 256.0 * 8192.0 * 2.0 / 1048576.0);
    }

    // Layer 1 PLE projections & norms
    if (file.find("model.language_model.layers.1.ple.conv1d.weight") != nullptr) {
        std::vector<float> pconv_f;
        if (!read_exact_f32(file, "model.language_model.layers.1.ple.conv1d.weight", 8192 * 4, pconv_f, err)) {
            cleanup(); return false;
        }
        std::vector<uint16_t> pconv_f16(pconv_f.size());
        for (size_t i = 0; i < pconv_f.size(); ++i) pconv_f16[i] = f32_to_f16(pconv_f[i]);

        if (!put_f16_host("blk.1.ple_conv1d.weight", 4, 8192, pconv_f16) ||
            !load_norm_f32("model.language_model.layers.1.ple.norm_conv.weight", "blk.1.ple_norm_conv.weight", 8192, true) ||
            !load_norm_f32("model.language_model.layers.1.ple.norm_key.weight", "blk.1.ple_norm_key.weight", 8192, true) ||
            !load_norm_f32("model.language_model.layers.1.ple.norm_query.weight", "blk.1.ple_norm_query.weight", 8192, true) ||
            !load_decoded_bf16("model.language_model.layers.1.ple.key_proj.weight", "blk.1.ple_key.weight", 2048, 8192, strata::kernels::FitqGdnPerm::None) ||
            !load_decoded_bf16("model.language_model.layers.1.ple.value_proj.weight", "blk.1.ple_value.weight", 2048, 2048, strata::kernels::FitqGdnPerm::None)) {
            cleanup(); return false;
        }
    }

    cleanup();
    const auto t_end = std::chrono::steady_clock::now();
    report_.tensors = table_.size();
    report_.arena_bytes = align_up(pos);
    report_.upload_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return true;
}

bool NativeHead::load_fitq(const FitqFile& file, int64_t n_in, int64_t n_out, std::string& err) {
    unload();
    const FitqTensor* t = file.find("lm_head.weight");
    if (!t || t->shape.size() != 2 || t->shape[0] != n_out || t->shape[1] != n_in) {
        err = "NativeHead::load_fitq: lm_head.weight missing or wrong shape";
        return false;
    }
    const uint64_t bytes = q8_0_bytes(n_out, n_in);
    void* weights = nullptr;
    void* scratch = nullptr;
    cudaStream_t cs = nullptr;
    if (!ck(cudaMalloc(&weights, bytes), "malloc lm_head Q8_0", err) ||
        !ck(cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes(static_cast<int>(n_in), 1)), "malloc lm_head scratch", err) ||
        !ck(cudaStreamCreate(&cs), "stream lm_head", err)) {
        if (weights) cudaFree(weights);
        if (scratch) cudaFree(scratch);
        if (cs) cudaStreamDestroy(cs);
        return false;
    }
    const bool ok = strata::kernels::fitq_decode_plain8_rows_to_q8_0(file, *t, weights, cs, err);
    cudaStreamDestroy(cs);
    if (!ok) {
        cudaFree(weights);
        cudaFree(scratch);
        return false;
    }

    weights_ = weights;
    host_ = nullptr;
    scratch_ = scratch;
    bytes_ = bytes;
    n_in_ = static_cast<int>(n_in);
    n_out_ = static_cast<int>(n_out);
    type_ = 8;  // GGML_TYPE_Q8_0
    { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }

    if (strata::kernels::vhead_bitplane_enabled()) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (1536ull << 20)) {
            bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
            if (bitplane_ != nullptr) {
                std::fprintf(stderr, "strata: FITQ exact bit-plane LM head enabled (Q8_0, +%.1f MiB VRAM)\n",
                             static_cast<double>(strata::kernels::vhead_bitplane_bytes(bitplane_)) / 1048576.0);
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    return true;
}

bool NativeEmbed::load_fitq(const FitqFile& file, int64_t n_embd, int64_t n_vocab, std::string& err) {
    const FitqTensor* t = file.find("model.language_model.embed_tokens.weight");
    if (!t || t->kind != FitqKind::Int8Row || t->shape.size() != 2 || t->shape[0] != n_vocab || t->shape[1] != n_embd) {
        err = "NativeEmbed::load_fitq: embed_tokens.weight missing or unexpected kind/shape";
        return false;
    }
    const uint8_t* h_u8 = file.part_ptr(t->u8, err);
    const uint8_t* h_sc = file.part_ptr(t->scale, err);
    if (!h_u8 || !h_sc) return false;

    const size_t row = static_cast<size_t>(n_embd / 32) * 34u;
    const uint64_t bytes = static_cast<uint64_t>(row) * static_cast<uint64_t>(n_vocab);

    void* hp = nullptr;
    void* dp = nullptr;
    if (!ck(cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc embed", err)) return false;
    if (!ck(cudaHostGetDevicePointer(&dp, hp, 0), "cudaHostGetDevicePointer embed", err)) {
        cudaFreeHost(hp);
        return false;
    }
    strata::kernels::fitq_int8row_to_q8_0_host(h_u8, reinterpret_cast<const uint16_t*>(h_sc), hp, n_vocab, n_embd);

    host_ = hp;
    dev_ = dp;
    bytes_ = bytes;
    row_ = row;
    n_embd_ = n_embd;
    n_vocab_ = n_vocab;
    type_ = 8;  // GGML_TYPE_Q8_0
    return true;
}

}  // namespace strata::core

#else
namespace strata::core {
bool WeightTable::fitq_pool_bytes(const FitqFile&, int, uint64_t&, std::string& err, int, int) {
    err = "FITQ support requires CUDA build"; return false;
}
bool WeightTable::load_fitq(const FitqFile&, void*, uint64_t, int, std::string& err, int, int) {
    err = "FITQ support requires CUDA build"; return false;
}
bool NativeHead::load_fitq(const FitqFile&, int64_t, int64_t, std::string& err) {
    err = "FITQ support requires CUDA build"; return false;
}
bool NativeEmbed::load_fitq(const FitqFile&, int64_t, int64_t, std::string& err) {
    err = "FITQ support requires CUDA build"; return false;
}
}  // namespace strata::core
#endif

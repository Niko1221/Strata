#include "strata/core/native_dense.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/scratch_lane.hpp"
#endif
#include "strata/core/dense_arena.hpp"
#include "strata/core/gfx103_extra.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/run_manifest.hpp"
#include <cstdlib>
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#endif
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
#ifdef STRATA_Q4_LITE
int g_tp2_rank = -1;                    // set_tp2_rank; -1: off, 0 or 1: TP=2 rank
struct Tp2SliceSpec {
    bool sliced = false;
    bool col_slice = false;   // false: row ranges along ne1; true: col ranges along ne0
    int64_t new_ne0 = 0;
    int64_t new_ne1 = 0;
    int n_seg = 0;
    int64_t seg_off[4] = {};
    int64_t seg_len[4] = {};
};
Tp2SliceSpec tp2_slice_for(const std::string& name, int64_t ne0, int64_t ne1, int rank) {
    Tp2SliceSpec s;
    s.new_ne0 = ne0;
    s.new_ne1 = ne1;
    if ((rank != 0 && rank != 1) || name.rfind("blk.", 0) != 0) return s;
    auto set_v_segs = [&](int64_t base, int64_t total_v, int start_idx) {
#if defined(STRATA_GDN_PAIR_GROUPED)
        s.seg_off[start_idx] = base + (int64_t) rank * (total_v / 2);
        s.seg_len[start_idx] = total_v / 2;
        s.n_seg = start_idx + 1;
#else
        const int64_t q = total_v / 4;
        s.seg_off[start_idx] = base + (int64_t) rank * q;
        s.seg_len[start_idx] = q;
        s.seg_off[start_idx + 1] = base + 2 * q + (int64_t) rank * q;
        s.seg_len[start_idx + 1] = q;
        s.n_seg = start_idx + 2;
#endif
    };
    if (name.ends_with(".attn_qkv.weight") && ne0 == 2048 && ne1 == 8192) {
        s.sliced = true; s.col_slice = false; s.new_ne0 = 2048; s.new_ne1 = 4096;
        s.seg_off[0] = (int64_t) rank * 1024; s.seg_len[0] = 1024;
        s.seg_off[1] = 2048 + (int64_t) rank * 1024; s.seg_len[1] = 1024;
        set_v_segs(4096, 4096, 2);
    } else if (name.ends_with(".attn_gate.weight") && ne0 == 2048 && ne1 == 4096) {
        s.sliced = true; s.col_slice = false; s.new_ne0 = 2048; s.new_ne1 = 2048;
        set_v_segs(0, 4096, 0);
    } else if (name.ends_with(".ssm_out.weight") && ne0 == 4096 && ne1 == 2048) {
        s.sliced = true; s.col_slice = true; s.new_ne0 = 2048; s.new_ne1 = 2048;
        set_v_segs(0, 4096, 0);
    } else if (name.ends_with(".attn_q.weight") && ne0 == 2048 && ne1 == 8192) {
        s.sliced = true; s.col_slice = false; s.new_ne0 = 2048; s.new_ne1 = 4096;
        s.n_seg = 1; s.seg_off[0] = (int64_t) rank * 4096; s.seg_len[0] = 4096;
    } else if ((name.ends_with(".attn_k.weight") || name.ends_with(".attn_v.weight") ||
                name.ends_with(".ffn_gate_shexp.weight") || name.ends_with(".ffn_up_shexp.weight")) &&
               ne0 == 2048 && ne1 == 512) {
        s.sliced = true; s.col_slice = false; s.new_ne0 = 2048; s.new_ne1 = 256;
        s.n_seg = 1; s.seg_off[0] = (int64_t) rank * 256; s.seg_len[0] = 256;
    } else if (name.ends_with(".attn_output.weight") && ne0 == 4096 && ne1 == 2048) {
        s.sliced = true; s.col_slice = true; s.new_ne0 = 2048; s.new_ne1 = 2048;
        s.n_seg = 1; s.seg_off[0] = (int64_t) rank * 2048; s.seg_len[0] = 2048;
    } else if (name.ends_with(".ffn_down_shexp.weight") && ne0 == 512 && ne1 == 2048) {
        s.sliced = true; s.col_slice = true; s.new_ne0 = 256; s.new_ne1 = 2048;
        s.n_seg = 1; s.seg_off[0] = (int64_t) rank * 256; s.seg_len[0] = 256;
    } else if ((name.ends_with(".ssm_alpha.weight") || name.ends_with(".ssm_beta.weight")) &&
               ne0 == 2048 && ne1 == 32) {
        s.sliced = true; s.col_slice = false; s.new_ne0 = 2048; s.new_ne1 = 16;
        set_v_segs(0, 32, 0);
    }
    return s;
}
std::vector<uint8_t> tp2_slice_bytes(const void* src_v, int gguf_type, int64_t full_ne0, int64_t full_ne1,
                                     const Tp2SliceSpec& s) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) gguf_type, be, bb) || be <= 0 || bb <= 0) return {};
    const uint8_t* src = static_cast<const uint8_t*>(src_v);
    const size_t full_rb = (size_t) (full_ne0 / be) * (size_t) bb;
    const size_t new_rb = (size_t) (s.new_ne0 / be) * (size_t) bb;
    std::vector<uint8_t> out(new_rb * (size_t) s.new_ne1);
    if (!s.col_slice) {
        size_t dst_r = 0;
        for (int i = 0; i < s.n_seg; ++i) {
            const size_t nbytes = (size_t) s.seg_len[i] * full_rb;
            std::memcpy(out.data() + dst_r * full_rb, src + (size_t) s.seg_off[i] * full_rb, nbytes);
            dst_r += (size_t) s.seg_len[i];
        }
    } else {
        for (int64_t r = 0; r < full_ne1; ++r) {
            const uint8_t* srow = src + (size_t) r * full_rb;
            uint8_t* drow = out.data() + (size_t) r * new_rb;
            size_t doff = 0;
            for (int i = 0; i < s.n_seg; ++i) {
                const size_t soff = (size_t) (s.seg_off[i] / be) * (size_t) bb;
                const size_t slen = (size_t) (s.seg_len[i] / be) * (size_t) bb;
                std::memcpy(drow + doff, srow + soff, slen);
                doff += slen;
            }
        }
    }
    return out;
}
#endif
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // STRATA_HC_Q8: 1 = on (the GGUF's own Q8_0 projections, or - a bf16 pack - a Q8_0 copy quantized at load); 0 = off;
    // unset / auto = on for gfx12 (RDNA4: the R9700 decode +2.5 to +4%, KL 0.0003-0.0010 over its noise floor) unless
    // STRATA_GFX12_DEFAULTS=0; also on for gfx1151 (Strix Halo, STRATA_HC_Q8=0 turns it off), off elsewhere
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_Q8");
        if (v != nullptr && v[0] == '1') return true;
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
#if defined(STRATA_USE_HIP)
        {   // Strix Halo (gfx1151): on by default (decode +9.5%, json/code/tool/chat/agent +7.9..+10.7%); the answers differ in
            // near-tie tokens by about the size of the engine's own CPU-vs-GPU expert rounding (docs/AMD_HIP.md);
            // STRATA_HC_Q8=0 keeps the bf16 read
            int dev1151 = 0;
            cudaDeviceProp p1151;
            const bool g1151 = cudaGetDevice(&dev1151) == cudaSuccess && cudaGetDeviceProperties(&p1151, dev1151) == cudaSuccess &&
                               strata::kernels::gfx_arch_is_gfx1151(p1151.gcnArchName);
            (void) cudaGetLastError();
            if (g1151) {
                std::fprintf(stderr, "strata: Strix Halo (gfx1151): 8-bit hyper-connection weights are on (decode about 9%% faster, "
                                     "answers can differ in near-tie tokens); STRATA_HC_Q8=0 keeps the bf16 read\n");
                return true;
            }
        }
        {   // Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102): Q8_0 hyper-connection projections halve verify HC memory traffic
            if (!strata::core::gfx11_wmma_defaults_disabled(strata::qwen_defaults_026())) {
                int dev11 = 0;
                cudaDeviceProp p11;
                const bool g11 = cudaGetDevice(&dev11) == cudaSuccess && cudaGetDeviceProperties(&p11, dev11) == cudaSuccess &&
                                 !p11.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(p11.gcnArchName);
                (void) cudaGetLastError();
                if (g11) {
#if defined(STRATA_Q4_LITE)
                    // T18 (#8345 / #11936): on Qwen4-35B-A3B discrete RDNA3 (gfx1100/1101/1102), Q8_0 HC introduces
                    // mean KLD=0.0132 (max 0.0368, 1/10 top-1 flip on RX 7900 XT) and consumes ~1 GiB VRAM needed by
                    // hot experts (-18.5% MTP decode on RX 7900 XT: 89.5 vs 106.0 tok/s). Default BF16; STRATA_HC_Q8=1 opts in.
                    std::fprintf(stderr, "strata: gfx11 (RDNA3): keeping bf16 hyper-connection read by default (#8345); "
                                         "STRATA_HC_Q8=1 forces Q8_0\n");
                    return false;
#else
                    std::fprintf(stderr, "strata: gfx11 (RDNA3): 8-bit hyper-connection weights are on (quantized at load, "
                                         "decode faster, answers can differ slightly); STRATA_HC_Q8=0 or STRATA_GFX11_DEFAULTS=0 keeps the bf16 read\n");
                    return true;
#endif
                }
            }
        }
        const char* d = std::getenv("STRATA_GFX12_DEFAULTS");
        if (d != nullptr && d[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p;
        const bool got_p = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        (void) cudaGetLastError();
        if (got_p && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) {
            std::fprintf(stderr, "strata: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (dual-Q8 GGUF pairs, "
                                 "decode faster); STRATA_HC_Q8=0 keeps the bf16 read\n");
            return true;
        }
        // X1 (#9413): discrete RDNA2 (RX 6000: gfx1030 / gfx1031 / gfx1032) reads native dual-Q8_0 HC projections directly
        // (-317 MB/tok, +~300 MiB VRAM = +257 Q3_K experts; guarded below so non-Q8_0 pairs like UD-IQ4_XS keep BF16).
        if (got_p && !p.integrated && strata::core::gfx_arch_is_discrete_rdna2(p.gcnArchName) &&
            !strata::core::gfx103_defaults_disabled(strata::qwen_defaults_026())) {
            std::fprintf(stderr, "strata: gfx103x (RDNA2): 8-bit hyper-connection weights are on for dual-Q8_0 GGUF pairs "
                                 "(-317 MB/tok, +~300 MiB VRAM, #9413); STRATA_HC_Q8=0 or STRATA_GFX103_DEFAULTS=0 keeps the bf16 read\n");
            return true;
        }
        return false;
#else
        return false;
#endif
    }();
    return on;
}
// STRATA_HC_Q8_ALL_STAGES=1: the Q8_0 hyper-connection rows of every layer are copied to every stage (the behaviour before #3559)
bool hc_q8_stage_local() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_ALL_STAGES"); return !(v != nullptr && v[0] == '1'); }();
    return on;
}
// STRATA_HC_Q8_INJECT=1: the F32 inject rows get a Q8_0 copy too (S25)
bool hc_q8_inject_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_INJECT"); return v && v[0] == '1'; }();
    return on;
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// X1 (#8345): map an HC down/up weight name to its paired partner so Q8_0 HC only activates when BOTH matrices of the pair
// are natively Q8_0 in the GGUF (preventing double-quantization of Q4_K/Q6_K/BF16 hc_*_up matrices in UD-IQ4_XS etc.).
std::string hc_q8_pair_partner(const std::string& name) {
    if (name == "output_hc_down.weight") return "output_hc_up.weight";
    if (name == "output_hc_up.weight") return "output_hc_down.weight";
    constexpr const char* kDown = "_down.weight";
    constexpr const char* kUp = "_up.weight";
    if (name.ends_with(kDown)) return name.substr(0, name.size() - std::strlen(kDown)) + kUp;
    if (name.ends_with(kUp)) return name.substr(0, name.size() - std::strlen(kUp)) + kDown;
    return {};
}
// Opt-in override to allow requantizing non-Q8_0 HC matrices to Q8_0 at load (legacy pre-X1 behavior).
bool hc_q8_requant_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_Q8_REQUANT");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
std::set<std::string> collect_dual_q8_hc_names(const std::vector<std::string>& shards) {
    std::set<std::string> q8_all;
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& t : g.tensors()) {
                if (t.type == 8 && t.shape.size() >= 2 &&
                    std::all_of(t.shape.begin() + 2, t.shape.end(), [](uint64_t d) { return d == 1; }) &&
                    hc_q8_name(t.name) && !t.name.ends_with("_inject.weight")) {
                    q8_all.insert(t.name);
                }
            }
        }
    } catch (const std::exception&) {}
    std::set<std::string> dual;
    for (const auto& name : q8_all) {
        const std::string partner = hc_q8_pair_partner(name);
        if (!partner.empty() && q8_all.count(partner)) dual.insert(name);
    }
    return dual;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        // Include the split MLA query and KV projection weights.
        ".attn_q_a.weight", ".attn_q_b.weight", ".attn_kv_a_mqa.weight",
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
        ".ffn_routed_down.weight", ".ffn_routed_up.weight",
        ".hc_attn_fn.weight", ".hc_ffn_fn.weight",
        ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight",
        ".indexer_compressor_gate.weight", ".indexer_compressor_value.weight",
        ".engram_kv.weight", ".nextn.eh_proj.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
bool is_2d_shape(const std::vector<uint64_t>& shape) {
    return shape.size() >= 2 &&
           std::all_of(shape.begin() + 2, shape.end(), [](uint64_t d) { return d == 1; });
}
#ifdef STRATA_Q4_LITE
// #12320: iq_pack.py --direct-native skips the 4 merged Qwen4 tensors (attn_qkv_gate, ssm_beta_alpha,
// hc_attn_down_inject, hc_ffn_down_inject) from index.txt, while gguf_reader.hpp splits them on load into
// 8 canonical tensors. Recognize those 8 split canonical tensors when absent from table.table_ so
// --direct-native works end-to-end without rebuilding trunk40.gguf.
bool is_qwen4_direct_split_quant(const std::string& name) {
    return name.rfind("blk.", 0) == 0 &&
           (name.ends_with(".attn_qkv.weight") || name.ends_with(".attn_gate.weight"));
}
bool is_qwen4_direct_split_bf16(const std::string& name) {
    return name.rfind("blk.", 0) == 0 &&
           (name.ends_with(".ssm_beta.weight") || name.ends_with(".ssm_alpha.weight") ||
            name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_attn_inject.weight") ||
            name.ends_with(".hc_ffn_down.weight") || name.ends_with(".hc_ffn_inject.weight"));
}
bool is_qwen4_direct_split_hc_down(const std::string& name) {
    return name.rfind("blk.", 0) == 0 &&
           (name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_ffn_down.weight"));
}
inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t) ((u + 0x7fffu + lsb) >> 16);
}
inline float fp16_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            uint32_t em = m, ee = 127 - 14;
            while ((em & 0x400u) == 0) { em <<= 1; --ee; }
            u = s | (ee << 23) | ((em & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
bool qwen4_split_tensor_to_bf16(const strata::GgufFile& gguf, const strata::TensorInfo& tensor,
                                std::vector<uint16_t>& out, std::string& err) {
    const uint64_t ne0 = tensor.shape[0], ne1 = tensor.shape[1];
    const uint64_t n = ne0 * ne1;
    out.resize((size_t) n);
    const void* src = gguf.tensor_data(tensor);
    if (tensor.type == 30) {           // BF16
        std::memcpy(out.data(), src, (size_t) n * sizeof(uint16_t));
        return true;
    }
    if (tensor.type == 0) {            // F32
        const float* p = static_cast<const float*>(src);
        for (uint64_t i = 0; i < n; ++i) out[(size_t) i] = f32_to_bf16_rne(p[i]);
        return true;
    }
    if (tensor.type == 1) {            // F16
        const uint16_t* p = static_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < n; ++i) out[(size_t) i] = f32_to_bf16_rne(fp16_to_f32_host(p[i]));
        return true;
    }
    if (tensor.type == 8 && (n % 32u) == 0u) {  // Q8_0
        const uint8_t* p = static_cast<const uint8_t*>(src);
        const uint64_t nb = n / 32u;
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = p + b * 34u;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = fp16_to_f32_host(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (uint64_t k = 0; k < 32u; ++k) out[(size_t) (b * 32u + k)] = f32_to_bf16_rne(d * (float) qs[k]);
        }
        return true;
    }
    // #12744: support quantized K-quant / IQ / legacy block types (e.g. Q5_K type 13, Q6_K type 14)
    // in split Qwen4 dense tensors (hc_*_down_inject, ssm_beta_alpha, and HC residency fallback).
    {
        auto dequant_blocks = [&](uint64_t blk_elems, uint64_t blk_bytes, auto fn) -> bool {
            if ((n % blk_elems) != 0u) return false;
            const uint8_t* p = static_cast<const uint8_t*>(src);
            const uint64_t nb = n / blk_elems;
            float tmp[256];
            for (uint64_t b = 0; b < nb; ++b) {
                fn(p + b * blk_bytes, tmp);
                for (uint64_t k = 0; k < blk_elems; ++k)
                    out[(size_t) (b * blk_elems + k)] = f32_to_bf16_rne(tmp[k]);
            }
            return true;
        };
        if (tensor.type == 2  && dequant_blocks(32u,  18u, strata::dequantize_q4_0))   return true;  // Q4_0
        if (tensor.type == 6  && dequant_blocks(32u,  22u, strata::dequantize_q5_0))   return true;  // Q5_0
        if (tensor.type == 7  && dequant_blocks(32u,  24u, strata::dequantize_q5_1))   return true;  // Q5_1
        if (tensor.type == 11 && dequant_blocks(256u, 110u, strata::dequantize_q3_K))  return true;  // Q3_K
        if (tensor.type == 12 && dequant_blocks(256u, 144u, strata::dequantize_q4_K))  return true;  // Q4_K
        if (tensor.type == 13 && dequant_blocks(256u, 176u, strata::dequantize_q5_K))  return true;  // Q5_K
        if (tensor.type == 14 && dequant_blocks(256u, 210u, strata::dequantize_q6_K))  return true;  // Q6_K
        if (tensor.type == 20 && dequant_blocks(32u,  18u, strata::dequantize_iq4_nl)) return true;  // IQ4_NL
        if (tensor.type == 23 && dequant_blocks(256u, 136u, strata::dequantize_iq4_xs)) return true; // IQ4_XS
    }
    err = "native dense: unsupported GGUF type " + std::to_string(tensor.type) + " for split tensor " + tensor.name;
    return false;
}
#endif
// #4741: a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30; Heretic v2 IQ4_NL has its layer-0 attn_gate so)
// has no native kernel.  Its siblings are Q8_0, so it is served as Q8_0 made from the file's BF16 values (ggml's rounding), and
// the dispatchers that need a native projection find one.  The pack's BF16 copy stays where it is.
bool bf16_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && is_2d_shape(tensor.shape) &&
           !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
}
// Shared-expert weights are read as raw 34-byte Q8_0 blocks by moe_sh9_q4.cuh; keep them raw under STRATA_Q8_SOA_SM120.
[[maybe_unused]] bool is_shexp_weight(const std::string& name) {
    return name.ends_with(".ffn_gate_shexp.weight") ||
           name.ends_with(".ffn_up_shexp.weight") ||
           name.ends_with(".ffn_down_shexp.weight");
}
bool q8_soa_sm120_wants_inplace(const strata::TensorInfo& tensor, int n_in, int n_out) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    return tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" && !is_shexp_weight(tensor.name) &&
           strata::kernels::native_q8_0_soa_sm120_enabled() &&
           strata::kernels::native_q8_0_soa_sm120_eligible(n_in, n_out);
#else
    (void) tensor;
    (void) n_in;
    (void) n_out;
    return false;
#endif
}
// A Q8_0 matrix takes a second slice (or allocation) only when decode keeps a separate packed copy.
bool arena_packed_copy(const strata::TensorInfo& tensor, int n_in, int n_out) {
    return tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
           strata::kernels::native_q8_0_packed_enabled() &&
           !(strata::kernels::native_q8_0_inplace_enabled() &&
             strata::kernels::native_q8_0_inplace_eligible(n_in, n_out)) &&
           !q8_soa_sm120_wants_inplace(tensor, n_in, n_out) &&
           strata::kernels::native_q8_0_packed_eligible(n_in, n_out);
}
#ifdef STRATA_Q4_LITE
// The packed decode copy `load` makes of a Q6_K / Q4_K / Q5_K / IQ4_XS matrix, 0 for none. It is its own allocation, never in the arena.
uint64_t packed_k_bytes(const strata::TensorInfo& tensor, int n_in, int n_out) {
    if (tensor.name == "blk.1.ple_key.weight" || n_in % 256 != 0 || n_in < 1024 || n_out < 512) return 0;
    if (tensor.type == 14 && strata::kernels::native_q6_k_packed_enabled())
        return strata::kernels::native_q6_k_packed_bytes(n_in, n_out);
    if ((tensor.type == 12 || tensor.type == 13 || tensor.type == 23) && strata::kernels::native_q45_k_packed_enabled())
        return strata::kernels::native_q45_k_packed_bytes((int) tensor.type, n_in, n_out);
    return 0;
}
#endif
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    void* data_ptr;
    DevicePtr data;
    void* packed_ptr;
    DevicePtr packed;   // STRATA_Q8_PACKED=1 copy, or null
    bool inplace_packed = false;
    bool soa_sm120_inplace = false;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    is_2d_shape(tensor.shape))
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
#ifdef STRATA_Q4_LITE
void NativeDense::set_tp2_rank(int rank) { g_tp2_rank = rank; }
#endif
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table without loading weights. A later stage's projections are not
// on the card when the split search prices that stage. Match the arena plan when enabled, otherwise keep the
// per-matrix price (#1238). A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen, hc_seen;
#if defined(STRATA_USE_HIP)
        const bool hip_dual_guard = hc_q8_env() && !hc_q8_requant_env() && !shards.empty();
        const std::set<std::string> dual_q8_hc = hip_dual_guard ? collect_dual_q8_hc_names(shards) : std::set<std::string>{};
#endif
        bool arena_on = dense_arena_enabled_or_default(std::getenv("STRATA_NATIVE_DENSE_ARENA"), /*default_on=*/true);
        auto price_matrix = [&](uint64_t sz) -> uint64_t {
            return arena_on ? dense_arena_align_up(sz) : alloc_bytes(sz);
        };
#ifdef STRATA_Q4_LITE
        uint64_t total = 0, separate = 0;   // separate: the packed copies outside the arena
#else
        uint64_t total = 0;
#endif
        auto in_stage = [&](const std::string& name) {   // a blk.<l>. tensor of layers [lb, le); the rest belongs to every stage
            if (name.rfind("blk.", 0) != 0) return true;
            const long l = std::strtol(name.c_str() + 4, nullptr, 10);
            return l >= lb && l < le;
        };
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                // STRATA_HC_Q8: `load` copies the GGUF's Q8_0 hyper-connection rows of its layers (and the final mixer's)
                // to the card, one cudaMalloc each, and the pack's bf16 rows get a Q8_0 copy below: priced as `load` makes them
                if (hc_q8_env() && hc_q8_name(tensor.name) && is_2d_shape(tensor.shape)) {
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
#if defined(STRATA_USE_HIP)
                    const bool pair_ok = f32_inject || !hip_dual_guard || dual_q8_hc.count(tensor.name) != 0;
#else
                    constexpr bool pair_ok = true;
#endif
                    if ((tensor.type == 8 || f32_inject) && pair_ok && (!hc_q8_stage_local() || in_stage(tensor.name)) &&
                        hc_seen.insert(tensor.name).second) {
                        const auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end() && found->second.ne0 % 32 == 0 &&
                            tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1)
                            total += price_matrix((uint64_t) found->second.ne0 / 32 * 34 * (uint64_t) found->second.ne1);
#ifdef STRATA_Q4_LITE
                        else if (found == table.table_.end() && is_qwen4_direct_split_bf16(tensor.name) &&
                                 tensor.shape[0] % 32 == 0)
                            total += price_matrix((uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1]);
#endif
                    }
                }
#ifdef STRATA_Q4_LITE
                if (is_qwen4_direct_split_bf16(tensor.name) && is_2d_shape(tensor.shape) && in_stage(tensor.name) &&
                    table.table_.find(tensor.name) == table.table_.end() && seen.insert(tensor.name).second) {
                    total += price_matrix(tensor.shape[0] * tensor.shape[1] * sizeof(uint16_t));
                    continue;
                }
#endif
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.rfind("blk.", 0) == 0 && tensor.name.find("ple") == std::string::npos) {   // `load` takes the PLE key on every stage
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                if (!seen.insert(tensor.name).second) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
#ifdef STRATA_Q4_LITE
                    if (is_qwen4_direct_split_quant(tensor.name) && is_2d_shape(tensor.shape) &&
                        tensor.shape[0] > 0 && tensor.shape[0] <= INT_MAX &&
                        tensor.shape[1] > 0 && tensor.shape[1] <= INT_MAX) {
                        if (tensor.type == 30 && tensor.shape[0] % 32 == 0) {
                            total += price_matrix(tensor.shape[0] / 32 * 34 * tensor.shape[1]);
                            continue;
                        }
                        if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                        const auto bytes = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) tensor.shape[0], (int) tensor.shape[1]);
                        total += price_matrix(bytes);
                        if (arena_packed_copy(tensor, (int) tensor.shape[0], (int) tensor.shape[1]))
                            total += price_matrix(bytes);
                        separate += alloc_bytes(packed_k_bytes(tensor, (int) tensor.shape[0], (int) tensor.shape[1]));
                        continue;
                    }
#endif
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (bf16_as_q8_0(tensor, ref)) {   // #4741
                    total += price_matrix((uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1);
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || !is_2d_shape(tensor.shape) ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1);
                total += price_matrix(bytes);
#ifdef STRATA_Q4_LITE
                if (arena_packed_copy(tensor, (int) ref.ne0, (int) ref.ne1))
                    total += price_matrix(bytes);
                separate += alloc_bytes(packed_k_bytes(tensor, (int) ref.ne0, (int) ref.ne1));
#else
                if (arena_on && arena_packed_copy(tensor, (int) ref.ne0, (int) ref.ne1))
                    total += price_matrix(bytes);
#endif
            }
        }
#if defined(STRATA_USE_HIP)
        if (hc_q8_env() && !hip_dual_guard)   // a bf16 pack (or explicit STRATA_HC_Q8_REQUANT=1)
#else
        if (hc_q8_env())   // a bf16 pack: `load` quantizes the layers' down / up projections that the GGUF does not carry as Q8_0
#endif
            for (const auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_stage(name) || !hc_q8_name(name) || hc_seen.count(name) ||
                    !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                    continue;
                if (ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1) total += price_matrix((uint64_t) ref.elements / 32 * 34);
            }
#ifdef STRATA_Q4_LITE
        out = (arena_on ? dense_arena_granule_bytes(total) : total) + separate;
#else
        out = arena_on ? dense_arena_granule_bytes(total) : total;
#endif
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// STRATA_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
// (STRATA_PP_TWIN: the second prompt unit of a card has its own, 32 entries on - scratch_lane.hpp)
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    release();
}

void NativeDense::release() {
    // what the destructor always did first: no HC scratch pointer and no packed-Q8 registry key may outlive the memory
    for (auto& dev : g_hc_scratch)
        for (auto& cl : dev)
            for (void*& b : cl)
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) b = nullptr;
    for (const void* p : packed_keys_) {
        strata::kernels::native_q8_0_packed_unregister(p);
        strata::kernels::native_q6_k_packed_unregister(p);
        strata::kernels::native_q45_k_packed_unregister(p);
    }
    for (const void* p : hc_soa_keys_) strata::kernels::fused_gr_hc_soa128_unregister(p);
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
    scratch_ = nullptr;
    weights_.clear();
    packed_keys_.clear();
    hc_soa_keys_.clear();
    deferred_packs_.clear();
    layer_bytes_.clear();
    bytes_ = 0;
    tensor_count_ = 0;
}

uint64_t NativeDense::bytes_in(int64_t lo, int64_t hi) const {
    uint64_t n = 0;
    for (int64_t l = std::max<int64_t>(lo, 0); l < hi && l < (int64_t) layer_bytes_.size(); ++l) n += layer_bytes_[(size_t) l];
    return n;
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi, bool defer_packed) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    auto layer_of = [&](const std::string& name) -> int64_t {   // the layer of a blk.<l>. tensor, -1 otherwise
        if (name.rfind("blk.", 0) != 0) return -1;
        return std::strtoll(name.c_str() + 4, nullptr, 10);
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
#ifdef STRATA_Q4_LITE
    tp2_rank_ = g_tp2_rank;
    const int tp2_r = tp2_rank_;
#endif
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
        size_t hc_q8_count = 0;
        std::vector<uint64_t> per_layer;
#ifdef STRATA_Q4_LITE
        uint64_t separate = 0;            // the packed copies outside the arena
#endif
        uint64_t split_count = 0, split_tensors = 0, split_listed_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        // Pack NativeDense into one contiguous 256 B-aligned arena by default on both CUDA and HIP
        // (eliminates per-matrix 2 MiB driver granule fragmentation: saves ~200-300+ MiB VRAM on 1-GPU & multi-GPU
        // layer-split; verified bit-exact on sm_86, sm_120, and RDNA). STRATA_NATIVE_DENSE_ARENA=0 disables.
        const char* const arena_env = std::getenv("STRATA_NATIVE_DENSE_ARENA");
        const bool arena_from_default = (arena_env == nullptr || arena_env[0] == '\0');
        bool arena_on = dense_arena_enabled_or_default(arena_env, /*default_on=*/true);
#if defined(STRATA_USE_HIP)
        const bool hip_dual_guard_plan = hc_q8_env() && !hc_q8_requant_env() && !shards.empty();
        const std::set<std::string> dual_q8_hc_plan = hip_dual_guard_plan ? collect_dual_q8_hc_names(shards) : std::set<std::string>{};
#endif
        DenseArena arena;
        DevicePtr arena_own;
        if (arena_on) {
            std::set<std::string> p_seen, p_hc_seen;
            for (const auto& path : shards) {
                strata::GgufFile gguf(path);
                for (const auto& tensor : gguf.tensors()) {
                    if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                        (in_range(tensor.name) || tensor.name.find("ple") != std::string::npos) &&
                        p_seen.insert(tensor.name).second) {
                        auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end()) {
                            const auto& ref = found->second;
#ifdef STRATA_Q4_LITE
                            const Tp2SliceSpec tsp = tp2_slice_for(tensor.name, ref.ne0, ref.ne1, tp2_r);
                            const int64_t p_ne0 = tsp.sliced ? tsp.new_ne0 : ref.ne0;
                            const int64_t p_ne1 = tsp.sliced ? tsp.new_ne1 : ref.ne1;
#else
                            const int64_t p_ne0 = ref.ne0, p_ne1 = ref.ne1;
#endif
                            if (bf16_as_q8_0(tensor, ref)) {
                                const uint64_t q8b = (uint64_t) p_ne0 / 32 * 34 * (uint64_t) p_ne1;
                                if (!arena.plan_add(q8b)) { err = "native dense arena overflow"; return false; }
                            } else if (strata::kernels::native_mmvq_supported(tensor.type) &&
                                       !(tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) &&
                                       ref.quantized() && is_2d_shape(tensor.shape) &&
                                       ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX &&
                                       tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1) {
                                const uint64_t mb = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) p_ne0, (int) p_ne1);
                                if (!arena.plan_add(mb)) { err = "native dense arena overflow"; return false; }
                                if (!defer_packed && arena_packed_copy(tensor, (int) p_ne0, (int) p_ne1)) {
                                    if (!arena.plan_add(mb)) { err = "native dense arena overflow"; return false; }
                                }
                            }
                        }
#ifdef STRATA_Q4_LITE
                        else if (is_qwen4_direct_split_quant(tensor.name) && is_2d_shape(tensor.shape) &&
                                 tensor.shape[0] > 0 && tensor.shape[0] <= INT_MAX &&
                                 tensor.shape[1] > 0 && tensor.shape[1] <= INT_MAX) {
                            const Tp2SliceSpec tsp = tp2_slice_for(tensor.name, (int64_t) tensor.shape[0], (int64_t) tensor.shape[1], tp2_r);
                            const int64_t p_ne0 = tsp.sliced ? tsp.new_ne0 : (int64_t) tensor.shape[0];
                            const int64_t p_ne1 = tsp.sliced ? tsp.new_ne1 : (int64_t) tensor.shape[1];
                            if (tensor.type == 30 && p_ne0 % 32 == 0) {
                                const uint64_t q8b = (uint64_t) p_ne0 / 32 * 34 * (uint64_t) p_ne1;
                                if (!arena.plan_add(q8b)) { err = "native dense arena overflow"; return false; }
                            } else if (strata::kernels::native_mmvq_supported(tensor.type)) {
                                const uint64_t mb = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) p_ne0, (int) p_ne1);
                                if (!arena.plan_add(mb)) { err = "native dense arena overflow"; return false; }
                                if (!defer_packed && arena_packed_copy(tensor, (int) p_ne0, (int) p_ne1)) {
                                    if (!arena.plan_add(mb)) { err = "native dense arena overflow"; return false; }
                                }
                            }
                        }
#endif
                    }
#ifdef STRATA_Q4_LITE
                    if (is_qwen4_direct_split_bf16(tensor.name) && !outside(tensor.name) && in_range(tensor.name) &&
                        is_2d_shape(tensor.shape) && table.table_.find(tensor.name) == table.table_.end() &&
                        p_seen.insert(tensor.name).second) {
                        // #12633: when STRATA_HC_Q8=1 serves this Q8_0 hc_*_down tensor directly in ref.hc_q8,
                        // skip planning a redundant BF16 copy in the arena (matches upload loop below).
                        const bool skip_bf16_for_hc_q8 =
                            hc_q8_env() && tensor.type == 8 && is_qwen4_direct_split_hc_down(tensor.name) &&
                            (tensor.shape[0] % 32 == 0)
#if defined(STRATA_USE_HIP)
                            && (!hip_dual_guard_plan || dual_q8_hc_plan.count(tensor.name) > 0)
#endif
                            ;
                        if (!skip_bf16_for_hc_q8) {
                            const Tp2SliceSpec tsp = tp2_slice_for(tensor.name, (int64_t) tensor.shape[0], (int64_t) tensor.shape[1], tp2_r);
                            const uint64_t sb = (uint64_t) (tsp.sliced ? tsp.new_ne0 : (int64_t) tensor.shape[0]) *
                                                (uint64_t) (tsp.sliced ? tsp.new_ne1 : (int64_t) tensor.shape[1]) * sizeof(uint16_t);
                            if (!arena.plan_add(sb)) { err = "native dense arena overflow"; return false; }
                        }
                    }
#endif
                    if (hc_q8_env() && hc_q8_name(tensor.name) && is_2d_shape(tensor.shape)) {
                        const bool f32_inj = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
#if defined(STRATA_USE_HIP)
                        if (!f32_inj && hip_dual_guard_plan && dual_q8_hc_plan.count(tensor.name) == 0) continue;
#endif
                        if ((tensor.type == 8 || f32_inj) && (!hc_q8_stage_local() || in_range(tensor.name)) &&
                            p_hc_seen.insert(tensor.name).second) {
                            auto found = table.table_.find(tensor.name);
                            if (found != table.table_.end() && found->second.ne0 % 32 == 0 &&
                                tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1) {
                                const uint64_t hb = (uint64_t) found->second.ne0 / 32 * 34 * (uint64_t) found->second.ne1;
                                if (!arena.plan_add(hb)) { err = "native dense arena overflow"; return false; }
                            }
#ifdef STRATA_Q4_LITE
                            else if (found == table.table_.end() && is_qwen4_direct_split_bf16(tensor.name) &&
                                     tensor.shape[0] % 32 == 0) {
                                const uint64_t hb = tensor.shape[0] / 32 * 34 * tensor.shape[1];
                                if (!arena.plan_add(hb)) { err = "native dense arena overflow"; return false; }
                            }
#endif
                        }
                    }
                }
            }
            if (hc_q8_env()) {
#if defined(STRATA_USE_HIP)
                if (hc_q8_requant_env())
#endif
                for (const auto& [name, ref] : table.table_) {
                    if (ref.q8_scale != nullptr || ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                        !hc_q8_name(name) || p_hc_seen.count(name) ||
                        !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                        continue;
                    if (ref.data == nullptr && ref.resident) continue;
                    if (ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1) {
                        const uint64_t hb = (uint64_t) ref.elements / 32 * 34;
                        if (!arena.plan_add(hb)) { err = "native dense arena overflow"; return false; }
                    }
                }
            }
            if (arena.cap > 0) {
                size_t fb0 = 0, tb0 = 0, fb1 = 0, tb1 = 0;
                (void) cudaMemGetInfo(&fb0, &tb0);
                void* raw = nullptr;
                const auto st = cudaMalloc(&raw, arena.cap);
                if (st != cudaSuccess) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "native dense: STRATA_NATIVE_DENSE_ARENA=1 arena alloc (%.1f MiB) declined (%s); falling back to per-matrix allocations (A8)\n",
                                 (double) arena.cap / 1048576.0, cudaGetErrorString(st));
                    arena_on = false;
                } else {
                    arena_own.reset(raw);
                    arena.bind(raw);
                    (void) cudaMemGetInfo(&fb1, &tb1);
                    const double drop_mib = fb0 > fb1 ? (double) (fb0 - fb1) / 1048576.0 : 0.0;
                    std::fprintf(stderr, "native dense: STRATA_NATIVE_DENSE_ARENA=1%s: %llu matrices packed into 1 arena "
                                         "(%.1f MiB slab, %.1f MiB actual free drop)\n",
                                 arena_from_default ? " (default)" : "",
                                 (unsigned long long) arena.count, (double) arena.cap / 1048576.0, drop_mib);
                }
            }
        }
        auto alloc_weight = [&](uint64_t n, void*& out_ptr, DevicePtr& own) -> cudaError_t {
            if (arena_on && arena.base != nullptr) {
                out_ptr = arena.carve(n);
                own.reset();
                return out_ptr != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
            }
            void* raw = nullptr;
            const auto st = cudaMalloc(&raw, n);
            if (st == cudaSuccess) {
                own.reset(raw);
                out_ptr = raw;
            }
            return st;
        };
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                // Validate that the file can be read before selecting the execution backend.
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number ||
                       count->u != split_count || number->u == 0 || number->u >= split_count) {
                // #12271: tolerate stale per-shard split.tensors.count (e.g. Unsloth BF16 engram shard updated
                // by set_split.py); the combined tensor count across all shards is verified below against shard 0.
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            split_listed_tensors += gguf.listed_tensors();
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    strata::kernels::native_mmvq_supported(tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            for (const auto& tensor : gguf.tensors()) {
#ifdef STRATA_Q4_LITE
                // #12320: synthesize and upload missing BF16 split Qwen4 tensors (ssm_beta/alpha, hc_*_down/inject)
                // omitted by iq_pack.py --direct-native so layer.cpp and hc_q8 find them in table.table_.
                if (is_qwen4_direct_split_bf16(tensor.name) && !outside(tensor.name) && in_range(tensor.name) &&
                    is_2d_shape(tensor.shape) && table.table_.find(tensor.name) == table.table_.end()) {
                    if (!seen.insert(tensor.name).second) {
                        err = "native dense: duplicate tensor " + tensor.name; return false;
                    }
                    // #12633: when STRATA_HC_Q8=1 will populate ref.hc_q8 from this Q8_0 hc_*_down tensor below,
                    // register the shape-only BF16 entry without uploading a redundant BF16 duplicate (~160 MiB saved).
                    const bool skip_bf16_for_hc_q8 =
                        hc_q8_env() && tensor.type == 8 && is_qwen4_direct_split_hc_down(tensor.name) &&
                        (tensor.shape[0] % 32 == 0)
#if defined(STRATA_USE_HIP)
                        && (!hip_dual_guard_plan || dual_q8_hc_plan.count(tensor.name) > 0)
#endif
                        ;
                    if (skip_bf16_for_hc_q8) {
                        WeightRef wr;
                        wr.data = nullptr;
                        wr.resident = false;
                        wr.bytes = 0;
                        wr.ne0 = (int64_t) tensor.shape[0];
                        wr.ne1 = (int64_t) tensor.shape[1];
                        wr.elements = wr.ne0 * wr.ne1;
                        wr.kind = WeightKind::Bf16InF32;
                        wr.code_bits = 0;
                        table.table_[tensor.name] = wr;
                        continue;
                    }
                    std::vector<uint16_t> bf16;
                    if (!qwen4_split_tensor_to_bf16(gguf, tensor, bf16, err)) return false;
                    const Tp2SliceSpec tsp = tp2_slice_for(tensor.name, (int64_t) tensor.shape[0], (int64_t) tensor.shape[1], tp2_r);
                    int64_t out_ne0 = (int64_t) tensor.shape[0], out_ne1 = (int64_t) tensor.shape[1];
                    if (tsp.sliced) {
                        std::vector<uint8_t> sl = tp2_slice_bytes(bf16.data(), 30, out_ne0, out_ne1, tsp);
                        bf16.resize(sl.size() / sizeof(uint16_t));
                        std::memcpy(bf16.data(), sl.data(), sl.size());
                        out_ne0 = tsp.new_ne0;
                        out_ne1 = tsp.new_ne1;
                    }
                    const uint64_t bytes = (uint64_t) bf16.size() * sizeof(uint16_t);
                    void* data_ptr = nullptr;
                    DevicePtr data;
                    auto status = alloc_weight(bytes, data_ptr, data);
                    if (status == cudaSuccess) status = cudaMemcpy(data_ptr, bf16.data(), bytes, cudaMemcpyHostToDevice);
                    if (status != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                    }
                    WeightRef wr;
                    wr.data = data_ptr;
                    wr.resident = true;
                    wr.bytes = bytes;
                    wr.ne0 = out_ne0;
                    wr.ne1 = out_ne1;
                    wr.elements = wr.ne0 * wr.ne1;
                    wr.kind = WeightKind::Bf16InF32;
                    wr.code_bits = 0;
                    table.table_[tensor.name] = wr;
                    if (data) weights_.push_back(data.release());
                    total += bytes;
                    allocated += arena_on ? dense_arena_align_up(bytes) : alloc_bytes(bytes);
                    continue;
                }
#endif
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
#ifdef STRATA_Q4_LITE
                    if (is_qwen4_direct_split_quant(tensor.name) && is_2d_shape(tensor.shape) &&
                        tensor.shape[0] > 0 && tensor.shape[0] <= INT_MAX &&
                        tensor.shape[1] > 0 && tensor.shape[1] <= INT_MAX) {
                        WeightRef wr;
                        wr.data = nullptr;
                        wr.resident = false;
                        wr.bytes = 0;
                        wr.ne0 = (int64_t) tensor.shape[0];
                        wr.ne1 = (int64_t) tensor.shape[1];
                        wr.elements = wr.ne0 * wr.ne1;
                        wr.kind = tensor.type == 30 ? WeightKind::Bf16InF32 : WeightKind::Verbatim;
                        wr.code_bits = tensor.type == 30 ? 0 : 8;
                        found = table.table_.emplace(tensor.name, wr).first;
                    } else
#endif
                    {
                        err = "native dense: tensor absent from canonical table: " + tensor.name;
                        return false;
                    }
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
#ifdef STRATA_Q4_LITE
                    const Tp2SliceSpec tsp = tp2_slice_for(tensor.name, ref.ne0, ref.ne1, tp2_r);
                    std::vector<uint8_t> sl_bf16;
                    const uint16_t* bf_ptr = (const uint16_t*) gguf.tensor_data(tensor);
                    if (tsp.sliced) {
                        sl_bf16 = tp2_slice_bytes(bf_ptr, 30, ref.ne0, ref.ne1, tsp);
                        bf_ptr = reinterpret_cast<const uint16_t*>(sl_bf16.data());
                        ref.ne0 = tsp.new_ne0;
                        ref.ne1 = tsp.new_ne1;
                        ref.elements = ref.ne0 * ref.ne1;
                    }
#else
                    const uint16_t* bf_ptr = (const uint16_t*) gguf.tensor_data(tensor);
#endif
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(bf_ptr, n);
                    void* data_ptr = nullptr;
                    DevicePtr data;
                    auto status = alloc_weight(q8.size(), data_ptr, data);
                    if (status == cudaSuccess) status = cudaMemcpy(data_ptr, q8.data(), q8.size(), cudaMemcpyHostToDevice);
                    if (status != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8.size();
                    allocated += arena_on ? dense_arena_align_up(q8.size()) : alloc_bytes(q8.size());
                    std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str());
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8.size(), data_ptr, std::move(data), nullptr, DevicePtr()});
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || !is_2d_shape(tensor.shape) ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
#ifdef STRATA_Q4_LITE
                const Tp2SliceSpec tsp = tp2_slice_for(tensor.name, ref.ne0, ref.ne1, tp2_r);
                std::vector<uint8_t> tp2_buf;
                const void* src_tensor_ptr = gguf.tensor_data(tensor);
                if (tsp.sliced) {
                    tp2_buf = tp2_slice_bytes(src_tensor_ptr, (int) tensor.type, ref.ne0, ref.ne1, tsp);
                    if (tp2_buf.empty()) { err = "native dense: TP2 slice failed for " + tensor.name; return false; }
                    src_tensor_ptr = tp2_buf.data();
                    ref.ne0 = tsp.new_ne0;
                    ref.ne1 = tsp.new_ne1;
                    ref.elements = ref.ne0 * ref.ne1;
                }
#else
                const void* src_tensor_ptr = gguf.tensor_data(tensor);
#endif
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
                // #11641: On <= 20 GiB discrete HIP cards (e.g., 16 GB RX 9060 XT / RX 9070 / RX 6800 XT),
                // duplicating Q8_0 matrices for STRATA_Q8_PACKED consumes ~1.9 GiB (~658 expert cache slots).
                // Pack eligible Q8_0 matrices in-place (+0.0 MiB VRAM, bitwise-identical decode) unless
                // STRATA_Q8_INPLACE=0 explicitly opts out.
                static const int hip_tight_q8_inplace_flag = [] {
                    const char* v = std::getenv("STRATA_Q8_INPLACE");
                    if (v && v[0] == '0') return 0;
                    size_t fb = 0, tb = 0;
                    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
                    return (tb > 0 && tb <= (20ull << 30)) ? 1 : 0;
                }();
                const bool hip_tight_q8_inplace = hip_tight_q8_inplace_flag != 0;
#else
                const bool hip_tight_q8_inplace = false;
#endif
#ifdef STRATA_Q4_LITE
                const bool tp2_no_inplace = (tp2_r == 0 || tp2_r == 1);
#else
                constexpr bool tp2_no_inplace = false;
#endif
                const bool want_legacy_inplace = !tp2_no_inplace && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                                 (strata::kernels::native_q8_0_inplace_enabled() ||
                                                  (hip_tight_q8_inplace && strata::kernels::native_q8_0_packed_enabled())) &&
                                                 strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                const bool want_soa_inplace = !tp2_no_inplace && q8_soa_sm120_wants_inplace(tensor, (int) ref.ne0, (int) ref.ne1);
                void* data_ptr = nullptr;
                DevicePtr data;
                auto status = alloc_weight(bytes, data_ptr, data);
                const bool ptr_aligned16 = (reinterpret_cast<std::uintptr_t>(data_ptr) & 15u) == 0u;
                const bool do_soa_inplace = (status == cudaSuccess) && want_soa_inplace && ptr_aligned16;
                const bool do_inplace = want_legacy_inplace || do_soa_inplace;
                if (status == cudaSuccess) {
                    if (do_inplace) {
                        std::vector<uint8_t> host(bytes);
                        strata::kernels::native_q8_0_pack_host(src_tensor_ptr, host.data(), (int) ref.ne0,
                                                               (int) ref.ne1);
                        status = cudaMemcpy(data_ptr, host.data(), bytes, cudaMemcpyHostToDevice);
                    } else {
                        status = cudaMemcpy(data_ptr, src_tensor_ptr, bytes, cudaMemcpyHostToDevice);
                    }
                }
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                allocated += arena_on ? dense_arena_align_up(bytes) : alloc_bytes(bytes);
                {
                    const int64_t layer = layer_of(tensor.name);
                    if (layer >= 0) {
                        if (per_layer.size() <= (size_t) layer) per_layer.resize((size_t) layer + 1, 0);
                        per_layer[(size_t) layer] += bytes;
                    }
                }
                // STRATA_Q8_PACKED=1 / STRATA_Q6_PACKED=1 / STRATA_Q45_PACKED=1: a second, packed copy of an eligible
                // Q8_0 / Q6_K / Q4_K / Q5_K / IQ4_XS matrix for decode (the GGUF copy stays: the prompt GEMMs read it).
                // When defer_packed is true (A13 / #11588), record candidates here and materialize only after the expert
                // cache is sized and confirmed 100% resident so partial-VRAM cards never lose expert slots.
                void* packed_ptr = nullptr;
                DevicePtr packed;
                if (!do_inplace && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&   // the PLE has its own kernel
                    strata::kernels::native_q8_0_packed_enabled() &&
                    strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1)) {
                    if (defer_packed) {
                        deferred_packs_.push_back(DeferredPack{&ref, 8, tensor.name, path, bytes});
                    } else {
                        std::vector<uint8_t> host(bytes);
                        strata::kernels::native_q8_0_pack_host(src_tensor_ptr, host.data(), (int) ref.ne0,
                                                               (int) ref.ne1);
                        auto packed_status = alloc_weight(bytes, packed_ptr, packed);
                        if (packed_status == cudaSuccess)
                            packed_status = cudaMemcpy(packed_ptr, host.data(), bytes, cudaMemcpyHostToDevice);
                        if (packed_status != cudaSuccess) {
                            err = "native dense packed upload " + tensor.name + ": " + cudaGetErrorString(packed_status);
                            return false;
                        }
                    }
                } else if (!do_inplace && tensor.type == 14 && tensor.name != "blk.1.ple_key.weight" &&
                           strata::kernels::native_q6_k_packed_enabled() &&
                           ref.ne0 % 256 == 0 && ref.ne0 >= 1024 && ref.ne1 >= 512) {
                    const std::size_t pbytes = strata::kernels::native_q6_k_packed_bytes((int) ref.ne0, (int) ref.ne1);
                    if (defer_packed) {
                        deferred_packs_.push_back(DeferredPack{&ref, 14, tensor.name, path, (uint64_t) pbytes});
                    } else {
                        size_t free_b = 0, total_b = 0;
                        const bool vram_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (6ull << 30));
                        if (!vram_ok) (void) cudaGetLastError();
                        if (vram_ok) {
                            std::vector<uint8_t> host(pbytes);
                            strata::kernels::native_q6_k_pack_host(src_tensor_ptr, host.data(), (int) ref.ne0,
                                                                   (int) ref.ne1);
                            void* packed_allocation = nullptr;
                            auto packed_status = cudaMalloc(&packed_allocation, pbytes);
                            packed.reset(packed_allocation);
                            if (packed_status == cudaSuccess)
                                packed_status = cudaMemcpy(packed.get(), host.data(), pbytes, cudaMemcpyHostToDevice);
                            if (packed_status != cudaSuccess) {
                                packed.reset();
                                (void) cudaGetLastError();
                            }
                        }
                    }
                } else if (!do_inplace && (tensor.type == 12 || tensor.type == 13 || tensor.type == 23) &&
                           tensor.name != "blk.1.ple_key.weight" &&
                           strata::kernels::native_q45_k_packed_enabled() &&
                           ref.ne0 % 256 == 0 && ref.ne0 >= 1024 && ref.ne1 >= 512) {
                    const std::size_t pbytes = strata::kernels::native_q45_k_packed_bytes((int) tensor.type, (int) ref.ne0, (int) ref.ne1);
                    if (defer_packed) {
                        deferred_packs_.push_back(DeferredPack{&ref, (int) tensor.type, tensor.name, path, (uint64_t) pbytes});
                    } else {
                        size_t free_b = 0, total_b = 0;
                        const bool vram_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (6ull << 30));
                        if (!vram_ok) (void) cudaGetLastError();
                        if (vram_ok) {
                            std::vector<uint8_t> host(pbytes);
                            strata::kernels::native_q45_k_pack_host((int) tensor.type, src_tensor_ptr, host.data(),
                                                                    (int) ref.ne0, (int) ref.ne1);
                            void* packed_allocation = nullptr;
                            auto packed_status = cudaMalloc(&packed_allocation, pbytes);
                            packed.reset(packed_allocation);
                            if (packed_status == cudaSuccess)
                                packed_status = cudaMemcpy(packed.get(), host.data(), pbytes, cudaMemcpyHostToDevice);
                            if (packed_status != cudaSuccess) {
                                packed.reset();
                                (void) cudaGetLastError();
                            }
                        }
                    }
                }
#ifdef STRATA_Q4_LITE
                if (const uint64_t copy = packed_ptr ? bytes : packed ? packed_k_bytes(tensor, (int) ref.ne0, (int) ref.ne1) : 0) {
                    if (!packed_ptr || !arena_on) separate += alloc_bytes(copy);
                    if (const int64_t layer = layer_of(tensor.name); layer >= 0) per_layer[(size_t) layer] += copy;
                }
#endif
                if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: the dense formats as held, and the packed copies
                    strata::core::manifest::instance().tensors("dense", strata::gguf_type_name((uint32_t) tensor.type), 1, bytes);
                    if (packed_ptr) strata::core::manifest::instance().tensors("dense_packed_copy", "Q8_0", 1, bytes);
                }
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, data_ptr, std::move(data), packed_ptr,
                                          std::move(packed), do_inplace, do_soa_inplace});
            }
            if (strata::core::manifest::enabled()) {
                const char* v = std::getenv("STRATA_HC_Q8");
                strata::core::manifest::instance().path("dense", "hc_q8", hc_q8_env(),
                    hc_q8_env() ? (v != nullptr && v[0] == '1' ? "STRATA_HC_Q8=1" : "architecture default (gfx12 / gfx1151 HIP)")
                                : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                               : "off by default on this backend"));
            }
            if (hc_q8_env()) {
#if defined(STRATA_USE_HIP)
                const bool hip_dual_guard = !hc_q8_requant_env() && !shards.empty();
                const std::set<std::string> dual_q8_hc = hip_dual_guard ? collect_dual_q8_hc_names(shards) : std::set<std::string>{};
#endif
                for (const auto& tensor : gguf.tensors()) {
                    // S25: the F32 inject rows hold BF16-exact values: the read takes the pack's BF16 rows unless
                    // STRATA_HC_Q8_INJECT=1 asks for a Q8_0 copy
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || !is_2d_shape(tensor.shape)) continue;
#if defined(STRATA_USE_HIP)
                    // X1 (#8345): only activate Q8_0 HC when BOTH down & up of the pair are Q8_0 in the GGUF.
                    if (!f32_inject && hip_dual_guard && dual_q8_hc.count(tensor.name) == 0) continue;
#endif
                    // a trimmed layer split: another stage's layers are never read here, so their rows are not copied (the upload
                    // loop above and the bf16 pack path below already filter this way; PR #3559, havok2-htwo).
                    // STRATA_HC_Q8_ALL_STAGES=1 copies them as before.
                    if (hc_q8_stage_local() && (outside(tensor.name) || !in_range(tensor.name))) {
                        hc_q8_skipped_bytes += (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
                        ++hc_q8_skipped;
                        continue;
                    }
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    void* p = nullptr;
                    std::vector<uint8_t> q8;
                    if (f32_inject) q8 = q8_0_of((const float*) gguf.tensor_data(tensor), (uint64_t) ref.ne0 * (uint64_t) ref.ne1);
                    DevicePtr hc_own;
                    if (alloc_weight(bytes, p, hc_own) != cudaSuccess ||
                        cudaMemcpy(p, f32_inject ? (const void*) q8.data() : gguf.tensor_data(tensor), bytes,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                    }
                    ref.hc_q8 = p;
                    if (hc_own) weights_.push_back(hc_own.release());
                    hc_q8_bytes += bytes;
                    ++hc_q8_count;
                    allocated += arena_on ? dense_arena_align_up(bytes) : alloc_bytes(bytes);
                    strata::core::manifest::instance().tensors("dense_hc_q8_copy", f32_inject ? "F32->Q8_0" : "Q8_0", 1, bytes);
                }
            }
        }
        if (split_count > 1 && split_tensors > 0 && split_numbers.size() == split_count &&
            split_listed_tensors != split_tensors) {
            err = "native dense: split shards carry a different tensor count than shard 0";
            return false;
        }
#if defined(STRATA_USE_HIP)
        // X1 (#8345): on HIP, never silently requantize non-Q8_0 GGUF HC matrices (e.g. UD-IQ4_XS Q4_K/Q6_K/BF16 hc_*_up)
        // into Q8_0; only run the BF16->Q8_0 quantizer on pure BF16 packs or when STRATA_HC_Q8_REQUANT=1 is set.
        if (hc_q8_env() && (shards.empty() || hc_q8_requant_env())) {
#else
        if (hc_q8_env()) {
#endif
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            uint64_t made = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.q8_scale != nullptr || ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                void* p = nullptr;
                DevicePtr hc_own;
                if (alloc_weight(bytes, p, hc_own) != cudaSuccess) { err = "native dense (STRATA_HC_Q8) alloc " + name; return false; }
                if (hc_own) weights_.push_back(hc_own.release());
                if (skipped) {
                    std::vector<uint16_t> host;
                    if (!table.read_bf16_host(name, host, err)) return false;
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(host.data(), (uint64_t) host.size());
                    if (cudaMemcpy(p, q8.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + name; return false;
                    }
                } else {
                    strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p, (int64_t) nb, nullptr);
                }
                ref.hc_q8 = p;
                hc_q8_bytes += bytes;
                ++hc_q8_count;
                allocated += arena_on ? dense_arena_align_up(bytes) : alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) {
                err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        if (hc_q8_env() && strata::kernels::fused_gr_hc_soa128_enabled()) {
            size_t soa_repacked = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 == nullptr || name.rfind("blk.", 0) != 0 || !hc_q8_name(name)) continue;
                const bool is_down = name.ends_with("_down.weight");
                const bool is_up = name.ends_with("_up.weight");
                if (!is_down && !is_up) continue;
                // A pair must share one layout. Earlier in-place writes cannot fall back to AoS.
                if (!strata::kernels::fused_gr_hc_soa128_repack_inplace((uint8_t*) ref.hc_q8, ref.ne0, ref.ne1, is_up, nullptr)) {
                    err = "native dense (STRATA_HC_SOA128): failed to repack " + name;
                    return false;
                }
                hc_soa_keys_.push_back(ref.hc_q8);
                ++soa_repacked;
            }
            if (soa_repacked > 0) {
                std::fprintf(stderr, "strata: STRATA_HC_SOA128=1: repacked %zu HC Q8_0 matrices in-place (+0.0 MiB VRAM)\n",
                             soa_repacked);
            }
        }
        if (hc_q8_env()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                const char* twin = std::getenv("STRATA_PP_TWIN");
                const int lanes = twin != nullptr && std::atoi(twin) > 0 && dev < kScratchLaneStride ? 2 : 1;
                for (int lane = 0; lane < lanes; ++lane) {
                    const int at = dev + lane * kScratchLaneStride;
#else
                {
                    const int at = dev;
#endif
                    for (int c = 0; c < 2; ++c)
                        for (int i = 0; i < 2; ++i) {
                            void* b = nullptr;
                            if (cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) { err = "native dense (STRATA_HC_Q8): scratch alloc"; return false; }
                            weights_.push_back(b);
                            g_hc_scratch[at][c][i] = b;
                        }
                    for (int i = 0; i < 2; ++i)
                        if (g_hc_ev[at][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[at][i], cudaEventDisableTiming) != cudaSuccess) {
                            err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                        }
                }
            }
        }
#ifdef STRATA_Q4_LITE
        // #12720/#12725/#12743/#12747: guarantee every in-range blk.*.hc_{attn,ffn}_{down,up}.weight
        // is pinned in VRAM (BF16 ref.data or Q8_0 ref.hc_q8 with allocated scratch) BEFORE ExpertCache
        // auto-fill so tight-VRAM starts (8/12/16/24 GB) can never leave HC weights unallocated.
        {
            std::vector<std::string> missing_hc;
            for (const auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_range(name) || !hc_q8_name(name)) continue;
                if (!(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                if (ref.data == nullptr && ref.hc_q8 == nullptr) missing_hc.push_back(name);
            }
            if (!missing_hc.empty()) {
                const std::set<std::string> need_hc(missing_hc.begin(), missing_hc.end());
                for (const auto& path : shards) {
                    strata::GgufFile gguf(path);
                    for (const auto& tensor : gguf.tensors()) {
                        if (!need_hc.count(tensor.name)) continue;
                        auto it = table.table_.find(tensor.name);
                        if (it == table.table_.end() || it->second.data != nullptr || it->second.hc_q8 != nullptr) continue;
                        std::vector<uint16_t> bf16;
                        if (!qwen4_split_tensor_to_bf16(gguf, tensor, bf16, err)) return false;
                        const uint64_t hb = (uint64_t) bf16.size() * sizeof(uint16_t);
                        void* raw = nullptr;
                        auto st = cudaMalloc(&raw, hb);
                        DevicePtr hown(raw);
                        if (st == cudaSuccess) st = cudaMemcpy(raw, bf16.data(), hb, cudaMemcpyHostToDevice);
                        if (st != cudaSuccess) {
                            err = "native dense: HC residency recovery upload " + tensor.name + ": " + cudaGetErrorString(st);
                            return false;
                        }
                        void* dev = hown.release();
                        it->second.data = dev;
                        it->second.resident = true;
                        it->second.bytes = hb;
                        weights_.push_back(dev);
                        total += hb;
                        separate += alloc_bytes(hb);
                    }
                }
                for (const auto& name : missing_hc) {
                    auto it = table.table_.find(name);
                    if (it != table.table_.end() && it->second.data == nullptr && it->second.hc_q8 == nullptr) {
                        std::vector<uint16_t> host;
                        if (!table.read_bf16_host(name, host, err)) {
                            err = "native dense: HC weight " + name + " has neither BF16 nor Q8_0 residency (" + err + ")";
                            return false;
                        }
                        const uint64_t hb = (uint64_t) host.size() * sizeof(uint16_t);
                        void* raw = nullptr;
                        auto st = cudaMalloc(&raw, hb);
                        DevicePtr hown(raw);
                        if (st == cudaSuccess) st = cudaMemcpy(raw, host.data(), hb, cudaMemcpyHostToDevice);
                        if (st != cudaSuccess) {
                            err = "native dense: HC pack recovery upload " + name + ": " + cudaGetErrorString(st);
                            return false;
                        }
                        void* dev = hown.release();
                        it->second.data = dev;
                        it->second.resident = true;
                        it->second.bytes = hb;
                        weights_.push_back(dev);
                        total += hb;
                        separate += alloc_bytes(hb);
                    }
                }
                std::fprintf(stderr, "native dense: HC residency guard pinned %zu skipped HC weight(s) to VRAM before expert cache\n",
                             missing_hc.size());
            }
        }
#endif
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }        // All checks and allocations finish before publishing any reference.
        if (arena_own) {
            weights_.push_back(arena_own.release());
            allocated = dense_arena_granule_bytes(arena.cap);
        } else {
            weights_.reserve(weights_.size() + pending.size());
        }
        uint64_t packed_bytes = 0, inplace_bytes = 0, soa_inplace_bytes = 0;
        size_t packed_count = 0, inplace_count = 0, soa_inplace_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data_ptr;
            item.ref->native_type = item.type;
            item.ref->native_bytes = item.bytes;
            item.ref->native_q8_1 = scratch.get();
            if (item.inplace_packed) {
                strata::kernels::native_q8_0_packed_register(item.data_ptr, item.data_ptr, (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data_ptr);
                if (item.soa_sm120_inplace) {
                    soa_inplace_bytes += item.bytes;
                    ++soa_inplace_count;
                } else {
                    inplace_bytes += item.bytes;
                    ++inplace_count;
                }
            } else if (item.packed_ptr || item.packed) {
                void* pp = item.packed_ptr ? item.packed_ptr : item.packed.get();
                if (item.type == 14) {
                    strata::kernels::native_q6_k_packed_register(item.data_ptr, pp, (int) item.ref->ne0,
                                                                 (int) item.ref->ne1);
                } else if (item.type == 12 || item.type == 13 || item.type == 23) {
                    strata::kernels::native_q45_k_packed_register(item.type, item.data_ptr, pp,
                                                                  (int) item.ref->ne0, (int) item.ref->ne1);
                } else {
                    strata::kernels::native_q8_0_packed_register(item.data_ptr, pp, (int) item.ref->ne0,
                                                                 (int) item.ref->ne1);
                }
                packed_keys_.push_back(item.data_ptr);
                packed_bytes += item.bytes;
                ++packed_count;
                if (item.packed) weights_.push_back(item.packed.release());
            }
            if (item.data) weights_.push_back(item.data.release());
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: packed %zu decode matrices (Q8_0/Q6_K/Q5_K/Q4_K/IQ4_XS, +%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (soa_inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_SOA_SM120 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM, shexp excluded)\n",
                         soa_inplace_count, soa_inplace_bytes / 1048576.0);
        if (inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                         inplace_count, inplace_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        tensor_count_ = pending.size() + hc_q8_count;
        layer_bytes_ = std::move(per_layer);
#ifdef STRATA_Q4_LITE
        allocated_ = allocated + separate;
#else
        allocated_ = allocated;
#endif
        if (hc_q8_skipped != 0 && strata::core::manifest::enabled())   // STRATA_MANIFEST: what the stage filter did not copy
            strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
        if (hc_q8_env())
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::materialize_packed_decode(bool all_experts_resident, uint64_t reserve_bytes) {
    if (deferred_packs_.empty()) return;
    std::vector<DeferredPack> items;
    items.swap(deferred_packs_);
    uint64_t need_bytes = 0;
    for (const auto& d : items) need_bytes += d.bytes;
    const bool force_pack = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED_FORCE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (!all_experts_resident && !force_pack) {
        std::fprintf(stderr, "native dense: deferred duplicate decode packing (%zu matrices, +%.1f MiB; "
                             "STRATA_Q8_PACKED/Q6_PACKED/Q45_PACKED) skipped while experts spill to RAM "
                             "(preserving expert cache slots; set STRATA_Q8_PACKED_FORCE=1 to override)\n",
                     items.size(), (double) need_bytes / 1048576.0);
        return;
    }
    size_t free_b = 0, total_b = 0;
    const uint64_t safety = reserve_bytes + (256ull << 20);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || (uint64_t) free_b <= need_bytes + safety) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "native dense: deferred duplicate decode packing (%zu matrices, +%.1f MiB) declined "
                             "(%.1f MiB free after expert cache, need %.1f MiB with reserve)\n",
                     items.size(), (double) need_bytes / 1048576.0,
                     (double) free_b / 1048576.0, (double) (need_bytes + safety) / 1048576.0);
        return;
    }
    uint64_t packed_bytes = 0;
    size_t packed_count = 0;
    bool alloc_stopped = false;
    try {
        std::string cur_shard;
        std::unique_ptr<strata::GgufFile> gguf;
        for (const auto& d : items) {
            if (!d.ref || !d.ref->native_data) continue;
            if (d.shard != cur_shard) {
                cur_shard = d.shard;
                gguf = std::make_unique<strata::GgufFile>(cur_shard);
            }
            const strata::TensorInfo* tensor = nullptr;
            for (const auto& t : gguf->tensors()) {
                if (t.name == d.name) { tensor = &t; break; }
            }
            if (!tensor) continue;
#ifdef STRATA_Q4_LITE
            const Tp2SliceSpec tsp = tp2_slice_for(d.name, (int64_t) tensor->shape[0], (int64_t) tensor->shape[1], tp2_rank_);
            std::vector<uint8_t> tp2_buf;
            const void* src_p = gguf->tensor_data(*tensor);
            if (tsp.sliced) {
                tp2_buf = tp2_slice_bytes(src_p, d.type, (int64_t) tensor->shape[0], (int64_t) tensor->shape[1], tsp);
                if (tp2_buf.empty()) continue;
                src_p = tp2_buf.data();
            }
#else
            const void* src_p = gguf->tensor_data(*tensor);
#endif
            std::vector<uint8_t> host((size_t) d.bytes);
            if (d.type == 8) {
                strata::kernels::native_q8_0_pack_host(src_p, host.data(), (int) d.ref->ne0, (int) d.ref->ne1);
            } else if (d.type == 14) {
                strata::kernels::native_q6_k_pack_host(src_p, host.data(), (int) d.ref->ne0, (int) d.ref->ne1);
            } else {
                strata::kernels::native_q45_k_pack_host(d.type, src_p, host.data(), (int) d.ref->ne0, (int) d.ref->ne1);
            }
            void* raw = nullptr;
            auto st = cudaMalloc(&raw, (size_t) d.bytes);
            DevicePtr packed(raw);
            if (st == cudaSuccess) st = cudaMemcpy(packed.get(), host.data(), (size_t) d.bytes, cudaMemcpyHostToDevice);
            if (st != cudaSuccess) {
                (void) cudaGetLastError();
                alloc_stopped = true;
                break;
            }
            void* pp = packed.release();
            weights_.push_back(pp);
            if (d.type == 14) {
                strata::kernels::native_q6_k_packed_register(d.ref->native_data, pp, (int) d.ref->ne0, (int) d.ref->ne1);
            } else if (d.type == 12 || d.type == 13 || d.type == 23) {
                strata::kernels::native_q45_k_packed_register(d.type, d.ref->native_data, pp, (int) d.ref->ne0, (int) d.ref->ne1);
            } else {
                strata::kernels::native_q8_0_packed_register(d.ref->native_data, pp, (int) d.ref->ne0, (int) d.ref->ne1);
            }
            packed_keys_.push_back(d.ref->native_data);
            packed_bytes += d.bytes;
            ++packed_count;
            if (strata::core::manifest::enabled())
                strata::core::manifest::instance().tensors("dense_packed_copy", strata::gguf_type_name((uint32_t) d.type), 1, d.bytes);
        }
    } catch (const std::exception&) {
        alloc_stopped = true;
    }
    if (packed_count > 0) {
        std::fprintf(stderr, "native dense: packed %zu decode matrices after expert cache (Q8_0/Q6_K/Q5_K/Q4_K/IQ4_XS, "
                             "+%.1f MiB%s)\n",
                     packed_count, (double) packed_bytes / 1048576.0,
                     alloc_stopped ? ", stopped early on VRAM headroom" : "");
    }
}
bool NativeDense::gguf_carries_q8_hc(const std::vector<std::string>& shards) {
#if defined(STRATA_USE_HIP)
    if (!hc_q8_requant_env()) return !collect_dual_q8_hc_names(shards).empty();
#endif
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& tensor : g.tensors())
                if (tensor.type == 8 && is_2d_shape(tensor.shape) && hc_q8_name(tensor.name) && !tensor.name.ends_with("_inject.weight")) return true;
        }
    } catch (const std::exception&) {}
    return false;
}

bool NativeDense::apply_hc_q8_default(const std::vector<std::string>& shards) {
    if (std::getenv("STRATA_HC_Q8") != nullptr || !gguf_carries_q8_hc(shards)) return false;
#if defined(_WIN32)
    _putenv_s("STRATA_HC_Q8", "1");
#else
    setenv("STRATA_HC_Q8", "1", 0);
#endif
    return true;
}

bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip,
                              const std::vector<std::string>* shards) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
#if defined(STRATA_USE_HIP)
    const bool filter_dual = shards != nullptr && !shards->empty() && !hc_q8_requant_env();
    const std::set<std::string> dual = filter_dual ? collect_dual_q8_hc_names(*shards) : std::set<std::string>{};
#else
    (void) shards;
#endif
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) {
#if defined(STRATA_USE_HIP)
            if (filter_dual && dual.count(n) == 0) continue;
#endif
            skip.insert(n);
        }
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    dev = scratch_slot(dev);   // the calling unit's own
#endif
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    dev = scratch_slot(dev);
#endif
    if (g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core

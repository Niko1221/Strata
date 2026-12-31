// Native (GGUF-form) Hy4 experts on the CPU: the glue between the pool and Strata's own row kernels (own_rows.hpp).
// Clean-room: the geometry and the SwiGLU are the model's definition; the row arithmetic is own_rows.cpp's.
#include "strata/hy4flash_gguf/cpu/native_expert.hpp"

#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "cpu/fused_gu_cpu.hpp"
#include "cpu/neon_iq2s_q2k.hpp"

#include "own/swiglu_math.hpp"

#include <cmath>
#include <cstdlib>
#include <string>

namespace strata::hy4_flash::cpu {
namespace {

namespace rows = own_rows;

constexpr size_t kActBlockBytes = 40;   // own/act_format.hpp: { float d; float s; int8 q[32]; }

size_t act_row_bytes(int64_t n) { return static_cast<size_t>(n / 32) * kActBlockBytes; }

/// h = silu(min(g, c)) * clamp(u, -c, c) with c > 0; c == 0 leaves both unclamped.  silu(x) = x / (1 + exp(-x)).
inline float swiglu(float g, float u, float c) {
    if (c > 0.f) {
        g = std::fmin(g, c);
        u = std::fmax(-c, std::fmin(u, c));
    }
    // the same exp / silu as the GPU decode kernels (own/swiglu_math.hpp), so that a CPU row and a GPU row of one expert
    // quantise the same h, bit for bit
    const float s = own::own_silu(g);
    volatile float h = s * u;
    return h;
}

}  // namespace

bool native_experts_available() noexcept { return true; }

bool native_fmt(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    if (!rows::type_supported(gate_type) || !rows::type_supported(up_type) || !rows::type_supported(d_type)) {
        err = "native experts: unsupported quant plane type (got types " + std::to_string(gate_type) + "," +
              std::to_string(up_type) + " and " + std::to_string(d_type) + ")";
        return false;
    }
    if (n_embd <= 0 || n_ff <= 0) {
        err = "native experts: invalid geometry";
        return false;
    }
    if (n_ff > kNativeFfMax) {
        err = "native experts: expert width " + std::to_string(n_ff) + " is above the supported " + std::to_string(kNativeFfMax);
        return false;
    }
    if (n_embd % rows::block_elems(gate_type) != 0 || n_embd % rows::block_elems(up_type) != 0 ||
        n_ff % rows::block_elems(d_type) != 0) {
        err = "native experts: widths " + std::to_string(n_embd) + " / " + std::to_string(n_ff) +
              " are not whole blocks of the plane types (" + std::to_string(rows::block_elems(gate_type)) + "," +
              std::to_string(rows::block_elems(up_type)) + " / " + std::to_string(rows::block_elems(d_type)) + ")";
        return false;
    }
    if (act_row_bytes(n_embd) > kNativeActBytes || act_row_bytes(n_ff) > kNativeHBytesMax) {
        err = "native experts: the quantised activation does not fit the pool buffers (n_embd " + std::to_string(n_embd) +
              ", n_ff " + std::to_string(n_ff) + ")";
        return false;
    }
    NativeFmt g{};
    g.gu_type = gate_type;
    g.up_type = up_type;
    g.d_type = d_type;
    g.n_embd = n_embd;
    g.n_ff = n_ff;
    g.gu_row = rows::row_bytes(gate_type, n_embd);
    g.up_row = rows::row_bytes(up_type, n_embd);
    g.d_row = rows::row_bytes(d_type, n_ff);
    g.up_off = g.gu_row * static_cast<size_t>(n_ff);
    g.down_off = g.up_off + g.up_row * static_cast<size_t>(n_ff);
    g.bytes = g.down_off + g.d_row * static_cast<size_t>(n_embd);
    g.act_bytes = act_row_bytes(n_embd);
    g.h_bytes = act_row_bytes(n_ff);
    f = g;
    return true;
}

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    return native_fmt(gu_type, gu_type, d_type, n_embd, n_ff, f, err);
}

void native_quant_act(const NativeFmt& f, const float* x, void* dst) { rows::best().quant(x, f.n_embd, dst); }
void native_quant_h(const NativeFmt& f, const float* h, void* dst) { rows::best().quant(h, f.n_ff, dst); }

bool native_gu_quant_supported(const NativeFmt& f) noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_FUSED_CPU_GU");
        return !e || std::atoi(e) != 0;
    }();
    if (!on || (f.n_ff % 32) != 0) return false;
#if defined(STRATA_OWN_ROWS_X86)
    return fused_v2::has_fused_simd(f.gu_type) && fused_v2::has_fused_simd(f.effective_up_type());
#elif defined(STRATA_OWN_ROWS_ARM64)
    return neon_v2::neon_ext_compiled();
#else
    return false;
#endif
}

void native_gu_quant_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                          void* const* hq, int r0, int r1) {
    if (r1 <= r0 || nt <= 0) return;
    const size_t up_row = f.effective_up_row();
    const uint8_t* gate = f.gate_data ? f.gate_data : blob;
    const uint8_t* up = f.up_data ? f.up_data : blob + f.up_off;
#if defined(STRATA_OWN_ROWS_X86)
    if (fused_v2::has_fused_simd(f.gu_type) && fused_v2::has_fused_simd(f.effective_up_type())) {
        fused_v2::fused_gu_swiglu_quant_rows(f.gu_type, gate, f.gu_row, f.effective_up_type(), up, up_row,
                                             f.n_embd, f.swiglu_clamp, act, nt, r0, r1, hq, nullptr);
        return;
    }
#elif defined(STRATA_OWN_ROWS_ARM64)
    if (neon_v2::neon_ext_compiled()) {
        neon_v2::neon_fused_gu_swiglu_quant_rows(f.gu_type, gate, f.gu_row, f.effective_up_type(), up, up_row,
                                                 f.n_embd, f.swiglu_clamp, act, nt, r0, r1, hq, nullptr);
        return;
    }
#endif
    (void) hq;
}

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                    int r1) {
    if (r1 <= r0 || nt <= 0) return;
    const size_t up_row = f.effective_up_row();
    const uint8_t* gate = f.gate_data ? f.gate_data : blob;
    const uint8_t* up = f.up_data ? f.up_data : blob + f.up_off;
#if defined(STRATA_OWN_ROWS_X86)
    static const bool fused_on = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_FUSED_CPU_GU");
        return !e || std::atoi(e) != 0;
    }();
    if (fused_on && fused_v2::has_fused_simd(f.gu_type) && fused_v2::has_fused_simd(f.effective_up_type())) {
        fused_v2::fused_gu_swiglu_rows(f.gu_type, gate, f.gu_row, f.effective_up_type(), up, up_row,
                                       f.n_embd, f.swiglu_clamp, act, nt, r0, r1, ff);
        return;
    }
#endif
    const rows::Kernels& k = rows::best();
    const rows::DotRowsFn gate_dot = k.for_type(f.gu_type);
    const rows::DotRowsFn up_dot = k.for_type(f.effective_up_type());
    if (!gate_dot || !up_dot) return;
    // one buffer pair per thread: row r of token t lives at [t][r], so the kernels' absolute row index needs no offset
    thread_local float g[rows::kMaxTokens][kNativeFfMax], u[rows::kMaxTokens][kNativeFfMax];
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = nt - t0 < rows::kMaxTokens ? nt - t0 : rows::kMaxTokens;
        float* gp[rows::kMaxTokens];
        float* up_[rows::kMaxTokens];
        for (int t = 0; t < nn; ++t) {
            gp[t] = g[t];
            up_[t] = u[t];
        }
        gate_dot(gate, f.gu_row, f.n_embd, act + t0, nn, r0, r1, gp);
        up_dot(up, up_row, f.n_embd, act + t0, nn, r0, r1, up_);
        for (int t = 0; t < nn; ++t)
            for (int r = r0; r < r1; ++r) ff[t0 + t][r] = swiglu(g[t][r], u[t][r], f.swiglu_clamp);
    }
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                      int r1) {
    if (r1 <= r0 || nt <= 0) return;
    const uint8_t* down = f.down_data ? f.down_data : blob + f.down_off;
#if defined(STRATA_OWN_ROWS_X86)
    static const bool fused_on = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_FUSED_CPU_GU");
        return !e || std::atoi(e) != 0;
    }();
    if (fused_on && fused_v2::has_fused_simd(f.d_type)) {
        fused_v2::fused_down_rows(f.d_type, down, f.d_row, f.n_ff, hq, nt, r0, r1, out);
        return;
    }
#endif
    const rows::DotRowsFn dot = rows::best().for_type(f.d_type);
    dot(down, f.d_row, f.n_ff, hq, nt, r0, r1, out);
}

void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                              int r0, int r1) {
    native_gu_rows(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1) {
    native_down_rows(f, blob, hq, nt, out, r0, r1);
}

}  // namespace strata::hy4_flash::cpu

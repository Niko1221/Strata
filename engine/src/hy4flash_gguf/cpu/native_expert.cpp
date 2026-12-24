// Native (GGUF-form) Hy4 experts on the CPU: the glue between the pool and Strata's own row kernels (own_rows.hpp).
// Clean-room: the geometry and the SwiGLU are the model's definition; the row arithmetic is own_rows.cpp's.
#include "strata/hy4flash_gguf/cpu/native_expert.hpp"

#include "strata/hy4flash_gguf/cpu/own_rows.hpp"

#include "own/swiglu_math.hpp"

#include <cmath>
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

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    if (!rows::type_supported(gu_type) || !rows::type_supported(d_type)) {
        err = "native experts: only Q3_K, Q4_K, Q6_K, Q8_0, IQ2_XXS and IQ3_XXS planes are supported (got types " +
              std::to_string(gu_type) + " and " + std::to_string(d_type) + ")";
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
    if (n_embd % rows::block_elems(gu_type) != 0 || n_ff % rows::block_elems(d_type) != 0) {
        err = "native experts: widths " + std::to_string(n_embd) + " / " + std::to_string(n_ff) +
              " are not whole blocks of the plane types (256 for Q4_K/Q6_K, 32 for Q8_0)";
        return false;
    }
    if (act_row_bytes(n_embd) > kNativeActBytes || act_row_bytes(n_ff) > kNativeHBytesMax) {
        err = "native experts: the quantised activation does not fit the pool buffers (n_embd " + std::to_string(n_embd) +
              ", n_ff " + std::to_string(n_ff) + ")";
        return false;
    }
    NativeFmt g{};
    g.gu_type = gu_type;
    g.d_type = d_type;
    g.n_embd = n_embd;
    g.n_ff = n_ff;
    g.gu_row = rows::row_bytes(gu_type, n_embd);
    g.d_row = rows::row_bytes(d_type, n_ff);
    g.up_off = g.gu_row * static_cast<size_t>(n_ff);
    g.down_off = 2 * g.up_off;
    g.bytes = g.down_off + g.d_row * static_cast<size_t>(n_embd);
    g.act_bytes = act_row_bytes(n_embd);
    g.h_bytes = act_row_bytes(n_ff);
    f = g;
    return true;
}

void native_quant_act(const NativeFmt& f, const float* x, void* dst) { rows::best().quant(x, f.n_embd, dst); }
void native_quant_h(const NativeFmt& f, const float* h, void* dst) { rows::best().quant(h, f.n_ff, dst); }

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                    int r1) {
    if (r1 <= r0 || nt <= 0) return;
    const rows::Kernels& k = rows::best();
    const rows::DotRowsFn dot = k.for_type(f.gu_type);
    const uint8_t* gate = f.gate_data ? f.gate_data : blob;
    const uint8_t* up = f.up_data ? f.up_data : blob + f.up_off;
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
        dot(gate, f.gu_row, f.n_embd, act + t0, nn, r0, r1, gp);
        dot(up, f.gu_row, f.n_embd, act + t0, nn, r0, r1, up_);
        for (int t = 0; t < nn; ++t)
            for (int r = r0; r < r1; ++r) ff[t0 + t][r] = swiglu(g[t][r], u[t][r], f.swiglu_clamp);
    }
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                      int r1) {
    if (r1 <= r0 || nt <= 0) return;
    const rows::DotRowsFn dot = rows::best().for_type(f.d_type);
    const uint8_t* down = f.down_data ? f.down_data : blob + f.down_off;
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

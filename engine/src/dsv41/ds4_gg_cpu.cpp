// Strata cleanroom CPU expert lane for strata-dsv41 (ZERO ggml-cpu dependency).
// Uses Strata's own cleanroom quant layer (engine/src/quant: strata::quant) for all IQ/K-quant/Q8_0/MXFP4
// block types and ds4_q10_cpu (Scalar/AVX2/AVX-512) for Q1_0 (GGUF type 41).
#include "ds4_gguf_cpu.hpp"
#include "ds4_q10_cpu.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::ds4::gguf {
namespace {

namespace sq = strata::quant;

struct CachedType {
    const sq::DotKernel* dot = nullptr;
    const sq::DotX4Kernel* dot_x4 = nullptr;
    const sq::DotMtKernel* dot_mt = nullptr;
    const sq::ActKernel* act = nullptr;
    int vec_dot_type = -1;
};

CachedType cached_type(int type) {
    constexpr int kMaxType = 64;
    static CachedType cache[kMaxType];
    static std::once_flag once[kMaxType];
    if (type < 0 || type >= kMaxType) return CachedType{};
    std::call_once(once[type], [type] {
        const sq::TypeInfo* ti = sq::type_info(type);
        if (!ti) return;
        CachedType c;
        const sq::Arith arith = sq::default_arith();
        if (ti->has_dot) {
            c.dot = sq::checked_dot_kernel(ti->type, arith);
            c.dot_x4 = sq::dot_x4_kernel(ti->type, arith);
            c.dot_mt = sq::dot_mt_kernel(ti->type, arith);
            c.vec_dot_type = static_cast<int>(ti->act);
        }
        if (ti->is_act) {
            c.act = sq::checked_act_kernel(ti->type, arith);
        }
        cache[type] = c;
    });
    return cache[type];
}

bool dbg() {
    static const bool on = std::getenv("DS4_DBG_GG") != nullptr;
    return on;
}

void dots(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
          float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    if (type == kTypeQ1_0) {
        q10_rows(w, rb, n, act, nt, out, r0, r1);
        return;
    }
    const CachedType c = cached_type(type);
    if (dbg()) std::fprintf(stderr, "ds4 cpu dots type %d n %d rows %d..%d nt %d\n", type, n, r0, r1, nt);
    if (nt >= 2 && c.dot_mt && c.dot_mt->fn) {
        c.dot_mt->fn(n, w, rb, act, nt, out, r0, r1, 1.0f);
        return;
    }
    if (nt == 1 && c.dot_x4 && c.dot_x4->fn) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            float tmp[4];
            c.dot_x4->fn(n, tmp, w + static_cast<size_t>(r) * rb, rb, act[0]);
            out[0][r + 0] = tmp[0];
            out[0][r + 1] = tmp[1];
            out[0][r + 2] = tmp[2];
            out[0][r + 3] = tmp[3];
        }
        for (; r < r1; ++r) {
            c.dot->fn(n, &out[0][r], w + static_cast<size_t>(r) * rb, act[0]);
        }
        return;
    }
    if (!c.dot || !c.dot->fn) {
        std::fprintf(stderr, "ds4: no cleanroom CPU dot kernel for type %d\n", type);
        std::abort();
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        for (int t = 0; t < nt; ++t) {
            c.dot->fn(n, &out[t][r], row, act[t]);
        }
    }
}

}  // namespace

bool gg_cpu_type(int type) {
    switch (type) {
        case 8:   // Q8_0
        case 10: case 11: case 12: case 13: case 14:   // Q2_K .. Q6_K
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29:   // IQ*
        case 39:  // MXFP4
        case 41:  // Q1_0
            return true;
        default:
            return false;
    }
}

bool gg_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    if (dbg()) std::fprintf(stderr, "gg_cpu_fmt %d %d\n", tg, td);
    if (!gg_cpu_type(tg) || !gg_cpu_type(td)) {
        err = "unsupported block quant types for CPU lane";
        return false;
    }
    auto resolve = [&](int type, int& act_out, size_t& row_out, int dim) -> bool {
        if (type == kTypeQ1_0) {
            act_out = static_cast<int>(sq::Type::Q8_0);
            row_out = q10_row_bytes(dim);
            return row_out > 0;
        }
        const CachedType c = cached_type(type);
        if (!c.dot || !c.dot->fn) return false;
        act_out = c.vec_dot_type;
        row_out = sq::row_bytes(type, dim);
        return row_out > 0;
    };
    f.tg = tg;
    f.td = td;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    if (!resolve(tg, f.gu_act, f.gu_row, n_embd) || !resolve(td, f.d_act, f.d_row, n_ff)) {
        err = "strata_quant has no CPU row dot for these types";
        return false;
    }
    f.act_bytes = sq::row_bytes(f.gu_act, n_embd);
    f.h_bytes = sq::row_bytes(f.d_act, n_ff);
    if (f.act_bytes == 0 || f.h_bytes == 0) {
        err = "invalid CPU activation row size";
        return false;
    }
    return true;
}

void gg_cpu_quant(int act, const float* x, int k, void* dst) {
    if (dbg()) std::fprintf(stderr, "gg_cpu_quant act %d k %d\n", act, k);
    const CachedType c = cached_type(act);
    if (c.act && c.act->fn) {
        c.act->fn(x, dst, k);
        return;
    }
    if (act == static_cast<int>(sq::Type::Q8_0)) {
        q10_quant_act_q8_0(x, k, dst);
        return;
    }
    std::fprintf(stderr, "ds4: no cleanroom CPU activation quantizer for type %d\n", act);
    std::abort();
}

void gg_cpu_set_iq256(int) {}

void gg_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
    constexpr int kMaxTok = 64;
    static thread_local std::vector<float> tmp[kMaxTok];
    float* uo[kMaxTok];
    if (nt > kMaxTok) {
        for (int t0 = 0; t0 < nt; t0 += kMaxTok) {
            gg_cpu_gate_up(f, gate, up, act + t0, (nt - t0 < kMaxTok) ? (nt - t0) : kMaxTok,
                           ff + t0, r0, r1, limit);
        }
        return;
    }
    for (int t = 0; t < nt; ++t) {
        tmp[t].resize(static_cast<size_t>(r1));
        uo[t] = tmp[t].data();
    }
    dots(f.tg, gate, f.gu_row, f.n_embd, act, nt, ff, r0, r1);
    dots(f.tg, up, f.gu_row, f.n_embd, act, nt, uo, r0, r1);
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            float g = ff[t][r];
            float u = uo[t][r];
            if (limit > 0.0f) {
                g = g < limit ? g : limit;
                u = u < -limit ? -limit : (u > limit ? limit : u);
            }
            ff[t][r] = g / (1.0f + std::exp(-g)) * u;
        }
    }
}

void gg_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    dots(f.td, down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
}

bool gg_row_to_bf16(int type, const uint8_t* row, int k, uint16_t* out) {
    if (type == kTypeQ1_0) return q10_row_to_bf16(row, k, out);
    static thread_local std::vector<float> f;
    f.resize(static_cast<size_t>(k));
    if (!sq::dequant_row(static_cast<sq::Type>(type), row, f.data(), k)) return false;
    for (int i = 0; i < k; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &f[static_cast<size_t>(i)], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        out[i] = static_cast<uint16_t>(u >> 16);
    }
    return true;
}

}  // namespace strata::ds4::gguf

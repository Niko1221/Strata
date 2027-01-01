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

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define STRATA_QUANT_TABLES
#include "../quant/internal.hpp"
#undef STRATA_QUANT_TABLES
#include <immintrin.h>
#define DS4_AVX_MATCH 1
#else
#define DS4_AVX_MATCH 0
#endif

namespace strata::ds4::gguf {
bool exact_lane_enabled() {
#if DS4_AVX_MATCH
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_EXACT_LANE");
        return v && std::atoi(v) != 0 && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    }();
    return enabled;
#else
    return false;
#endif
}

bool exact_lane_type(int type) {
    using T = strata::quant::Type;
    switch (static_cast<T>(type)) {
        case T::IQ2_XXS: case T::IQ2_XS: case T::IQ2_S:
        case T::IQ3_XXS: case T::IQ3_S: case T::Q3_K: return true;
        default: return false;
    }
}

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

#if DS4_AVX_MATCH
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")

// Each 32-element dot stays in integer arithmetic until it reaches the same
// rounding point as sub_dot in ds4_iq.cu. The eight dots belong to eight
// adjacent CUDA lanes. Q8_K activations are in [-127,127], so sign is exact.
struct Group32 { __m256i mag, sign, scale; };
template<class T> inline T load_exact(const uint8_t* p) {
    T v;
    std::memcpy(&v,p,sizeof(v));
    return v;
}
inline __m256i signs32(uint32_t bits) {
    const __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits),
        _mm256_setr_epi64x(0,0x0101010101010101LL,0x0202020202020202LL,0x0303030303030303LL));
    const __m256i mask = _mm256_set1_epi64x(0x8040201008040201ULL);
    return _mm256_cmpeq_epi8(_mm256_and_si256(bytes,mask),mask);
}
template<sq::Type Type>
inline Group32 group32(const uint8_t* b,int j) {
    using T = sq::Type;
    __m256i mag, sign;
    int lo, hi;
    if constexpr (Type == T::Q3_K) {
        const __m256i bits = _mm256_loadu_si256((const __m256i*)b);
        const __m256i q = _mm256_loadu_si256((const __m256i*)(b+32+32*(j/4)));
        const __m256i low = _mm256_and_si256(_mm256_srli_epi16(q,2*(j%4)),_mm256_set1_epi8(3));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(bits,_mm256_set1_epi8(1<<j)),_mm256_setzero_si256());
        sign = _mm256_sub_epi8(low,_mm256_and_si256(neg,_mm256_set1_epi8(4)));
        mag = _mm256_abs_epi8(sign);
        const int high = (b[104+(2*j)%4] >> (2*(j/2))) & 3;
        const int high2 = (b[105+(2*j)%4] >> (2*(j/2))) & 3;
        lo = ((b[96+2*(j%4)] >> (4*(j/4))) & 15) + high*16 - 32;
        hi = ((b[97+2*(j%4)] >> (4*(j/4))) & 15) + high2*16 - 32;
    } else {
        const uint8_t* q = b + 2 + 8*j;
        uint32_t aux = 0;
        if constexpr (Type == T::IQ2_XXS) aux = load_exact<uint32_t>(q+4);
        if constexpr (Type == T::IQ3_XXS) aux = load_exact<uint32_t>(b+66+4*j);
        if constexpr (Type == T::IQ2_XXS || Type == T::IQ3_XXS) {
            sign = _mm256_setr_epi64x(ksigns64[aux&127],ksigns64[(aux>>7)&127],
                                       ksigns64[(aux>>14)&127],ksigns64[(aux>>21)&127]);
            lo = hi = 1 + 2*(aux>>28);
        } else if constexpr (Type == T::IQ2_XS) {
            sign = _mm256_setr_epi64x(ksigns64[q[1]>>1],ksigns64[q[3]>>1],ksigns64[q[5]>>1],ksigns64[q[7]>>1]);
        } else {
            sign = signs32(load_exact<uint32_t>(b+(Type == T::IQ2_S ? 34 : 74)+4*j));
        }
        sign = _mm256_or_si256(sign,_mm256_set1_epi8(1));
        if constexpr (Type == T::IQ2_XS || Type == T::IQ2_S) {
            const int sc = b[(Type == T::IQ2_XS ? 66 : 74)+j];
            lo = 1 + 2*(sc&15);
            hi = 1 + 2*(sc>>4);
        }
        if constexpr (Type == T::IQ3_S) lo = hi = 1+2*((b[106+j/2]>>(4*(j%2)))&15);
        if constexpr (Type == T::IQ2_XXS) {
            mag = _mm256_setr_epi64x(iq2xxs_grid[q[0]],iq2xxs_grid[q[1]],iq2xxs_grid[q[2]],iq2xxs_grid[q[3]]);
        } else if constexpr (Type == T::IQ2_XS) {
            mag = _mm256_setr_epi64x(iq2xs_grid[load_exact<uint16_t>(q)&511],iq2xs_grid[load_exact<uint16_t>(q+2)&511],
                                      iq2xs_grid[load_exact<uint16_t>(q+4)&511],iq2xs_grid[load_exact<uint16_t>(q+6)&511]);
        } else if constexpr (Type == T::IQ2_S) {
            const uint8_t* a = b+2+4*j;
            const int h = b[66+j];
            mag = _mm256_setr_epi64x(iq2s_grid[a[0]+256*(h&3)],iq2s_grid[a[1]+256*((h>>2)&3)],
                                      iq2s_grid[a[2]+256*((h>>4)&3)],iq2s_grid[a[3]+256*(h>>6)]);
        } else {
            uint32_t v[8];
#pragma GCC unroll 8
            for (int i=0;i<8;++i)
                v[i] = Type == T::IQ3_XXS ? iq3xxs_grid[q[i]] : iq3s_grid[q[i]+256*((b[66+j]>>i)&1)];
            mag = _mm256_loadu_si256((const __m256i*)v);
        }
    }
    return {mag,sign,_mm256_set_m128i(_mm_set1_epi16(hi),_mm_set1_epi16(lo))};
}

inline __m256i four_sums(const __m256i* p) {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(p[0],p[1]),_mm256_hadd_epi32(p[2],p[3]));
}
template<sq::Type Type, int N>
void cuda_dots(const uint8_t* w,size_t rb,int n,const void* const* act,float* const* out,int r0,int r1,bool down) {
    using T = sq::Type;
    constexpr float factor = Type == T::IQ3_XXS ? .25f : Type == T::Q3_K || Type == T::IQ3_S ? 1.f : .125f;
    const int stride = down ? 2 : 4;  // CUDA: 16 lanes per down row, 32 per gate/up
    const size_t bs = rb/(n/256);
    for (int r=r0;r<r1;++r) {
        __m256 a[N][4] = {};
        const uint8_t* b = w+(size_t)r*rb;
        for (int k=0;k<n/256;++k,b+=bs) {
            const float scale = _cvtsh_ss(load_exact<uint16_t>(b + (Type == T::Q3_K ? 108 : 0))) * factor;
            __m256i p[N][8];
#pragma GCC unroll 8
            for (int j=0;j<8;++j) {
                const Group32 g = group32<Type>(b,j);
                for (int t=0;t<N;++t) {
                    const auto& x = ((const block_q8_K*)act[t])[k];
                    const __m256i y = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(x.qs+32*j)),g.sign);
                    p[t][j] = _mm256_madd_epi16(_mm256_maddubs_epi16(g.mag,y),g.scale);
                }
            }
            for (int t=0;t<N;++t) {
                // The horizontal adds leave the two 16-value halves in separate
                // 128-bit lanes. Join the halves before converting each dot to float.
                const __m256i x = four_sums(p[t]), y = four_sums(p[t]+4);
                const __m256i dot = _mm256_add_epi32(_mm256_permute2x128_si256(x,y,0x20),
                                                    _mm256_permute2x128_si256(x,y,0x31));
                const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(scale));
                const __m256 dx = _mm256_set1_ps(((const block_q8_K*)act[t])[k].d);
                __m256& v = a[t][k&(stride-1)];
                v = _mm256_fmadd_ps(dx,sub,v);
            }
        }
        for (int t=0;t<N;++t) {
            const __m256 v = _mm256_add_ps(_mm256_add_ps(a[t][0],a[t][2]),_mm256_add_ps(a[t][1],a[t][3]));
            const __m128 x = _mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
            const __m128 y = _mm_add_ps(x,_mm_movehl_ps(x,x));
            out[t][r] = _mm_cvtss_f32(_mm_add_ss(y,_mm_shuffle_ps(y,y,1)));
        }
    }
}
template<sq::Type Type>
void match_dots(const uint8_t* w,size_t rb,int n,const void* const* act,int nt,float* const* out,int r0,int r1,bool down) {
    int i=0;
    for (;i+2<=nt;i+=2) cuda_dots<Type,2>(w,rb,n,act+i,out+i,r0,r1,down);
    if (i<nt) cuda_dots<Type,1>(w,rb,n,act+i,out+i,r0,r1,down);
}
#pragma GCC pop_options
#endif

void dots(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
          float* const* out, int r0, int r1, bool down = false) {
    if (nt <= 0 || r0 >= r1) return;
#if DS4_AVX_MATCH
    if (exact_lane_enabled() && n >= 256 && n % 256 == 0) {
#define MATCH_TYPE(T) case sq::Type::T: return match_dots<sq::Type::T>(w,rb,n,act,nt,out,r0,r1,down)
        switch (static_cast<sq::Type>(type)) {
            MATCH_TYPE(Q3_K); MATCH_TYPE(IQ2_XXS); MATCH_TYPE(IQ2_XS);
            MATCH_TYPE(IQ3_XXS); MATCH_TYPE(IQ3_S); MATCH_TYPE(IQ2_S);
            default: break;
        }
#undef MATCH_TYPE
    }
#endif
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
    const bool match = exact_lane_enabled() && exact_lane_type(f.tg);
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            float g = ff[t][r];
            float u = uo[t][r];
            if (limit > 0.0f) {
                g = g < limit ? g : limit;
                u = u < -limit ? -limit : (u > limit ? limit : u);
            }
            const float ex = match ? (float)std::exp(-(double)g) : std::exp(-g);
            ff[t][r] = g / (1.0f + ex) * u;
        }
    }
}

void gg_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    dots(f.td, down, f.d_row, f.n_ff, hq, nt, out, r0, r1, true);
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

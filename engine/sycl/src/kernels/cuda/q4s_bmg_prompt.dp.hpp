// Native Q4S prefill on Battlemage. Included by q4s_expert.dp.cpp.
#pragma once

namespace strata::kernels::q4s_bmg {

// The 16-column weight tiles already have DPAS pair order. A work-group
// shares one block of 32 routed rows across 512 output columns.
namespace prompt {
constexpr int M = 32;
constexpr int WG = 32;
static_assert(M == WG);
using namespace sycl::ext::intel::esimd;
using half = sycl::half;
constexpr auto aligned = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::alignment<16>};
constexpr auto prefetch_hints = sycl::ext::oneapi::experimental::properties{
    sycl::ext::oneapi::experimental::alignment<16>, cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

// S selects the 16-element fragment within the 64-element scale group.
// E8P stores a table index and eight sign bits per codeword. Other
// encodings have two or four low bits and at most one high bit.
template<int C, int S>
SYCL_ESIMD_FUNCTION inline simd<half, 256> decode(const uint32_t* strided, const uint32_t* bits,
                                                  const uint32_t* magnitudes) {
    constexpr int L = Panel<C>::low_bits;
    constexpr int N = C == 7 ? 2 : L / 2;
    simd<uint32_t, 16 * N> words = block_load<uint32_t, 16 * N>(strided + 16 * N * (C == 7 ? S % 2 : S), aligned);
    simd<uint32_t, 128> result;
    if constexpr (C == 7) {
#pragma unroll
        for (int t = 0; t < 2; t++) {
            simd<uint32_t, 16> code = (words.template select<16, 1>(16 * t).read() >> (S / 2 * 16)) & 65535u;
            simd<uint32_t, 16> pos = (code & 255u) * 16;
            simd<uint32_t, 64> mag = gather<uint32_t, 64, 4>(magnitudes, pos, simd_mask<16>(1), simd<uint32_t, 64>(0));
            // The two sign bits in each pair are one bit apart in
            // the code and sixteen bits apart in the packed halves.
            simd<uint32_t, 16> signs = (code << 1) | (code << 16);
#pragma unroll
            for (int j = 0; j < 4; j++)
                mag.template select<16, 1>(j * 16) ^= (signs << (6 - 2 * j)) & 0x80008000u;
            result.template select<64, 1>(t * 64) = mag;
        }
    } else {
        simd<uint32_t, 16> hi;
        if constexpr (C == 3 || C == 5) hi = block_load<uint32_t, 16>(bits + 16 * (S / 2), aligned) >> (8 * (S % 2));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            constexpr uint32_t mask = ((1 << L) - 1) * 0x10001u;
            simd<uint32_t, 16> u = words.template select<16, 1>(16 * (i * L / 16)).read() >> ((i * L) % 16);
            simd<uint32_t, 16> v = u & mask;
            if constexpr (C != 4) v |= ((hi >> i) & 0x10001u) << L;
            result.template select<16, 1>(i * 16) = 0x60006000u | (v << 1);
        }
        // The FP16 exponent for 512 makes the mantissa increment 0.5.
        // Insert twice the unsigned code, then remove the bias and zero point.
        simd<half, 256> a = result.template bit_cast_view<half>();
        return a - half(512.f + q4s_sk_half(C));
    }
    return result.template bit_cast_view<half>();
}

template<int TileRows, int C, bool Down>
SYCL_ESIMD_FUNCTION inline void project_tile(int lane, int valid, int first, int column, const int32_t* tokens,
                                             const int32_t* dst, const uint8_t* blob, const float* x, float* out,
                                             const uint32_t* magnitudes) {
    constexpr int K = Down ? 512 : 2048, D = Down ? 2048 : 1024, T = TileRows / 8;
    constexpr int L = Panel<C>::low_bits, W = Panel<C>::words;
    constexpr int bytes = 16 * (K / 256) * q4s_sb_bytes(C), plane_bytes = (TileRows * 260);
    const auto* data = reinterpret_cast<const uint32_t*>(blob + (column / 16) * bytes);
    const auto* high_bits = data + (K / 64) * L * 2 * 16;
    const auto* meta = data + (K / 64) * W * 16;
    simd<float, 128> total[T];
#pragma unroll
    for (int i = 0; i < T; i++)
        total[i] = 0.f;
    const int row = first + (lane < valid ? lane : 0);
    const int token = Down ? row : tokens[row];
    // One lane writes a row. Each plane contains 64 high and 64
    // residual halves per row and a vector of inverse scale factors.
    auto stage = [&](int k) SYCL_ESIMD_FUNCTION {
        const int base = (k & 1) * plane_bytes;
        const float* xp = x + token * K + k * 64;
        if (lane < TileRows) {
            int r = lane;
            simd<float, 64> a = block_load<float, 64>(xp, aligned);
            float maximum = hmax<float>(abs(a));
            int exp = int((sycl::bit_cast<uint32_t>(maximum) >> 23) & 255) - 127;
            if (exp < -100) exp = -100;
            float scale = sycl::bit_cast<float>(uint32_t(137 - exp) << 23);
            float inverse = sycl::bit_cast<float>(uint32_t(117 + exp) << 23);
            simd<float, 64> scaled = a * scale;
            simd<half, 64> hi = scaled;
            simd<float, 64> top = hi;
            simd<half, 64> lo = scaled - top;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int addr = base + (r + j * TileRows) * 32;
                slm_block_store<half, 16>(addr, hi.template select<16, 1>(j * 16), aligned);
                slm_block_store<half, 16>(addr + TileRows * 128, lo.template select<16, 1>(j * 16), aligned);
            }
            slm_scalar_store<float>(base + TileRows * 256 + r * 4, inverse);
        }
    };
    stage(0);
#pragma unroll 1
    for (int k = 0; k < K / 64; k++) {
        const int base = (k & 1) * plane_bytes;
        // Keep every address inside this tile, including the last
        // lookahead. Both projections contain a power of two K groups.
        static_assert(K == 2048 || K == 512);
        const int next = (k + 1) & (K / 64 - 1);
        prefetch<uint32_t, 64>(data + next * L * 32, prefetch_hints);
        if constexpr (L == 4) prefetch<uint32_t, 64>(data + next * L * 32 + 64, prefetch_hints);
        if constexpr (C == 3 || C == 5) prefetch<uint32_t, 32>(high_bits + next * 32, prefetch_hints);
        if (lane < TileRows) prefetch<float, 64>(x + token * K + next * 64, prefetch_hints);
        // Make the new plane visible before signaling. Only read
        // private registers and independent global weights until wait.
        namespace exp = sycl::ext::intel::experimental::esimd;
        using Action = exp::split_barrier_action;
        fence<memory_kind::local>();
        exp::split_barrier<Action::signal>();
        simd<float, 16> d = block_load<half, 16>(reinterpret_cast<const half*>(meta) + k / 4 * 16, aligned);
        simd<uint32_t, 16> q = block_load<uint32_t, 16>(meta + K / 256 * 8 + k / 4 * 16, aligned);
        simd<float, 16> code = (q >> (8 * (k % 4))) & 255u;
        simd<float, 16> scale = d * (code * 0x1.0101p-8f + code * 0x1.010102p-32f);
        const auto head = decode<C, 0>(data + L * 32 * k, high_bits + 32 * k, magnitudes);
        exp::split_barrier<Action::wait>();

        // Every inverse is a power of two. Use a uniform scale rule for
        // each tile, including the unused entries of the final group.
        simd<float, 32> inverse_rows = 1.f;
        const int offset = base + TileRows * 256;
        if constexpr (TileRows == 24) {
            inverse_rows.template select<16, 1>(0) = slm_block_load<float, 16>(offset, aligned);
            inverse_rows.template select<8, 1>(16) = slm_block_load<float, 8>(offset + 64, aligned);
        } else {
            inverse_rows.template select<TileRows, 1>(0) = slm_block_load<float, TileRows>(offset, aligned);
        }
        const auto bits = inverse_rows.template bit_cast_view<uint32_t>().read();
        const simd<uint32_t, 32> biased = bits - ((127u - 56u) << 23);
        const bool normal = (biased <= (136u << 23)).all() != 0;

        simd<float, 128> acc[T];
#pragma unroll
        for (int i = 0; i < T; i++)
            acc[i] = 0.f;
        auto fragment = [&]<int B>() SYCL_ESIMD_FUNCTION {
            simd<half, 256> weight;
            if constexpr (B == 0) weight = head;
            else weight = decode<C, B>(data + L * 32 * k, high_bits + 32 * k, magnitudes);
#pragma unroll
            for (int i = 0; i < T; i++) {
                int addr = base + (B * TileRows + i * 8) * 32;
                auto hi = slm_block_load<half, 128>(addr, aligned);
                auto lo = slm_block_load<half, 128>(addr + TileRows * 128, aligned);
                acc[i] = xmx::dpas<8, 8, float, float, half, half>(acc[i], weight, hi);
                acc[i] = xmx::dpas<8, 8, float, float, half, half>(acc[i], weight, lo);
            }
        };
        fragment.template operator()<0>();
        fragment.template operator()<1>();
        // The last wait retired every read of the opposite plane.
        // Stage the next activation beside the current DPAS fragments.
        if (k + 1 < K / 64) stage(k + 1);
        fragment.template operator()<2>();
        fragment.template operator()<3>();

        // For a finite FP16 scale and a nonzero u/255 the effective
        // scale lies in [2^-32,2^16). The dot uses half-integer or
        // integral weights and normalized halves, so nonzero partials
        // have magnitude in [2^-25,2^26). Inverse exponents -56..80
        // keep both product orders normal. Shifting by this exact power
        // after rounding scale*partial therefore preserves the FP32 sum.
        auto accumulate = [&]<bool ShiftLast>() SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int i = 0; i < T; i++) {
                simd<float, 8> inv = inverse_rows.template select<8, 1>(8 * i);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    auto part = acc[i].template select<16, 1>(16 * j).read();
                    auto sum = total[i].template select<16, 1>(16 * j);
                    if constexpr (ShiftLast) {
                        const simd<float, 16> power = float(inv[j]);
                        sum = sycl::ext::intel::experimental::esimd::fma<float, 16>(scale * part, power, sum.read());
                    } else {
                        // Extreme rows retain the separately rounded product.
                        simd<float, 16> product = (scale * float(inv[j])) * part;
                        simd<int, 16> indices(column, 1);
                        product.merge(0.f, indices >= D);
                        sum += product;
                    }
                }
            }
        };
        if (normal) accumulate.template operator()<true>();
        else accumulate.template operator()<false>();
    }
#pragma unroll
    for (int i = 0; i < T; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int r = i * 8 + j;
            if (r >= valid) continue;
            int dest = Down ? dst[first + r] : first + r;
            block_store<float, 16>(out + dest * D + column, total[i].template select<16, 1>(16 * j), aligned);
        }
    }
}

template<bool Down>
void projection(sycl::queue& q, const uint8_t* const* ptr, const int32_t* start, const int32_t* tokens, const int32_t* dst,
                int count, int n, const float* x, float* out, const uint32_t* magnitudes, const int32_t* tiles,
                int tile_count) {
    constexpr int rows = Down ? 2048 : 1024, W = WG * 16, cols = rows / W;
    const int grid = (tiles ? tile_count : n / M + count) * cols;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(grid) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<260 * M * 2>();
            int bid = it.get_group(0), tile = bid / cols, lane = it.get_local_id(0);
            int g = 0, first, valid;
            if (tiles) {
                const unsigned entry = unsigned(tiles[tile]);
                g = entry & 255;
                first = (entry >> 8) & 32767;
                valid = entry >> 23;
            } else {
                // floor(start[g] / M) + g assigns disjoint tile ranges,
                // including a possible empty last tile at a group boundary.
                int hi = count;
                while (g + 1 < hi) {
                    int mid = (g + hi) / 2;
                    if (start[mid] / M + mid <= tile)
                        g = mid;
                    else
                        hi = mid;
                }
                first = start[g] + (tile - g - start[g] / M) * M;
                int nr = start[g + 1] - first;
                valid = nr < M ? nr : M;
                if (valid <= 0) return;
            }
            const auto* slab = ptr[g];
            const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(slab);
            const int code = Down ? hdr->dn_code : hdr->gu_code;
            const auto* body = slab + kQ4sHeaderBytes + (Down ? hdr->dn_off : hdr->gu_off);
            int column = bid % cols * W + lane * 16;
            auto op = [&]<int TileRows>() SYCL_ESIMD_FUNCTION {
                switch (code) {
                case 3:
                    project_tile<TileRows, 3, Down>(lane, valid, first, column, tokens, dst, body, x, out, magnitudes);
                    break;
                case 4:
                    project_tile<TileRows, 4, Down>(lane, valid, first, column, tokens, dst, body, x, out, magnitudes);
                    break;
                case 5:
                    if constexpr (Down)
                        project_tile<TileRows, 5, Down>(lane, valid, first, column, tokens, dst, body, x, out, magnitudes);
                    break;
                case 7:
                    project_tile<TileRows, 7, Down>(lane, valid, first, column, tokens, dst, body, x, out, magnitudes);
                    break;
                }
            };
            // A work-group always computes whole eight-row DPAS fragments.
            // The last fragment writes only its live destination rows.
            if (valid <= 8)
                op.template operator()<8>();
            else if (valid <= 16)
                op.template operator()<16>();
            else if (valid <= 24)
                op.template operator()<24>();
            else
                op.template operator()<32>();
        });
    });
}

} // namespace prompt

// One work-group per routed row keeps the activation launch independent
// of the most popular expert's row count. All trunk slabs carry S_xd.
inline void prompt_activation(sycl::queue& q, const uint8_t* const* ptr, const int32_t* start, int groups, int rows,
                              const float* gu, float* act) {
    q.parallel_for(sycl::nd_range<1>{size_t(rows) * 128, 128}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        int row = it.get_group_linear_id();
        int group = 0, end = groups;
        while (group + 1 < end) {
            const int mid = (group + end) / 2;
            if (start[mid] <= row)
                group = mid;
            else
                end = mid;
        }
        int offset = it.get_local_linear_id() * 4;
        const auto* input = gu + row * 1024 + offset;
        const auto* sx = reinterpret_cast<const sycl::half*>(ptr[group] + kQ4sHeaderBytes) + offset;
        const auto gate = *reinterpret_cast<const sycl::float4*>(input);
        const auto up = *reinterpret_cast<const sycl::float4*>(input + 512);
        const auto scale = *reinterpret_cast<const sycl::half4*>(sx);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            v[j] = q4s_silu(gate[j]) * up[j] / float(scale[j]);
        fwht128_warp(it.get_sub_group(), v);
        *reinterpret_cast<sycl::float4*>(act + row * 512 + offset) = sycl::float4(v[0], v[1], v[2], v[3]);
    });
}

} // namespace strata::kernels::q4s_bmg

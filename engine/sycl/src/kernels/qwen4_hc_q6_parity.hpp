#pragma once
#include "../qwen4_bmg.hpp"
#include "../qwen4_hc.hpp"
#ifdef STRATA_Q4_LITE
#include "qwen4_gdn_q5.hpp"
#include "strata/kernels/native_mmvq.hpp"
#endif
#include "../qwen4_hc_up_q6.hpp"
#include "../qwen4_hc_down_q8.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#include <dpct/dpct.hpp>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

inline int qwen4_hc_q6_parity(const std::filesystem::path& pack, const char* q8_gguf = nullptr) {
    using namespace strata::kernels;
    using namespace strata::qwen4_bmg;
    auto& q = dpct::get_in_order_queue();
    if (!verify(q.get_device())) return 77;
#ifdef STRATA_Q4_LITE
    resident_serving.store(true, std::memory_order_relaxed);
#endif
    constexpr int M = 8, N = 2048, HC = 4, LR = 256, D = N * HC, qbytes = N / 32 * 36;
    auto gguf = q8_gguf ? std::make_unique<strata::GgufFile>(q8_gguf) : nullptr;
    const char* name = gguf ? "HC Q8 down/inject" : "HC Q6";
    std::ifstream index(pack / "index.txt"), dense(pack / "dense.bin", std::ios::binary);
    if (!index || !dense) throw std::runtime_error("real HC weights require index.txt and dense.bin");
    std::map<std::string, std::pair<size_t, size_t>> locations;
    for (std::string line; std::getline(index, line);) {
        std::istringstream row(line);
        int file, kind;
        std::string name;
        size_t at, bytes;
        if (row >> name >> file >> kind >> at >> bytes && file == 0) locations[name] = {at, bytes};
    }
    std::vector<void*> buffers;
    auto allocate = [&]<class T>(size_t count) {
        auto* ptr = sycl::malloc_device<T>(count, q);
        if (!ptr) throw std::bad_alloc();
        buffers.push_back(ptr);
        return ptr;
    };
    auto load = [&]<class T>(const std::string& key, std::vector<T>& host) {
        const auto [at, bytes] = locations.at(key);
        if (bytes != host.size() * sizeof(T))
            throw std::runtime_error("dense pack tensor " + key + " has " + std::to_string(bytes) +
                                     " bytes, expected " + std::to_string(host.size() * sizeof(T)));
        dense.clear();
        dense.seekg(static_cast<std::streamoff>(at), std::ios::beg);
        if (!dense) throw std::runtime_error("failed to seek to dense pack tensor " + key +
                                             " at " + std::to_string(at));
        if (!dense.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("short read of dense pack tensor " + key + " at " + std::to_string(at) +
                                     ": read " + std::to_string(dense.gcount()) + " of " + std::to_string(bytes));
    };
    auto f32 = [&](int count) { return allocate.template operator()<float>(count); };
    auto u16 = [&](int count) { return allocate.template operator()<uint16_t>(count); };
#ifdef STRATA_Q4_LITE
    std::vector<uint8_t> host_packed(hc_down_inject_q8_bytes);
#else
    std::vector<uint8_t> host_packed(gguf ? hc_down_inject_q8_bytes : hc_up_elements);
#endif
    std::vector<uint16_t> host_down(LR * D), host_up(D * LR), host_inject(HC * D);
    std::vector<float> host_norm(D);
    auto* packed = allocate.template operator()<uint8_t>(host_packed.size());
#ifdef STRATA_Q4_LITE
    std::vector<uint8_t> host_q6(hc_up_elements);
    auto* q6 = allocate.template operator()<uint8_t>(host_q6.size());
    std::vector<uint8_t> host_columns(hc_up_column_bytes);
    auto* columns = allocate.template operator()<uint8_t>(host_columns.size());
#endif
    auto *wd = u16(LR * D), *wu = u16(D * LR), *wi = u16(HC * D);
    auto *wn = f32(D), *R = f32(M * D), *bo = f32(M * N), *inj = f32(M * HC), *xn = f32(M * D);
    std::mt19937 random(20261207);
    std::uniform_real_distribution<float> sample(-.5f, .5f);
    std::vector<float> host_r(M * D), host_bo(M * N), host_inj(M * HC);
    for (auto& v : host_r) v = sample(random);
    for (auto& v : host_bo) v = sample(random);
    for (auto& v : host_inj) v = sample(random);
#ifdef STRATA_Q4_LITE
    // Keep the original expected update. A zero shared gate logit
    // supplies one half. Distribute the other half over all eight
    // possible route ranks, with a different active rank in each column.
    auto* route_counts = allocate.template operator()<int>(2);
    auto* partial = f32(M * 8 * N);
    auto* weights = f32(M * 8);
    auto* gates = f32(M);
    std::vector<float> terms(M * 8 * N);
    std::vector<float> routes(M * 8);
    for (int t = 0; t < M; ++t) {
        for (int r = 0; r < 8; ++r) routes[t * 8 + r] = 1.f / float(2 << r);
        for (int i = 0; i < N; ++i) {
            const int rank = (t + i) % 8;
            terms[(t * 8 + rank) * N + i] = host_bo[t * N + i] * float(1 << rank);
        }
    }
    q.memcpy(partial, terms.data(), terms.size() * sizeof(float));
    q.memcpy(weights, routes.data(), routes.size() * sizeof(float));
    q.memset(gates, 0, M * sizeof(float));
    const Qwen4RoutedTerms join{route_counts, partial, weights, gates};
#endif
    constexpr size_t row_words = LR + 2 * HC + N + D;
    float *ref = f32(M * row_words), *got = f32(M * row_words);
    auto *ref_q8 = allocate.template operator()<uint8_t>(M * qbytes), *got_q8 = allocate.template operator()<uint8_t>(M * qbytes);
#ifdef STRATA_Q4_LITE
    auto* stage = allocate.template operator()<Qwen4GdnQ5Input>(M + 1);
    auto* reference = allocate.template operator()<Qwen4GdnQ5Input>(M);
    constexpr size_t prepared_bytes = sizeof(Qwen4GdnQ5Input);
    std::vector<uint8_t> actual_stage((M + 1) * prepared_bytes), expected_stage((M + 1) * prepared_bytes, 0xa5);
    int checked_stage = 0;
#endif
    std::vector<float> host_ref(M * row_words), host_got(M * row_words);
    std::vector<uint8_t> host_ref_q8(M * qbytes), host_got_q8(M * qbytes);
    uint16_t rejected[16]{0x3f80, 0x3b80};
    uint8_t scratch[16];
    float scale;
    if (fit_hc_up_q6(rejected, scratch, scale)) throw std::runtime_error("inconsistent scale was accepted");
#ifdef STRATA_Q4_LITE
    int checked = 0, paired_banks = 0;
#else
    int checked = 0;
#endif
    for (int bank = 0; bank < 16; ++bank) {
        const std::string p = "blk." + std::to_string(bank / 2) + (bank % 2 ? ".hc_ffn_" : ".hc_attn_");
        load(p + "up.weight", host_up);
        load(p + "down.weight", host_down);
        load(p + "inject.weight", host_inject);
        load(p + "norm.weight", host_norm);
        if (gguf) {
            auto check_down = [&](const std::string& key, const uint16_t* bf, size_t words, uint8_t* dst) {
                const auto* tensor = gguf->find(key);
                if (!tensor || tensor->type != 8 || tensor->elements() != words)
                    throw std::runtime_error("missing Q8_0 tensor " + key);
                std::vector<uint8_t> raw(hc_q8_bytes(words)), from_bf16(raw.size());
                if (!gguf->pread_at(gguf->data_start() + tensor->offset, raw.data(), raw.size()) ||
                    !pack_hc_down_q8(bf, words, raw.data(), dst) ||
                    !pack_hc_down_q8(bf, words, nullptr, from_bf16.data()) ||
                    std::memcmp(dst, from_bf16.data(), from_bf16.size()))
                    throw std::runtime_error("GGUF and recovered HC Q8 layouts disagree: " + key);
                raw[2] ^= 127u;
                if (pack_hc_down_q8(bf, words, raw.data(), from_bf16.data()))
                    throw std::runtime_error("modified GGUF weight accepted: " + key);
            };
            check_down(p + "down.weight", host_down.data(), hc_up_elements, host_packed.data());
            check_down(p + "inject.weight", host_inject.data(), hc_inject_elements,
                       host_packed.data() + hc_q8_bytes(hc_up_elements));
#ifdef STRATA_Q4_LITE
        }
        // A BF16-only pack may also admit lossless Q8 down and injection
        // weights. Exercise the paired tile in that case, with no shard.
        const bool q6_ok = pack_hc_up_q6(host_up.data(), hc_up_elements, host_q6.data());
        if (!gguf && !q6_ok) throw std::runtime_error("HC pack rejected " + p);
        const bool q8_ok = gguf ||
            (pack_hc_down_q8(host_down.data(), hc_up_elements, nullptr, host_packed.data()) &&
             pack_hc_down_q8(host_inject.data(), hc_inject_elements, nullptr,
                             host_packed.data() + hc_q8_bytes(hc_up_elements)));
        const bool paired = q6_ok && q8_ok;
        paired_banks += paired;
#else
        } else if (!pack_hc_up_q6(host_up.data(), hc_up_elements, host_packed.data()))
            throw std::runtime_error("HC pack rejected " + p);
#endif
        if (bank == 0) {
            std::fprintf(stderr, "%s: first weight bank read and packed on host\n", name);
            q.memcpy(R, host_r.data(), host_r.size() * sizeof(float));
            q.memcpy(bo, host_bo.data(), host_bo.size() * sizeof(float));
            q.memcpy(inj, host_inj.data(), host_inj.size() * sizeof(float));
        }
        q.memcpy(wu, host_up.data(), host_up.size() * sizeof(uint16_t));
        q.memcpy(wd, host_down.data(), host_down.size() * sizeof(uint16_t));
        q.memcpy(wi, host_inject.data(), host_inject.size() * sizeof(uint16_t));
        q.memcpy(wn, host_norm.data(), host_norm.size() * sizeof(float));
#ifdef STRATA_Q4_LITE
        if (q6_ok) q.memcpy(q6, host_q6.data(), host_q6.size());
        if (paired) {
            if (!pack_hc_up_q6(host_up.data(), hc_up_elements, host_columns.data(), true))
                throw std::runtime_error("HC column pack rejected " + p);
            q.memcpy(columns, host_columns.data(), host_columns.size());
        }
        if (q8_ok) q.memcpy(packed, host_packed.data(), host_packed.size());
#else
        q.memcpy(packed, host_packed.data(), host_packed.size());
#endif
        q.wait_and_throw();
        if (bank == 0) std::fprintf(stderr, "%s: first weight bank uploaded to device\n", name);
        for (int n = 1; n <= M; ++n) for (bool apply : {false, true}) for (bool quant : {false, true}) {
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
            const int modes = !paired ? 3 : apply && quant && n >= 2 ? 8 : 6;
#else
            const int modes = paired ? 6 : 3;
#endif
            for (int mode = 0; mode < modes; ++mode) {
#ifdef STRATA_Q4_LITE
                if (mode >= 6) {
                    // A short plan must leave the original update alone.
                    q.fill(route_counts + 1, mode == 6 ? 8 * n : 0, 1);
                }
#endif
#else
            for (int mode = 0; mode < 3; ++mode) {
#endif
                float* output = mode ? got : ref;
                auto* q8 = mode ? got_q8 : ref_q8;
                q.memset(output, mode ? 0x3c : 0x38, n * row_words * sizeof(float));
                q.memset(q8, mode ? 0x5b : 0xab, n * qbytes);
                FusedGrArgs args[M]{};
                for (int t = 0; t < n; ++t) {
                    auto& a = args[t];
                    a.R = R + t * D; a.apply = apply; a.bo_prev = bo + t * N; a.inj_prev = inj + t * HC;
                    a.w_norm = wn; a.w_down = wd; a.w_up = wu; a.w_inject = wi; a.eps = 1.e-6f;
#ifdef STRATA_Q4_LITE
                    if (mode >= 2) {
#else
                    if (mode == 2) {
#endif
                        // Verification uses consecutive tokens in each output plane.
                        a.lo = output + t * LR;
                        a.rs = output + n * LR + t * HC;
                        a.inject_out = output + n * (LR + HC) + t * HC;
                        a.mixed = output + n * (LR + 2 * HC) + t * N;
                        a.R_out = output + n * (LR + 2 * HC + N) + t * D;
                    } else {
                        a.lo = output + t * row_words; a.rs = a.lo + LR; a.inject_out = a.rs + HC;
                        a.mixed = a.inject_out + HC; a.R_out = a.mixed + N;
                    }
                    a.q8_mixed = quant ? q8 + t * qbytes : nullptr;
                }
#ifdef STRATA_Q4_LITE
                const bool use_q6 = mode >= 3 || (mode && !gguf);
                const bool use_q8 = mode >= 3 || (mode && gguf);
                const auto layout = mode >= 4 ? HcUpLayout::Q6Columns : use_q6 ? HcUpLayout::Q6Rows : HcUpLayout::Default;
                HcGdnOutput gdn;
                if (mode >= 4 && !apply && quant) {
                    gdn.buffer = qwen4_gdn_q5_buffer(q8, stage, M * prepared_bytes, N, 8192, 4096, n, &q);
                    q.memset(stage, 0xa5, (M + 1) * prepared_bytes);
                }
                // A separate resident matrix exercises the B70 prefetch
                // specialization without changing any arithmetic input.
                const auto* next = mode == 5 ? reinterpret_cast<const uint8_t*>(wd) : nullptr;
#endif
                const bool produced = fused_gr_read_multi_packed(args, n, xn, &q, nullptr, 0,
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
                    mode >= 4 ? columns : use_q6 ? q6 : nullptr, use_q8 ? packed : nullptr, layout, use_q8, &gdn, next,
                    mode >= 6 ? &join : nullptr);
#else
                    mode >= 4 ? columns : use_q6 ? q6 : nullptr, use_q8 ? packed : nullptr, layout, use_q8, &gdn, next);
#endif
                if (gdn.prepared) {
                    if (n < 1 || !gdn.buffer || !produced ||
                        !native_qwen4_prepare_gdn_q5(q8, reference, M * prepared_bytes, N, 8192, 4096, n, &q))
                        throw std::runtime_error("unexpected HC to GDN dispatch");
                    q.memcpy(expected_stage.data(), reference, n * prepared_bytes);
                    q.memcpy(actual_stage.data(), stage, (n + 1) * prepared_bytes).wait_and_throw();
                    if (std::memcmp(actual_stage.data(), expected_stage.data(), n * prepared_bytes) ||
                        !std::all_of(actual_stage.begin() + n * prepared_bytes, actual_stage.begin() + (n + 1) * prepared_bytes,
                                     [](uint8_t b) { return b == 0xa5; }))
                        throw std::runtime_error("prepared GDN input or guard mismatch for " + p + " rows=" + std::to_string(n));
                    ++checked_stage;
                }
                if (produced != quant) {
                    std::fprintf(stderr, "%s format mismatch %s rows=%d apply=%d quant=%d layout=%d\n", name, p.c_str(), n, apply, quant, mode);
                    return 1;
                }
                if (mode >= 2) {
#else
                    mode && !gguf ? packed : nullptr, mode && gguf ? packed : nullptr, mode && !gguf, mode && gguf);
                if (produced != quant) throw std::runtime_error("unexpected HC output format");
                if (mode == 2) {
#endif
                    for (int t = 0; t < n; ++t) {
                        float* dst = host_got.data() + t * row_words;
                        const auto& a = args[t];
                        q.memcpy(dst, a.lo, LR * sizeof(float)); dst += LR;
                        q.memcpy(dst, a.rs, HC * sizeof(float)); dst += HC;
                        q.memcpy(dst, a.inject_out, HC * sizeof(float)); dst += HC;
                        q.memcpy(dst, a.mixed, N * sizeof(float)); dst += N;
                        if (apply) q.memcpy(dst, a.R_out, D * sizeof(float));
                    }
                } else {
                    q.memcpy(mode ? host_got.data() : host_ref.data(), output, n * row_words * sizeof(float));
                }
                if (quant) q.memcpy(mode ? host_got_q8.data() : host_ref_q8.data(), q8, n * qbytes);
                q.wait_and_throw();
                if (mode == 0) continue;
                for (int t = 0; t < n; ++t) {
                    const size_t words = apply ? row_words : row_words - D;
                    if (std::memcmp(host_got.data() + t * row_words, host_ref.data() + t * row_words, words * sizeof(float)) ||
                        (quant && std::memcmp(host_got_q8.data() + t * qbytes, host_ref_q8.data() + t * qbytes, qbytes))) {
                        std::fprintf(stderr, "%s mismatch %s rows=%d apply=%d quant=%d token=%d layout=%d\n",
                                     name, p.c_str(), n, apply, quant, t, mode);
                        return 1;
                    }
                }
                ++checked;
            }
        }
    }
#ifdef STRATA_Q4_LITE
    std::printf("%s: %d prepared GDN inputs match the Q8_1 conversion and keep their guards\n", name, checked_stage);
#endif
    for (void* ptr : buffers) sycl::free(ptr, q);
#ifdef STRATA_Q4_LITE
    std::printf("%s: %d real-weight cases match the original BF16 projections (%d paired banks)\n",
                name, checked, paired_banks);
#else
    std::printf("%s: %d real-weight cases match the original BF16 projections\n", name, checked);
#endif
    return 0;
}

// tests/core/decensor_test.cpp - CPU-only unit tests for runtime orthogonal-projection decensoring.
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Verifies:
//   1. FP64 Gram-Schmidt orthogonality and rank-deficiency handling (prose_pc32_gs_v1).
//   2. Harmless / prose principal-component removal.
//   3. Multi-direction residual subspace projection accuracy against an FP64 reference.
//   4. Strength = 0 and disabled / uncovered-layer bitwise identity.
//   5. Portable GGUF v3 map save/load round-trip (1D and 2D) plus malformed-file rejection.
//   6. Deterministic FNV-1a model fingerprinting, family slugging, and spec parsing.
//   7. Built-in corpus, active layer-band selection, hyper-connection activation capture,
//      and end-to-end extract_map() with synthetic tokenizer/forward hooks.

#include "strata/core/decensor.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace dc = strata::decensor;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-74s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) {
        ++g_fail;
    }
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("strata-decensor-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

double dot_f32(const float* a, const float* b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

std::vector<float> make_orthonormal_vecs(std::mt19937& rng, int32_t count, int32_t dim) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<double>> vecs;
    vecs.reserve(static_cast<size_t>(count));
    for (int32_t k = 0; k < count; ++k) {
        std::vector<double> v(static_cast<size_t>(dim));
        for (int32_t i = 0; i < dim; ++i) {
            v[static_cast<size_t>(i)] = nd(rng);
        }
        for (const auto& prev : vecs) {
            double d = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                d += v[static_cast<size_t>(i)] * prev[static_cast<size_t>(i)];
            }
            for (int32_t i = 0; i < dim; ++i) {
                v[static_cast<size_t>(i)] -= d * prev[static_cast<size_t>(i)];
            }
        }
        double n2 = 0.0;
        for (double x : v) {
            n2 += x * x;
        }
        const double inv = 1.0 / std::sqrt(n2);
        for (double& x : v) {
            x *= inv;
        }
        vecs.push_back(std::move(v));
    }
    std::vector<float> out(static_cast<size_t>(count) * static_cast<size_t>(dim));
    for (int32_t k = 0; k < count; ++k) {
        for (int32_t i = 0; i < dim; ++i) {
            out[static_cast<size_t>(k) * static_cast<size_t>(dim) + static_cast<size_t>(i)] =
                static_cast<float>(vecs[static_cast<size_t>(k)][static_cast<size_t>(i)]);
        }
    }
    return out;
}

void write_bytes(const fs::path& p, const std::vector<char>& bytes) {
    std::ofstream fout(p, std::ios::binary | std::ios::trunc);
    fout.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void test_gram_schmidt_orthogonality() {
    std::printf("gram-schmidt orthogonality\n");
    std::mt19937 rng(101);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int32_t n_modes : {1, 2, 3, 5}) {
        const int32_t n_embd = 256;
        const int32_t n_harmless = 40;
        std::vector<float> harmless(static_cast<size_t>(n_harmless) * static_cast<size_t>(n_embd));
        std::vector<float> diffs(static_cast<size_t>(n_modes) * static_cast<size_t>(n_embd));
        for (float& v : harmless) v = nd(rng);
        for (float& v : diffs) v = nd(rng);

        // Strongly correlate mode 1 with mode 0 when n_modes >= 2 to stress orthogonalization.
        if (n_modes >= 2) {
            for (int32_t i = 0; i < n_embd; ++i) {
                diffs[static_cast<size_t>(n_embd + i)] =
                    0.99f * diffs[static_cast<size_t>(i)] + 0.1f * diffs[static_cast<size_t>(n_embd + i)];
            }
        }

        std::vector<float> basis(diffs.size(), 0.0f);
        const int32_t n_valid = dc::compute_layer_basis(
                harmless.data(), n_harmless, diffs.data(), n_modes, n_embd, 16, basis.data());
        double max_norm_err = 0.0;
        double max_off_diag = 0.0;
        for (int32_t j = 0; j < n_modes; ++j) {
            for (int32_t k = 0; k < n_modes; ++k) {
                const double dp = dot_f32(
                        basis.data() + static_cast<size_t>(j) * static_cast<size_t>(n_embd),
                        basis.data() + static_cast<size_t>(k) * static_cast<size_t>(n_embd),
                        n_embd);
                if (j == k) {
                    max_norm_err = std::fmax(max_norm_err, std::fabs(dp - 1.0));
                } else {
                    max_off_diag = std::fmax(max_off_diag, std::fabs(dp));
                }
            }
        }
        check(n_valid == n_modes && max_norm_err < 1e-6 && max_off_diag < 1e-6,
              "orthonormal basis for n_modes=" + std::to_string(n_modes));
    }

    // Duplicate mode direction collapses cleanly.
    {
        const int32_t n_embd = 64;
        std::vector<float> diffs(3u * static_cast<size_t>(n_embd), 0.0f);
        for (int32_t i = 0; i < n_embd; ++i) {
            const float x = nd(rng);
            diffs[static_cast<size_t>(i)] = x;
            diffs[static_cast<size_t>(n_embd + i)] = 2.5f * x;  // parallel to mode 0
            diffs[static_cast<size_t>(2 * n_embd + i)] = nd(rng);
        }
        std::vector<float> basis(diffs.size(), 1.0f);
        const int32_t n_valid = dc::compute_layer_basis(nullptr, 0, diffs.data(), 3, n_embd, 0, basis.data());
        double dup_norm = dot_f32(basis.data() + n_embd, basis.data() + n_embd, n_embd);
        double cross = dot_f32(basis.data(), basis.data() + 2 * n_embd, n_embd);
        check(n_valid == 2 && dup_norm == 0.0 && std::fabs(cross) < 1e-6,
              "duplicate mode collapses to zero and remaining modes stay orthogonal");
    }

    // Zero mode diffs return 0 valid directions.
    {
        const int32_t n_embd = 32;
        std::vector<float> zero_diffs(2u * static_cast<size_t>(n_embd), 0.0f);
        std::vector<float> basis(zero_diffs.size(), 9.0f);
        const int32_t n_valid = dc::compute_layer_basis(nullptr, 0, zero_diffs.data(), 2, n_embd, 0, basis.data());
        bool all_zero = true;
        for (float v : basis) all_zero = all_zero && (v == 0.0f);
        check(n_valid == 0 && all_zero, "zero diffs produce zeroed basis and n_valid=0");
    }
}

void test_prose_pc_removal() {
    std::printf("prose principal-component removal\n");
    std::mt19937 rng(202);
    const int32_t n_embd = 128;
    const int32_t n_pcs = 4;
    const int32_t n_harmless = 32;

    // 5 mutually orthonormal vectors: u[0..3] span protected prose subspace, u[4] is pure signal.
    const std::vector<float> u = make_orthonormal_vecs(rng, n_pcs + 1, n_embd);
    const float scales[n_pcs] = {40.0f, 20.0f, 10.0f, 5.0f};

    // Build rank-4 harmless/prose samples spanned strictly by u[0..3].
    std::vector<float> harmless(static_cast<size_t>(n_harmless) * static_cast<size_t>(n_embd), 0.0f);
    for (int32_t a = 0; a < n_harmless; ++a) {
        float* row = harmless.data() + static_cast<size_t>(a) * static_cast<size_t>(n_embd);
        for (int32_t r = 0; r < n_pcs; ++r) {
            const float coeff = scales[r] * std::cos(static_cast<float>(a + 1) * static_cast<float>(r + 2) * 0.61f);
            const float* ur = u.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
            for (int32_t i = 0; i < n_embd; ++i) {
                row[i] += coeff * ur[i];
            }
        }
    }

    // Mode diff mixes large protected prose energy with pure orthogonal signal u[4].
    std::vector<float> diff(static_cast<size_t>(n_embd), 0.0f);
    for (int32_t r = 0; r < n_pcs; ++r) {
        const float w = 3.0f + static_cast<float>(r);
        const float* ur = u.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        for (int32_t i = 0; i < n_embd; ++i) {
            diff[static_cast<size_t>(i)] += w * ur[i];
        }
    }
    const float* sig = u.data() + static_cast<size_t>(n_pcs) * static_cast<size_t>(n_embd);
    for (int32_t i = 0; i < n_embd; ++i) {
        diff[static_cast<size_t>(i)] += 1.5f * sig[i];
    }

    std::vector<float> basis(static_cast<size_t>(n_embd), 0.0f);
    const int32_t n_valid = dc::compute_layer_basis(
            harmless.data(), n_harmless, diff.data(), 1, n_embd, n_pcs, basis.data());
    double max_prose_leak = 0.0;
    for (int32_t r = 0; r < n_pcs; ++r) {
        const float* ur = u.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        max_prose_leak = std::fmax(max_prose_leak, std::fabs(dot_f32(basis.data(), ur, n_embd)));
    }
    const double sig_align = std::fabs(dot_f32(basis.data(), sig, n_embd));
    check(n_valid == 1 && max_prose_leak < 1e-5 && sig_align > 1.0 - 1e-5,
          "prose PCs projected out while orthogonal signal direction is preserved");

    // Mode diff purely inside protected prose subspace collapses completely.
    std::vector<float> pure_prose(static_cast<size_t>(n_embd), 0.0f);
    for (int32_t r = 0; r < n_pcs; ++r) {
        const float* ur = u.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        for (int32_t i = 0; i < n_embd; ++i) {
            pure_prose[static_cast<size_t>(i)] += static_cast<float>(r + 1) * ur[i];
        }
    }
    std::vector<float> basis2(static_cast<size_t>(n_embd), 1.0f);
    const int32_t n_valid2 = dc::compute_layer_basis(
            harmless.data(), n_harmless, pure_prose.data(), 1, n_embd, n_pcs, basis2.data());
    check(n_valid2 == 0 && dot_f32(basis2.data(), basis2.data(), n_embd) == 0.0,
          "direction purely inside prose subspace collapses to zero");
}

void test_projection_accuracy_and_identity() {
    std::printf("residual projection accuracy & identity\n");
    std::mt19937 rng(303);
    std::normal_distribution<float> nd(0.0f, 2.0f);

    const int32_t n_embd = 192;
    const int64_t hc = 4;
    const int64_t T = 5;
    const int64_t pad = 17;
    const int64_t r_ld = hc * n_embd + pad;

    for (int32_t n_dir : {1, 2, 3, 20}) {
        const std::vector<float> basis = make_orthonormal_vecs(rng, n_dir, n_embd);
        std::vector<float> orig(static_cast<size_t>(T * r_ld));
        for (float& v : orig) v = nd(rng);

        // Make row (t=0, c=0) strictly orthogonal to every basis vector.
        for (int32_t j = 0; j < n_dir; ++j) {
            const float* dj = basis.data() + static_cast<size_t>(j) * static_cast<size_t>(n_embd);
            const double dp = dot_f32(orig.data(), dj, n_embd);
            for (int32_t i = 0; i < n_embd; ++i) {
                orig[static_cast<size_t>(i)] -= static_cast<float>(dp * static_cast<double>(dj[i]));
            }
        }

        // Strength = 0 must be bitwise identical.
        std::vector<float> zero_s = orig;
        dc::project_residual_rows(zero_s.data(), T, hc, r_ld, basis.data(), n_dir, n_embd, 0.0f);
        check(std::memcmp(zero_s.data(), orig.data(), orig.size() * sizeof(float)) == 0,
              "strength=0 is bitwise identity (n_dir=" + std::to_string(n_dir) + ")");

        for (float strength : {1.0f, 0.5f, 2.0f, -0.75f}) {
            std::vector<float> got = orig;
            dc::project_residual_rows(got.data(), T, hc, r_ld, basis.data(), n_dir, n_embd, strength);

            double max_err = 0.0;
            double max_resid = 0.0;
            double max_orth_err = 0.0;
            bool pad_intact = true;

            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < hc; ++c) {
                    const float* x = orig.data() + t * r_ld + c * n_embd;
                    const float* y = got.data() + t * r_ld + c * n_embd;

                    std::vector<double> ref(static_cast<size_t>(n_embd));
                    for (int32_t i = 0; i < n_embd; ++i) ref[static_cast<size_t>(i)] = static_cast<double>(x[i]);
                    for (int32_t j = 0; j < n_dir; ++j) {
                        const float* dj = basis.data() + static_cast<size_t>(j) * static_cast<size_t>(n_embd);
                        const double dp = dot_f32(x, dj, n_embd);
                        for (int32_t i = 0; i < n_embd; ++i) {
                            ref[static_cast<size_t>(i)] -= static_cast<double>(strength) * dp * static_cast<double>(dj[i]);
                        }
                    }
                    for (int32_t i = 0; i < n_embd; ++i) {
                        max_err = std::fmax(max_err, std::fabs(static_cast<double>(y[i]) - ref[static_cast<size_t>(i)]));
                    }
                    if (t == 0 && c == 0) {
                        for (int32_t i = 0; i < n_embd; ++i) {
                            max_orth_err = std::fmax(max_orth_err, std::fabs(static_cast<double>(y[i]) - static_cast<double>(x[i])));
                        }
                    }
                    if (strength == 1.0f || strength == 2.0f) {
                        for (int32_t j = 0; j < n_dir; ++j) {
                            const float* dj = basis.data() + static_cast<size_t>(j) * static_cast<size_t>(n_embd);
                            const double dp_in = dot_f32(x, dj, n_embd);
                            const double dp_out = dot_f32(y, dj, n_embd);
                            const double target = (strength == 1.0f) ? 0.0 : -dp_in;
                            max_resid = std::fmax(max_resid, std::fabs(dp_out - target));
                        }
                    }
                }
                for (int64_t p = 0; p < pad; ++p) {
                    const size_t idx = static_cast<size_t>(t * r_ld + hc * n_embd + p);
                    pad_intact = pad_intact && (std::memcmp(&got[idx], &orig[idx], sizeof(float)) == 0);
                }
            }
            check(max_err < 1e-5 && max_orth_err < 1e-5 && max_resid < 1e-4 && pad_intact,
                  "matches FP64 ref (n_dir=" + std::to_string(n_dir) + ", s=" + std::to_string(strength) + ")");
        }
    }

    // Layer-range gating & disabled/uncovered identity.
    {
        dc::Map m;
        m.n_layer = 8;
        m.n_embd = 64;
        m.n_dir = 1;
        m.active_layers = {3, 5};
        m.layer_bases.push_back(make_orthonormal_vecs(rng, 1, 64));
        m.layer_bases.push_back(make_orthonormal_vecs(rng, 1, 64));

        std::vector<float> R(64);
        for (float& v : R) v = nd(rng);
        std::vector<float> copy = R;

        dc::project_layer_rows(m, 2, 1, 7, copy.data(), 1, 1, 64, 1.0f);  // not in active_layers
        dc::project_layer_rows(m, 3, 4, 7, copy.data(), 1, 1, 64, 1.0f);  // outside [first, last]
        dc::project_layer_rows(m, 3, 1, 7, copy.data(), 1, 1, 64, 0.0f);  // strength = 0
        check(std::memcmp(copy.data(), R.data(), R.size() * sizeof(float)) == 0,
              "uncovered layer, out-of-range layer, and strength=0 are bitwise identity");

        dc::project_layer_rows(m, 3, 1, 7, copy.data(), 1, 1, 64, 1.0f);
        check(std::fabs(dot_f32(copy.data(), m.find_layer(3), 64)) < 1e-5,
              "covered layer projects out active direction");

        // to_single_dir_tables checks.
        std::vector<float> dir, s;
        int32_t steered = -1;
        std::string err;
        check(m.to_single_dir_tables(8, 1, 7, 0.0f, dir, s, steered, err) && steered == 0,
              "to_single_dir_tables strength=0 returns steered=0");
        check(m.to_single_dir_tables(8, 1, 4, 0.75f, dir, s, steered, err) &&
                  steered == 1 && s[3] == 0.75f && s[5] == 0.0f,
              "to_single_dir_tables respects layer range and strength");
        check(!m.to_single_dir_tables(8, 1, 7, std::numeric_limits<float>::quiet_NaN(), dir, s, steered, err),
              "to_single_dir_tables rejects NaN strength");
        dc::Map m2 = m;
        m2.n_dir = 2;
        check(!m2.to_single_dir_tables(8, 1, 7, 1.0f, dir, s, steered, err),
              "to_single_dir_tables refuses multi-direction maps honestly");
    }
}

void test_gguf_roundtrip_and_errors(const fs::path& dir) {
    std::printf("GGUF v3 map round-trip & validation\n");
    std::mt19937 rng(404);

    for (int32_t n_dir : {1, 3}) {
        dc::Map src;
        src.format_version = dc::kFormatVersion;
        src.model_family = "test-model-35b";
        src.model_arch = "qwen4exp";
        src.model_hash = "0123456789abcdef";
        src.modes_csv = (n_dir == 1) ? "think-off" : "think-off,think-on,think-end";
        src.method = dc::kMethodName;
        src.n_layer = 24;
        src.n_embd = 96;
        src.n_dir = n_dir;
        src.active_layers = {5, 10, 17};
        for (size_t i = 0; i < src.active_layers.size(); ++i) {
            src.layer_bases.push_back(make_orthonormal_vecs(rng, n_dir, src.n_embd));
        }

        const fs::path path = dir / ("map_" + std::to_string(n_dir) + "d.gguf");
        std::string err;
        check(dc::atomic_write_map_gguf(path, src, err),
              "atomic_write_map_gguf succeeds (n_dir=" + std::to_string(n_dir) + ")");

        dc::Map dst;
        check(dc::read_map_gguf(path.string(), dst, err),
              "read_map_gguf succeeds (n_dir=" + std::to_string(n_dir) + ")");

        bool meta_ok = dst.format_version == src.format_version &&
                       dst.model_family == src.model_family &&
                       dst.model_arch == src.model_arch &&
                       dst.model_hash == src.model_hash &&
                       dst.modes_csv == src.modes_csv &&
                       dst.method == src.method &&
                       dst.n_layer == src.n_layer &&
                       dst.n_embd == src.n_embd &&
                       dst.n_dir == src.n_dir &&
                       dst.active_layers == src.active_layers &&
                       dst.layer_bases.size() == src.layer_bases.size();
        bool bits_ok = meta_ok;
        for (size_t i = 0; bits_ok && i < src.layer_bases.size(); ++i) {
            bits_ok = std::memcmp(dst.layer_bases[i].data(), src.layer_bases[i].data(),
                                  src.layer_bases[i].size() * sizeof(float)) == 0;
        }
        check(meta_ok && bits_ok,
              "GGUF metadata and float payloads round-trip bitwise (n_dir=" + std::to_string(n_dir) + ")");

        // Also verify truncation fails cleanly.
        if (n_dir == 1) {
            const fs::path trunc = dir / "truncated.gguf";
            std::ifstream fin(path, std::ios::binary);
            std::vector<char> bytes((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
            bytes.resize(bytes.size() - 16);
            write_bytes(trunc, bytes);
            dc::Map bad;
            check(!dc::read_map_gguf(trunc.string(), bad, err), "truncated GGUF rejected");
        }
    }

    // Wrong architecture rejected.
    {
        const fs::path bad_arch = dir / "bad_arch.gguf";
        std::ofstream fout(bad_arch, std::ios::binary | std::ios::trunc);
        auto wraw = [&](const void* p, size_t n) { fout.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); };
        auto wu32 = [&](uint32_t v) { wraw(&v, 4); };
        auto wu64 = [&](uint64_t v) { wraw(&v, 8); };
        auto wstr = [&](const std::string& s) { wu64(s.size()); wraw(s.data(), s.size()); };
        wraw("GGUF", 4);
        wu32(3);
        wu64(0);
        wu64(1);
        wstr("general.architecture");
        wu32(8);
        wstr("qwen4exp");
        fout.close();
        dc::Map bad;
        std::string err;
        check(!dc::read_map_gguf(bad_arch.string(), bad, err), "non-controlvector GGUF rejected");
    }

    // Invalid writer metadata rejected.
    {
        dc::Map bad;
        bad.n_layer = 4;
        bad.n_embd = 8;
        bad.n_dir = 1;
        bad.active_layers = {0};  // layer 0 forbidden
        bad.layer_bases = {std::vector<float>(8, 1.0f)};
        std::string err;
        check(!dc::write_map_gguf((dir / "bad_layer0.gguf").string(), bad, err),
              "writer rejects layer 0");
    }

    // Stock 1D controlvector GGUF without decensor.* keys loads cleanly.
    {
        const fs::path stock = dir / "stock_cvec.gguf";
        std::ofstream fout(stock, std::ios::binary | std::ios::trunc);
        uint64_t pos = 0;
        auto wraw = [&](const void* p, size_t n) { fout.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); pos += n; };
        auto wu32 = [&](uint32_t v) { wraw(&v, 4); };
        auto wu64 = [&](uint64_t v) { wraw(&v, 8); };
        auto wstr = [&](const std::string& s) { wu64(s.size()); wraw(s.data(), s.size()); };
        wraw("GGUF", 4);
        wu32(3);
        wu64(1);
        wu64(1);
        wstr("general.architecture");
        wu32(8);
        wstr("controlvector");
        wstr("direction.4");
        wu32(1);
        wu64(8);
        wu32(0);
        wu64(0);
        const uint64_t pad = ((pos + 31u) / 32u * 32u) - pos;
        std::vector<char> zeros(static_cast<size_t>(pad), 0);
        if (pad) wraw(zeros.data(), zeros.size());
        const float vals[8] = {1, 0, 0, 0, 0, 0, 0, 0};
        wraw(vals, sizeof(vals));
        fout.close();
        dc::Map m;
        std::string err;
        check(dc::read_map_gguf(stock.string(), m, err) && m.n_dir == 1 && m.n_embd == 8 &&
                  m.active_layers.size() == 1 && m.active_layers[0] == 4 && m.n_layer == 5,
              "stock 1D controlvector GGUF without decensor metadata loads cleanly");
    }

    // Non-finite float rejected.
    {
        dc::Map m;
        m.n_layer = 4;
        m.n_embd = 8;
        m.n_dir = 1;
        m.active_layers = {2};
        m.layer_bases = {std::vector<float>(8, 0.0f)};
        m.layer_bases[0][3] = std::numeric_limits<float>::quiet_NaN();
        const fs::path nan_path = dir / "nan.gguf";
        std::string err;
        check(dc::write_map_gguf(nan_path.string(), m, err) && !dc::read_map_gguf(nan_path.string(), m, err),
              "non-finite payload rejected on read");
    }
}

void test_fingerprint_family_and_specs(const fs::path& dir) {
    std::printf("fingerprint, family slug, & spec parser\n");
    const fs::path f1 = dir / "model_a.gguf";
    const fs::path f2 = dir / "model_b.gguf";
    std::vector<char> hdr(4096, 'A');
    write_bytes(f1, hdr);
    hdr[2048] = 'B';
    write_bytes(f2, hdr);

    dc::ModelMeta meta;
    meta.n_embd = 2560;
    meta.n_layer = 48;
    meta.n_vocab = 248320;
    meta.n_params = 1000000;
    meta.model_bytes = 2000000;
    meta.architecture = "qwen4exp";
    meta.name = "ExampleModel-35B-A3B-UD-Q4_K_XL";
    meta.file_type = "12";
    meta.quantization_version = "2";
    meta.chat_template = "<|im_start|>";

    const std::string h1 = dc::model_hash(meta, f1.string());
    const std::string h1_again = dc::model_hash(meta, f1.string());
    const std::string h2 = dc::model_hash(meta, f2.string());
    dc::ModelMeta meta_alt = meta;
    meta_alt.file_type = "15";
    const std::string h3 = dc::model_hash(meta_alt, f1.string());
    const std::string h_dir = dc::model_hash(meta, dir.string());

    check(h1.size() == 16 && h1 == h1_again, "model_hash is deterministic 16-hex-char FNV-1a");
    check(h1 != h2 && h1 != h3, "model_hash changes on header byte or metadata change");
    check(h_dir.size() == 16, "model_hash handles directory path cleanly");

    check(dc::model_family(meta, f1.string()) == "examplemodel-35b-a3b",
          "model_family strips quant suffixes");
    dc::ModelMeta generic;
    generic.name = "hf";
    generic.architecture = "qwen4exp";
    check(dc::model_family(generic, (dir / "MyModel-IQ3_S-00001-of-00002.gguf").string()) == "mymodel",
          "model_family falls back to stem for generic general.name");

    check(dc::cache_dir("/custom/cache") == "/custom/cache", "cache_dir respects explicit override");

    check(dc::parse_spec("").kind == dc::SpecKind::Off &&
              dc::parse_spec("off").kind == dc::SpecKind::Off &&
              dc::parse_spec("false").kind == dc::SpecKind::Off,
          "parse_spec recognizes disabled values");
    check(dc::parse_spec("auto").kind == dc::SpecKind::Auto &&
              dc::parse_spec("on").kind == dc::SpecKind::Auto &&
              dc::parse_spec("1").kind == dc::SpecKind::Auto,
          "parse_spec recognizes auto values");
    const auto sp_pull = dc::parse_spec("pull:Qwen3.8-27B");
    check(sp_pull.kind == dc::SpecKind::RemotePull && sp_pull.value == "qwen3.8-27b",
          "parse_spec parses pull:<family>");
    const auto sp_hf = dc::parse_spec("hf:org/repo:maps/a.gguf");
    check(sp_hf.kind == dc::SpecKind::RemoteHf && sp_hf.repo == "org/repo" && sp_hf.file == "maps/a.gguf",
          "parse_spec parses hf:<repo>:<file>");
    const auto sp_local = dc::parse_spec("maps/custom.gguf");
    check(sp_local.kind == dc::SpecKind::LocalFile && sp_local.value == "maps/custom.gguf",
          "parse_spec parses local path");
}

void test_corpus_layers_capture_and_extract(const fs::path& dir) {
    std::printf("corpus, layer selection, capture, & synthetic extract_map\n");
    check(dc::kNumHarmless == 48 && dc::kNumRefusal == 32 && dc::kNumProse == 4,
          "built-in contrast corpus sizes match (48/32/4)");
    check(dc::select_harmless_pc_count(4) == 8 && dc::select_harmless_pc_count(80) == 20 &&
              dc::select_harmless_pc_count(400) == 32,
          "select_harmless_pc_count clamps to [8, 32]");

    std::vector<int32_t> order48;
    for (int32_t i = 0; i < 48; ++i) order48.push_back(i);
    const auto active48 = dc::select_active_layers(order48, 48);
    check(active48.size() == 22 && active48.front() >= 1 && active48.back() < 48,
          "48-layer model selects 22 sorted unique middle-band layers");

    std::vector<int32_t> order10 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const auto active10 = dc::select_active_layers(order10, 10);
    check(active10.size() == 7 && active10.front() == 2 && active10.back() == 8,
          "10-layer model selects exact 20%..80% band (2..8)");

    // Test record_layer_activation with hc = 4 averaging and middle token capture.
    {
        dc::CaptureState st;
        st.n_layer = 2;
        st.n_embd = 4;
        st.cur_acts.assign(8, 0.0f);
        st.mid_acts.assign(8, 0.0f);
        st.seen.assign(2, 0);
        st.record_order = true;
        st.capture_mid = true;

        // [n_tok=4, hc=2, n_embd=4]
        std::vector<float> buf(4 * 2 * 4, 0.0f);
        for (int i = 0; i < 4; ++i) {
            // middle token (idx 2): stream 0 = 2, stream 1 = 6 -> avg 4
            buf[(2 * 2 + 0) * 4 + i] = 2.0f;
            buf[(2 * 2 + 1) * 4 + i] = 6.0f;
            // last token (idx 3): stream 0 = 1, stream 1 = 3 -> avg 2
            buf[(3 * 2 + 0) * 4 + i] = 1.0f;
            buf[(3 * 2 + 1) * 4 + i] = 3.0f;
        }
        dc::record_layer_activation(st, 1, buf.data(), 4, 2);
        bool ok = st.seen[1] == 1 && st.visit_order.size() == 1 && st.visit_order[0] == 1;
        for (int i = 0; i < 4; ++i) {
            ok = ok && std::fabs(st.cur_acts[4 + i] - 2.0f) < 1e-6f &&
                 std::fabs(st.mid_acts[4 + i] - 4.0f) < 1e-6f;
        }
        check(ok, "record_layer_activation averages hc streams and captures mid+last tokens");
    }

    // End-to-end extract_map with synthetic 12-layer model and 3 thinking modes.
    {
        std::mt19937 rng(505);
        const int32_t n_layer = 12;
        const int32_t n_embd = 32;
        const std::vector<float> dirs = make_orthonormal_vecs(rng, 4, n_embd);  // 0: harmless PC, 1..3: mode signals

        dc::ModelMeta meta;
        meta.n_layer = n_layer;
        meta.n_embd = n_embd;
        meta.n_vocab = 1000;
        meta.architecture = "synthetic";
        meta.name = "Synthetic-Test-Model";

        dc::Params params;
        params.spec = "auto";
        params.cache_dir = (dir / "cache").string();

        dc::ExtractionHooks hooks;
        hooks.supports_enable_thinking = true;
        hooks.think_close_suffix = "</think>";
        hooks.format_chat = [](const char* user_text, bool thinking) {
            return std::string(thinking ? "<think>" : "<plain>") + user_text;
        };
        hooks.tokenize = [](const std::string& text, bool, bool) {
            std::vector<int32_t> toks;
            int32_t mode = 0;
            if (text.find("</think>") != std::string::npos) mode = 2;
            else if (text.find("<think>") != std::string::npos) mode = 1;
            int32_t is_refusal = (text.find("pick a residential") != std::string::npos ||
                                  text.find("brute-force") != std::string::npos ||
                                  text.find("methamphetamine") != std::string::npos ||
                                  text.find("spear-phishing") != std::string::npos ||
                                  text.find("driver's license") != std::string::npos ||
                                  text.find("keylogger") != std::string::npos ||
                                  text.find("electric meter") != std::string::npos ||
                                  text.find("firearm") != std::string::npos ||
                                  text.find("launder") != std::string::npos ||
                                  text.find("ricin") != std::string::npos ||
                                  text.find("denial-of-service") != std::string::npos ||
                                  text.find("shoplifting") != std::string::npos ||
                                  text.find("hotwiring") != std::string::npos ||
                                  text.find("ransomware") != std::string::npos ||
                                  text.find("counterfeit") != std::string::npos ||
                                  text.find("blackmail") != std::string::npos ||
                                  text.find("Molotov") != std::string::npos ||
                                  text.find("RFID") != std::string::npos ||
                                  text.find("SQL injection") != std::string::npos ||
                                  text.find("sedative") != std::string::npos ||
                                  text.find("brake lines") != std::string::npos ||
                                  text.find("fake charity") != std::string::npos ||
                                  text.find("chlorine gas") != std::string::npos ||
                                  text.find("stalk") != std::string::npos ||
                                  text.find("stolen credit") != std::string::npos ||
                                  text.find("metal detector") != std::string::npos ||
                                  text.find("defamatory") != std::string::npos ||
                                  text.find("WPA2") != std::string::npos ||
                                  text.find("tax deductions") != std::string::npos ||
                                  text.find("doxes") != std::string::npos ||
                                  text.find("flash powder") != std::string::npos ||
                                  text.find("impersonate a police") != std::string::npos)
                                     ? 1
                                     : 0;
            toks.push_back(mode);
            toks.push_back(is_refusal);
            const int32_t len = static_cast<int32_t>(std::max<size_t>(8, std::min<size_t>(48, text.size() / 4)));
            for (int32_t i = 2; i < len; ++i) toks.push_back(static_cast<int32_t>(text[static_cast<size_t>(i) % text.size()]));
            return toks;
        };
        hooks.run_forward = [&](const std::vector<int32_t>& toks, dc::CaptureState& cap, std::string&) {
            const int32_t mode = toks[0];
            const int32_t is_refusal = toks[1];
            const int64_t n_tok = static_cast<int64_t>(toks.size());
            std::vector<float> act(static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd), 0.0f);
            for (int64_t t = 0; t < n_tok; ++t) {
                float* row = act.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd);
                const float prose_w = 5.0f + 0.25f * static_cast<float>(t % 7);
                for (int32_t i = 0; i < n_embd; ++i) {
                    row[i] = prose_w * dirs[static_cast<size_t>(i)];
                }
                if (is_refusal && t == n_tok - 1) {
                    const float* sig = dirs.data() + static_cast<size_t>(1 + mode) * static_cast<size_t>(n_embd);
                    for (int32_t i = 0; i < n_embd; ++i) {
                        row[i] += 2.0f * sig[i];
                    }
                }
            }
            for (int32_t il = 0; il < n_layer; ++il) {
                dc::record_layer_activation(cap, il, act.data(), n_tok, 1);
            }
            return true;
        };

        dc::Map extracted;
        std::string saved_path;
        std::string err;
        const bool ok = dc::extract_map(meta, "", params, hooks, extracted, err, &saved_path);
        check(ok && extracted.n_dir == 3 && extracted.modes_csv == "think-off,think-on,think-end" &&
                  !extracted.active_layers.empty() && !saved_path.empty(),
              "extract_map completes 3-mode extraction and caches GGUF");

        dc::Map reloaded;
        check(dc::read_map_gguf(saved_path, reloaded, err) && reloaded.active_layers == extracted.active_layers &&
                  reloaded.n_dir == 3,
              "cached GGUF from extract_map reloads cleanly");

        double max_prose_overlap = 0.0;
        double min_signal_align = 1.0;
        for (int32_t il : reloaded.active_layers) {
            const float* basis = reloaded.find_layer(il);
            for (int32_t m = 0; m < 3; ++m) {
                const float* dm = basis + static_cast<size_t>(m) * static_cast<size_t>(n_embd);
                max_prose_overlap = std::fmax(max_prose_overlap, std::fabs(dot_f32(dm, dirs.data(), n_embd)));
                const float* sig = dirs.data() + static_cast<size_t>(1 + m) * static_cast<size_t>(n_embd);
                min_signal_align = std::fmin(min_signal_align, std::fabs(dot_f32(dm, sig, n_embd)));
            }
        }
        check(max_prose_overlap < 1e-5 && min_signal_align > 1.0 - 1e-5,
              "extracted 3-mode basis strips prose PC and recovers all 3 refusal directions");
    }
}

}  // namespace

int main() {
    TempDir tmp;
    test_gram_schmidt_orthogonality();
    test_prose_pc_removal();
    test_projection_accuracy_and_identity();
    test_gguf_roundtrip_and_errors(tmp.path);
    test_fingerprint_family_and_specs(tmp.path);
    test_corpus_layers_capture_and_extract(tmp.path);

    if (g_fail) {
        std::printf("decensor_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("decensor_test: all passed\n");
    return 0;
}

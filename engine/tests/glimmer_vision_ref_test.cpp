#undef NDEBUG
// Pure-host frozen CPU reference test harness for GlimmerVision (4D BF16 ViT).
// Emits deterministic reference tensors for patch, layer 0, mid, final, merged,
// and projector outputs (including perception_emb_norm) on a synthetic 4D BF16 ViT.
//
// Usage:
//   glimmer_vision_ref_test                     # run all deterministic assertions
//   glimmer_vision_ref_test --dump-ref <dir>    # also dump mmproj.gguf, input.bmp, and *.f32 refs

#include "glimmer_vision.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Rng {
    uint32_t s = 0x12345678u;
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    uint8_t byte() {
        return static_cast<uint8_t>(next_u32() & 0xFFu);
    }
};

uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

uint64_t fnv1a_f32(const std::vector<float>& v) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    const size_t n = v.size() * sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void write_u32(std::vector<uint8_t>& out, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + 4);
}

void write_u64(std::vector<uint8_t>& out, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + 8);
}

void write_f32(std::vector<uint8_t>& out, float v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + 4);
}

void write_str(std::vector<uint8_t>& out, const std::string& s) {
    write_u64(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

void align_vec(std::vector<uint8_t>& out, size_t alignment) {
    const size_t rem = out.size() % alignment;
    if (rem != 0) {
        out.insert(out.end(), alignment - rem, 0);
    }
}

struct GgufTensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0; // 0 = F32, 30 = BF16
    std::vector<uint8_t> bytes;
};

struct GgufBuilder {
    std::vector<uint8_t> kv;
    uint64_t n_kv = 0;
    std::vector<GgufTensorSpec> tensors;

    void add_u32(const std::string& key, uint32_t v) {
        write_str(kv, key);
        write_u32(kv, 4u); // UINT32
        write_u32(kv, v);
        ++n_kv;
    }

    void add_f32(const std::string& key, float v) {
        write_str(kv, key);
        write_u32(kv, 6u); // FLOAT32
        write_f32(kv, v);
        ++n_kv;
    }

    void add_f32_arr(const std::string& key, const std::vector<float>& arr) {
        write_str(kv, key);
        write_u32(kv, 9u); // ARRAY
        write_u32(kv, 6u); // FLOAT32
        write_u64(kv, static_cast<uint64_t>(arr.size()));
        for (float f : arr) write_f32(kv, f);
        ++n_kv;
    }

    void add_f32_tensor(const std::string& name, const std::vector<uint64_t>& dims,
                        const std::vector<float>& vals) {
        GgufTensorSpec t;
        t.name = name;
        t.dims = dims;
        t.type = 0u;
        t.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        tensors.push_back(std::move(t));
    }

    void add_bf16_tensor(const std::string& name, const std::vector<uint64_t>& dims,
                         const std::vector<uint16_t>& vals) {
        GgufTensorSpec t;
        t.name = name;
        t.dims = dims;
        t.type = 30u;
        t.bytes.resize(vals.size() * sizeof(uint16_t));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        tensors.push_back(std::move(t));
    }

    void add_f16_tensor(const std::string& name, const std::vector<uint64_t>& dims,
                        const std::vector<uint16_t>& vals) {
        GgufTensorSpec t;
        t.name = name;
        t.dims = dims;
        t.type = 1u;
        t.bytes.resize(vals.size() * sizeof(uint16_t));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        tensors.push_back(std::move(t));
    }

    void write_to(const fs::path& path, size_t alignment = 32) const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        write_u32(out, 3u); // version
        write_u64(out, static_cast<uint64_t>(tensors.size()));
        write_u64(out, n_kv);
        out.insert(out.end(), kv.begin(), kv.end());

        uint64_t cur_off = 0;
        for (const auto& t : tensors) {
            write_str(out, t.name);
            write_u32(out, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) write_u64(out, d);
            write_u32(out, t.type);
            write_u64(out, cur_off);
            cur_off += static_cast<uint64_t>(t.bytes.size());
            const uint64_t rem = cur_off % alignment;
            if (rem != 0) cur_off += (alignment - rem);
        }
        align_vec(out, alignment);
        for (const auto& t : tensors) {
            out.insert(out.end(), t.bytes.begin(), t.bytes.end());
            align_vec(out, alignment);
        }

        std::ofstream f(path, std::ios::binary);
        assert(f.good());
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        assert(f.good());
    }
};

void write_bmp24(const fs::path& path, int w, int h, Rng& rng) {
    const uint32_t row_stride = ((static_cast<uint32_t>(w) * 3u) + 3u) & ~3u;
    const uint32_t pix_bytes = row_stride * static_cast<uint32_t>(h);
    const uint32_t file_size = 54u + pix_bytes;

    std::vector<uint8_t> buf(file_size, 0);
    buf[0] = 'B';
    buf[1] = 'M';
    std::memcpy(buf.data() + 2, &file_size, 4);
    const uint32_t off = 54u;
    std::memcpy(buf.data() + 10, &off, 4);
    const uint32_t dib = 40u;
    std::memcpy(buf.data() + 14, &dib, 4);
    std::memcpy(buf.data() + 18, &w, 4);
    std::memcpy(buf.data() + 22, &h, 4);
    const uint16_t planes = 1u;
    std::memcpy(buf.data() + 26, &planes, 2);
    const uint16_t bpp = 24u;
    std::memcpy(buf.data() + 28, &bpp, 2);
    std::memcpy(buf.data() + 34, &pix_bytes, 4);

    for (int y = 0; y < h; ++y) {
        uint8_t* row = buf.data() + 54u + static_cast<size_t>(y) * row_stride;
        for (int x = 0; x < w; ++x) {
            row[x * 3 + 0] = rng.byte();
            row[x * 3 + 1] = rng.byte();
            row[x * 3 + 2] = rng.byte();
        }
    }

    std::ofstream f(path, std::ios::binary);
    assert(f.good());
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    assert(f.good());
}

void write_f32_file(const fs::path& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    assert(f.good());
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(float)));
    assert(f.good());
}

void assert_all_finite(const std::vector<float>& v) {
    assert(!v.empty());
    for (float f : v) {
        assert(std::isfinite(f));
    }
}

void assert_bitwise_eq(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void assert_rows_rmsnorm_bounded(const std::vector<float>& v, int n_rows, int dim) {
    assert(static_cast<size_t>(n_rows) * static_cast<size_t>(dim) == v.size());
    for (int r = 0; r < n_rows; ++r) {
        double sum_sq = 0.0;
        const float* row = v.data() + static_cast<size_t>(r) * static_cast<size_t>(dim);
        for (int i = 0; i < dim; ++i) {
            const double d = static_cast<double>(row[i]);
            sum_sq += d * d;
        }
        const double mean_sq = sum_sq / static_cast<double>(dim);
        // After weight-less RMSNorm with eps > 0, mean_sq = in / (in + eps) is in (0, 1].
        assert(mean_sq > 0.0 && mean_sq <= 1.0 + 1e-4);
    }
}

std::vector<float> rand_f32(Rng& rng, size_t n, float scale) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = rng.uniform(-scale, scale);
    }
    return v;
}

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = f32_to_bf16_rn(rng.uniform(-scale, scale));
    }
    return v;
}

std::vector<float> ones_f32(Rng& rng, size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = 1.0f + rng.uniform(-0.05f, 0.05f);
    }
    return v;
}

struct SynthSpec {
    int image_size = 64;
    int patch_size = 4;
    int merge_size = 2;
    int n_embd = 16;
    int n_ff = 32;
    int n_layers = 4;
    int n_head = 2;
    int proj_dim = 24;
    int mm_hid = 20;
    float eps = 1e-5f;
};

enum class PatchFixture { FrozenF32, WidenedF32, F16, InvalidF16Shape, InvalidBF16 };

void build_synthetic_mmproj(const SynthSpec& s, const fs::path& gguf_path, Rng& rng,
                            PatchFixture patch = PatchFixture::FrozenF32, bool second_patch = false) {
    GgufBuilder b;
    b.add_u32("clip.vision.image_size", static_cast<uint32_t>(s.image_size));
    b.add_u32("clip.vision.patch_size", static_cast<uint32_t>(s.patch_size));
    b.add_u32("clip.vision.spatial_merge_size", static_cast<uint32_t>(s.merge_size));
    b.add_u32("clip.vision.embedding_length", static_cast<uint32_t>(s.n_embd));
    b.add_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(s.n_ff));
    b.add_u32("clip.vision.block_count", static_cast<uint32_t>(s.n_layers));
    b.add_u32("clip.vision.attention.head_count", static_cast<uint32_t>(s.n_head));
    b.add_u32("clip.vision.projection_dim", static_cast<uint32_t>(s.proj_dim));
    b.add_f32("clip.vision.attention.layer_norm_epsilon", s.eps);
    b.add_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    b.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    const uint64_t P = static_cast<uint64_t>(s.patch_size);
    const uint64_t H = static_cast<uint64_t>(s.n_embd);
    const uint64_t I = static_cast<uint64_t>(s.n_ff);
    const uint64_t grid = static_cast<uint64_t>(s.image_size / s.patch_size);
    const uint64_t pos_n = grid * grid;
    const uint64_t merged_dim = static_cast<uint64_t>(s.merge_size * s.merge_size) * H;
    const uint64_t mh = static_cast<uint64_t>(s.mm_hid);
    const uint64_t pd = static_cast<uint64_t>(s.proj_dim);

    // Preserve the frozen fixture; parity fixtures use the same binary16 values
    // in both encodings, including normals, subnormals and signed zero.
    if (patch == PatchFixture::FrozenF32) {
        b.add_f32_tensor("v.patch_embd.weight", {P, P, 3u, H},
                         rand_f32(rng, static_cast<size_t>(P * P * 3u * H), 0.1f));
    } else {
        for (int i = 0; i < (second_patch ? 2 : 1); ++i) {
            const std::string name = i == 0 ? "v.patch_embd.weight" : "v.patch_embd.weight.1";
            const uint64_t h = patch == PatchFixture::InvalidF16Shape ? H - 1 : H;
            std::vector<uint16_t> half(static_cast<size_t>(P * P * 3u * h));
            std::vector<float> widened(half.size());
            for (size_t j = 0; j < half.size(); ++j) {
                const uint32_t rnd = rng.next_u32();
                const uint16_t mantissa = static_cast<uint16_t>(rnd & 0x3FFu);
                const unsigned exp = j % 3 == 0 ? 0u : 10u;
                const uint16_t m = j % 19 == 0 ? 0u : mantissa;
                const bool negative = (rnd & 0x8000u) != 0;
                half[j] = static_cast<uint16_t>((negative ? 0x8000u : 0u) | (exp << 10) | m);
                const float value = exp == 0 ? std::ldexp(static_cast<float>(m), -24)
                                             : std::ldexp(static_cast<float>(1024u + m), -15);
                widened[j] = negative ? -value : value;
            }
            if (patch == PatchFixture::WidenedF32) {
                b.add_f32_tensor(name, {P, P, 3u, h}, widened);
            } else if (patch == PatchFixture::InvalidBF16) {
                b.add_bf16_tensor(name, {P, P, 3u, h}, half);
            } else {
                b.add_f16_tensor(name, {P, P, 3u, h}, half);
            }
        }
    }
    b.add_f32_tensor("v.position_embd.weight", {H, pos_n},
                     rand_f32(rng, static_cast<size_t>(pos_n * H), 0.05f));
    b.add_f32_tensor("v.pre_ln.weight", {H}, ones_f32(rng, static_cast<size_t>(H)));
    b.add_f32_tensor("v.pre_ln.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
    b.add_f32_tensor("v.post_ln.weight", {H}, ones_f32(rng, static_cast<size_t>(H)));
    b.add_f32_tensor("v.post_ln.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));

    // Projector weights in BF16.
    b.add_bf16_tensor("mm.0.weight", {merged_dim, mh},
                      rand_bf16(rng, static_cast<size_t>(merged_dim * mh), 0.08f));
    b.add_bf16_tensor("mm.1.weight", {mh, mh},
                      rand_bf16(rng, static_cast<size_t>(mh * mh), 0.08f));
    b.add_bf16_tensor("mm.2.weight", {mh, pd},
                      rand_bf16(rng, static_cast<size_t>(mh * pd), 0.08f));

    // Transformer layer weights: norms/biases F32, all matmuls BF16.
    for (int l = 0; l < s.n_layers; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        b.add_f32_tensor(pfx + "ln1.weight", {H}, ones_f32(rng, static_cast<size_t>(H)));
        b.add_f32_tensor(pfx + "ln1.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
        b.add_f32_tensor(pfx + "ln2.weight", {H}, ones_f32(rng, static_cast<size_t>(H)));
        b.add_f32_tensor(pfx + "ln2.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
        b.add_bf16_tensor(pfx + "attn_q.weight", {H, H}, rand_bf16(rng, static_cast<size_t>(H * H), 0.1f));
        b.add_f32_tensor(pfx + "attn_q.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
        b.add_bf16_tensor(pfx + "attn_k.weight", {H, H}, rand_bf16(rng, static_cast<size_t>(H * H), 0.1f));
        b.add_f32_tensor(pfx + "attn_k.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
        b.add_bf16_tensor(pfx + "attn_v.weight", {H, H}, rand_bf16(rng, static_cast<size_t>(H * H), 0.1f));
        b.add_f32_tensor(pfx + "attn_v.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
        b.add_bf16_tensor(pfx + "attn_out.weight", {H, H}, rand_bf16(rng, static_cast<size_t>(H * H), 0.1f));
        b.add_f32_tensor(pfx + "attn_out.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
        b.add_bf16_tensor(pfx + "ffn_up.weight", {H, I}, rand_bf16(rng, static_cast<size_t>(H * I), 0.08f));
        b.add_f32_tensor(pfx + "ffn_up.bias", {I}, rand_f32(rng, static_cast<size_t>(I), 0.02f));
        b.add_bf16_tensor(pfx + "ffn_down.weight", {I, H}, rand_bf16(rng, static_cast<size_t>(I * H), 0.08f));
        b.add_f32_tensor(pfx + "ffn_down.bias", {H}, rand_f32(rng, static_cast<size_t>(H), 0.02f));
    }

    b.write_to(gguf_path, 32);
}

} // namespace

int main(int argc, char** argv) {
    fs::path dump_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-ref") == 0 && i + 1 < argc) {
            dump_dir = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--dump-ref <dir>]\n", argv[0]);
            return 2;
        }
    }

    const bool keep_dir = !dump_dir.empty();
    fs::path work_dir = keep_dir
        ? dump_dir
        : (fs::temp_directory_path() / "glimmer_vision_ref_test_tmp");
    std::error_code ec;
    fs::create_directories(work_dir, ec);
    assert(!ec);

    const fs::path gguf_path = work_dir / "synth_bf16_4d_mmproj.gguf";
    const fs::path img_path = work_dir / "synth_input.bmp";

    Rng rng;
    SynthSpec spec;
    build_synthetic_mmproj(spec, gguf_path, rng);
    write_bmp24(img_path, spec.image_size, spec.image_size, rng);

    strata::glimmer::GlimmerVision vis;
    std::string err;
    assert(vis.load(gguf_path.string(), err));
    assert(vis.loaded());
    assert(vis.image_size() == spec.image_size);
    assert(vis.patch_size() == spec.patch_size);
    assert(vis.merge_size() == spec.merge_size);
    assert(vis.proj_dim() == spec.proj_dim);
    assert(!vis.use_gpu());
    assert(!vis.gpu_enabled());

    // Default untraced CPU call.
    strata::glimmer::VisionImageResult res_default;
    assert(vis.encode_image_file(img_path.string(), res_default, err));

    // Traced CPU calls (must match default 0-ULP bitwise and each other 0-ULP bitwise).
    strata::glimmer::VisionImageResult res_t1, res_t2;
    strata::glimmer::VisionTrace t1, t2;
    assert(vis.encode_image_file_traced(img_path.string(), res_t1, &t1, err));
    assert(vis.encode_image_file_traced(img_path.string(), res_t2, &t2, err));

    const int expect_grid = spec.image_size / spec.patch_size;
    const int expect_patches = expect_grid * expect_grid;
    const int expect_nx = expect_grid / spec.merge_size;
    const int expect_ny = expect_grid / spec.merge_size;
    const int expect_tok = expect_nx * expect_ny;
    const int expect_merged = spec.merge_size * spec.merge_size * spec.n_embd;

    assert(res_default.nx == expect_nx);
    assert(res_default.ny == expect_ny);
    assert(res_default.n_tokens == expect_tok);
    assert(res_default.proj_dim == spec.proj_dim);
    assert(res_default.emb.size() == static_cast<size_t>(expect_tok * spec.proj_dim));

    assert(t1.grid == expect_grid);
    assert(t1.n_patches == expect_patches);
    assert(t1.n_embd == spec.n_embd);
    assert(t1.n_layers == spec.n_layers);
    assert(t1.mid_layer == spec.n_layers / 2);
    assert(t1.final_layer == spec.n_layers - 1);
    assert(t1.patch_out.size() == static_cast<size_t>(expect_patches * spec.n_embd));
    assert(t1.layer0_out.size() == static_cast<size_t>(expect_patches * spec.n_embd));
    assert(t1.mid_out.size() == static_cast<size_t>(expect_patches * spec.n_embd));
    assert(t1.final_out.size() == static_cast<size_t>(expect_patches * spec.n_embd));
    assert(t1.merged_out.size() == static_cast<size_t>(expect_tok * expect_merged));
    assert(t1.proj_out.size() == static_cast<size_t>(expect_tok * spec.proj_dim));

    assert_all_finite(t1.patch_out);
    assert_all_finite(t1.layer0_out);
    assert_all_finite(t1.mid_out);
    assert_all_finite(t1.final_out);
    assert_all_finite(t1.merged_out);
    assert_all_finite(t1.proj_out);

    assert_rows_rmsnorm_bounded(res_default.emb, expect_tok, spec.proj_dim);
    assert_bitwise_eq(t1.proj_out, res_t1.emb);

    assert_bitwise_eq(res_default.emb, res_t1.emb);
    assert_bitwise_eq(res_t1.emb, res_t2.emb);
    assert_bitwise_eq(t1.patch_out, t2.patch_out);
    assert_bitwise_eq(t1.layer0_out, t2.layer0_out);
    assert_bitwise_eq(t1.mid_out, t2.mid_out);
    assert_bitwise_eq(t1.final_out, t2.final_out);
    assert_bitwise_eq(t1.merged_out, t2.merged_out);
    assert_bitwise_eq(t1.proj_out, t2.proj_out);

    // A stock F16 mmproj and its losslessly widened F32 patch equivalent must
    // have identical traces and output embeddings, with and without optional patch .1.
    SynthSpec patch_spec = spec;
    patch_spec.patch_size = 3; // 3*P*P has a partial SIMD panel.
    patch_spec.image_size = 60;
    for (bool second_patch : {false, true}) {
        const fs::path f16_path = work_dir / "synth_f16_patch.gguf";
        const fs::path f32_path = work_dir / "synth_widened_patch.gguf";
        Rng f16_rng, f32_rng;
        build_synthetic_mmproj(patch_spec, f16_path, f16_rng, PatchFixture::F16, second_patch);
        build_synthetic_mmproj(patch_spec, f32_path, f32_rng, PatchFixture::WidenedF32, second_patch);
        strata::glimmer::GlimmerVision f16, f32;
        assert(f16.load(f16_path.string(), err));
        assert(f32.load(f32_path.string(), err));
        strata::glimmer::VisionImageResult a, b;
        strata::glimmer::VisionTrace ta, tb;
        assert(f16.encode_image_file_traced(img_path.string(), a, &ta, err));
        assert(f32.encode_image_file_traced(img_path.string(), b, &tb, err));
        assert_all_finite(a.emb);
        assert(a.n_tokens == b.n_tokens && a.proj_dim == b.proj_dim);
        assert_bitwise_eq(ta.patch_out, tb.patch_out);
        assert_bitwise_eq(ta.layer0_out, tb.layer0_out);
        assert_bitwise_eq(ta.mid_out, tb.mid_out);
        assert_bitwise_eq(ta.final_out, tb.final_out);
        assert_bitwise_eq(ta.merged_out, tb.merged_out);
        assert_bitwise_eq(ta.proj_out, tb.proj_out);
        assert_bitwise_eq(a.emb, b.emb);
        std::printf("F16 patch parity passed (second_patch=%d)\n", second_patch);
    }
    for (PatchFixture invalid : {PatchFixture::InvalidF16Shape, PatchFixture::InvalidBF16}) {
        const fs::path invalid_path = work_dir / "synth_invalid_patch.gguf";
        Rng bad_rng;
        build_synthetic_mmproj(spec, invalid_path, bad_rng, invalid);
        strata::glimmer::GlimmerVision bad;
        assert(!bad.load(invalid_path.string(), err));
        assert(err.find("v.patch_embd.weight") != std::string::npos);
    }

    // Non-square aspect-ratio preservation (#11109): landscape and portrait inputs must yield
    // transposed rectangular grids without squashing to a square.
    {
        const fs::path land_path = work_dir / "synth_landscape.bmp";
        const fs::path port_path = work_dir / "synth_portrait.bmp";
        write_bmp24(land_path, 128, 72, rng);
        write_bmp24(port_path, 72, 128, rng);
        strata::glimmer::VisionImageResult res_land, res_port;
        strata::glimmer::VisionTrace t_land, t_port;
        std::string rect_err;
        assert(vis.encode_image_file_traced(land_path.string(), res_land, &t_land, rect_err));
        assert(vis.encode_image_file_traced(port_path.string(), res_port, &t_port, rect_err));
        assert(res_land.nx > res_land.ny);
        assert(res_port.ny > res_port.nx);
        assert(res_land.nx == res_port.ny && res_land.ny == res_port.nx);
        assert(t_land.grid_w == res_land.nx * spec.merge_size);
        assert(t_land.grid_h == res_land.ny * spec.merge_size);
        assert(t_land.n_patches == t_land.grid_w * t_land.grid_h);
        assert(res_land.n_tokens == res_land.nx * res_land.ny);
        assert(res_land.n_tokens <= expect_tok);
        assert_all_finite(res_land.emb);
        assert_all_finite(res_port.emb);
        assert_rows_rmsnorm_bounded(res_land.emb, res_land.n_tokens, spec.proj_dim);
        assert_rows_rmsnorm_bounded(res_port.emb, res_port.n_tokens, spec.proj_dim);
    }

    // Explicit opt-in GPU request on host-only build must fail cleanly (never silently fall back).
    if (!strata::glimmer::vision_detail::cuda_vision_available()) {
        assert(vis.gpu_mode() == strata::glimmer::VisionGpuMode::Off);
        for (strata::glimmer::VisionGpuMode m : {
                 strata::glimmer::VisionGpuMode::Stream2Slot,
                 strata::glimmer::VisionGpuMode::Resident}) {
            vis.set_gpu_mode(m);
            assert(vis.gpu_enabled());
            assert(vis.gpu_mode() == m);
            strata::glimmer::VisionImageResult res_gpu;
            std::string gpu_err;
            const bool ok_gpu = vis.encode_image_file(img_path.string(), res_gpu, gpu_err);
            assert(!ok_gpu);
            assert(!gpu_err.empty());
        }
        vis.release_gpu_cache();
        // Restoring opt-out returns exact 0-ULP bitwise CPU output.
        vis.set_gpu_mode(strata::glimmer::VisionGpuMode::Off);
        assert(!vis.gpu_enabled());
        assert(vis.gpu_mode() == strata::glimmer::VisionGpuMode::Off);
        std::string cpu_err;
        strata::glimmer::VisionImageResult res_restored;
        assert(vis.encode_image_file(img_path.string(), res_restored, cpu_err));
        assert_bitwise_eq(res_default.emb, res_restored.emb);
    }

    if (keep_dir) {
        write_f32_file(work_dir / "ref_patch_out.f32", t1.patch_out);
        write_f32_file(work_dir / "ref_layer0_out.f32", t1.layer0_out);
        write_f32_file(work_dir / "ref_mid_out.f32", t1.mid_out);
        write_f32_file(work_dir / "ref_final_out.f32", t1.final_out);
        write_f32_file(work_dir / "ref_merged_out.f32", t1.merged_out);
        write_f32_file(work_dir / "ref_proj_out.f32", t1.proj_out);
    }

    std::printf(
        "glimmer_vision_ref_test passed "
        "(grid=%d patches=%d tokens=%d proj_dim=%d "
        "fnv64 patch=%016llx l0=%016llx mid=%016llx final=%016llx merged=%016llx proj=%016llx)\n",
        t1.grid, t1.n_patches, res_default.n_tokens, res_default.proj_dim,
        static_cast<unsigned long long>(fnv1a_f32(t1.patch_out)),
        static_cast<unsigned long long>(fnv1a_f32(t1.layer0_out)),
        static_cast<unsigned long long>(fnv1a_f32(t1.mid_out)),
        static_cast<unsigned long long>(fnv1a_f32(t1.final_out)),
        static_cast<unsigned long long>(fnv1a_f32(t1.merged_out)),
        static_cast<unsigned long long>(fnv1a_f32(t1.proj_out)));

    if (!keep_dir) {
        fs::remove_all(work_dir, ec);
    }
    return 0;
}

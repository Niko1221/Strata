// Synthetic Muse projector tests. These instantiate the exact CPU source with no GPU toolkit.
#undef NDEBUG
#include "core/gguf_fixture.hpp"
#include "../src/museglimmer/glimmer_vision.cpp"

#include <cassert>
#include <chrono>
#include <limits>

namespace fs = std::filesystem;

int main() {
    const fs::path dir = fs::temp_directory_path() / ("strata-muse-vision-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{dir};
    const auto gguf = dir / "projector.gguf";
    auto kv = std::vector<fixture::Kv>{
        fixture::u32("clip.vision.projection_dim", 4), fixture::u32("clip.vision.image_size", 8),
        fixture::u32("clip.vision.patch_size", 1), fixture::u32("clip.vision.spatial_merge_size", 1),
        fixture::u32("clip.vision.embedding_length", 4), fixture::u32("clip.vision.feed_forward_length", 4),
        fixture::u32("clip.vision.block_count", 1), fixture::u32("clip.vision.attention.head_count", 1),
    };
    std::vector<fixture::Tensor> weights{{"v.patch_embd.weight", {1, 1, 3, 4}},
        {"v.position_embd.weight", {4, 64}}, {"mm.0.weight", {4, 4}},
        {"mm.1.weight", {4, 4}}, {"mm.2.weight", {4, 4}}};
    for (auto stem : {"v.pre_ln", "v.post_ln", "v.blk.0.ln1", "v.blk.0.ln2"}) {
        weights.push_back({std::string(stem) + ".weight", {4}});
        weights.push_back({std::string(stem) + ".bias", {4}});
    }
    for (auto stem : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
        const std::string p = std::string("v.blk.0.") + stem;
        weights.push_back({p + ".weight", {4, 4}});
        weights.push_back({p + ".bias", {4}});
    }
    // Fill tensors with zeros instead of arbitrary float bytes. A real encode
    // must take the fixture through the projector and return 64 finite rows.
    const auto written = fixture::write(gguf, kv, weights);
    {
        std::fstream f(gguf, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(written.data_start);
        const std::vector<char> zeros(written.size - written.data_start, 0);
        f.write(zeros.data(), zeros.size());
        assert(f.good());
    }
    const auto image = dir / "pixel.bmp";
    {
        unsigned char bmp[58] = {};
        bmp[0] = 'B'; bmp[1] = 'M'; bmp[2] = sizeof(bmp); bmp[10] = 54; bmp[14] = 40;
        bmp[18] = 1; bmp[22] = 1; bmp[26] = 1; bmp[28] = 24;
        std::ofstream f(image, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bmp), sizeof(bmp));
    }
    strata::glimmer::GlimmerVision vision;
    strata::glimmer::VisionImageResult image_result;
    std::string err;
    assert(vision.load(gguf.string(), err));
    assert(vision.encode_image_file(image.string(), image_result, err));
    assert(image_result.n_tokens == 64 && image_result.proj_dim == 4 && image_result.emb.size() == 256);
    for (float v : image_result.emb) assert(std::isfinite(v) && v == 0.0f);

    // Separate files avoid rewriting a mapped model in the successful case.
    const auto bad = dir / "bad.gguf";
    kv.push_back(fixture::f32("clip.vision.attention.layer_norm_epsilon", std::numeric_limits<float>::infinity()));
    fixture::write(bad, kv, weights);
    assert(!vision.load(bad.string(), err) && err.find("epsilon") != std::string::npos);
    kv.pop_back();
    kv[1] = fixture::str("clip.vision.image_size", "8");
    fixture::write(bad, kv, weights);
    assert(!vision.load(bad.string(), err) && err.find("integer") != std::string::npos);
    assert(vision.loaded() && vision.proj_dim() == 4);
    return 0;
}

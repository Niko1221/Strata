// Xing4.0-29B-A4B forward smoke: a real GGUF, one full chunk and the same two tokens through the KV cache.
//
//   xing4_forward_smoke /path/xing4_0-29b-q6_k.gguf [token_id ...]
//
// The full-chunk logits and the cached second step must agree: one pass over two tokens and two one-token
// passes with an append in between exercise different halves of the layer (the chunk projects its own KV; the
// cached step appends then reads it back), and a divergence there is the first thing a real prompt would hit.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/xing4_gguf/kv_cache.hpp"
#include "strata/xing4_gguf/forward.hpp"
#include "strata/xing4_gguf/geometry.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [token_id ...]  (default: 1 2 3)\n", argv[0]);
        return 2;
    }
    try {
        const strata::GgufFile meta(argv[1]);
        strata::xing4_0::Geometry g;
        std::string err = strata::xing4_0::read_geometry(meta, g, 0);
        if (!err.empty()) {
            std::fprintf(stderr, "geometry: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s", strata::xing4_0::describe(g).c_str());
        std::printf("\n");

        std::vector<int32_t> tokens;
        for (int i = 2; i < argc; ++i) tokens.push_back((int32_t) std::strtol(argv[i], nullptr, 10));
        if (tokens.empty()) tokens = {1, 2, 3};
        const int nt = (int) tokens.size();

        // One load for every pass: the decoder loop reuses these weights, and this smoke checks that path too.
        std::unique_ptr<strata::xing4_0::Model> model = strata::xing4_0::Model::load(argv[1], g, err);
        if (!model) {
            std::fprintf(stderr, "load: %s\n", err.c_str());
            return 1;
        }

        // Serving prefills a chunk STRAIGHT INTO the cache; XING4_SMOKE_CHUNK_CACHE=1 exercises that shape so the
        // no-cache chunk (F32 KV scratch) is not the only thing compared.
        std::unique_ptr<strata::xing4_0::KvCache> chunk_cache;
        if (std::getenv("XING4_SMOKE_CHUNK_CACHE") != nullptr) {
            chunk_cache = std::make_unique<strata::xing4_0::KvCache>();
            if (!strata::xing4_0::kv_cache_init(*chunk_cache, g.trunk_blocks, g.kv_lora_rank, g.rope_dim,
                                                  nt + 4, strata::xing4_0::kKvQ8, err)) {
                std::fprintf(stderr, "chunk kv cache: %s\n", err.c_str());
                return 1;
            }
        }
        std::vector<float> full;
        strata::xing4_0::ForwardOptions no_cache;
        no_cache.want_logits = true;
        no_cache.logits_last_only = true;
        no_cache.cache = chunk_cache.get();
        if (!model->forward(tokens, full, err, no_cache)) {
            std::fprintf(stderr, "full chunk: %s\n", err.c_str());
            return 1;
        }

        strata::xing4_0::KvCache cache;
        if (!strata::xing4_0::kv_cache_init(cache, g.trunk_blocks, g.kv_lora_rank, g.rope_dim, nt + 4,
                                              strata::xing4_0::kKvQ8, err)) {
            std::fprintf(stderr, "kv cache: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> cached;
        strata::xing4_0::ForwardOptions with_cache;
        with_cache.cache = &cache;
        with_cache.want_logits = true;
        with_cache.logits_last_only = true;
        for (int t = 0; t < nt; ++t) {
            std::vector<int32_t> one{tokens[(std::size_t) t]};
            if (!model->forward(one, cached, err, with_cache)) {
                std::fprintf(stderr, "cached step %d: %s\n", t, err.c_str());
                return 1;
            }
        }

        // XING4_SMOKE_LOGITS=path writes the full-chunk logits as raw little-endian float32 (one value per
        // vocabulary entry), so a CPU reference (e.g. the Hugging Face model on the same token ids) can be
        // compared against the engine's own numbers.
        if (const char* dump = std::getenv("XING4_SMOKE_LOGITS"); dump != nullptr && !full.empty()) {
            if (FILE* f = std::fopen(dump, "wb"); f != nullptr) {
                const size_t n = std::fwrite(full.data(), sizeof(float), full.size(), f);
                std::fclose(f);
                std::printf("  logits dumped %s (%zu/%zu floats)\n", dump, n, full.size());
            } else {
                std::fprintf(stderr, "logits dump: cannot open %s\n", dump);
            }
        }

        if (const char* dump = std::getenv("XING4_SMOKE_LOGITS_CACHED"); dump != nullptr && !cached.empty()) {
            if (FILE* f = std::fopen(dump, "wb"); f != nullptr) {
                const size_t n = std::fwrite(cached.data(), sizeof(float), cached.size(), f);
                std::fclose(f);
                std::printf("  cached logits dumped %s (%zu/%zu floats)\n", dump, n, cached.size());
            }
        }

        double worst = 0.0, scale = 0.0;
        int argmax_full = 0, argmax_cached = 0;
        for (std::size_t i = 0; i < full.size(); ++i) {
            worst = std::max(worst, (double) std::fabs((double) full[i] - cached[i]));
            scale = std::max(scale, (double) std::fabs(full[i]));
            if (full[i] > full[(std::size_t) argmax_full]) argmax_full = (int) i;
            if (cached[i] > cached[(std::size_t) argmax_cached]) argmax_cached = (int) i;
        }
        std::printf("  tokens        %d; logits %zu\n", nt, full.size());
        std::printf("  chunk vs cache worst %.6g (max |logit| %.4g); argmax %d vs %d\n", worst, scale, argmax_full,
                    argmax_cached);
        const bool ok = worst < 2e-3 * std::max(1.0, scale) && argmax_full == argmax_cached;
        std::printf("%s\n", ok ? "all ok" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

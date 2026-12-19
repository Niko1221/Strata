// src/muse_glimmer/muse_glimmer_main.cpp - the Muse-Glimmer 1.5 30B (GGUF architecture
// `muse-glimmer`) reference runner.
//
// forward.hpp's CPU forward, its tensors read from a GGUF and dequantized one row at a time
// (nothing is materialized whole: a 21 GB file would not fit as f32), and a greedy decode loop.
// This is the reference, exactness-first path, not a performance engine: one token at a time.
//
// Modes:
//   --model FILE --tokens IDS[,IDS...] [--n N] [--dump-logits FILE]
//       prints the greedy continuations ("gen: id id ..."); --dump-logits writes the last step's logits.
//
// The sandwich attention block, the 3 sliding : 1 full pattern and the head are documented in
// forward.hpp.  Batching, sampling options and session reuse are not implemented yet.

#include "forward.hpp"
#include "muse_glimmer_cuda.hpp"

#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::muse_glimmer {
namespace {

/// One GGUF shard's tensors for the forward: rows dequantized on demand into a per-Mat scratch.
class GgufWeights final : public WeightSource {
public:
    explicit GgufWeights(const GgufModel& model) : model_(model) {}

    Mat mat(const std::string& name) const override {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (t == nullptr) return {};
        if (t->shape.empty()) throw std::runtime_error("Muse-Glimmer runner: " + name + " has no dimensions");
        int64_t cols = (int64_t) t->shape[0];
        int64_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= (int64_t) t->shape[i];
        const uint8_t* base = model_.shard(shard).tensor_data(*t);
        const uint32_t type = t->type;
        const size_t row_bytes = row_bytes_of(type, cols);
        auto scratch = std::make_shared<std::vector<float>>((size_t) cols);
        Mat m;
        m.rows = rows;
        m.cols = cols;
        // the raw view: a GPU backend reads the row blocks in their GGUF form
        m.raw = base;
        m.raw_type = type;
        m.raw_row_bytes = row_bytes;
        m.row = [base, row_bytes, cols, type, scratch](int64_t r) -> const float* {
            return decode_row(type, base + (size_t) r * row_bytes, cols, scratch->data());
        };
        return m;
    }

    const float* vec(const std::string& name, int64_t n) const override {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (t == nullptr) return nullptr;
        // The real packs pad these vectors with trailing 1s ([128,1,1,1]), so accept any
        // shape whose first dimension is n and whose other dimensions are all 1.
        const bool vector_of_n = !t->shape.empty() && (int64_t) t->shape[0] == n &&
            std::all_of(t->shape.begin() + 1, t->shape.end(), [](int64_t d) { return d == 1; });
        if (!vector_of_n)
            throw std::runtime_error("Muse-Glimmer runner: " + name + " is not a vector of " + std::to_string(n));
        auto it = vecs_.find(name);
        if (it == vecs_.end()) {
            const uint8_t* base = model_.shard(shard).tensor_data(*t);
            std::vector<float> v((size_t) n);
            // a 1-D tensor reads as one row of n values (its blocks cover n)
            decode_row(t->type, base, n, v.data());
            it = vecs_.emplace(name, std::move(v)).first;
        }
        return it->second.data();
    }

private:
    static size_t row_bytes_of(uint32_t type, int64_t cols) {
        if (type == (uint32_t) quant::Type::F32) return (size_t) cols * 4;
        if (type == (uint32_t) quant::Type::F16 || type == (uint32_t) quant::Type::BF16) return (size_t) cols * 2;
        const size_t b = quant::row_bytes((int) type, cols);
        if (b == 0)
            throw std::runtime_error("Muse-Glimmer runner: type " + std::to_string(type) + " is unknown to this build");
        return b;
    }
    static float f16(uint16_t h) {
        const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
        if (e == 0) {
            const float v = std::ldexp((float) m, -24);
            return s ? -v : v;
        }
        const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
        float out;
        std::memcpy(&out, &f, sizeof out);
        return out;
    }
    /// One row of `n` values from `src`, `type`'s encoding, into `dst`.
    static const float* decode_row(uint32_t type, const uint8_t* src, int64_t n, float* dst) {
        if (type == (uint32_t) quant::Type::F32) {
            std::memcpy(dst, src, (size_t) n * sizeof(float));
            return dst;
        }
        if (type == (uint32_t) quant::Type::F16) {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, src + 2 * i, 2);
                dst[i] = f16(h);
            }
            return dst;
        }
        if (type == (uint32_t) quant::Type::BF16) {
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t h = (uint16_t) (src[2 * i] | (src[2 * i + 1] << 8));
                const uint32_t f = (uint32_t) h << 16;
                std::memcpy(dst + i, &f, sizeof f);
            }
            return dst;
        }
        if (!quant::can_dequant((quant::Type) type))
            throw std::runtime_error("Muse-Glimmer runner: type " + std::to_string(type) +
                                     " is not dequantized by this build's quant layer");
        if (!quant::dequant_row((quant::Type) type, src, dst, n))
            throw std::runtime_error("Muse-Glimmer runner: a row of type " + std::to_string(type) + " did not dequantize");
        return dst;
    }

    const GgufModel& model_;
    mutable std::map<std::string, std::vector<float>> vecs_;
};

void usage() {
    std::printf("usage: strata-muse-glimmer --model FILE.gguf --tokens IDS[,IDS...] [--n N] [--dump-logits FILE]\n"
                "                          [--device N | --gpus N] [--list-devices]\n"
                "                          [--vram-budget-mib N] [--reserve-mib N] [--ram-budget-mib N]\n"
                "                          [--nvme-dir DIR] [--print-placement]\n"
                "  the Muse-Glimmer (muse-glimmer) reference path: the prompt's ids run through the model one at a\n"
                "  time, then N tokens (default 0, greedy).  --model may name any shard of a split model.\n"
                "  --device/--gpus N runs on CUDA device N (0 first; a CUDA build only); the default is the CPU\n"
                "  reference.  --list-devices shows the CUDA devices this build sees.\n"
                "  The placement flags (opt-in) spread the weights over VRAM, host RAM and an NVMe spill file:\n"
                "  --vram-budget-mib N caps the weights' VRAM (default: the card's free memory), --reserve-mib N\n"
                "  keeps N MiB free beside them (default 1024), --ram-budget-mib N is the host RAM for the\n"
                "  streamed weights (a quarter pinned, the rest pageable) and --nvme-dir DIR holds the overflow\n"
                "  spill file.  --print-placement prints the decision table and exits without serving.\n");
}

}  // namespace

int run(int argc, char** argv) {
    std::string model_path, dump;
    std::vector<int64_t> tokens;
    int64_t max_new = 0, device = -1;
    PlacementOptions placement;
    bool placement_flags = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-muse-glimmer: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model" || a == "--native") {
            model_path = next("--model");
        } else if (a == "--tokens") {
            const char* s = next("--tokens");
            tokens.clear();
            while (*s) {
                char* end = nullptr;
                const long long v = std::strtoll(s, &end, 10);
                if (end == s) {
                    std::fprintf(stderr, "strata-muse-glimmer: --tokens is not a comma-separated id list\n");
                    return 2;
                }
                tokens.push_back((int64_t) v);
                s = *end == ',' ? end + 1 : end;
            }
        } else if (a == "--n") {
            max_new = std::atoll(next("--n"));
        } else if (a == "--dump-logits") {
            dump = next("--dump-logits");
        } else if (a == "--device" || a == "--gpus" || a == "--gpu") {
            device = std::atoll(next("--device"));
        } else if (a == "--vram-budget-mib") {
            placement.vram_budget_mib = std::atoll(next("--vram-budget-mib"));
            placement_flags = true;
        } else if (a == "--reserve-mib") {
            placement.reserve_mib = std::atoll(next("--reserve-mib"));
            placement_flags = true;
        } else if (a == "--ram-budget-mib") {
            placement.ram_budget_mib = std::atoll(next("--ram-budget-mib"));
            placement_flags = true;
        } else if (a == "--nvme-dir") {
            placement.nvme_dir = next("--nvme-dir");
            placement_flags = true;
        } else if (a == "--print-placement") {
            placement.print_placement = true;
            placement_flags = true;
        } else if (a == "--list-devices") {
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
            const std::vector<CudaDevice> devices = cuda_devices();
            for (const CudaDevice& d : devices)
                std::printf("device %d: %s (sm_%d%d)\n", d.index, d.name.c_str(), d.compute_major, d.compute_minor);
            if (devices.empty()) std::printf("no CUDA device is visible\n");
#else
            std::printf("this build has no CUDA path (the CPU reference only)\n");
#endif
            return 0;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (a == "--version" || a == "-V") {
            std::printf("strata-muse-glimmer %s\n", STRATA_VERSION);
            return 0;
        } else {
            std::fprintf(stderr, "strata-muse-glimmer: unknown argument %s (--help lists them)\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "strata-muse-glimmer: --model is required (--help)\n");
        return 2;
    }
    if (tokens.empty()) {
        std::fprintf(stderr, "strata-muse-glimmer: --tokens is required: this runner takes token ids, not text\n");
        return 2;
    }
    try {
        const GgufModel model = GgufModel::open(model_path);
        Config cfg;
        std::string err;
        if (!config_from_gguf(model.meta(), cfg, err)) {
            std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
            return 2;
        }
        std::fprintf(stderr,
                     "strata-muse-glimmer: %s: %lld layers, hidden %lld, %lld Q / %lld KV heads x %lld, FFN %lld, "
                     "window %lld (%lld full layers), vocab %lld\n",
                     model_family_title(cfg.g.family), (long long) cfg.g.n_layers, (long long) cfg.g.n_embd,
                     (long long) cfg.g.n_head, (long long) cfg.g.n_head_kv, (long long) cfg.g.head_dim,
                     (long long) cfg.g.n_ff, (long long) cfg.sliding_window, (long long) cfg.g.n_qsa_layers(),
                     (long long) cfg.g.n_vocab);
        GgufWeights weights(model);
        if (placement.print_placement) {
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
            std::string terr;
            const std::string table = placement_table_for(cfg, weights, (int) (device >= 0 ? device : 0), placement, terr);
            if (table.empty()) {
                std::fprintf(stderr, "strata-muse-glimmer: %s\n", terr.c_str());
                return 2;
            }
            std::printf("%s", table.c_str());
            return 0;
#else
            std::printf("this build has no CUDA path: nothing is placed (the CPU reference keeps the model in RAM)\n");
            return 0;
#endif
        }
        std::unique_ptr<Runner> backend;
        if (device >= 0) {
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
            backend = make_cuda_model(cfg, weights, (int) device, err, placement_flags ? &placement : nullptr);
            if (!backend) {
                std::fprintf(stderr, "strata-muse-glimmer: CUDA device %lld is not usable: %s\n",
                             (long long) device, err.c_str());
                return 2;
            }
            std::fprintf(stderr, "strata-muse-glimmer: running on CUDA device %lld\n", (long long) device);
#else
            std::fprintf(stderr, "strata-muse-glimmer: --device needs a CUDA build; this build has the CPU reference only\n");
            return 2;
#endif
        } else {
            backend = std::make_unique<Model>(cfg, weights);
        }
        Runner& m = *backend;
        std::vector<float> logits;
        for (int64_t t : tokens)
            if (!m.step(t, logits, err)) {
                std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
                return 2;
            }
        std::vector<int64_t> gen;
        for (int64_t i = 0; i < max_new; ++i) {
            int64_t best = 0;
            for (int64_t v = 1; v < (int64_t) logits.size(); ++v)
                if (logits[(size_t) v] > logits[(size_t) best]) best = v;
            gen.push_back(best);
            if (!m.step(best, logits, err)) {
                std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
                return 2;
            }
        }
        std::printf("gen:");
        for (int64_t t : gen) std::printf(" %lld", (long long) t);
        std::printf("\n");
        if (!dump.empty()) {
            std::ofstream out(dump, std::ios::binary | std::ios::trunc);
            if (!out) {
                std::fprintf(stderr, "strata-muse-glimmer: cannot write %s\n", dump.c_str());
                return 2;
            }
            out.write((const char*) logits.data(), (std::streamsize) (logits.size() * sizeof(float)));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-muse-glimmer: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::muse_glimmer

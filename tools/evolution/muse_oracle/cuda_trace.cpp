#include "../../../engine/src/muse_glimmer/muse_glimmer_main.cpp"
namespace strata::muse_glimmer {
Runner* probe_slice(const Config&, const WeightSource&, int, int, int);
}

int main(int argc, char** argv) {
    using namespace strata::muse_glimmer;
    if (argc < 8) return 1;
#ifdef _WIN32
    MuseIoGuard io_guard;
    if (!io_guard) return 75;
    MuseFileGuard files;
    const auto paths = strata::gguf_split_paths(argv[1]);
    for (const auto& path : paths) if (!files.protect(path)) return 75;
    const strata::GgufModel model(paths, files.shards());
#else
    const auto model = strata::GgufModel::open(argv[1]);
#endif
    Config cfg;
    std::string err;
    if (!config_from_gguf(model.meta(), cfg, err)) return 2;
    const int dev = atoi(argv[2]), first = atoi(argv[3]), last = atoi(argv[4]);
    if (first < 0 || first >= last || last > cfg.g.n_layers) return 3;
    GgufWeights weights(model);
    std::unique_ptr<Runner> runner(probe_slice(cfg, weights, dev, first, last));
    FILE* in = first ? fopen(argv[5], "rb") : nullptr;
    if (first && !in) return 4;
    FILE* out = fopen(argv[6], "wbx");
    if (!out) return 5;
    std::vector<float> x;
    for (int i = 7; i < argc; ++i) {
        if (first) {
            x.resize(cfg.g.n_embd);
            if (fread(x.data(), sizeof(float), x.size(), in) != x.size()) return 6;
        }
        if (!runner->step(atoi(argv[i]), x, err)) {
            fprintf(stderr,"%s\n",err.c_str());
            return 7;
        }
        if (last == cfg.g.n_layers && i != argc - 1) continue;
        if (fwrite(x.data(), sizeof(float), x.size(), out) != x.size()) return 8;
    }
    if (in && (fgetc(in) != EOF || fclose(in))) return 9;
    return fclose(out) ? 10 : 0;
}

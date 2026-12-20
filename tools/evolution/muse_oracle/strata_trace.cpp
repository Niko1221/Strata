#define STRATA_VERSION "probe"
#include <cstdio>
#include <vector>
static FILE *out;
#include <cstdint>
#include <stdexcept>
static void trace(int64_t, int64_t, const std::vector<float> &x) {
  if (fwrite(x.data(), sizeof(float), x.size(), out) != x.size())
    throw std::runtime_error("short write");
}
#include "../../../engine/src/muse_glimmer/muse_glimmer_main.cpp"
int main(int argc, char **argv) {
  if (argc < 4)
    return 1;
  using namespace strata::muse_glimmer;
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
  if (!config_from_gguf(model.meta(), cfg, err)) {
    fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  GgufWeights weights(model);
  Model runner(cfg, weights, trace);
  out = fopen(argv[2], "wbx");
  if (!out)
    return 3;
  std::vector<float> logits;
  for (int i = 3; i < argc; ++i) {
    if (!runner.step(atoi(argv[i]), logits, err)) {
      fprintf(stderr, "%s\n", err.c_str());
      return 4;
    }
    trace(i - 3, cfg.g.n_layers, logits);
  }
  return fclose(out) ? 5 : 0;
}

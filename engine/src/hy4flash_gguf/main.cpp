// Standalone CLI entry point for strata-hy4 (Hy4.1-Flash unified NVIDIA CUDA + CPU GGUF engine).
#include "strata/hy4flash_gguf/engine.hpp"

#include <cstdio>
#include <cstring>

#ifndef STRATA_ENGINE_VERSION
#if defined(STRATA_VERSION_STR)
#define STRATA_ENGINE_VERSION STRATA_VERSION_STR
#elif defined(STRATA_VERSION)
#define STRATA_ENGINE_VERSION STRATA_VERSION
#else
#define STRATA_ENGINE_VERSION "0.1.96"
#endif
#endif

#ifndef STRATA_HY4_PROGRAM_NAME
#define STRATA_HY4_PROGRAM_NAME "strata-hy4"
#endif

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0) {
            std::printf("%s %s\n", STRATA_HY4_PROGRAM_NAME, STRATA_ENGINE_VERSION);
            return 0;
        }
        if (std::strcmp(argv[i], "--geometry") == 0) {
            std::printf("hy4\n");
            std::fflush(stdout);
            return 0;
        }
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("usage: %s --native MODEL.gguf --pack PACK_DIR [--engram NGRAM.gguf | --no-engram] [--context N] [--expert-vram GIB] [--vision-shard MMPROJ.gguf] [--vision-mode cpu|gpu] [--draft dfly2.1 --draft-model DFLY.gguf] [--serve [--engine-builder [--parallel 1]]]\n", STRATA_HY4_PROGRAM_NAME);
            return 0;
        }
    }
    return strata::hy4_flash::run(argc, argv);
}

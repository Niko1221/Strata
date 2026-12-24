// Standalone CLI entry point for strata-hy4 (Hy4.1-Flash unified NVIDIA CUDA + CPU GGUF engine).
#include "strata/hy4flash_gguf/engine.hpp"

int main(int argc, char** argv) {
    return strata::hy4_flash::run(argc, argv);
}

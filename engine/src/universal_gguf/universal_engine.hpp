// engine/src/universal_gguf/universal_engine.hpp
// Public entry point for Strata's Pure-Native Universal GGUF Runner (C11 multi-ISA + C++20 + CUDA 13.5).
#pragma once

namespace strata::universal {

int run(int argc, char** argv);
int run_glm54(int argc, char** argv);

}  // namespace strata::universal

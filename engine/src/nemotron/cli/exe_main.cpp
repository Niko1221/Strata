// cli/exe_main.cpp: entry point of the standalone strata-nemotron binary.
// The family itself has no main(): cli/main.cpp defines strata::nemotron::run and the unified engine
// reaches it through the family dispatch in src/program/generate.cpp. This translation unit exists so the
// same code can be built, started and banner-checked without the qwen35/q4 halves of `strata`.
#include "nemotron_engine.hpp"

int main(int argc, char** argv) {
    return strata::nemotron::run(argc, argv);
}

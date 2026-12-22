// engine/src/universal_gguf/universal_cli.cpp
// Standalone CLI wrapper for strata-universal[.exe].
#include "universal_engine.hpp"

int main(int argc, char** argv) {
    return strata::universal::run(argc, argv);
}

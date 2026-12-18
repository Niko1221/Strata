// src/nemochonk/nemochonk_cli.cpp - strata-nemochonk: the NemoChonk path on its own (the same entry point
// `strata` switches to for a nemochonk model).
#include "strata/nemochonk/engine.hpp"

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::printf("strata-nemochonk %s\n", STRATA_VERSION);
            return 0;
        }
    }
    return strata::nemochonk::run(argc, argv);
}

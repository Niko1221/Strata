// nemotron: the Nemotron 3.5 Lightning (nemotron_h_moe) backend entry.
// src/nemotron/nemotron_engine.hpp - the Nemotron 3.5 Lightning (nemotron_h_moe) backend entry.
// SPR: everything for this family lives under src/nemotron; the engine core only dispatches here
// (generate.cpp: `strata::nemotron::run(argc, argv)` when STRATA_HAVE_NEMOTRON is defined).
#pragma once

namespace strata::nemotron {

/// Runs the engine for a nemotron_h_moe GGUF (the model flag is in argv); returns the process exit code.
int run(int argc, char** argv);

}  // namespace strata::nemotron

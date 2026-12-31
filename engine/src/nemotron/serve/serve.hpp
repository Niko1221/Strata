// serve: the Strata engine's stdin/stdout line protocol for Nemotron 3.5 Lightning:
// src/nemotron/nemotron_serve.hpp - the Strata engine's stdin/stdout line protocol for Nemotron 3.5 Lightning:
// READY <ctx>, then per line `GEN <max_new> [key=value ...] <ids-csv>` -> `T <id>` lines -> `DONE <gen> <prompt> <pt_ms> <dec_ms> <finish>`;
// QUIT ends the loop.  Greedy only; unknown keys are ignored.
#pragma once

#include <cstdint>
#include <string>

#include "geometry/geometry.hpp"
#include "weights/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

int run_serve(const GgufFile& f, const Geometry& g, const Weights& w, int64_t max_ctx, double vram_frac);

}  // namespace strata::nemotron

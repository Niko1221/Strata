// engine/src/nemochonk/nc_serve.hpp - the `--serve` line protocol of strata-nemochonk, shared by the two binaries.
//
// run_serve is the stdin/stdout GEN protocol (INFO / READY / RESUME / PP / T / DONE / ERR) that serve/nemochonk_kind.py drives.
// It lived in nc_main.cpp only; the ncx runtime needs it too to serve a community GGUF through the native reader (issue #10327),
// so it moved here (verbatim) and both executables link it from nemochonk_core.
#pragma once
#include "nc_engine.hpp"
#include "nc_sampling.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

// strict number parsers (no partial parse, no locale surprises): the GEN line and the CLI share them
bool parse_i32_safe(const std::string& s, int& out);
bool parse_u64_safe(const std::string& s, uint64_t& out);
bool parse_f32_safe(const std::string& s, float& out);
std::vector<int> parse_csv_ints(const std::string& s);
bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out);

inline int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

// the --serve line protocol over stdin/stdout (the engine must be loaded); returns the process exit code
int run_serve(NcEngine& eng, const NcEngineOpts& opts);

}  // namespace strata::nemochonk

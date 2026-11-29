// metal/src/gemma4/gemma4_profile.h - the Gemma expert-profile file (STRP v1) for the SSD expert arena.
//
// The profile ranks (layer, expert) pairs by observed routing frequency so the arena's initial fill holds the
// hottest experts.  Format: magic "STRP", header [version=1, n_layers, n_expert, 0, count], then count (layer,
// expert) uint16 pairs, highest frequency first, ties broken by layer then expert.  The engine passes the pairs
// to ExpertStream::make_arena, which fills in rank order; a missing or mismatched profile falls back to a
// layer-interleaved fill there.  Loading here validates strictly: a Qwen profile (40 layers x 256 experts) is
// refused with the actual header values in the error.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::metal_gemma4 {

inline constexpr int kGemma4Layers = 30;
inline constexpr int kGemma4Experts = 128;

// Pairs must already be ranked (highest frequency first).  Writes magic + header + pairs.
bool save_expert_profile(const std::string& path,
                         const std::vector<std::pair<uint16_t, uint16_t>>& pairs,
                         std::string& err,
                         int n_layers = kGemma4Layers,
                         int n_expert = kGemma4Experts);

// Reads and validates magic, version 1, n_layers, n_expert, and every pair's range.  Any mismatch fails;
// Qwen profiles are rejected here because their header (40/256) never matches Gemma's (30/128).
bool load_expert_profile(const std::string& path,
                         int n_layers,
                         int n_expert,
                         std::vector<std::pair<uint16_t, uint16_t>>& pairs,
                         std::string& err);

}  // namespace strata::metal_gemma4

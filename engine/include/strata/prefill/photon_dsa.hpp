#pragma once
// photon_dsa.hpp - PHOTON-DSA v2: domain-agnostic structural segment partitioner +
// relevance-gated submodular greedy weighted set cover, ported from nefon v0.2.5
// (catonooka/nefon, engine.cu). Operates purely on token ids, so it is quantization-format
// agnostic (GSQ here, EXL3 in nefon).
//
// Given the compressed prompt range and the active query, it returns the 48-token tiles that
// should be kept EXACT (full-resolution) instead of compressed, so verbatim recall and
// tool-call schema survive PHOTON compression with zero adapter retraining.
//
// Scope note vs nefon: nefon also uses this for warm-turn refresh of an already-compressed
// session (LazyPHOTON + session-resume). Strata's PHOTON is a cold windowed prefill with no
// session-resume ring, so only the cold-prefill selection path is wired here; the warm-turn
// upgrade (is_warm_turn=true) is kept in the algorithm but not driven by the engine yet.

#include <cstdint>
#include <vector>

namespace strata::prefill {

// A contiguous run of 48-token tiles [t_lo, t_hi) inside the compressed range.
struct PhotonDsaSegment {
    int t_lo;
    int t_hi;
};

struct PhotonDsaParams {
    int budget_tiles = 42;       // max tiles to upgrade to exact on a cold prefill
    int max_seg_tiles = 42;      // structural segments longer than this are split
    float gamma_decay = 0.30f;   // coverage discount after a segment is taken
    float intent_boost = 6.0f;   // Tail-of-Query Recency Salience multiplier (closing 128 tokens)
    int max_coh = 3;             // stop once this many coherent segments are exact (warm path)
    bool dbg = false;
};

// Partition the compressed range into structural segments (chat turns when delimiters are
// present, fixed ~24-tile blocks otherwise). When out_delim/out_role are non-null they receive
// the detected delimiter token id and the cycle-initiator role token id (-1 when none found).
std::vector<PhotonDsaSegment> photon_dsa_build_segments(
    const int64_t* full_tokens, int comp_start, int N_pre, int max_seg_tiles,
    int64_t* out_delim = nullptr, int64_t* out_role = nullptr);

// Select the tiles to keep exact for this prompt. Returns sorted unique tile indices relative
// to comp_start. `already_exact_tile` (size N_pre/48) marks tiles already exact (front anchor /
// tail / prior picks) so they are not re-counted. is_warm_turn enables the warm-path early stops.
std::vector<int> photon_dsa_select_segments(
    const int64_t* full_tokens, int comp_start, int N_pre,
    const int64_t* query_tokens, int query_len,
    const std::vector<uint8_t>& already_exact_tile,
    const PhotonDsaParams& p, bool is_warm_turn = false);

// Process-wide DSA configuration, set once at startup from the CLI (--photon-dsa family) and
// read by Prefill::photon_prefill. Mirrors the photon_post_l2_configure() global pattern.
struct PhotonDsaConfig {
    bool enabled = false;        // --photon-dsa: select exact tiles by query relevance
    int64_t min_tail = 1024;     // --photon-dsa-min-tail: trailing tokens kept exact (GDN washout)
    int64_t front_exact = 512;   // --photon-front-exact: leading tokens kept exact (anchor)
    PhotonDsaParams params;      // budget / max_coh / gamma / intent_boost
    // nefon's --photon-comp-bias QSA trust margin is intentionally NOT ported: Strata's PHOTON
    // coarse sweep writes KV at exact consecutive positions (Skip-KV reconstruction), so there
    // are no compressed-KV blocks for a logit margin to discount. It would need a decode-time
    // exact/reconstructed KV mask plumbed through the QSA kernels -- a separate effort.
};
void photon_dsa_configure(const PhotonDsaConfig& cfg);
const PhotonDsaConfig& photon_dsa_config();
}  // namespace strata::prefill


// STRATA_SESSION_CKPT_EVERY: which checkpoints a session file keeps.  Unset or 0: the deepest alone (the behaviour
// before the knob).  N: the deepest plus any at least N tokens apart from what is already kept, capped at 8.
#include "strata/core/conversation_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::ConversationCheckpoint;
using strata::core::SavedConversation;

static int failures = 0;

static void check(bool ok, const char* what, size_t got, size_t want) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s: got %zu, want %zu\n", what, got, want);
}

static void set_every(const char* v) {
#ifdef _WIN32
    _putenv_s("STRATA_SESSION_CKPT_EVERY", v == nullptr ? "" : v);
#else
    if (v == nullptr) unsetenv("STRATA_SESSION_CKPT_EVERY"); else setenv("STRATA_SESSION_CKPT_EVERY", v, 1);
#endif
}

// A chain of checkpoints at these depths; each one's tokens are distinct so nothing else can merge them.
static std::vector<ConversationCheckpoint> chain_of(const std::vector<size_t>& depths, bool pinned_last_only = false) {
    std::vector<ConversationCheckpoint> chain(depths.size());
    for (size_t i = 0; i < depths.size(); ++i) {
        chain[i].ids.resize(depths[i]);
        for (size_t k = 0; k < depths[i]; ++k) chain[i].ids[k] = (int32_t) (k * 31 + (int64_t) i * 7);
        chain[i].pinned = !pinned_last_only || i + 1 == depths.size();
    }
    return chain;
}

static strata::core::SessionSaveLive live_for_peak() {
    strata::core::SessionSaveLive live;
    live.state_bytes = 1u << 20;
    live.tokens = 20000;
    return live;
}

static std::vector<int64_t> depths_of(const std::vector<ConversationCheckpoint>& saved) {
    std::vector<int64_t> d;
    for (const auto& c : saved) d.push_back((int64_t) c.ids.size());
    return d;
}

static bool contains(const std::vector<int64_t>& v, int64_t x) {
    for (int64_t y : v) if (y == x) return true;
    return false;
}

static bool sorted(const std::vector<int64_t>& v) {
    for (size_t i = 1; i < v.size(); ++i) if (v[i] < v[i - 1]) return false;
    return true;
}

static bool spaced(const std::vector<int64_t>& v, int64_t every) {
    for (size_t i = 1; i < v.size(); ++i) if (v[i] - v[i - 1] < every) return false;
    return true;
}

int main() {
    const std::vector<size_t> depths{1024, 4096, 8192, 12000, 20000};
    const auto chain = chain_of(depths);

    set_every(nullptr);
    auto saved = strata::core::session_checkpoints_to_save(chain);
    check(saved.size() == 1, "unset keeps the deepest alone", saved.size(), 1);
    check(saved.size() == 1 && (int64_t) saved[0].ids.size() == 20000, "unset keeps the deepest", saved.size(), 1);

    set_every("0");
    saved = strata::core::session_checkpoints_to_save(chain);
    check(saved.size() == 1, "0 keeps the deepest alone", saved.size(), 1);

    set_every("2048");
    saved = strata::core::session_checkpoints_to_save(chain);
    auto d = depths_of(saved);
    check(!d.empty(), "N keeps more than one", d.size(), 2);
    check(contains(d, 20000), "the deepest is always kept", d.size(), d.size());
    check(spaced(d, 2048), "kept checkpoints are at least N apart", d.size(), d.size());
    check(sorted(d), "kept checkpoints keep the chain's order", d.size(), d.size());
    check(d.size() <= 8, "the list is capped", d.size(), 8);

    set_every("100");
    saved = strata::core::session_checkpoints_to_save(chain);
    d = depths_of(saved);
    check(d.size() == 5, "a tight spacing keeps every distinct depth", d.size(), 5);
    check(spaced(d, 100), "spacing holds at 100", d.size(), d.size());

    // A pinned chain: only pinned checkpoints count (the file's resume point is the deepest pinned one).
    const auto pinned = chain_of(depths, true);
    set_every("2048");
    saved = strata::core::session_checkpoints_to_save(pinned);
    d = depths_of(saved);
    check(d.size() == 1 && d[0] == 20000, "a pinned chain keeps the pinned deepest", d.size(), 1);

    // The save path (with its RAM admission) keeps the same set as the plain picker for the same chain.
    const auto expected = depths_of(strata::core::session_checkpoints_to_save(chain));
    const ConversationCheckpoint* deepest = strata::core::session_deepest_checkpoint(chain);
    const uint64_t deepest_only_peak = strata::core::session_save_peak_bytes(deepest, live_for_peak());
    std::vector<ConversationCheckpoint> out;
    std::string why;
    strata::core::SessionSaveLive live = live_for_peak();
    uint64_t asked = 0;
    const bool ok = strata::core::session_save_checkpoints(chain, live,
        [&](uint64_t need, std::string&) { asked = need; return true; }, out, why);
    check(ok, "session_save_checkpoints succeeds", 0, 0);
    check(depths_of(out) == expected, "the save path keeps the same set", out.size(), expected.size());
    check(asked > deepest_only_peak, "the admission counts every checkpoint kept", (size_t) asked, (size_t) deepest_only_peak);

    set_every(nullptr);
    std::printf("session_checkpoints_spacing_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
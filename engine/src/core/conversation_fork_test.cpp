// #7648: a fork reads a prefix of a parked live state.  conversation_prefix answers 0 when the state is longer than
// the prompt; conversation_live_lcp answers the common prefix, which is where the engine rewinds the state and rereads
// the tail.  A fork is a borrower (the entry stays parked), and the borrow's mount depth is the donor's deepest
// checkpoint that is a prefix of the prompt - the guard that keeps a borrow from asking for a checkpoint that is not
// there.  Header-only; no device.
#include "strata/core/conversation_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

ConversationCheckpoint state(size_t tokens, int32_t base = 1000) {
    ConversationCheckpoint c;
    for (size_t i = 0; i < tokens; ++i) c.ids.push_back(int32_t(base + i));
    return c;
}

std::vector<int32_t> prompt_of(size_t tokens, size_t fork_at, int32_t base = 1000) {
    std::vector<int32_t> p;
    for (size_t i = 0; i < tokens; ++i) p.push_back(i < fork_at ? int32_t(base + i) : int32_t(500000 + i));
    return p;
}

}  // namespace

int main() {
    // 1) the prefix test refuses a fork, the live LCP names it
    {
        const ConversationCheckpoint live = state(4000);
        const auto prompt = prompt_of(1500, 1200);
        check(conversation_prefix(live, prompt, {}) == 0, "a longer state is not a prefix (the old answer)");
        check(conversation_live_lcp(live, prompt, {}) == 1200, "the live LCP is the fork point");
    }
    // 2) the floor and the end rules are the same as for a mounted state
    {
        const ConversationCheckpoint live = state(4000);
        check(conversation_live_lcp(live, prompt_of(900, 500), {}) == 0, "under the floor: no mount");
        const auto whole = prompt_of(4000, 4000);
        check(conversation_live_lcp(live, whole, {}) == 0, "the whole prompt: not a partial mount");
    }
    // 3) a picture below the fork point that the prompt lacks makes the state unusable
    {
        ConversationCheckpoint live = state(4000);
        live.imgs = {{1000, 0xabcull}};
        const auto prompt = prompt_of(1500, 1200);
        check(conversation_live_lcp(live, prompt, {}) == 0, "a picture below the fork point the prompt lacks");
        const std::vector<ConversationImageKey> same{{1000, 0xabcull}};
        check(conversation_live_lcp(live, prompt, same) == 1200, "the same picture passes");
    }
    // 4) a parked entry: a fork is a borrower, its mount depth is the deepest checkpoint that is a prefix
    {
        ConversationCache cache(/*budget*/ size_t(1) << 30, /*slots*/ 2);
        SavedConversation e;
        e.live = state(4000);
        e.checkpoints.push_back(state(1024));
        e.checkpoints.push_back(state(1500));
        e.cvec = false;
        check(cache.put(std::move(e)), "park the entry");
        const auto prompt = prompt_of(1600, 1200);
        const auto m = cache.best(prompt, {}, false);
        check(m.tokens == 1200, "best() finds the fork at its fork point");
        check(m.live, "and names it a live match");
        check(cache.borrows(m), "a fork is a borrower: the parked entry survives");
        check(cache.mountable_tokens(m, prompt, {}) == 1024, "the deepest checkpoint under the fork point");
        // the same entry matched whole is still taken, not borrowed (a real request always has a tail past the state:
        // the last prompt token starts the next verify window, so an equal-length prompt matches nothing)
        const auto whole = prompt_of(4008, 4000);
        const auto m2 = cache.best(whole, {}, false);
        check(m2.tokens == 4000, "a whole match");
        check(!cache.borrows(m2), "the same conversation going on is taken");
        // a fork with no checkpoint under its point: nothing to mount, the caller prefills plainly
        ConversationCache c2(/*budget*/ size_t(1) << 30, /*slots*/ 2);
        SavedConversation e2;
        e2.live = state(4000);
        e2.checkpoints.push_back(state(2000));
        e2.cvec = false;
        check(c2.put(std::move(e2)), "park the second entry");
        const auto fork_low = prompt_of(1000, 900);
        const auto m3 = c2.best(fork_low, {}, false);
        check(m3.tokens == 0, "under the floor: nothing matches");
    }
    std::printf("conversation_fork_test: %d checks\n", checks);
    return 0;
}
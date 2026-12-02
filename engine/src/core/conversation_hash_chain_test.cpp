// #7648: the block hash chain answers exactly what the token scan answers.  Every size pair up to 8192 and six ways to
// diverge (inside a block, on a block edge, one past it, at the last token, at the first token) plus 400 random cases;
// then the index is timed on 20 conversations of 277K tokens.  A single spot check would not have caught the three
// differences this test found while the chain was written (see the commit message).
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no device, no model.
#include "strata/core/conversation_cache.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::core;

namespace {

int checks = 0;
int failures = 0;

void expect(bool ok, const char* what, long long a, long long b, size_t ci, size_t pi) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("MISMATCH %s: hash=%lld scan=%lld (checkpoint %zu, prompt %zu)\n", what, a, b, ci, pi);
}

std::vector<uint64_t> prompt_chain(const std::vector<int32_t>& p) {
    return conversation_prompt_block_hashes(p);
}

}  // namespace

int main() {
    const int64_t sizes[] = {0, 1, 2, 1023, 1024, 1025, 2048, 2049, 4096, 8192};
    std::mt19937 rng(20261202u);
    for (const int64_t cn : sizes) {
        for (const int64_t pn : sizes) {
            for (int variant = 0; variant < 6; ++variant) {
                ConversationCheckpoint c;
                std::vector<int32_t> prompt((size_t) pn);
                const int64_t common = std::min(cn, pn);
                c.ids.resize((size_t) cn);
                for (int64_t i = 0; i < cn; ++i) c.ids[(size_t) i] = (int32_t) (i * 7 + 3);
                for (int64_t i = 0; i < pn; ++i) prompt[(size_t) i] = (int32_t) (i * 7 + 3);
                int64_t diverge = common;
                if (variant == 1 && common > 0) diverge = common / 2;
                if (variant == 2 && common > 1) diverge = common - 1;
                if (variant == 3) diverge = 0;
                if (variant == 4 && common > 1024) diverge = 1024;
                if (variant == 5 && common > 1025) diverge = 1025;
                for (int64_t i = diverge; i < cn; ++i) c.ids[(size_t) i] = (int32_t) ((i * 7 + 3) ^ (int32_t) (rng() & 0xff));
                for (int64_t i = diverge; i < pn; ++i) prompt[(size_t) i] = (int32_t) ((i * 7 + 3) ^ (int32_t) (rng() & 0xff));
                c.block_hashes = conversation_block_hashes(c.ids);
                const auto ph = prompt_chain(prompt);
                std::vector<ConversationImageKey> images;
                if (variant % 2 == 0 && common > 1) images.push_back({common / 2, 42ull});
                const int64_t sh = conversation_prefix_hash(c, prompt, images, ph);
                const int64_t ss = conversation_prefix(c, prompt, images);
                expect(sh == ss, "prefix", sh, ss, (size_t) cn, (size_t) pn);
                const int64_t lh = conversation_live_lcp_hash(c, prompt, images, ph);
                const int64_t ls = conversation_live_lcp(c, prompt, images);
                expect(lh == ls, "live_lcp", lh, ls, (size_t) cn, (size_t) pn);
            }
        }
    }
    for (int t = 0; t < 400; ++t) {
        const int64_t cn = (int64_t) (rng() % 6000);
        const int64_t pn = (int64_t) (rng() % 6000);
        ConversationCheckpoint c;
        std::vector<int32_t> prompt((size_t) pn);
        c.ids.resize((size_t) cn);
        for (auto& v : c.ids) v = (int32_t) (rng() % 64);
        for (auto& v : prompt) v = (int32_t) (rng() % 64);
        c.block_hashes = conversation_block_hashes(c.ids);
        const auto ph = prompt_chain(prompt);
        const std::vector<ConversationImageKey> images;
        expect(conversation_prefix_hash(c, prompt, images, ph) == conversation_prefix(c, prompt, images), "prefix-rand", 0, 0,
               (size_t) cn, (size_t) pn);
        expect(conversation_live_lcp_hash(c, prompt, images, ph) == conversation_live_lcp(c, prompt, images), "live-rand", 0, 0,
               (size_t) cn, (size_t) pn);
    }
    std::printf("conversation_hash_chain_test: %d cases, %d mismatches\n", checks, failures);

    // The index, on the shape that costs the scan most: 20 conversations of 277K tokens, every one of them matching the
    // prompt's 277K prefix (the scan walks all of it; the chain's binary search walks the blocks).
    {
        std::vector<ConversationCheckpoint> entries(20);
        for (auto& e : entries) {
            e.ids.resize(277162);
            for (size_t i = 0; i < e.ids.size(); ++i) e.ids[i] = (int32_t) (i * 13 + 7);
            e.block_hashes = conversation_block_hashes(e.ids);
        }
        std::vector<int32_t> prompt = entries[3].ids;
        prompt.resize(277162 + 4096, 99);
        const auto ph = prompt_chain(prompt);
        const auto t0 = std::chrono::steady_clock::now();
        int64_t s = 0;
        for (int rep = 0; rep < 20; ++rep)
            for (const auto& e : entries) s += conversation_prefix(e, prompt, {});
        const auto t1 = std::chrono::steady_clock::now();
        int64_t hh = 0;
        for (int rep = 0; rep < 20; ++rep)
            for (const auto& e : entries) hh += conversation_prefix_hash(e, prompt, {}, ph);
        const auto t2 = std::chrono::steady_clock::now();
        const double scan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double hash_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::printf("index bench: 20 conversations x 277K, 20 reps each: scan %.1f ms, hash %.1f ms (%.1fx), answers %lld/%lld\n",
                    scan_ms, hash_ms, hash_ms > 0 ? scan_ms / hash_ms : 0.0, (long long) s, (long long) hh);
        expect(s == hh, "bench answers", s, hh, 0, 0);
    }
    return failures == 0 ? 0 : 1;
}
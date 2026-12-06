// draft_vocab_test: the DFlash2-alone start's draft-vocabulary choice (include/strata/spec/draft_vocab.hpp).
#include "strata/spec/draft_vocab.hpp"

#include <cstdio>
#include <set>
#include <string>

using strata::spec::df2_vocab_resolve;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

int main() {
    const std::set<std::string> files = {"/mtp/with/draft_vocab.bin", "/given.bin", "/pkg/data/draft_vocab.bin"};
    auto exists = [&](const std::string& p) { return files.count(p) > 0; };

    // the MTP folder has the subset: it is used, packaged default or not
    for (const char* pkg : {"", "/pkg/data/draft_vocab.bin"}) {
        auto r = df2_vocab_resolve("/mtp/with", "", pkg, false, exists);
        CHECK(r.ok && r.path == "/mtp/with/draft_vocab.bin" && !r.packaged && !r.whole_head);
    }
    // a file the person named wins over the folder's
    { auto r = df2_vocab_resolve("/mtp/with", "/given.bin", "/pkg/data/draft_vocab.bin", false, exists); CHECK(r.ok && r.path == "/given.bin" && !r.packaged); }
    // the Mac: the MTP folder has none, the build ships its default: that is used (what Metal did before the merge)
    { auto r = df2_vocab_resolve("/mtp/empty", "", "/pkg/data/draft_vocab.bin", false, exists); CHECK(r.ok && r.packaged && r.path == "/pkg/data/draft_vocab.bin"); }
    // CUDA / HIP / SYCL (no packaged default named): a missing file is the error it was
    { auto r = df2_vocab_resolve("/mtp/empty", "", "", false, exists); CHECK(!r.ok && r.why.find("/mtp/empty/draft_vocab.bin") != std::string::npos); }
    // no subset can be found at all (the build's default is missing too): the error, on every backend
    { auto r = df2_vocab_resolve("/mtp/empty", "", "/nowhere/draft_vocab.bin", false, exists); CHECK(!r.ok && !r.packaged); }
    // a file the person named that does not exist is their mistake: no silent fallback to the default
    { auto r = df2_vocab_resolve("/mtp/with", "/typo.bin", "/pkg/data/draft_vocab.bin", false, exists); CHECK(!r.ok && r.why.find("/typo.bin") != std::string::npos); }
    // the whole head asked for on purpose (STRATA_METAL_DRAFT_VOCAB=full) is not an error
    { auto r = df2_vocab_resolve("/mtp/empty", "", "", true, exists); CHECK(r.ok && r.whole_head); }

    // S4-B dynamic L2 draft-head planner (32K+512) unit tests
    {
        using strata::spec::Df2L2VocabPlan;
        using strata::spec::df2_l2_head_parse_env;
        using strata::spec::df2_l2_vocab_fill_tail;
        using strata::spec::df2_l2_vocab_plan;

        CHECK(df2_l2_head_parse_env(nullptr) == -1);
        CHECK(df2_l2_head_parse_env("") == -1);
        CHECK(df2_l2_head_parse_env("0") == 0);
        CHECK(df2_l2_head_parse_env("1") == 32768);
        CHECK(df2_l2_head_parse_env("24576") == 24576);
        CHECK(df2_l2_head_parse_env("16500") == 16384);
        CHECK(df2_l2_head_parse_env("2000") == 4096);

        // Synthetic vocab: 2000 target vocab, 1200 full subset (unsorted, with duplicates + specials >= 1488)
        std::vector<int32_t> full;
        for (int32_t i = 0; i < 1100; ++i) full.push_back(i);
        for (int32_t i = 1990; i < 2000; ++i) full.push_back(i);   // 10 specials
        full.push_back(5); full.push_back(1999);                   // duplicates
        std::reverse(full.begin(), full.end());                    // unsorted input

        Df2L2VocabPlan plan;
        CHECK(!df2_l2_vocab_plan(full, 2000, 1200, 16, plan));     // <= unique count (1110) -> false
        CHECK(df2_l2_vocab_plan(full, 2000, 1024, 16, plan));      // 1008 static + 16 dyn
        CHECK(plan.n_static == 1008 && plan.n_dyn == 16);
        CHECK(plan.init_vocab.size() == 1024 && plan.fallback_tail.size() == 16);
        // All 10 specials [1990..1999] must be in static core, plus lowest 998 regulars [0..997]
        std::set<int32_t> uniq_init(plan.init_vocab.begin(), plan.init_vocab.end());
        CHECK(uniq_init.size() == 1024);
        for (int32_t s = 1990; s < 2000; ++s) CHECK(plan.static_bits[(size_t) s >> 3] & (1u << (s & 7)));
        for (int32_t r = 0; r < 998; ++r) CHECK(plan.static_bits[(size_t) r >> 3] & (1u << (r & 7)));
        CHECK(plan.fallback_tail[0] == 998 && plan.fallback_tail[15] == 1013);

        std::vector<int32_t> tail = plan.fallback_tail;
        // Empty prompt: unchanged
        CHECK(!df2_l2_vocab_fill_tail(plan, nullptr, 0, tail));
        // Prompt with in-vocab (5, 1995), out-of-range (-1, 2000), and OOV (1500 x2, 1600 x1 at pos 4, 1700 x1 at pos 6, fallback overlap 1000 x3)
        const int32_t prompt1[] = {5, -1, 1500, 1995, 1600, 1000, 1700, 1500, 1000, 2000, 1000};
        CHECK(df2_l2_vocab_fill_tail(plan, prompt1, sizeof(prompt1) / sizeof(prompt1[0]), tail));
        CHECK(tail.size() == 16);
        // Ranking: 1000 (cnt=3), 1500 (cnt=2), 1700 (cnt=1, last_pos=6), 1600 (cnt=1, last_pos=4), then fallback skipping 1000
        CHECK(tail[0] == 1000 && tail[1] == 1500 && tail[2] == 1700 && tail[3] == 1600);
        // Zero duplicates across entire 1024 vocab
        std::set<int32_t> all_ids(plan.init_vocab.begin(), plan.init_vocab.begin() + 1008);
        for (int32_t id : tail) { CHECK(all_ids.insert(id).second); }
        CHECK(all_ids.size() == 1024);
        // Repeat identical prompt -> no-op (returns false)
        CHECK(!df2_l2_vocab_fill_tail(plan, prompt1, sizeof(prompt1) / sizeof(prompt1[0]), tail));
        // >16 unique OOV tokens -> truncates to top 16
        std::vector<int32_t> big_prompt;
        for (int32_t i = 1200; i < 1240; ++i) big_prompt.push_back(i);
        CHECK(df2_l2_vocab_fill_tail(plan, big_prompt.data(), big_prompt.size(), tail));
        CHECK(tail.size() == 16 && tail[0] == 1239 && tail[15] == 1224);   // all cnt=1 -> most recent first
    }

    if (g_fail == 0) std::printf("draft_vocab_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}

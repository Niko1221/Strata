// STRATA_MSG_CKPT_TAIL: where a prompt read takes its message-boundary checkpoint (include/strata/program/
// message_boundary.hpp, message_cut), against STRATA_CACHE_MESSAGE_BOUNDARY as it was and the default path (none), and
// a host model of an agent's turns that shows which checkpoint the next turn can resume from.  Header-only, CPU: no
// model, no GPU.
//
// The agent (measured on production, 2026-10-14 06:43-07:37, the prefix diagnostic): every request ends with a
// transient user message of about 2531 tokens that the next request no longer carries; the next request has the reply
// and a tool result in its place.  So the last request's turn checkpoint (at its last <|im_start|>, after that
// message) is never a prefix of the next prompt, and the next turn resumes at the last periodic checkpoint, about 10K
// tokens back on average.  A checkpoint in front of the transient message is a prefix.
//
// What this does not test: the engine's prompt read, checkpoint_at and the conversation cache (the GPU check,
// tools/msg_ckpt_check.py, does that).  `starts` below is a transcription of generate.cpp's starts_with (the n - 1 rule
// and the picture keys below the length), so the model can say which checkpoint a turn resumes from; `read` (where
// the checkpoints land) is a transcription too.  Only message_cut, msg_ckpt_tail_parse and the eviction policy
// (conv_cache.hpp) are the engine's own code.  The tokens-read-again numbers it prints are a model, not a measurement.
#include "strata/program/conv_cache.hpp"
#include "strata/program/message_boundary.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace mb = strata::program;

namespace {
int failures = 0, checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr int64_t kTurn = 248045;    // <|im_start|>
constexpr int64_t kPad = 248056;     // <|image_pad|>
constexpr int64_t kEvery = 16384;    // --prompt-cache-every
constexpr int64_t kRoot = 2048;      // --prompt-cache-root
constexpr int64_t kTransient = 2531; // the agent's last user message, measured

struct Img {
    int64_t start;
    uint64_t hash;
    bool operator==(const Img& o) const { return start == o.start && hash == o.hash; }
};
struct Prompt {
    std::vector<int64_t> ids;
    std::vector<Img> imgs;
};
struct Check {
    int64_t len;
    std::vector<Img> imgs;
};

std::vector<Img> below(const std::vector<Img>& all, int64_t L) {
    std::vector<Img> v;
    for (const Img& k : all) if (k.start < L) v.push_back(k);
    return v;
}

// one message: <|im_start|>, a role word, `n` tokens of text from stream `seed`
void message(Prompt& p, int64_t role, int64_t n, uint32_t seed) {
    p.ids.push_back(kTurn);
    p.ids.push_back(role);
    uint32_t x = seed * 2654435761u + 7u;
    for (int64_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        p.ids.push_back(1000 + (int64_t) (x >> 12) % 150000);
    }
}
void picture(Prompt& p, int64_t rows, uint64_t hash) {
    p.imgs.push_back({(int64_t) p.ids.size(), hash});
    for (int64_t i = 0; i < rows; ++i) p.ids.push_back(kPad);
}
constexpr int64_t kSystem = 1, kUser = 2, kAssistant = 3;

// the conversation's history after `turns` turns: a system prompt, message 3 with three pictures, then per turn the
// reply and a tool result (the parts every later request carries)
Prompt history(int turns, uint64_t pic_hash = 0xabc) {
    Prompt p;
    message(p, kSystem, 7200, 1);
    message(p, kUser, 400, 2);
    message(p, kAssistant, 300, 3);
    message(p, kUser, 50, 4);
    picture(p, 1200, pic_hash);
    picture(p, 1200, pic_hash + 1);
    picture(p, 1200, pic_hash + 2);
    for (int t = 0; t < turns; ++t) {
        message(p, kAssistant, 600 + 37 * t, 100 + t);
        message(p, kUser, 900 + 53 * t, 200 + t);
    }
    return p;
}
// the request of turn `t`: the history, the transient message, the assistant header
Prompt request(int t, uint64_t pic_hash = 0xabc) {
    Prompt p = history(t, pic_hash);
    message(p, kUser, kTransient - 2, 9000 + t);   // a different reminder each turn
    p.ids.push_back(kTurn);
    p.ids.push_back(kAssistant);
    p.ids.push_back(10);
    return p;
}

// generate.cpp's starts_with: tokens and the pictures below the length, at most n - 1 of them
bool starts(const Prompt& p, const Prompt& from, const Check& c) {
    const int64_t n = (int64_t) p.ids.size();
    if (c.len < 1 || c.len > n - 1 || c.len > (int64_t) from.ids.size()) return false;
    if (!std::equal(from.ids.begin(), from.ids.begin() + c.len, p.ids.begin())) return false;
    return below(p.imgs, c.len) == c.imgs;
}

int64_t last_turn(const std::vector<int64_t>& ids, int64_t resume) {
    for (int64_t i = (int64_t) ids.size() - 1; i > resume; --i)
        if (ids[(size_t) i] == kTurn) return i;
    return -1;
}

// the checkpoints a read of `p` from `resume` takes (the root from 0, every kEvery from resume, the turn checkpoint
// and the message cut), as generate.cpp's cuts and pp_next_check place them (the periodic ones at their nominal
// positions: the engine takes them at the next chunk end, which this model does not need)
std::vector<Check> read(const Prompt& p, int64_t resume, bool multi_gpu, int64_t tail, bool legacy,
                        int64_t* msg_at = nullptr) {
    std::vector<Check> out;
    const int64_t n = (int64_t) p.ids.size();
    const int64_t turn_at = last_turn(p.ids, resume);
    if (resume == 0)
        for (int64_t i = 1; i < turn_at; ++i)
            if (p.ids[(size_t) i] == kTurn) {
                if (i >= kRoot) out.push_back({i, below(p.imgs, i)});
                break;
            }
    for (int64_t L = resume + kEvery; L < n - 1; L += kEvery) out.push_back({L, below(p.imgs, L)});
    const mb::MessageCut cut = mb::message_cut(p.ids, resume, turn_at, kTurn, true, legacy, multi_gpu, tail);
    if (msg_at) *msg_at = cut.at;
    if (cut.at > resume) out.push_back({cut.at, below(p.imgs, cut.at)});
    if (turn_at > resume) out.push_back({turn_at, below(p.imgs, turn_at)});
    return out;
}

int64_t resume_of(const Prompt& next, const Prompt& prev, const std::vector<Check>& cs) {
    int64_t r = 0;
    for (const Check& c : cs)
        if (c.len > r && starts(next, prev, c)) r = c.len;
    return r;
}
}  // namespace

int main() {
    // ---- the switch's value
    check(mb::msg_ckpt_tail_parse(nullptr) == 0, "unset: off");
    check(mb::msg_ckpt_tail_parse("") == 0, "empty: off");
    check(mb::msg_ckpt_tail_parse("0") == 0, "0: off");
    check(mb::msg_ckpt_tail_parse("-4096") == 0, "negative: off");
    check(mb::msg_ckpt_tail_parse("abc") == 0, "not a number: off");
    check(mb::msg_ckpt_tail_parse("4096x") == 0, "trailing garbage: off");
    check(mb::msg_ckpt_tail_parse("4096") == 4096, "4096");
    check(mb::msg_ckpt_tail_parse("99999999999") == (1LL << 20), "clamped to 1 << 20");

    // ---- the default path and STRATA_CACHE_MESSAGE_BOUNDARY as before (the old expression, side by side)
    const Prompt r3 = request(3);
    const int64_t t3 = last_turn(r3.ids, 0);
    for (int64_t resume : {(int64_t) 0, (int64_t) 8000, t3 - 10})
        for (int legacy = 0; legacy < 2; ++legacy)
            for (int multi = 0; multi < 2; ++multi)
                for (int cache = 0; cache < 2; ++cache) {
                    const mb::MessageCut c = mb::message_cut(r3.ids, resume, t3, kTurn, cache, legacy, multi, 0);
                    const int64_t old = legacy && !multi && cache
                                        ? mb::message_checkpoint_boundary(r3.ids, resume, t3, kTurn, 8192, mb::kLegacyMessageTail) : -1;
                    check(c.at == old, "tail 0: message_at is the old expression's");
                    check(c.as_tail == (legacy && !multi && cache), "tail 0: the tail kind exactly where it was on");
                }
    // v0.2.23 (#6533): the legacy tail is 16384, so the agent's 2531-token message is inside it (the fork's was 1024)
    check(mb::message_cut(r3.ids, 0, t3, kTurn, true, true, false, 0).at == (int64_t) history(3).ids.size(),
          "STRATA_CACHE_MESSAGE_BOUNDARY alone (v0.2.23): the 2531-token message is inside its 16384-token tail");
    check(mb::message_cut(r3.ids, 0, t3, kTurn, true, true, true, 0).at == -1, "STRATA_CACHE_MESSAGE_BOUNDARY on a layer split: none");

    // ---- the switch: in front of the transient message, on a layer split too, an ordinary checkpoint
    const int64_t front = (int64_t) history(3).ids.size();   // the transient message's <|im_start|>
    for (int multi = 0; multi < 2; ++multi) {
        const mb::MessageCut c = mb::message_cut(r3.ids, 0, t3, kTurn, true, false, multi, 4096);
        check(c.at == front, "tail 4096: at the transient message's <|im_start|>");
        check(!c.as_tail, "tail 4096: an ordinary checkpoint (not evicted first)");
        check(mb::message_cut(r3.ids, 0, t3, kTurn, true, true, multi, 4096).at == front,
              "tail 4096 wins over STRATA_CACHE_MESSAGE_BOUNDARY");
    }
    check(mb::message_cut(r3.ids, 0, t3, kTurn, false, false, true, 4096).at == -1, "no prompt cache: none");
    check(mb::message_cut(r3.ids, 0, t3, kTurn, true, false, true, kTransient - 10).at == -1,
          "a tail below the message: none");
    check(mb::message_cut(r3.ids, front, t3, kTurn, true, false, true, 4096).at == -1,
          "resumed at the boundary itself: nothing new to take");
    check(mb::message_cut(r3.ids, 0, -1, kTurn, true, false, true, 4096).at == -1, "ckpt=0 (no turn_at): none");

    // ---- the agent's turns: which checkpoint the next turn resumes from
    int64_t reread_off = 0, reread_on = 0;
    for (int t = 3; t < 40; ++t) {
        const Prompt prev = request(t), next = request(t + 1);
        const int64_t prev_turn = last_turn(prev.ids, 0);
        int64_t at = -1;
        const std::vector<Check> off = read(prev, 0, true, 0, false);
        const std::vector<Check> on = read(prev, 0, true, 8192, false, &at);
        const int64_t r_off = resume_of(next, prev, off), r_on = resume_of(next, prev, on);
        check(!starts(next, prev, {prev_turn, below(prev.imgs, prev_turn)}),
              "the last request's turn checkpoint is never a prefix of the next prompt");
        check(at == (int64_t) history(t).ids.size(), "the message cut is in front of the transient message");
        check(r_on == at, "on: the next turn resumes at the message cut");
        check(r_off > 0 && r_off < at && (r_off % kEvery == 0 || r_off < kEvery),
              "off: the next turn resumes at a periodic checkpoint (or the root)");
        reread_off += (int64_t) next.ids.size() - r_off;
        reread_on += (int64_t) next.ids.size() - r_on;
        // the pictures: another picture at the same tokens (another hash) resumes from none of them past message 3
        const Prompt other = request(t + 1, 0xdef);
        check(resume_of(other, prev, on) < other.imgs[0].start + 1, "other pictures: nothing past them resumes");
    }
    check(reread_on * 2 < reread_off, "on: under half the tokens read again");
    std::printf("message_cut_test: tokens read again over 37 agent turns: %lld off, %lld on (a model, not a "
                "measurement)\n", (long long) reread_off, (long long) reread_on);

    // ---- production's size with --prompt-cache 6: the cut survives the eviction (conv_cache.hpp's real policy: the
    // root pinned, the rest least recently used; a checkpoint's stamp advances when created and when a request resumes
    // from it, generate.cpp 8877/8984/12477).  The conversation is read from 0 at turn 30 (about 96K tokens: the root,
    // five periodic checkpoints, the cut and the turn checkpoint, more than 6) and then turn by turn to about 168K; the
    // chain the main session holds is what it parks (all of `checks`), so it is what the next turn finds.
    {
        struct Item {
            Check c;
            uint64_t used;
        };
        std::vector<Item> chain;
        uint64_t clock = 0;
        int64_t resume = 0;
        int evicted = 0;
        bool cut_kept = true, resumed_at_cut = true;
        for (int t = 30; t < 46; ++t) {
            const Prompt cur = request(t), next = request(t + 1);
            // what is kept: the checkpoints the request resumed through (a prefix of it); the one it resumed from bumped
            std::vector<Item> kept;
            for (Item& it : chain)
                if (it.c.len <= resume) {
                    if (it.c.len == resume) it.used = ++clock;
                    kept.push_back(it);
                }
            chain = kept;
            int64_t at = -1;
            for (const Check& c : read(cur, resume, true, 8192, false, &at)) {
                chain.push_back({c, ++clock});
                while ((int) chain.size() > 6) {
                    std::vector<uint64_t> stamps;
                    for (const Item& it : chain) stamps.push_back(it.used);
                    chain.erase(chain.begin() + (std::ptrdiff_t) strata::program::conv_cache::eviction_victim(
                                                    stamps.data(), stamps.size(), 6));
                    ++evicted;
                }
            }
            cut_kept = cut_kept && std::any_of(chain.begin(), chain.end(), [&](const Item& it) { return it.c.len == at; });
            std::vector<Check> cs;
            for (const Item& it : chain) cs.push_back(it.c);
            const int64_t r = resume_of(next, cur, cs);
            resumed_at_cut = resumed_at_cut && r == at;
            resume = r;
        }
        check(evicted > 0, "production size: the eviction runs");
        check(cut_kept, "production size, --prompt-cache 6: every turn's cut is still in the chain after its read");
        check(resumed_at_cut, "production size, --prompt-cache 6: every next turn resumes at the cut");
        check(chain.front().c.len < kEvery && chain.front().c.len >= kRoot, "the root is still the chain's first");
        std::printf("message_cut_test: 16 turns at %zu-%zu tokens, --prompt-cache 6: %d evicted, the cut always kept\n",
                    request(30).ids.size(), request(45).ids.size(), evicted);
    }

    if (failures) {
        std::fprintf(stderr, "message_cut_test: %d of %d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("message_cut_test OK (%d checks)\n", checks);
    return 0;
}

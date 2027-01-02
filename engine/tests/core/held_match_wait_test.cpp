// A request whose conversation the background SSD writer still holds takes it back from RAM.  It may wait for that
// conversation's own write, never for another conversation's (STRATA_SPILL_NOWAIT_MIB).  No GPU, no model.
// The test is by penica (pull request #9744); the cases "stopped" and "tie" were added.
//
// held_match_block.inc is the serve loop's own block, cut out of src/program/generate.cpp by the build.  Around it stand only
// the names it uses; the writer, the SSD tier and the snapshot files are the real ones.  Gates decide when a write may go on.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <future>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace std::chrono_literals;
using strata::core::SavedConversation;
using Writer = strata::core::BackgroundWriter<SavedConversation>;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}

class Gate {
public:
    void open() { { std::lock_guard<std::mutex> lk(mu_); open_ = true; } cv_.notify_all(); }
    void pass() {
        std::unique_lock<std::mutex> lk(mu_);
        reached_ = true;
        cv_.notify_all();
        cv_.wait(lk, [&] { return open_; });
    }
    void wait_reached() { std::unique_lock<std::mutex> lk(mu_); cv_.wait(lk, [&] { return reached_; }); }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool open_ = false, reached_ = false;
};

const std::vector<int32_t> kOwn{1, 2, 3}, kOther{7, 8, 9}, kPrompt{1, 2, 3, 4};   // kPrompt continues kOwn only
constexpr auto kHold = 5s;   // how long another conversation's write is held for a request that does not come back

SavedConversation image(const std::vector<int32_t>& ids) {
    SavedConversation s;
    s.live.ids = ids;
    s.live.gdn.assign(1 << 16, (uint8_t) ids[0]);
    s.cvec = true;
    return s;
}

struct Request {
    std::optional<SavedConversation> image;
    strata::core::ConversationCache::Match match;
    bool from_writer = false;
    int writes_before = 0;   // writes finished when the request came back
    double ms = 0;
};

struct Case {
    const char* name;
    strata::core::ConversationSpill spill;
    Gate own, other;
    bool stops = false;   // the write looks at cancelling() after its gate, as the serve loop's does before every block
    std::atomic<int> written{0};
    std::optional<Writer> writer;

    Case(const char* n, const fs::path& root) : name(n) {
        std::string err;
        check(spill.open(root, uint64_t(64) << 20, err), says("the SSD tier opens"));
        writer.emplace([this](const SavedConversation& s) -> uint64_t {
            (s.live.ids == kOwn ? own : other).pass();
            if (stops && writer->cancelling()) return 0;
            std::string e;
            uint64_t serial = 0;
            const bool ok = spill.put(s, strata::core::SessionFileIdentity{31, 41}, e, &serial);
            ++written;
            return ok ? serial : 0;
        });
    }
    std::string says(const char* what) const { return std::string(name) + ": " + what; }

    Request request(const int64_t resume = 0) {   // resume: the tokens of the prompt that the session holds already
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto& spill_writer = writer;
        const std::vector<int> stages;
        const std::vector<int32_t>& ids = kPrompt;
        const std::vector<strata::core::ConversationImageKey> req_imgs;
        const bool want_cvec = true;
        [[maybe_unused]] const uint64_t want_loop_key = 0;
        const int64_t slot_tokens = 0;
        const uint64_t spill_nowait = uint64_t(4096) << 20;   // the switch is on; without it the request waits for every write
        const strata::core::ConversationCache::Match parked;
        std::optional<SavedConversation> incoming;
        bool from_ssd = false;
        auto taken = parked;
        // the watchdog's part of a wait: not under test
        [[maybe_unused]] int spill_wait_active = 0, spill_flush_bytes = 0;
        struct SpillWaitScope { SpillWaitScope(int&, int&) {} ~SpillWaitScope() {} };
#include "held_match_block.inc"
        Request r;
        r.writes_before = written;
        r.image = std::move(incoming);
        r.match = taken;
        r.from_writer = from_ssd;
        r.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return r;
    }

    // The other conversation's write stands at its gate.  The request has to come back before that gate opens.
    void finish(std::future<Request>& pending, int own_writes) {
        const bool back = pending.wait_for(kHold) == std::future_status::ready;
        const int during = written;
        other.open();
        const Request r = pending.get();
        std::printf("%s: %s while the other conversation's write was held; %d writes finished before it came back "
                    "(needed: %d), %.1f ms\n", name, back ? "came back" : "DID NOT come back", r.writes_before, own_writes, r.ms);
        check(back, says("the request does not wait for another conversation's write"));
        check(r.writes_before == own_writes, says("no other write was finished before the request came back"));
        check(during == own_writes, says("only its own write was finished while the other one was held"));
        took_own(r);
        writer->wait_idle();
        check(spill.size() == 1 && spill.best(std::vector<int32_t>{7, 8, 9, 10}, {}, true).tokens == (int64_t) kOther.size(),
              says("the other conversation is on the SSD tier, the one taken back is not"));
    }
    void took_own(const Request& r) const {
        check(r.from_writer && r.image && r.image->live.ids == kOwn && r.image->live.gdn == image(kOwn).live.gdn &&
              r.match.tokens == (int64_t) kOwn.size() && r.match.live, says("the request gets its conversation back, whole"));
    }
};
}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("strata-held-match-" + std::to_string(std::random_device{}()));
    {   // still queued behind the other one: it is in RAM, nothing has to be written for it
        Case c("queued", root);
        c.writer->push(image(kOther));
        c.other.wait_reached();
        c.writer->push(image(kOwn));
        c.own.open();
        auto pending = std::async(std::launch::async, [&] { return c.request(); });
        c.finish(pending, 0);
    }
    {   // its own write in flight, the other one queued behind it: it waits for its own write only
        Case c("in flight", root);
        c.writer->push(image(kOwn));
        c.own.wait_reached();
        c.writer->push(image(kOther));
        auto pending = std::async(std::launch::async, [&] { return c.request(); });
        // (this one can only pass wrongly, on a slow start of the thread; finish() checks what came back and what is on the tier)
        check(pending.wait_for(100ms) == std::future_status::timeout, "in flight: the request waits for its own write");
        c.own.open();
        c.other.wait_reached();
        c.finish(pending, 1);
    }
    {   // the same, and the write looks whether it is still wanted: it stops, nothing of it is on the tier
        Case c("stopped", root);
        c.stops = true;
        c.writer->push(image(kOwn));
        c.own.wait_reached();
        c.writer->push(image(kOther));
        auto pending = std::async(std::launch::async, [&] { return c.request(); });
        check(pending.wait_for(100ms) == std::future_status::timeout, "stopped: the request waits until its own write has let go");
        c.own.open();
        c.other.wait_reached();
        c.finish(pending, 0);
    }
    {   // already written and not yet handed back, only the other one in flight: nothing to wait for
        Case c("written", root);
        c.own.open();
        c.writer->push(image(kOwn));
        check(c.writer->wait_done(), "written: its write is done");
        c.writer->push(image(kOther));
        c.other.wait_reached();
        auto pending = std::async(std::launch::async, [&] { return c.request(); });
        c.finish(pending, 1);
    }
    {   // control: no other conversation
        Case c("alone", root);
        c.own.open();
        c.writer->push(image(kOwn));
        c.took_own(c.request());
        c.writer->wait_idle();
        check(c.spill.size() == 0, "alone: its SSD copy is dropped");
    }
    {   // control: the writer holds only the other conversation, which gives this prompt nothing
        Case c("no match", root);
        c.writer->push(image(kOther));
        c.other.wait_reached();
        const Request r = c.request();
        check(!r.from_writer && !r.image && r.writes_before == 0, "no match: the request goes on at once");
        c.other.open();
    }
    {   // the session holds as much of the prompt as the queued conversation gives: it stays with the writer
        Case c("tie", root);
        c.writer->push(image(kOther));
        c.other.wait_reached();
        c.writer->push(image(kOwn));
        c.own.open();
        const Request r = c.request((int64_t) kOwn.size());
        check(!r.from_writer && !r.image && r.writes_before == 0, "tie: the request goes on at once");
        c.other.open();
        c.writer->wait_idle();
        check(c.spill.size() == 2, "tie: both conversations are written");
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("held_match_wait_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}

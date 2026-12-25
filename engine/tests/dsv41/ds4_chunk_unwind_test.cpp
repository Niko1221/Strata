#include "ds4_chunk_unwind.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

#define EXPECT_TRUE(cond)                                                                           \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
            ++g_fail;                                                                               \
        }                                                                                           \
    } while (0)

void test_abortable_wait_normal_and_immediate_abort() {
    using namespace strata::ds4::chunk_unwind;
    std::atomic<bool> aborted{false};

    // Null flag honors abort state without dereferencing.
    EXPECT_TRUE(host_wait_at_least_abortable(nullptr, 1u, aborted));
    aborted.store(true, std::memory_order_release);
    EXPECT_TRUE(!host_wait_at_least_abortable(nullptr, 1u, aborted));
    aborted.store(false, std::memory_order_release);

    // Already satisfied flag returns true immediately.
    unsigned flag = 5u;
    EXPECT_TRUE(host_wait_at_least_abortable(&flag, 5u, aborted));
    EXPECT_TRUE(host_wait_at_least_abortable(&flag, 3u, aborted));

    // Poisoned / satisfied flag MUST still return false once aborted is set.
    aborted.store(true, std::memory_order_release);
    EXPECT_TRUE(!host_wait_at_least_abortable(&flag, 5u, aborted));
    aborted.store(false, std::memory_order_release);

    // Producer thread advancing flag wakes waiter with true.
    flag = 0u;
    std::thread prod([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        volatile unsigned* vp = &flag;
        *vp = 7u;
    });
    EXPECT_TRUE(host_wait_at_least_abortable(&flag, 7u, aborted));
    prod.join();
}

void test_multi_peer_non_hanging_abort() {
    using namespace strata::ds4::chunk_unwind;
    std::atomic<bool> aborted{false};
    unsigned peer_flags[4] = {0u, 0u, 0u, 0u};
    std::atomic<int> woke_false{0};

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> peers;
    for (int i = 0; i < 4; ++i) {
        peers.emplace_back([&, i] {
            if (!host_wait_at_least_abortable(&peer_flags[i], 42u, aborted)) {
                woke_false.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    aborted.store(true, std::memory_order_release);
    poison_flag_words(peer_flags, 4u);
    for (auto& th : peers) th.join();

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    EXPECT_TRUE(woke_false.load() == 4);
    EXPECT_TRUE(elapsed_ms < 500);
    for (unsigned v : peer_flags) {
        EXPECT_TRUE(v == kSyncPoisonSeq);
        EXPECT_TRUE((int) (v - 42u) >= 0);
    }
    // Null poison is a safe no-op.
    poison_flag_words(nullptr, 16u);
}

void test_primary_error_selection() {
    using namespace strata::ds4::chunk_unwind;
    {
        std::vector<std::string> errs = {
            kPeerAbortErr,
            kPeerAbortErr,
            "stopped",
            "",
            "cudaMemcpyAsync failed on device 4: out of memory",
            kPeerAbortErr,
        };
        EXPECT_TRUE(pick_primary_chunk_error(errs, "stopped") ==
                    "cudaMemcpyAsync failed on device 4: out of memory");
    }
    {
        std::vector<std::string> errs = {"", "stopped", kPeerAbortErr};
        EXPECT_TRUE(pick_primary_chunk_error(errs, "stopped") == kPeerAbortErr);
    }
    {
        std::vector<std::string> errs = {"", "stopped", ""};
        EXPECT_TRUE(pick_primary_chunk_error(errs, "stopped").empty());
    }
    {
        std::vector<std::string> errs = {"stopped", "primary failure"};
        EXPECT_TRUE(pick_primary_chunk_error(errs, nullptr, nullptr) == "stopped");
    }
}

}   // namespace

int main() {
    test_abortable_wait_normal_and_immediate_abort();
    test_multi_peer_non_hanging_abort();
    test_primary_error_selection();
    if (g_fail == 0) {
        std::printf("ds4_chunk_unwind_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_chunk_unwind_test: %d FAILED\n", g_fail);
    return 1;
}

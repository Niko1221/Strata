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

    // Synchronized producer thread advancing flag wakes waiter with true (TSan-clean).
    store_flag_word(&flag, 0u);
    std::thread prod([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        store_flag_word(&flag, 7u);
    });
    EXPECT_TRUE(host_wait_at_least_abortable(&flag, 7u, aborted));
    prod.join();
}

void test_multi_peer_non_hanging_abort() {
    using namespace strata::ds4::chunk_unwind;
    std::atomic<bool> aborted{false};
    std::atomic<bool> poison_claimed{false};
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
    EXPECT_TRUE(claim_poison_writer(poison_claimed));
    poison_flag_words(peer_flags, 4u);
    for (auto& th : peers) th.join();

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    EXPECT_TRUE(woke_false.load() == 4);
    EXPECT_TRUE(elapsed_ms < 500);
    for (size_t i = 0; i < 4u; ++i) {
        const unsigned v = load_flag_word(&peer_flags[i]);
        EXPECT_TRUE(v == kSyncPoisonSeq);
        EXPECT_TRUE(static_cast<int>(v - 42u) >= 0);
    }
    reset_flag_words(peer_flags, 4u);
    for (size_t i = 0; i < 4u; ++i) EXPECT_TRUE(load_flag_word(&peer_flags[i]) == 0u);

    // Null poison / reset are safe no-ops.
    poison_flag_words(nullptr, 16u);
    reset_flag_words(nullptr, 16u);
}

void test_concurrent_two_gpu_failures_and_retry() {
    using namespace strata::ds4::chunk_unwind;
    constexpr int kDevs = 4;
    unsigned hand_flags[kDevs] = {0u, 0u, 0u, 0u};
    unsigned ack_flags[kDevs] = {0u, 0u, 0u, 0u};

    // Pass 1: devices 1 and 3 fail concurrently while devices 0 and 2 wait on peer sync flags.
    // Exactly one failing worker claims the poison write token; waiters unwind promptly with
    // kPeerAbortErr and zero TSan races, and a primary root-cause error is surfaced.
    {
        std::atomic<bool> aborted{false};
        std::atomic<bool> poison_claimed{false};
        std::atomic<int> poison_writes{0};
        std::atomic<int> ready_waiters{0};
        std::atomic<bool> inject_now{false};
        std::vector<std::string> errs(kDevs);

        auto trigger_abort = [&] {
            aborted.store(true, std::memory_order_release);
            if (claim_poison_writer(poison_claimed)) {
                poison_writes.fetch_add(1, std::memory_order_relaxed);
                poison_flag_words(hand_flags, kDevs);
                poison_flag_words(ack_flags, kDevs);
            }
        };

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        for (int di = 0; di < kDevs; ++di) {
            workers.emplace_back([&, di] {
                if (di == 0 || di == 2) {
                    ready_waiters.fetch_add(1, std::memory_order_release);
                    const unsigned* f = (di == 0) ? &hand_flags[1] : &ack_flags[3];
                    if (!host_wait_at_least_abortable(f, 10u, aborted)) {
                        errs[(size_t) di] = kPeerAbortErr;
                        // Peer-abort wakeups must not trigger redundant poisoning.
                        return;
                    }
                    return;
                }
                while (!inject_now.load(std::memory_order_acquire)) std::this_thread::yield();
                errs[(size_t) di] =
                    (di == 1) ? "cudaMemcpyAsync failed on device 1: out of memory"
                              : "cudaStreamSynchronize failed on device 3: out of memory";
                trigger_abort();
            });
        }

        while (ready_waiters.load(std::memory_order_acquire) < 2) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        inject_now.store(true, std::memory_order_release);
        for (auto& th : workers) th.join();

        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        EXPECT_TRUE(elapsed_ms < 500);
        EXPECT_TRUE(poison_writes.load(std::memory_order_relaxed) == 1);
        EXPECT_TRUE(errs[0] == kPeerAbortErr);
        EXPECT_TRUE(errs[2] == kPeerAbortErr);

        const std::string primary = pick_primary_chunk_error(errs, "stopped", kPeerAbortErr);
        EXPECT_TRUE(primary == "cudaMemcpyAsync failed on device 1: out of memory");

        // Post-unwind cleanup resets flags and single-writer state for the retry run.
        const bool was_aborted = aborted.exchange(false, std::memory_order_acq_rel);
        const bool was_poisoned = poison_claimed.exchange(false, std::memory_order_acq_rel);
        EXPECT_TRUE(was_aborted && was_poisoned);
        reset_flag_words(hand_flags, kDevs);
        reset_flag_words(ack_flags, kDevs);
    }

    // Pass 2 (retry): verify reset flags are zero and a healthy 4-device pipeline completes
    // without observing stale poison values (which would falsely satisfy seq=11 prematurely).
    {
        for (int i = 0; i < kDevs; ++i) {
            EXPECT_TRUE(load_flag_word(&hand_flags[i]) == 0u);
            EXPECT_TRUE(load_flag_word(&ack_flags[i]) == 0u);
        }

        std::atomic<bool> aborted{false};
        std::atomic<int> stage_done{0};
        std::vector<std::string> errs(kDevs);
        const unsigned retry_seq = 11u;

        std::vector<std::thread> workers;
        for (int di = 0; di < kDevs; ++di) {
            workers.emplace_back([&, di] {
                if (di > 0) {
                    if (!host_wait_at_least_abortable(&hand_flags[di - 1], retry_seq, aborted)) {
                        errs[(size_t) di] = kPeerAbortErr;
                        return;
                    }
                    // Verify upstream stage actually ran before we woke up.
                    EXPECT_TRUE(stage_done.load(std::memory_order_acquire) >= di);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                stage_done.fetch_add(1, std::memory_order_release);
                store_flag_word(&hand_flags[di], retry_seq);
                store_flag_word(&ack_flags[di], retry_seq);
            });
        }
        for (auto& th : workers) th.join();

        EXPECT_TRUE(stage_done.load(std::memory_order_acquire) == kDevs);
        EXPECT_TRUE(pick_primary_chunk_error(errs, "stopped", kPeerAbortErr).empty());
        for (int i = 0; i < kDevs; ++i) {
            EXPECT_TRUE(load_flag_word(&hand_flags[i]) == retry_seq);
            EXPECT_TRUE(load_flag_word(&ack_flags[i]) == retry_seq);
        }
    }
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
    test_concurrent_two_gpu_failures_and_retry();
    test_primary_error_selection();
    if (g_fail == 0) {
        std::printf("ds4_chunk_unwind_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_chunk_unwind_test: %d FAILED\n", g_fail);
    return 1;
}

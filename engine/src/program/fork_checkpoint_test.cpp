// src/program/fork_checkpoint_test.cpp - STRATA_FORK_CKPT: where the checkpoint at a prompt's fork goes (CPU).
#include "strata/program/fork_checkpoint.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using strata::program::fork_checkpoint_boundary;
    // {reread_to, root_at, message_at, turn_at, n - 1}: a system prompt of 3000 tokens, then one 20000-token turn
    const std::vector<int64_t> cuts{-1, 3000, -1, 20000, 20009};
    const int64_t n = 20010;
    CHECK(fork_checkpoint_boundary(cuts, 0, 15000, n, 2048, 0) == 15000);        // every expert in VRAM: at the fork
    CHECK(fork_checkpoint_boundary(cuts, 0, 15000, n, 2048, 8192) == 11192);     // else a whole chunk after the root
    CHECK(fork_checkpoint_boundary(cuts, 0, 9000, n, 2048, 8192) == 9000);       // no whole chunk fits: at the fork
    CHECK(fork_checkpoint_boundary(cuts, 0, 4000, n, 2048, 0) == -1);            // too near the root's checkpoint
    CHECK(fork_checkpoint_boundary(cuts, 0, 2500, n, 2048, 0) == 2500);          // inside the system prompt
    CHECK(fork_checkpoint_boundary(cuts, 0, 20000, n, 2048, 0) == -1);           // a checkpoint is taken there already
    CHECK(fork_checkpoint_boundary(cuts, 0, 20005, n, 2048, 0) == -1);           // only the reply differs
    CHECK(fork_checkpoint_boundary({-1, -1, -1, -1, 20009}, 0, 99999, n, 2048, 0) == 20008);   // no turn token, the same prompt again
    CHECK(fork_checkpoint_boundary({-1, -1, -1, 20000, 20009}, 14000, 15000, n, 2048, 0) == -1);   // resumed just before the fork
    CHECK(fork_checkpoint_boundary({-1, -1, -1, 20000, 20009}, 15000, 15000, n, 1, 0) == -1);      // resumed at the fork
    CHECK(fork_checkpoint_boundary(cuts, 0, 15000, n, 0, 0) == -1);              // off
    CHECK(fork_checkpoint_boundary({-1, -1, -1, -1, 0}, 0, 1, 1, 1, 0) == -1);   // a one-token prompt

    if (fails == 0) std::printf("fork_checkpoint_test: ok\n");
    return fails == 0 ? 0 : 1;
}

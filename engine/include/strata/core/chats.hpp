// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/chats.hpp - the switches for several chats in one step (--batch).  Each is off when unset, and the engine then does what it did.
//
//   STRATA_CHATS_DRAFTS=1|2   up to --spec - 1 drafts for every chat instead of one, as many as pay at the measured cost of a step (program/chats_rule.hpp).
//                             1: every chat of a step gets the same number of rows; 2: each chat its own number.  Also drafts through draft_chats()
//                             (mtp_chats.cpp): one pass for the accepted rows, a graph per chain step, an end when no chat's next draft is worth its row.
//   STRATA_CHATS_CTX=1        a chat's drafter starts with the end of the prompt's draft K/V instead of nothing, and keeps its context when a step takes its
//                             drafts from the lookup
//   STRATA_CHATS_LOADER=1     the loader kernel (STRATA_L2_LOADER) beside the steps of several chats too
//   STRATA_CHATS_PRIO=1       their graphs run each kernel at its own stream's priority (STRATA_GRAPH_PRIO, STRATA_GATE_LOW), as a single chat's do
//   STRATA_CHATS_GDN=1        the state step of all chats in 512 small blocks a chat, its output norm as a kernel of its own (which may wait for the gate
//                             product alone, STRATA_LATE_Z), as a single chat's steps run it; the same bits as the kernel it replaces
//   STRATA_CHATS_WARM=1       the common step shapes of all slots are captured before the first request
//   STRATA_CHATS=1            all of them (a switch of its own that is set wins)
//   STRATA_CHATS_ROWS=n       the most rows of a step (default: slots x --spec, at most 32)
#pragma once

#include <algorithm>
#include <cstdlib>

#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
#define STRATA_CHATS_BUILT 0
#else
#define STRATA_CHATS_BUILT 1   // CUDA only: elsewhere every switch reads as off
#endif

namespace strata::core::chats {

inline int value(const char* name, int with_all) {
    if (STRATA_CHATS_BUILT == 0) return 0;
    const char* v = std::getenv(name);
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    const char* a = std::getenv("STRATA_CHATS");
    return a != nullptr && std::atoi(a) != 0 ? with_all : 0;
}
inline int drafts() { static const int v = std::clamp(value("STRATA_CHATS_DRAFTS", 1), 0, 2); return v; }
inline bool context() { static const bool v = value("STRATA_CHATS_CTX", 1) != 0; return v; }
inline bool loader() { static const bool v = value("STRATA_CHATS_LOADER", 1) != 0; return v; }
inline bool priorities() { static const bool v = value("STRATA_CHATS_PRIO", 1) != 0; return v; }
inline bool state_step() { static const bool v = value("STRATA_CHATS_GDN", 1) != 0; return v; }
inline bool warm() { static const bool v = value("STRATA_CHATS_WARM", 1) != 0; return v; }

/// The rows of the widest step for `slots` chats of up to `per_chat` rows (the token and its drafts) each.
inline int max_rows(int slots, int per_chat, int build_max) {
    const char* v = std::getenv("STRATA_CHATS_ROWS");
    const int asked = v != nullptr && v[0] != '\0' ? std::atoi(v) : 0;
    const int want = std::max(1, slots) * std::max(2, per_chat);
    const int cap = asked > 0 ? asked : std::min(want, 32);
    return std::clamp(cap, std::min(std::max(slots, 8), build_max), build_max);
}

/// A chat's most rows in one step: the kernels of a step with several chats take runs of up to 8 rows (record_window, the batch attention).
inline constexpr int kRowsPerChat = 8;

}  // namespace strata::core::chats

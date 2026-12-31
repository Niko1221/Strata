// gpu: lazy STRATA_NEMOTRON_* environment helpers (one getenv, cached in a static)
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace strata::nemotron {
namespace {

// the phase profile is the only reader of the staging timers, and PROF_NOSYNC asks for the unmeasured path
static bool stage_prof_on() {
    static const bool v = std::getenv("STRATA_NEMOTRON_PROF_MOE") != nullptr &&
                          std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
    return v;
}

// STRATA_NEMOTRON_NOSYNC_ROUTING=0 restores the blocking routing read-back and the shared chain after the groups
static bool route_async_on() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_NOSYNC_ROUTING");
        return !(s && std::atoi(s) == 0);
    }();
    return v;
}

// experts whose pinned staging runs ahead of the compute; STRATA_NEMOTRON_PREFETCH=0 restores the serial path
static int prefetch_depth() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_PREFETCH");
        return s ? (std::max)(0, std::atoi(s)) : 8;
    }();
    return v;
}

// chunks a band holds in VRAM while the layers sweep it; STRATA_NEMOTRON_BAND=0 (default) keeps the
// chunk-sequential prefill, where every chunk re-reads the whole expert set over PCIe
static int band_chunks() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_BAND");
        return s ? (std::max)(0, std::atoi(s)) : 0;
    }();
    return v;
}

// STRATA_NEMO_STAGE_V2=1 (strict) switches the moe_batch expert staging to the non-blocking arm/commit path and
// the packed single H2D of the grouping block; the default OFF path stays byte-for-byte the blocking one
static bool stage_v2_on() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NEMO_STAGE_V2");
        return s && std::strcmp(s, "1") == 0;
    }();
    return v;
}

// STRATA_NEMO_DYNK=1 gives a "light" token (the first DYNK_KEEP ranks carry at least DYNK_THETA of the top-used
// router mass) only DYNK_KEEP experts instead of n_expert_used; OFF by default - dropping experts changes bits.
static bool dynk_on() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NEMO_DYNK");
        return s && std::atoi(s) != 0;
    }();
    return v;
}

static int dynk_keep() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMO_DYNK_KEEP");
        const int x = s ? std::atoi(s) : 3;
        return x < 1 || x > 16 ? 3 : x;
    }();
    return v;
}

static float dynk_theta() {
    static const float v = [] {
        const char* s = std::getenv("STRATA_NEMO_DYNK_THETA");
        const float x = s ? (float)std::atof(s) : 0.66f;
        return x <= 0.0f || x > 1.0f ? 0.66f : x;
    }();
    return v;
}

// STRATA_NEMO_REUSE_V2=1 (strict) keeps the chat reuse snapshots in device memory (a K-slot ring of conv/ssm D2D
// copies plus each boundary's id row) and resumes a chat request at the longest user-turn boundary row that is an
// exact prefix of the new prompt; the default OFF path stays byte-for-byte the host-snapshot memcmp one
static bool reuse_v2_on() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NEMO_REUSE_V2");
        return s && std::strcmp(s, "1") == 0;
    }();
    return v;
}

}  // namespace
}  // namespace strata::nemotron

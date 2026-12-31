// ncx_rh_shm.hpp - shared-memory block of the cross-process expert helper (ncx --rhelper-serve NAME / --rhelper NAME).
//
// One POSIX shm object, created by the helper process and opened by the lead. Both processes register the whole block with
// their GPU runtime as mapped pinned memory, so kernels on both cards read and write it directly (the in-process peer's
// mailbox, moved to /dev/shm). Layout: the header below, then 4 KiB-aligned arrays at the offsets the header records.
//
// Per-session handshake (host side):
//   helper: create, fill the static fields, helper_state = IDLE
//   lead  : open, check magic / version / pack, wait for IDLE, write the session fields + owner mask, reset the flags,
//           lead_ready = session
//   helper: helper_state = LOADING, upload its experts, helper_ready = session, helper_state = SERVING
//   lead  : on helper_ready == session the engine starts; quit = 1 when it exits (or the helper sees its pid gone)
// Per forward: the lead's host appends T to the ring (ring_head); the helper's host launches that forward's expert work.
// A side that stops waiting (timeout, quit, dead) goes on with whatever the block holds, so that no kernel hangs; it sets or has seen `dead` before it does.
// The lead's host therefore checks `dead` after the GPU has finished a forward and before it uses the logits (RhLead::check_result), and watches the
// helper process (RhLead::watch), so that a helper that dies ends the engine at once with an error instead of an answer computed without its experts.
// Per MoE layer (GPU side): the lead publishes ids/weights/latent and in_flag = n; the helper waits for in_flag >= n, computes
// its pairs, writes its weighted partial sum and out_flag = n; the lead waits for out_flag >= n and combines.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>

namespace ncx {
namespace rh {

constexpr uint32_t kMagic = 0x5258434eu;  // "NCXR"
constexpr uint32_t kVersion = 1;
constexpr int kRing = 256;
constexpr int kDirectT = 8;
constexpr int kTopK = 10;
constexpr int kLat = 768;

enum HelperState : uint32_t { ST_NONE = 0, ST_IDLE = 1, ST_LOADING = 2, ST_SERVING = 3, ST_FAILED = 4 };
enum Dead : uint32_t { DEAD_NONE = 0, DEAD_LEAD_TIMEOUT = 1, DEAD_HELPER_TIMEOUT = 2, DEAD_HELPER_ERROR = 3, DEAD_HELPER_GONE = 4 };

struct alignas(128) Line {
    uint32_t v;
    uint32_t pad[31];
};

struct Hdr {
    uint32_t magic, version;
    uint64_t total_bytes;
    // ---- static, written by the helper at creation ----
    uint32_t n_moe, n_exp, max_T, helper_pid;
    uint64_t pack_size, sec4_len;
    uint64_t helper_free;        // VRAM bytes the helper offers for expert slabs
    char helper_dev[96];
    uint64_t off_ids, off_wts, off_lat, off_ps, off_mask;
    // ---- per session, written by the lead before lead_ready ----
    uint32_t lead_pid, lead_tmax;
    float clamp;
    uint32_t timeout_ms;
    // ---- per session, written by the helper before helper_ready ----
    uint64_t helper_shard_bytes;
    uint32_t helper_experts;
    float helper_load_s;
    char helper_err[256];
    Line helper_state, lead_ready, helper_ready, quit, dead;
    Line ring_head, ring_tail;
    Line in_flag, out_flag;
    int32_t ring[kRing];
};

struct Layout {
    uint64_t off_ids, off_wts, off_lat, off_ps, off_mask, total;
};

inline uint64_t align4k(uint64_t x) { return (x + 4095ull) & ~4095ull; }

inline Layout layout(uint32_t n_moe, uint32_t n_exp, uint32_t max_T) {
    Layout L{};
    uint64_t o = align4k(sizeof(Hdr));
    L.off_ids = o;  o = align4k(o + (uint64_t)max_T * kTopK * 4);
    L.off_wts = o;  o = align4k(o + (uint64_t)max_T * kTopK * 4);
    L.off_lat = o;  o = align4k(o + (uint64_t)max_T * kLat * 2);
    L.off_ps = o;   o = align4k(o + (uint64_t)max_T * kLat * 4);
    L.off_mask = o; o = align4k(o + (uint64_t)n_moe * n_exp);
    L.total = o;
    return L;
}

// host-side atomics on the shared lines (both processes are on the same CPU)
inline uint32_t hload(const Line& l) { return __atomic_load_n(&l.v, __ATOMIC_ACQUIRE); }
inline void hstore(Line& l, uint32_t v) { __atomic_store_n(&l.v, v, __ATOMIC_RELEASE); }
inline uint32_t* dev_flag(Hdr* dev_hdr, Line Hdr::*m) { return &((dev_hdr->*m).v); }

// create (helper) / open (lead) the named block; name without the leading '/'. Returns the mapping or nullptr with err set.
void* shm_create(const std::string& name, uint64_t bytes, std::string& err);
void* shm_open_existing(const std::string& name, uint64_t& bytes, std::string& err);
void shm_close(void* p, uint64_t bytes);
void shm_remove(const std::string& name);

}  // namespace rh
}  // namespace ncx

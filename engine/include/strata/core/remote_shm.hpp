#pragma once
// remote_shm.hpp - the shared-memory block of the cross-process expert helper (--remote-expert-shm NAME on the lead,
// `strata --remote-expert-serve NAME --pack DIR --native GGUF` on the helper; the helper may be the HIP build on another
// vendor's card), for the host-driven expert lane of RemoteExperts: the lead's CPU pool callback hands a layer-window's
// helper rows over, the helper's host thread runs the grouped expert kernels on them and publishes the compact result rows.
//
// One POSIX shm object, created by the helper and opened by the lead; the helper registers it with its GPU runtime as mapped
// memory, so its kernels read the activation and write the result rows in place (no staging copies on either side).
//
// Per-session handshake (host side):
//   helper: create, fill the static fields, helper_state = IDLE
//   lead  : open, check magic / version / geometry / layout signature, wait for IDLE, write the session fields and the
//           pair list, reset the job lines, lead_ready = session
//   helper: helper_state = LOADING, upload the listed experts (kept when the next session lists the same pairs),
//           helper_ready = session, helper_state = SERVING
//   lead  : quit = 1 when it closes; the helper also drops the session when the lead's pid is gone
// Per layer-window: the lead writes {layer, n_tok, groups, rows}, the group table and x, then job_seq = n; the helper
// computes and writes the compact rows, then done_seq = n (job_status != 0: the helper failed that job).
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::core::rshm {

constexpr uint32_t kMagic = 0x524e4651u;   // "QFNR"
constexpr uint32_t kVersion = 2;
// v2: every layer-window is a job (job_seq counts layers, ring[seq & kRingMask] = its layer, or -(layer + 1) for a job the helper
// has no rows in, which the lead does not wait for), so the helper can queue each job's kernels before it arrives and its GPU
// takes the job inside a running kernel (STRATA_RSHM_PIPE).  passed_seq: the last job the helper's stream went past (done or not);
// redo_seq: a queued job the helper's kernels could not take (another layer format than queued, too many groups) and its host
// runs the classic way; cancel: the helper host ends its queued kernels.
constexpr uint32_t kRing = 256, kRingMask = kRing - 1;

enum HelperState : uint32_t { ST_NONE = 0, ST_IDLE = 1, ST_LOADING = 2, ST_SERVING = 3, ST_FAILED = 4 };

struct alignas(128) Line {
    uint32_t v;
    uint32_t pad[31];
};

struct alignas(128) Job {
    int32_t layer, n_tok, groups, rows;
    int32_t status;   // helper: 0 ok, else failed (helper_err says why)
};

struct Hdr {
    uint32_t magic, version;
    uint64_t total_bytes;
    // ---- static, written by the helper at creation ----
    uint32_t helper_pid, cap, max_t, h, ff, n_layers, n_expert, pad0;
    uint64_t layout_sig;     // FNV-1a over the expert layout (both sides must have loaded the same model)
    uint64_t helper_free;    // VRAM bytes the helper offers for expert slots
    char helper_dev[96];
    uint64_t off_pairs, off_groups, off_x, off_out;
    // ---- per session, written by the lead before lead_ready ----
    uint32_t lead_pid, n_pairs, timeout_ms, pad1;
    // ---- per session, written by the helper before helper_ready ----
    uint64_t shard_bytes;
    uint32_t helper_experts;
    float load_s;
    char helper_err[256];
    Line helper_state, lead_ready, helper_ready, quit;
    Line job_seq, done_seq;
    Job job;
    Line passed_seq, redo_seq, cancel;
    int32_t ring[kRing];
};

// the group table of one job: per group its expert and first row; per row its packed destination and token
struct Groups {
    static uint64_t bytes(uint32_t cap) { return (uint64_t) (4 * cap + 1) * 4; }
    static int32_t* expert(void* p, uint32_t) { return (int32_t*) p; }
    static int32_t* start(void* p, uint32_t cap) { return (int32_t*) p + cap; }
    static int32_t* dst(void* p, uint32_t cap) { return (int32_t*) p + 2 * cap + 1; }
    static int32_t* tok(void* p, uint32_t cap) { return (int32_t*) p + 3 * cap + 1; }
};

struct Layout {
    uint64_t off_pairs, off_groups, off_x, off_out, total;
};

inline uint64_t align4k(uint64_t x) { return (x + 4095ull) & ~4095ull; }

inline Layout layout(uint32_t n_layers, uint32_t n_expert, uint32_t cap, uint32_t max_t, uint32_t h) {
    Layout L{};
    uint64_t o = align4k(sizeof(Hdr));
    L.off_pairs = o;  o = align4k(o + (uint64_t) n_layers * n_expert * 8);
    L.off_groups = o; o = align4k(o + Groups::bytes(cap));
    L.off_x = o;      o = align4k(o + (uint64_t) max_t * h * 4);
    L.off_out = o;    o = align4k(o + (uint64_t) cap * h * 4);
    L.total = o;
    return L;
}

inline uint32_t hload(const Line& l) { return __atomic_load_n(&l.v, __ATOMIC_ACQUIRE); }
inline void hstore(Line& l, uint32_t v) { __atomic_store_n(&l.v, v, __ATOMIC_RELEASE); }

// create (helper) / open (lead) the named block; name without the leading '/'
void* shm_create(const std::string& name, uint64_t bytes, std::string& err);
void* shm_open_existing(const std::string& name, uint64_t& bytes, std::string& err);
void shm_close(void* p, uint64_t bytes);
void shm_remove(const std::string& name);
bool pid_alive(int pid);
/// helper: in stream `s`, after the work queued before it, store `v` to `dev_flag` (a mapped Line of the block) with system release
cudaError_t signal_async(uint32_t* dev_flag, uint32_t v, cudaStream_t s);

/// helper, STRATA_RSHM_PIPE: the device side of one queued job (remote_expert_opt.cu).  `take` waits inside the kernel for job `n`
/// (or `cancel`), checks it is of layer format `want_class` with at most `cap_groups` groups, and fills the group table the grouped
/// kernels read (count 0 for a job with no rows here or one it cannot take).  `give` then publishes done, or redo for a job the
/// take refused, and passed.
struct PipeMeta { unsigned long long* ptr; int32_t* start; int32_t* dst; int32_t* tok; int32_t* count; };
struct PipeView {   // the block's parts as the helper GPU sees them
    const uint32_t* job_seq; const uint32_t* cancel; const int32_t* ring; const Job* job; const int32_t* groups; uint32_t cap;
    uint32_t* done; uint32_t* passed; uint32_t* redo;
};
cudaError_t take_async(const PipeView& v, uint32_t n, int32_t want_class, int32_t cap_groups, const unsigned long long* slot_ptr,
                       const int32_t* class_of, int32_t n_expert, PipeMeta meta, uint32_t* skip, cudaStream_t s);
cudaError_t give_async(const PipeView& v, uint32_t n, const uint32_t* skip, cudaStream_t s);

}  // namespace strata::core::rshm

// strata/core/expert_tap.hpp - the expert tap's file (STRATA_EXPERT_TAP=<file>, off by default): which experts every layer of
// the last decode window routed, and a running count per (layer, expert).  Host code only, no GPU, so it is tested without a
// device (src/core/expert_tap_test.cpp).
//
// Who does what.  The file and its counts belong to the shared host code: Verifier (src/core/verify.cpp) opens the file at init and
// publishes after every decode window, one slot or batch slots, on whichever backend it runs.  A backend's part is the window's
// log (ExpertLog below): every layer's routed ids of the last window, kept where the host can read them, because a window's layers
// share one ids buffer and each layer's router overwrites it.
//   Metal            the window copies each layer's ids into the log on the GPU (metal/kernels/expert_tap.metal)
//   CUDA, HIP        the verifier copies each layer's ids into a device log after its router (record_window) and reads the log
//                    back once a decode window has run (Verifier::expert_tap_fetch).  One GPU: a layer split across GPUs is
//                    reported as not recorded.  HIP shares the code and has not been run.
//   SYCL             has its own window code and does not read the setting
// Windows: the file is mapped with POSIX calls, so open() fails there until it has a mapping of its own.
//
// The file (little-endian; every field naturally aligned, which is why open() refuses an odd number of ids), mapped MAP_SHARED so a reader sees it without a call into the engine:
//   0   char[8]  "STXTAP1\0"
//   8   uint32   version (1)        12  uint32 n_layers       16  uint32 n_experts      20  uint32 topk
//   24  uint32   max_rows           28  uint32 last_rows (rows of the last window)
//   32  uint64   seq    - odd while the file is being written (a window, or open() laying it out), even when it is consistent.
//       It never goes back: an engine that opens an existing tap file continues from the seq it finds, so a reader that kept the
//       file open across an engine restart sees seq change and reads again (the counts start from 0 with each engine).
//   40  uint64   windows            48  uint64 rows (rows of all windows)                 56  int64 last_pos
//       last_pos: the context position of the last window's first row (-1: no window yet).  A window of batch slots (--parallel)
//       has rows of several sequences, each at its own position: last_pos is then the highest of them, and the rows are the
//       window's rows in the order the engine ran them (one per slot, or a few successive tokens of a slot), not one sequence.
//   64  int32    last_ids[n_layers * max_rows * topk]   (-1: no id; row r of layer l at (l * max_rows + r) * topk)
//   ..  uint64   counts[n_layers * n_experts]            (times the pair was routed: every row of every decode window)
// A reader copies the file and takes the copy when seq was even before and is unchanged after; otherwise it copies again.
// Any model the decode window routes experts for: the sizes are the model's own and are in the header.
// Decode windows only: a prompt is not counted, whichever way the engine reads it (the verifier publishes a window only when its
// tokens are sampled).  A model with a looped core (--loop-adapter) runs a layer several times per window: the last pass is
// what is recorded.  A reader should not keep a mapping longer than the file: a model with a smaller log shortens it.  The rows of a window include drafted rows that are
// rejected afterwards, so the counts are "experts computed", a little more than "experts behind the final text".
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

struct ExpertTapHead {
    char magic[8];
    uint32_t version, n_layers, n_experts, topk, max_rows, last_rows;
    uint64_t seq, windows, rows;
    int64_t last_pos;
};
static_assert(sizeof(ExpertTapHead) == 64, "the expert tap's header is 64 bytes");

// A backend's log of the last decode window: ids[(l * max_rows + r) * topk + k] is the k-th expert layer l routed for row r, in
// memory the host can read once the window has run.  ids == nullptr: the backend keeps no log.
struct ExpertLog {
    const int32_t* ids = nullptr;
    int n_layers = 0, n_experts = 0, topk = 0, max_rows = 0;
};

class ExpertTap {
public:
    ExpertTap() = default;
    ExpertTap(const ExpertTap&) = delete;
    ExpertTap& operator=(const ExpertTap&) = delete;
    ~ExpertTap() { close(); }

    static size_t file_bytes(int n_layers, int n_experts, int topk, int max_rows) {
        return sizeof(ExpertTapHead) + (size_t) 4 * n_layers * max_rows * topk + (size_t) 8 * n_layers * n_experts;
    }

    // Creates the file (or lays an existing one out again) and maps it.  False, with nothing left open, when the sizes are not
    // positive or the file cannot be created, given its blocks, or mapped.
    bool open(const char* path, int n_layers, int n_experts, int topk, int max_rows) {
        close();
        if (path == nullptr || path[0] == 0 || n_layers < 1 || n_experts < 1 || topk < 1 || max_rows < 1) return false;
#if defined(_WIN32)
        return false;
#else
        if ((((size_t) n_layers * (size_t) max_rows * (size_t) topk) & 1) != 0) return false;   // counts[] would not be 8-aligned
        const size_t len = file_bytes(n_layers, n_experts, topk, max_rows);
        // Not O_TRUNC: a reader may have the file mapped (a monitor that outlives the engine), and a file of length 0 under its
        // mapping is a bus error.  The file is laid out again under the seq protocol instead: odd first, even when it is whole.
        const int fd = ::open(path, O_RDWR | O_CREAT, 0644);
        if (fd < 0) return false;
        ExpertTapHead old{};
        const bool had = ::pread(fd, &old, sizeof old, 0) == (ssize_t) sizeof old && std::memcmp(old.magic, "STXTAP1", 8) == 0;
        const uint64_t odd = (had ? old.seq : 0) | 1;   // continues an existing file's seq, so it never repeats a value a reader saw
        // An existing file is marked "being written" before its length changes: a reader that copies it while it is resized
        // must not find the old even seq before and after its copy.
        if (had && ::pwrite(fd, &odd, sizeof odd, offsetof(ExpertTapHead, seq)) != (ssize_t) sizeof odd) { ::close(fd); return false; }
        if (::ftruncate(fd, (off_t) len) != 0) { ::close(fd); return false; }
        // The blocks are reserved now: a sparse file on a full volume would fault (SIGBUS) at the first store through the mapping,
        // here or in a later publish(), and end the engine over an opt-in diagnostic.
        if (!reserve(fd, len)) { ::close(fd); return false; }
        void* m = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        map_ = (uint8_t*) m; len_ = len;
        nl_ = n_layers; ne_ = n_experts; topk_ = topk; rows_ = max_rows;
        ExpertTapHead* hp = (ExpertTapHead*) map_;
        __atomic_store_n(&hp->seq, odd, __ATOMIC_SEQ_CST);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);        // the odd seq is visible before any of the stores below
        ExpertTapHead h{};
        std::memcpy(h.magic, "STXTAP1", 8);
        h.version = 1; h.n_layers = (uint32_t) nl_; h.n_experts = (uint32_t) ne_; h.topk = (uint32_t) topk_; h.max_rows = (uint32_t) rows_;
        h.seq = odd;
        h.last_pos = -1;
        std::memcpy(map_, &h, sizeof h);
        std::memset(map_ + sizeof h, 0xff, (size_t) 4 * n_ids());   // -1: no id yet
        std::memset(map_ + sizeof h + (size_t) 4 * n_ids(), 0, (size_t) 8 * nl_ * ne_);
        __atomic_store_n(&hp->seq, odd + 1, __ATOMIC_SEQ_CST);   // even: consistent
        return true;
#endif
    }

    void close() {
#if !defined(_WIN32)
        if (map_ != nullptr) ::munmap(map_, len_);
#endif
        map_ = nullptr; len_ = 0;
    }

    bool on() const { return map_ != nullptr; }
    size_t bytes() const { return len_; }
    size_t n_ids() const { return (size_t) nl_ * rows_ * topk_; }   // the ids of one window's log: what publish() reads

    // One decode window of `rows` rows at context position `pos0`.  `ids` is the window's log, n_ids() values laid out as last_ids
    // above; only the first rows * topk values of each layer are read.  An id outside [0, n_experts) is published as it is and not
    // counted.  A window with no rows, or more than max_rows, is ignored.
    void publish(const int32_t* ids, int rows, int64_t pos0) {
#if defined(_WIN32)
        (void) ids; (void) rows; (void) pos0;   // never mapped on Windows (open() fails): nothing to write
#else
        if (map_ == nullptr || ids == nullptr || rows < 1 || rows > rows_) return;
        ExpertTapHead* h = (ExpertTapHead*) map_;
        int32_t* last = (int32_t*) (map_ + sizeof(ExpertTapHead));
        uint64_t* cnt = (uint64_t*) (map_ + sizeof(ExpertTapHead) + (size_t) 4 * n_ids());
        const int per = rows_ * topk_, live = rows * topk_;
        __atomic_store_n(&h->seq, h->seq + 1, __ATOMIC_SEQ_CST);   // odd: being written
        __atomic_thread_fence(__ATOMIC_SEQ_CST);                   // ... and visible before the stores below (a release store orders only what came before it)
        for (int l = 0; l < nl_; ++l) {
            const int32_t* s = ids + (size_t) l * per;
            int32_t* d = last + (size_t) l * per;
            for (int k = 0; k < per; ++k) {
                const int32_t e = k < live ? s[k] : -1;
                d[k] = e;
                if (e >= 0 && e < ne_) ++cnt[(size_t) l * (size_t) ne_ + (size_t) e];
            }
        }
        h->last_rows = (uint32_t) rows;
        h->last_pos = pos0;
        ++h->windows;
        h->rows += (uint64_t) rows;
        __atomic_store_n(&h->seq, h->seq + 1, __ATOMIC_SEQ_CST);   // even: consistent
#endif
    }

private:
#if !defined(_WIN32)
    // Every block of the file's first `len` bytes allocated, or false.  macOS has no posix_fallocate, and its F_PREALLOCATE
    // reserves past the end of the file, not the holes ftruncate left: there each block is written back with what it holds
    // (the odd seq included), which allocates it or fails with ENOSPC instead of faulting later.  The file is about 100 KB.
    static bool reserve(int fd, size_t len) {
#if defined(__APPLE__)
        char keep[4096];
        for (size_t at = 0; at < len; at += sizeof keep) {
            const size_t n = len - at < sizeof keep ? len - at : sizeof keep;
            if (::pread(fd, keep, n, (off_t) at) != (ssize_t) n) return false;
            if (::pwrite(fd, keep, n, (off_t) at) != (ssize_t) n) return false;
        }
        return true;
#else
        return ::posix_fallocate(fd, 0, (off_t) len) == 0;
#endif
    }
#endif
    uint8_t* map_ = nullptr;
    size_t len_ = 0;
    int nl_ = 0, ne_ = 0, topk_ = 0, rows_ = 0;
};

}   // namespace strata::core

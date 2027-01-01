// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_engram_io.hpp - DeepSeek's Engram (n-gram memory) rows read off the decode's critical path.
//
// A token's Engram rows depend only on the token ids, so they are asked for as soon as the window's tokens are known
// and collected only right before the layer that adds them (layer 1's hide behind the embedding and layer 0, layer
// 14's behind layers 0-13).  The reads run on the reader's own threads, each with its own handles to the model's files
// (on Windows each worker issues FILE_FLAG_OVERLAPPED parallel NVMe batches through an I/O Completion Port), FIFO:
// the first Engram layer's rows first.  A bounded row cache (clock eviction) keeps rows already fetched: a row that
// recurs (the same n-gram again, in the prompt or later) is a copy, not a read.  The rows are the file's bytes either
// way, so the output is the same.
#pragma once

#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::ds4 {

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// Compact per-row payload bytes for Engram format `fmt` (0 MXFP8, 1 Q6_K, 2 IQ4_NL, 3 split FP8, 4 BF16, 5 Q8_0).
/// Self-contained block formats (IQ4_NL: 18 B/32, Q6_K: 210 B/256, Q8_0: 34 B/32, BF16: 2 B/elem) carry no separate
/// E8M0 scale array, saving ~45.5% cache/staging/H2D bytes on IQ4_NL compared to reserving `hd + hd/32`.
inline size_t engram_row_bytes(int fmt, int hd) {
    if (hd <= 0) return 0;
    switch (fmt) {
        case 1: return (size_t) (hd / 256) * 210;   // Q6_K
        case 2: return (size_t) (hd / 32) * 18;     // IQ4_NL
        case 4: return (size_t) hd * 2;             // BF16
        case 5: return (size_t) (hd / 32) * 34;     // Q8_0
        default: return (size_t) hd;                // MXFP8 (0) or split FP8 (3)
    }
}

/// Per-row external E8M0 scale bytes for Engram format `fmt` (only MXFP8 and split FP8 use external scales).
inline size_t engram_scale_bytes(int fmt, int hd) {
    if (hd <= 0) return 0;
    return (fmt == 0 || fmt == 3) ? (size_t) (hd / 32) : 0;
}

/// Rows already fetched: key -> `bytes` of payload, at most `cap` rows (grown on demand in blocks), clock eviction.
/// Not thread-safe (the caller locks).
class EgRowCache {
public:
    void init(size_t cap, size_t bytes) {
        cap_ = cap;
        bytes_ = bytes;
        map_.reserve(std::min<size_t>(cap, 1u << 20));
    }
    size_t capacity() const { return cap_; }
    size_t size() const { return keys_.size(); }
    /// The row's payload, or nullptr (a hit marks it recently used).
    const uint8_t* find(uint64_t key) {
        if (cap_ == 0) return nullptr;
        const auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        ref_[it->second] = 1;
        return at(it->second);
    }
    /// Room for key's payload (the caller fills it): a new slot while below capacity, else the clock's victim.
    uint8_t* put(uint64_t key) {
        if (cap_ == 0 || bytes_ == 0) return nullptr;
        const auto it = map_.find(key);
        if (it != map_.end()) return at(it->second);
        uint32_t s;
        if (keys_.size() < cap_) {
            s = (uint32_t) keys_.size();
            if (s % kBlock == 0) blocks_.emplace_back(new uint8_t[(size_t) kBlock * bytes_]);
            keys_.push_back(key);
            ref_.push_back(0);
        } else {
            while (ref_[hand_]) {   // (a second chance for rows used since the hand last passed)
                ref_[hand_] = 0;
                hand_ = (hand_ + 1) % (uint32_t) cap_;
            }
            s = hand_;
            hand_ = (hand_ + 1) % (uint32_t) cap_;
            map_.erase(keys_[s]);
            keys_[s] = key;
            ref_[s] = 0;
        }
        map_.emplace(key, s);
        return at(s);
    }

private:
    static constexpr uint32_t kBlock = 4096;
    uint8_t* at(uint32_t s) { return blocks_[s / kBlock].get() + (size_t) (s % kBlock) * bytes_; }
    size_t cap_ = 0, bytes_ = 0;
    uint32_t hand_ = 0;
    std::unordered_map<uint64_t, uint32_t> map_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
};

/// One row to fetch: its bytes to dst, its scales to scales.  mx8: n bytes at off of a file, [scale, 32 codes] blocks
/// (a GGUF's MXFP8 row); else n row bytes at off and n2 scale bytes at off2 of file2 (two reads; n2 0: none - a GGUF's
/// Q6_K or IQ4_NL row, their scales inside their n bytes: 210 a 256 values, 18 a 32).
struct EgRead {
    int file = -1;
    uint64_t off = 0;
    uint32_t n = 0;
    uint8_t* dst = nullptr;
    uint8_t* scales = nullptr;
    bool mx8 = false;
    int file2 = -1;
    uint64_t off2 = 0;
    uint32_t n2 = 0;
    uint64_t key = 0;
};

/// A batch of rows (one Engram layer of a window): reads, the other places a row read once goes, and its state.
struct EgBatch {
    std::vector<EgRead> reads;
    std::vector<std::pair<int, std::pair<uint8_t*, uint8_t*>>> dups;   // read i -> another (codes, scales)
    std::vector<uint8_t> ok;                                            // per read: 1 read whole
    std::atomic<int> left{0};                                           // reads not yet done
    std::atomic<int> post{0};                                           // 0 pending, 1 finishing, 2 finished
    int64_t t0 = 0;                                                     // submitted (now_ns())
    std::atomic<int64_t> t1{0};                                         // the last read done
    bool live = false;                                                  // submitted and not yet finished
    void clear() {
        reads.clear();
        dups.clear();
        ok.clear();
        left.store(0);
        post.store(0);
        live = false;
    }
};

/// The reader's threads: each read on whichever is free, in submission order, with that thread's own file handles.
class EgReader {
public:
    ~EgReader() { stop(); }
    /// direct[i]: file i read unbuffered (Windows, a file nothing maps: os::open_unbuffered), else buffered
    void start(const std::vector<std::string>& paths, int threads, std::vector<char> direct = {}) {
        stop();
        quit_ = false;
        paths_ = paths;
        direct_ = std::move(direct);
        const int nth = std::max(1, threads);
        for (int i = 0; i < nth; ++i) th_.emplace_back([this] { loop(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
        th_.clear();
        const int64_t cn = check_n_.exchange(0);
        if (cn > 0)
            std::fprintf(stderr, "ds4 Engram check (DS4_EG_CHECK): %lld rows read unbuffered, %lld differed from a buffered read\n",
                         (long long) cn, (long long) check_bad_.exchange(0));
    }
    int threads() const { return (int) th_.size(); }
    void submit(EgBatch& b) {
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int n = (int) b.reads.size();
        if (n == 0) return;
#if defined(_WIN32)
        // Each Windows worker runs a parallel IOCP overlapped batch (up to 128 in-flight NVMe ops), so keep chunks
        // large enough to build deep NVMe queue depth without waking extra threads unnecessarily.
        const int max_workers = std::max(1, std::min<int>((int) th_.size(), 4));
        const int step = (n <= 128) ? n : std::max(64, std::min(256, (n + max_workers - 1) / max_workers));
#else
        // a token's rows one job each; a prompt chunk's in runs (fewer trips through the queue's lock)
        const int step = std::max(1, std::min(32, n / (int) (th_.size() * 4)));
#endif
        int jobs = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; i += step, ++jobs) q_.push_back({&b, i, std::min(n, i + step)});
        }
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    /// Until every read of b is done.
    void wait(EgBatch& b) {
        if (b.left.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&] { return b.left.load(std::memory_order_acquire) == 0; });
    }

private:
    void loop() {
        std::vector<os::fd_t> fds(paths_.size(), os::kBadFd);   // this thread's own handles, opened on first use
        std::vector<os::fd_t> ufds(paths_.size(), os::kBadFd);  // (and its unbuffered ones)
#if defined(_WIN32)
        WinBatchScratch scratch;
#else
        std::vector<uint8_t> ufail(paths_.size(), 0);           // avoid retrying open_unbuffered when FS rejects O_DIRECT
        std::vector<uint8_t> buf, abuf(3 * os::kDirectAlign);
        uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
#endif
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
                if (quit_ && q_.empty()) break;
                job = q_.front();
                q_.pop_front();
            }
            EgBatch& b = *job.b;
#if defined(_WIN32)
            read_batch_win(fds, ufds, scratch, b, job.i0, job.i1);
#else
            for (int i = job.i0; i < job.i1; ++i) b.ok[(size_t) i] = read(fds, ufds, ufail, al, b.reads[(size_t) i], buf) ? 1 : 0;
#endif
            const int64_t t = now_ns();
            for (int64_t prev = b.t1.load(); t > prev && !b.t1.compare_exchange_weak(prev, t);) {
            }
            if (b.left.fetch_sub(job.i1 - job.i0, std::memory_order_acq_rel) == job.i1 - job.i0) {   // (b is the waiter's again)
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_all();
            }
        }
#if defined(_WIN32)
        scratch.io.reset_handles();
#endif
        for (os::fd_t f : fds) os::close_fd(f);
        for (os::fd_t f : ufds) os::close_fd(f);
    }
#if defined(_WIN32)
    struct WinBatchScratch {
        os::OverlappedBatchIO io;
        std::vector<os::BatchReadReq> reqs;
        std::vector<os::BatchReadReq> retry_reqs;
        struct ReqMeta {
            int read_idx = 0;
            int file = -1;
        };
        std::vector<ReqMeta> meta;
        struct MxSpan {
            int read_idx = 0;
            size_t off = 0;
            uint32_t n = 0;
        };
        std::vector<MxSpan> mx_spans;
        std::vector<uint8_t> mx_buf;
        std::vector<uint8_t> check_ref;
    };

    void read_batch_win(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, WinBatchScratch& sc,
                        EgBatch& b, int i0, int i1) {
        auto get_fd = [&](int file) -> os::fd_t {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) fds[(size_t) file] = os::open_overlapped_random(paths_[(size_t) file]);
            return fds[(size_t) file];
        };
        auto get_ufd = [&](int file) -> os::fd_t {
            if (file < 0 || file >= (int) ufds.size()) return os::kBadFd;
            if (ufds[(size_t) file] == os::kBadFd) ufds[(size_t) file] = os::open_unbuffered(paths_[(size_t) file]);
            return ufds[(size_t) file];
        };
        auto can_direct = [&](int file, uint64_t off, uint32_t len) -> bool {
            return file >= 0 && (size_t) file < direct_.size() && direct_[(size_t) file] &&
                   len > 0 && os::direct_span(off, len) <= os::OverlappedBatchIO::kSlabBytes;
        };

        sc.reqs.clear();
        sc.retry_reqs.clear();
        sc.meta.clear();
        sc.mx_spans.clear();

        size_t mx_total = 0;
        for (int i = i0; i < i1; ++i) {
            const EgRead& r = b.reads[(size_t) i];
            if (r.mx8) mx_total += r.n;
        }
        if (sc.mx_buf.size() < mx_total) sc.mx_buf.resize(mx_total);

        size_t mx_off = 0;
        for (int i = i0; i < i1; ++i) {
            const EgRead& r = b.reads[(size_t) i];
            b.ok[(size_t) i] = 0;

            bool use_u1 = can_direct(r.file, r.off, r.n);
            os::fd_t h1 = use_u1 ? get_ufd(r.file) : os::kBadFd;
            if (h1 == os::kBadFd) {
                use_u1 = false;
                h1 = get_fd(r.file);
            }
            if (h1 == os::kBadFd) continue;

            const bool dual = (!r.mx8 && r.n2 > 0);
            bool use_u2 = false;
            os::fd_t h2 = os::kBadFd;
            if (dual) {
                use_u2 = can_direct(r.file2, r.off2, r.n2);
                h2 = use_u2 ? get_ufd(r.file2) : os::kBadFd;
                if (h2 == os::kBadFd) {
                    use_u2 = false;
                    h2 = get_fd(r.file2);
                }
                if (h2 == os::kBadFd) continue;
            }

            b.ok[(size_t) i] = 1;
            uint8_t* dst1 = r.dst;
            if (r.mx8) {
                dst1 = sc.mx_buf.data() + mx_off;
                sc.mx_spans.push_back({i, mx_off, r.n});
                mx_off += r.n;
            }

            os::BatchReadReq q1;
            q1.fd = h1;
            q1.off = r.off;
            q1.len = r.n;
            q1.dst = dst1;
            q1.unbuffered = use_u1;
            q1.tag = (uint32_t) sc.reqs.size();
            sc.reqs.push_back(q1);
            sc.meta.push_back({i, r.file});

            if (dual) {
                os::BatchReadReq q2;
                q2.fd = h2;
                q2.off = r.off2;
                q2.len = r.n2;
                q2.dst = r.scales;
                q2.unbuffered = use_u2;
                q2.tag = (uint32_t) sc.reqs.size();
                sc.reqs.push_back(q2);
                sc.meta.push_back({i, r.file2});
            }
        }

        if (sc.reqs.empty()) return;

        os::pread_batch_overlapped(sc.io, sc.reqs.data(), sc.reqs.size());

        // Seamless buffered fallback for any unbuffered read that failed.
        for (size_t ri = 0; ri < sc.reqs.size(); ++ri) {
            const os::BatchReadReq& q = sc.reqs[ri];
            if (q.unbuffered && !q.ok) {
                const os::fd_t fb = get_fd(sc.meta[ri].file);
                if (fb == os::kBadFd) continue;
                os::BatchReadReq rq = q;
                rq.fd = fb;
                rq.unbuffered = false;
                rq.tag = (uint32_t) ri;
                rq.ok = 0;
                sc.retry_reqs.push_back(rq);
            }
        }
        if (!sc.retry_reqs.empty()) {
            os::pread_batch_overlapped(sc.io, sc.retry_reqs.data(), sc.retry_reqs.size());
            for (const os::BatchReadReq& rq : sc.retry_reqs) {
                if (rq.ok) {
                    sc.reqs[rq.tag].ok = 1;
                    sc.reqs[rq.tag].unbuffered = false;
                }
            }
        }

        static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;
        if (check) {
            for (size_t ri = 0; ri < sc.reqs.size(); ++ri) {
                const os::BatchReadReq& q = sc.reqs[ri];
                if (!q.unbuffered || !q.ok) continue;
                if (sc.check_ref.size() < q.len) sc.check_ref.resize(q.len);
                const os::fd_t f2 = get_fd(sc.meta[ri].file);
                const bool ok = f2 != os::kBadFd && os::pread_full(f2, sc.check_ref.data(), q.len, q.off);
                if (!ok || std::memcmp(sc.check_ref.data(), q.dst, q.len) != 0) ++check_bad_;
                ++check_n_;
            }
        }

        for (size_t ri = 0; ri < sc.reqs.size(); ++ri) {
            if (!sc.reqs[ri].ok) b.ok[(size_t) sc.meta[ri].read_idx] = 0;
        }

        for (const WinBatchScratch::MxSpan& sp : sc.mx_spans) {
            if (!b.ok[(size_t) sp.read_idx]) continue;
            const EgRead& r = b.reads[(size_t) sp.read_idx];
            const uint8_t* src = sc.mx_buf.data() + sp.off;
            for (uint32_t k = 0; k < sp.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                r.scales[k] = src[(size_t) k * 33];
                std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
            }
        }
    }
#else
    bool read(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, std::vector<uint8_t>& ufail, uint8_t* al,
              const EgRead& r, std::vector<uint8_t>& buf) {
        if ((r.mx8 || r.n2 == 0) && r.file >= 0 && (size_t) r.file < direct_.size() && (size_t) r.file < ufds.size() &&
            direct_[(size_t) r.file] && !ufail[(size_t) r.file] && os::direct_span(r.off, r.n) <= 2 * os::kDirectAlign) {
            os::fd_t& u = ufds[(size_t) r.file];
            if (u == os::kBadFd) {
                u = os::open_unbuffered(paths_[(size_t) r.file]);
                if (u == os::kBadFd) ufail[(size_t) r.file] = 1;
            }
            if (u != os::kBadFd && (errno = 0, os::pread_unbuffered(u, al, r.n, r.off))) {
                const uint8_t* src = al + r.off % os::kDirectAlign;
                static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;   // (each row read buffered too)
                if (check) {
                    std::vector<uint8_t> ref(r.n);
                    os::fd_t& f2 = fds[(size_t) r.file];
                    if (f2 == os::kBadFd) f2 = os::open_ro(paths_[(size_t) r.file]);
                    const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                    if (!ok || std::memcmp(ref.data(), src, r.n) != 0) ++check_bad_;
                    ++check_n_;
                }
                if (!r.mx8) {   // (a GGUF's Q6_K / IQ4_NL row: its bytes as they are, the scales inside)
                    std::memcpy(r.dst, src, r.n);
                    return true;
                }
                for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                    r.scales[k] = src[(size_t) k * 33];
                    std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
                }
                return true;
            } else if (u != os::kBadFd && errno == EINVAL) {
                os::close_fd(u);
                u = os::kBadFd;
                ufail[(size_t) r.file] = 1;
            }   // (else buffered, below)
        }
        auto fd = [&](int file) {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) fds[(size_t) file] = os::open_ro(paths_[(size_t) file]);
            return fds[(size_t) file];
        };
        const os::fd_t f = fd(r.file);
        if (f == os::kBadFd) return false;
        if (!r.mx8) {
            if (!os::pread_full(f, r.dst, r.n, r.off)) return false;
            if (r.n2 == 0) return true;
            const os::fd_t f2 = fd(r.file2);
            return f2 != os::kBadFd && os::pread_full(f2, r.scales, r.n2, r.off2);
        }
        buf.resize(r.n);
        if (!os::pread_full(f, buf.data(), r.n, r.off)) return false;
        for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
            r.scales[k] = buf[(size_t) k * 33];
            std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
        }
        return true;
    }
#endif

    std::vector<std::string> paths_;
    std::vector<char> direct_;

public:
    std::atomic<int64_t> check_n_{0}, check_bad_{0};   // (DS4_EG_CHECK: rows compared, rows that differed)
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct Job {
        EgBatch* b = nullptr;
        int i0 = 0, i1 = 0;   // reads [i0, i1)
    };
    std::deque<Job> q_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

}  // namespace strata::ds4

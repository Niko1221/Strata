// metal/src/engine/stream.cpp - see stream.h.
#include "geo.h"
#include "stream.h"

#include "arena_budget.h"

#include <sys/sysctl.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

namespace strata::metal_engine {

namespace {
// NE is the widest routed-expert count any supported model has: it is the stride of the smap the kernels read
// (moe.metal, function constant 20) and the key stride of where_, so it stays a constant even for a model with
// fewer experts.  The LAYER count is NOT a constant any more - it is the model's expert ordinals (stream.h).
constexpr int NE = 512;
constexpr uint64_t PAGE = 16384;
constexpr int kMaxAhead = 64;   // the read-ahead's per-token depth cap (STRATA_METAL_PREFETCH / PREFETCH2)
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int env_int(const char* n, int d) {
    const char* e = std::getenv(n);
    return e && *e ? std::atoi(e) : d;
}
}  // namespace

bool ExpertStream::wanted(const gguf::File& f, const mtl::Context& cx) {
    const char* e = std::getenv("STRATA_METAL_STREAM");
    if (e && std::string(e) == "1") return true;
    if (e && std::string(e) == "0") return false;
    // auto: stream when the mapped weights (experts and dense) and ~12 GiB beside them (the prompt buffers, KV, the
    // draft layer, macOS) do not fit the resident footprint cap: the GPU working set, or on a big Mac the RAM less the
    // 30% macOS and its file cache keep (arena_budget.h: footprint_cap).
    uint64_t all = 0;
    for (const auto& kv : f.tensors)
        if (kv.first != "per_layer_token_embd.weight") all += kv.second.bytes;
    uint64_t phys = 0;
    size_t len = sizeof phys;
    sysctlbyname("hw.memsize", &phys, &len, nullptr, 0);
    return !resident_fits((double) phys, (double) cx.recommended_working_set(), (double) all, 12.0 * (1ull << 30));
}

ExpertStream::~ExpertStream() {
    if (bg_.joinable()) { bg_stop_ = true; bg_.join(); }
    {
        std::lock_guard<std::mutex> g(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    cv_urgent_.notify_all();
    for (auto& t : io_) t.join();
    if (fd_ >= 0) ::close(fd_);
}

bool ExpertStream::open_file(const std::string& path, std::string& err) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) { err = "metal stream: cannot open " + path; return false; }
    fcntl(fd_, F_NOCACHE, 1);
    fcntl(fd_, F_RDAHEAD, 0);
    return true;
}

bool ExpertStream::open(const gguf::File& f, std::string& err) {
    constexpr int nl = strata_metal::geo::NL;
    std::vector<std::string> prefix((size_t) nl);
    for (int l = 0; l < nl; ++l) prefix[(size_t) l] = "blk." + std::to_string(l) + ".";
    return open(f, prefix, err);
}

bool ExpertStream::open(const gguf::File& f, const std::vector<std::string>& block_prefix, std::string& err) {
    if (block_prefix.empty()) { err = "metal stream: open() was given no expert layers"; return false; }
    nl_ = (int) block_prefix.size();
    if (!open_file(f.path, err)) return false;
    lay_.resize((size_t) nl_);
    if (const gguf::Tensor* g0 = f.find(block_prefix[0] + "ffn_gate_exps.weight");
        g0 && g0->shape.size() >= 3 && g0->shape[2] > 0 && g0->shape[2] <= NE)
        ne_ = (int) g0->shape[2];
    for (int l = 0; l < nl_; ++l) {
        const std::string& b = block_prefix[(size_t) l];
        const gguf::Tensor* g = f.find(b + "ffn_gate_exps.weight");
        const gguf::Tensor* u = f.find(b + "ffn_up_exps.weight");
        const gguf::Tensor* d = f.find(b + "ffn_down_exps.weight");
        if (!g || !u || !d) { err = "metal stream: " + b + " has no routed experts"; return false; }
        lay_[(size_t) l] = {g->offset, g->bytes / ne_, u->offset, u->bytes / ne_, d->offset, d->bytes / ne_, -1};
    }
    // the expert-contiguous copy beside the GGUF, when it is this GGUF's (sizes in its header) and its first and
    // last experts match the GGUF's bytes
    if (env_int("STRATA_METAL_CONTIG", 1) != 0) {
        const std::string cp = f.path + ".experts";
        const int cfd = ::open(cp.c_str(), O_RDONLY);
        bool ok = cfd >= 0;
        std::vector<uint64_t> off((size_t) nl_);
        if (ok) {
            uint8_t h[64];
            std::vector<uint64_t> t((size_t) nl_ * 4);
            struct stat st {};
            ::fstat(fd_, &st);
            ok = ::pread(cfd, h, 64, 0) == 64 && std::memcmp(h, "STRX", 4) == 0 &&
                 ::pread(cfd, t.data(), t.size() * 8, 64) == (ssize_t) (t.size() * 8);
            uint32_t ver = 0, nl = 0, ne = 0;
            uint64_t src = 0;
            std::memcpy(&ver, h + 4, 4); std::memcpy(&nl, h + 8, 4); std::memcpy(&ne, h + 12, 4); std::memcpy(&src, h + 16, 8);
            ok = ok && ver == 1 && nl == (uint32_t) nl_ && ne == (uint32_t) ne_ && src == (uint64_t) st.st_size;
            for (int l = 0; ok && l < nl_; ++l) {
                const Lay& x = lay_[(size_t) l];
                ok = t[(size_t) l * 4 + 1] == x.gs && t[(size_t) l * 4 + 2] == x.us && t[(size_t) l * 4 + 3] == x.ds;
                off[(size_t) l] = t[(size_t) l * 4];
            }
            if (ok) {   // spot check: the first ordinal's first and the last ordinal's last expert, every slice
                for (const int l : {0, nl_ - 1}) {
                    const Lay& x = lay_[(size_t) l];
                    const int e = l == 0 ? 0 : ne_ - 1;
                    std::vector<uint8_t> a(x.gs + x.us + x.ds), b(a.size());
                    ok = ok && ::pread(cfd, a.data(), a.size(), (off_t) (off[(size_t) l] + (uint64_t) e * a.size())) == (ssize_t) a.size() &&
                         ::pread(fd_, b.data(), x.gs, (off_t) (x.g + (uint64_t) e * x.gs)) == (ssize_t) x.gs &&
                         ::pread(fd_, b.data() + x.gs, x.us, (off_t) (x.u + (uint64_t) e * x.us)) == (ssize_t) x.us &&
                         ::pread(fd_, b.data() + x.gs + x.us, x.ds, (off_t) (x.d + (uint64_t) e * x.ds)) == (ssize_t) x.ds &&
                         a == b;
                }
            }
        }
        if (ok) {
            fcntl(cfd, F_NOCACHE, 1);
            fcntl(cfd, F_RDAHEAD, 0);
            cfd_ = cfd;
            coff_ = off;
            std::fprintf(stderr, "strata metal stream: experts read from %s (one request per expert)\n", cp.c_str());
        } else if (cfd >= 0) {
            ::close(cfd);
            std::fprintf(stderr, "strata metal stream: %s is not this GGUF's (sizes or bytes differ): the GGUF is read\n",
                         cp.c_str());
        }
    }
    // size classes: one LRU pool per class.  The layers' slot sizes (9 in the IQ3_XXS mix, 2 in hy4-flash's Q3_K/Q4_K
    // and IQ2_XXS/Q4_K mixes) are merged into a few classes, each as big as its largest member, so that no member
    // wastes more than STRATA_METAL_CLASS_WASTE (default 0.15) of its slot: every class must hold a whole layer's
    // experts for a prompt chunk, so fewer classes = less memory tied up in those minimums.  The classes come from
    // the slice sizes the file actually has, so a new quantisation needs no table here.
    {
        const char* ew = std::getenv("STRATA_METAL_CLASS_WASTE");
        const double waste = ew ? std::atof(ew) : 0.15;
        std::vector<uint64_t> pages_of((size_t) nl_);
        std::vector<uint64_t> sizes;
        for (int l = 0; l < nl_; ++l) {
            const Lay& x = lay_[(size_t) l];
            pages_of[(size_t) l] = (x.gs + x.us + x.ds + PAGE - 1) / PAGE;
            sizes.push_back(pages_of[(size_t) l]);
        }
        std::sort(sizes.begin(), sizes.end());
        sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
        std::vector<uint64_t> tops;   // each class's slot pages, largest first
        for (auto it = sizes.rbegin(); it != sizes.rend(); ++it)
            if (tops.empty() || (double) *it < (1.0 - waste) * (double) tops.back()) tops.push_back(*it);
        for (uint64_t t : tops) { Cls c; c.pages = t; cls_.push_back(c); }
        for (int l = 0; l < nl_; ++l) {
            int best = 0;   // the smallest class that holds the layer's slot
            for (int c = 0; c < (int) cls_.size(); ++c)
                if (cls_[(size_t) c].pages >= pages_of[(size_t) l]) best = c;
            lay_[(size_t) l].cls = best;
        }
    }
    nio_ = std::max(1, env_int("STRATA_METAL_IO_THREADS", 6));
    urgent_io_ = std::max(0, std::min(nio_ - 1, env_int("STRATA_METAL_URGENT_IO", nio_ >= 4 ? 2 : 0)));
    split_ = std::max(1, std::min(8, env_int("STRATA_METAL_READ_SPLIT", 1)));
    // The read-ahead's depth and where its experts wait in the LRU both follow the expert size: small experts take a
    // deeper read-ahead held at the LRU front, and experts big enough that the SSD is the limit take a shallower one
    // parked at the tail.  `big` is that split.
    uint64_t eb = 0;
    for (const auto& x : lay_) eb += x.gs + x.us + x.ds;
    const bool big = (double) eb / nl_ > 1.5e6;
    pre_k_ = env_int("STRATA_METAL_PREFETCH", big ? 6 : 10);
    pre_k2_ = env_int("STRATA_METAL_PREFETCH2", 0);
    pre_max_ = std::max(0, env_int("STRATA_METAL_PREFETCH_MAX", 3));
    {
        const char* em = std::getenv("STRATA_METAL_PREFETCH_MARGIN");
        pre_margin_ = (em && *em) ? (float) std::atof(em) : 2.0f;
    }
    prefetch_ = pre_k_ > 0;
    pre_mru_ = env_int("STRATA_METAL_PREFETCH_MRU", big ? 0 : 1) != 0;
    // timing only (WRONG answers): every missing expert is pointed at slot 0, nothing is read
    fake_ = env_int("STRATA_METAL_STREAM_FAKE", 0) != 0;
    held_on_ = env_int("STRATA_METAL_HELD", 1) != 0;
    hold_.assign((size_t) nl_, 0);
    skip_.assign((size_t) nl_, 0);
    return true;
}

uint64_t ExpertStream::slice_bytes(int l, int k) const {
    const Lay& x = lay_[(size_t) l];
    return k == 0 ? x.gs : (k == 1 ? x.us : x.ds);
}

uint64_t ExpertStream::slice_offset(int l, int e, int k) const {
    const Lay& x = lay_[(size_t) l];
    const uint64_t base = k == 0 ? x.g : (k == 1 ? x.u : x.d);
    return base + (uint64_t) e * slice_bytes(l, k);
}

uint64_t ExpertStream::expert_bytes(int l) const {
    const Lay& x = lay_[(size_t) l];
    return x.gs + x.us + x.ds;
}


bool ExpertStream::read(void* dst, uint64_t len, uint64_t off) const {
    uint8_t* p = (uint8_t*) dst;
    while (len > 0) {
        const ssize_t r = ::pread(fd_, p, (size_t) std::min<uint64_t>(len, 64ull << 20), (off_t) off);
        if (r <= 0) return false;
        p += r;
        off += (uint64_t) r;
        len -= (uint64_t) r;
    }
    return true;
}

bool ExpertStream::load_dense(gguf::File& f, mtl::Context& cx, const std::vector<std::string>& skip, mtl::Buffer& out,
                              std::string& err) {
    const double t0 = now_ms();
    std::vector<gguf::Tensor*> ts;
    uint64_t tot = 0;
    for (auto& kv : f.tensors) {
        gguf::Tensor& t = kv.second;
        if (t.name.find("_exps") != std::string::npos) continue;
        // the n-gram table is read by the host from the SSD, a few rows at a time (src/ngram/ple_reader.cpp).  It is its own shard in
        // the ISTA / Unsloth files; in agentionai's Gyro files it is the first 28.8 GB of the one file, and must not be read in here
        if (t.name == "per_layer_token_embd.weight") continue;
        if (std::find(skip.begin(), skip.end(), t.name) != skip.end()) { t.offset = 0; continue; }
        ts.push_back(&t);
        tot += (t.bytes + 255) / 256 * 256;
    }
    out = cx.alloc((tot + PAGE - 1) / PAGE * PAGE);
    std::vector<uint64_t> src(ts.size()), dst(ts.size());
    uint64_t o = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        src[i] = ts[i]->offset;
        dst[i] = o;
        o += (ts[i]->bytes + 255) / 256 * 256;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> th;
    for (int k = 0; k < 4; ++k)
        th.emplace_back([&] {
            for (;;) {
                const size_t i = next++;
                if (i >= ts.size()) break;
                if (!read(out.as<uint8_t>() + dst[i], ts[i]->bytes, src[i])) ok = false;
            }
        });
    for (auto& x : th) x.join();
    if (!ok) { err = "metal stream: reading the dense tensors failed"; return false; }
    for (size_t i = 0; i < ts.size(); ++i) dense_reads_.push_back({dst[i], ts[i]->bytes, src[i]});
    for (size_t i = 0; i < ts.size(); ++i) ts[i]->offset = dst[i];
    std::fprintf(stderr, "strata metal stream: %zu dense tensors read into memory (%.2f GB, %.1f s; %zu left out)\n", ts.size(),
                 tot / 1e9, (now_ms() - t0) / 1e3, skip.size());
    return true;
}

bool ExpertStream::reload_dense(uint8_t* base) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> th;
    for (int k = 0; k < 4; ++k)
        th.emplace_back([&] {
            for (size_t i; (i = next++) < dense_reads_.size();)
                if (!read(base + dense_reads_[i].dst, dense_reads_[i].len, dense_reads_[i].src)) ok = false;
        });
    for (auto& x : th) x.join();
    return ok;
}

int ExpertStream::cls_of(int s) const {   // the class ranges are contiguous
    int ci = 0;
    while (!(s >= cls_[(size_t) ci].base && s < cls_[(size_t) ci].base + cls_[(size_t) ci].n)) ++ci;
    return ci;
}

void ExpertStream::lru_unlink(int s) {
    Slot& x = slots_[(size_t) s];
    Cls& k = cls_[(size_t) cls_of(s)];
    if (x.prev < 0 && x.next < 0 && k.head != s) return;   // not in the list (a shed slot coming back)
    if (x.prev >= 0) slots_[(size_t) x.prev].next = x.next; else k.head = x.next;
    if (x.next >= 0) slots_[(size_t) x.next].prev = x.prev; else k.tail = x.prev;
    x.prev = x.next = -1;
}

void ExpertStream::lru_back(int s) {
    lru_unlink(s);
    Cls& k = cls_[(size_t) cls_of(s)];
    Slot& x = slots_[(size_t) s];
    x.prev = k.tail;
    x.next = -1;
    if (k.tail >= 0) slots_[(size_t) k.tail].next = s;
    k.tail = s;
    if (k.head < 0) k.head = s;
}

void ExpertStream::lru_front(int s) {
    lru_unlink(s);
    Cls& k = cls_[(size_t) cls_of(s)];
    Slot& x = slots_[(size_t) s];
    x.next = k.head;
    x.prev = -1;
    if (k.head >= 0) slots_[(size_t) k.head].prev = s;
    k.head = s;
    if (k.tail < 0) k.tail = s;
}

int ExpertStream::victim(int ci) {
    Cls& k = cls_[(size_t) ci];
    // Not evictable: a slot with a read queued or running (state != 0, its bytes are being written), and a slot the
    // GPU was handed within the last fence_lag_ + 1 handshakes (stream.h: set_fence_lag).
    for (int s = k.tail; s >= 0; s = slots_[(size_t) s].prev)
        if (slots_[(size_t) s].state.load() == 0 && slots_[(size_t) s].pin + (uint64_t) fence_lag_ < stamp_.load(std::memory_order_relaxed)) {
            Slot& x = slots_[(size_t) s];
            if (x.layer >= 0) {
                const int key = x.layer * NE + x.e;
                where_[(size_t) key] = -1;
                smap_.as<uint32_t>()[key] = 0xFFFFFFFFu;
            }
            x.layer = x.e = -1;
            return s;
        }
    return -1;
}

// One piece of an expert: slice part / split_ (gate, up, down), piece part % split_ of it.  The pieces of one expert
// go to several I/O threads, so a single miss is read with several requests in flight (its latency, not only the
// SSD's throughput, is what a layer waits for).
void ExpertStream::read_part(int s, int l, int e, int part) {
    const Lay& x = lay_[(size_t) l];
    if (cfd_ >= 0) {   // the contiguous copy: the whole expert, piece part of split_ (the slot keeps gate | up | down)
        const uint64_t len = x.gs + x.us + x.ds, src = coff_[(size_t) l] + (uint64_t) e * len;
        const uint64_t a = len * (uint64_t) part / (uint64_t) split_ / 4096 * 4096;
        const uint64_t b = part + 1 == split_ ? len : len * (uint64_t) (part + 1) / (uint64_t) split_ / 4096 * 4096;
        uint8_t* p = host_[(size_t) s] + a;
        uint64_t n = b - a, o = src + a;
        while (n > 0) {
            const ssize_t r = ::pread(cfd_, p, (size_t) n, (off_t) o);
            if (r <= 0) {
                std::fprintf(stderr, "strata metal stream: reading expert %d of layer %d failed\n", e, l);
                std::exit(6);
            }
            p += r; o += (uint64_t) r; n -= (uint64_t) r;
        }
        bytes_read_ += b - a;
        return;
    }
    const int k = part / split_, p = part % split_;
    const uint64_t len = k == 0 ? x.gs : (k == 1 ? x.us : x.ds);
    const uint64_t src = (k == 0 ? x.g : (k == 1 ? x.u : x.d)) + (uint64_t) e * len;
    const uint64_t dst = k == 0 ? 0 : (k == 1 ? x.gs : x.gs + x.us);
    const uint64_t a = len * (uint64_t) p / (uint64_t) split_ / 4096 * 4096;
    const uint64_t b = p + 1 == split_ ? len : len * (uint64_t) (p + 1) / (uint64_t) split_ / 4096 * 4096;
    if (b > a && !read(host_[(size_t) s] + dst + a, b - a, src + a)) {
        std::fprintf(stderr, "strata metal stream: reading expert %d of layer %d failed\n", e, l);
        std::exit(6);
    }
    bytes_read_ += b - a;
}

void ExpertStream::io_main(int tid) {
    const bool urgent_only = tid < urgent_io_;
    for (;;) {
        Job j{};
        {
            std::unique_lock<std::mutex> g(mu_);
            if (urgent_only) {
                // During decode (mode 1), urgent_only workers stay strictly reserved for demand misses; during prompt
                // prefill (mode 2), they also drain next-layer prompt read-aheads whenever urgent_q_ is empty.
                cv_urgent_.wait(g, [&] {
                    return stop_ || !urgent_q_.empty() ||
                           (mode_.load(std::memory_order_relaxed) == 2 && !pre_q_.empty());
                });
                if (stop_) return;
                if (!urgent_q_.empty()) {
                    j = urgent_q_.front();
                    urgent_q_.pop_front();
                } else {
                    j = pre_q_.front();
                    pre_q_.pop_front();
                }
                slots_[(size_t) j.slot].state = 2;
            } else {
                cv_.wait(g, [&] {
                    return stop_ || !urgent_q_.empty() || !pre_q_.empty() || !fill_q_.empty() ||
                           (!region_held_ && outstanding_ == 0 && !refill_pending_.empty() &&
                            refill_allowed_.load(std::memory_order_relaxed));
                });
                if (stop_) return;
                if (!urgent_q_.empty()) {
                    j = urgent_q_.front();
                    urgent_q_.pop_front();
                    slots_[(size_t) j.slot].state = 2;
                } else if (!pre_q_.empty()) {
                    j = pre_q_.front();
                    pre_q_.pop_front();
                    slots_[(size_t) j.slot].state = 2;
                } else if (!fill_q_.empty()) {
                    j = fill_q_.front();
                    fill_q_.pop_front();
                    slots_[(size_t) j.slot].state = 2;
                } else {
                    // Lazy strictly-idle refill (1 expert in flight only when outstanding_ == 0) so region restoration
                    // never contends with decode demand misses or decode read-aheads.
                    bool claimed = false;
                    while (!region_held_ && outstanding_ == 0 && !refill_pending_.empty() &&
                           refill_allowed_.load(std::memory_order_relaxed)) {
                        const auto [rl, re] = refill_pending_.front();
                        refill_pending_.pop_front();
                        if (rl < 0 || rl >= nl_ || re < 0 || re >= ne_) continue;
                        if (where_[(size_t) (rl * NE + re)] >= 0) continue;
                        const int ci = lay_[(size_t) rl].cls;
                        int empty_s = -1;
                        const uint64_t cur_stamp = stamp_.load(std::memory_order_relaxed);
                        for (int s = cls_[(size_t) ci].tail; s >= 0; s = slots_[(size_t) s].prev) {
                            const Slot& x = slots_[(size_t) s];
                            if (x.layer == -1 && !retired_[(size_t) s] &&
                                (parked_.empty() || !parked_[(size_t) s]) &&
                                x.state.load() == 0 &&
                                x.pin + (uint64_t) fence_lag_ < cur_stamp) {
                                empty_s = s;
                                break;
                            }
                        }
                        if (empty_s < 0) {
                            refill_pending_.clear();   // all slots in this class are already occupied by live experts
                            break;
                        }
                        Slot& x = slots_[(size_t) empty_s];
                        x.layer = (int16_t) rl;
                        x.e = (int16_t) re;
                        x.state = 2;
                        x.pre = false;
                        x.mode = 3;   // idle arena restoration: tracked in refill_bytes_, separate from decode dr_bytes_
                        const int parts = cfd_ >= 0 ? split_ : 3 * split_;
                        x.left = parts;
                        ++outstanding_;
                        ++refilled_;
                        where_[(size_t) (rl * NE + re)] = empty_s;
                        lru_back(empty_s);
                        for (int p = 1; p < parts; ++p) pre_q_.push_back({empty_s, rl, re, p});
                        j = {empty_s, rl, re, 0};
                        claimed = true;
                        break;
                    }
                    if (!claimed) continue;
                }
            }
        }
        read_part(j.slot, j.layer, j.e, j.part);
        bool done = false;
        bool wake_refill = false;
        {
            std::lock_guard<std::mutex> g(mu_);
            Slot& x = slots_[(size_t) j.slot];
            if (--x.left == 0) {
                smap_.as<uint32_t>()[j.layer * NE + j.e] = code_[(size_t) j.slot];
                x.state = 0;
                --outstanding_;
                ++reads_;
                // Attributed here, not in read_part, because only here is the expert whole and only the slot
                // knows which mode asked for it.  A read-ahead cancelled before it started never gets here and
                // never read a byte, so the two agree.
                if (x.mode == 1) dr_bytes_ += expert_bytes(j.layer);
                else if (x.mode == 3) refill_bytes_ += expert_bytes(j.layer);
                done = true;
                wake_refill = (outstanding_ == 0 && !region_held_ && !refill_pending_.empty() &&
                               refill_allowed_.load(std::memory_order_relaxed));
            }
        }
        if (done) done_cv_.notify_all();
        if (wake_refill) cv_.notify_one();
    }
}

void ExpertStream::submit(int s, int l, int e, bool urgent, bool fill) {
    Slot& x = slots_[(size_t) s];
    x.layer = (int16_t) l;
    x.e = (int16_t) e;
    x.state = 1;
    x.pre = !urgent;
    x.mode = (uint8_t) mode_.load(std::memory_order_relaxed);
    const int parts = cfd_ >= 0 ? split_ : 3 * split_;
    x.left = parts;
    ++outstanding_;
    where_[(size_t) (l * NE + e)] = s;
    for (int p = 0; p < parts; ++p) (urgent ? urgent_q_ : fill ? fill_q_ : pre_q_).push_back({s, l, e, p});
}

// a queued read-ahead nobody wants: its pieces dropped, the slot freed (only before any piece has started)
void ExpertStream::cancel_slot(int s) {
    Slot& x = slots_[(size_t) s];
    for (auto it = pre_q_.begin(); it != pre_q_.end();) it = it->slot == s ? pre_q_.erase(it) : it + 1;
    for (auto it = fill_q_.begin(); it != fill_q_.end();) it = it->slot == s ? fill_q_.erase(it) : it + 1;
    where_[(size_t) (x.layer * NE + x.e)] = -1;
    x.layer = x.e = -1;
    x.state = 0;
    x.pre = false;
    x.left = 0;
    --outstanding_;
    ++pre_cancel_;
    lru_back(s);
}

// a read-ahead that is wanted now: its queued pieces go first
void ExpertStream::promote_slot(int s) {
    std::vector<Job> mine;
    for (auto* q : {&pre_q_, &fill_q_})   // a held layer's queued fill read too
        for (auto it = q->begin(); it != q->end();)
            if (it->slot == s) { mine.push_back(*it); it = q->erase(it); }
            else ++it;
    for (auto it = mine.rbegin(); it != mine.rend(); ++it) urgent_q_.push_front(*it);
}

bool ExpertStream::make_arena(mtl::Context& cx, uint64_t budget, const std::string& profile, int min_slots, std::string& err,
                              const std::function<uint64_t()>& recheck, const std::function<bool(uint64_t)>& grow,
                              uint64_t initial_live_cap) {
    const double t0 = now_ms();
    shrink_to_ = 0;
    min_slots_ = min_slots;
    cx_ = &cx;
    const char* el = std::getenv("STRATA_METAL_ARENA_ELASTIC");   // the arena follows memory (window.cpp arena_elastic)
    const bool dyn = el && std::string(el) == "1";
    balance_on_ = !dyn && env_int("STRATA_METAL_ARENA_BALANCE", 0) != 0;
    for (auto& k : cls_) k.n = 0;   // a second try (after a shrink) lays the arena out again
    // the ranking: the profile's pairs, then every pair it misses, layer-interleaved
    std::vector<std::pair<int, int>> rank;
    std::vector<uint8_t> seen((size_t) nl_ * NE, 0);
    if (FILE* f = std::fopen(profile.c_str(), "rb")) {
        char magic[4];
        uint32_t h[5];
        if (std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "STRP", 4) == 0 && std::fread(h, 4, 5, f) == 5 &&
            h[1] == (uint32_t) nl_ && h[2] == (uint32_t) ne_) {
            for (uint32_t i = 0; i < h[4]; ++i) {
                uint16_t p[2];
                if (std::fread(p, 2, 2, f) != 2) break;
                if (p[0] < nl_ && p[1] < ne_ && !seen[(size_t) p[0] * NE + p[1]]) {
                    seen[(size_t) p[0] * NE + p[1]] = 1;
                    rank.push_back({p[0], p[1]});
                }
            }
        }
        std::fclose(f);
    } else {
        std::fprintf(stderr, "strata metal stream: no expert profile at %s: the arena starts layer-interleaved\n", profile.c_str());
    }
    const size_t from_profile = rank.size();
    loaded_rank_ = rank;
    heat_.assign((size_t) nl_ * (size_t) ne_, 0);
    for (int e = 0; e < ne_; ++e)
        for (int l = 0; l < nl_; ++l)
            if (!seen[(size_t) l * NE + e]) rank.push_back({l, e});
    // the pool of each size class: at least cls_min[c] (capped at cls_cap[c] = layers_in_class * ne_), then the
    // top-ranked pairs that fit in the budget
    std::vector<int> cls_cap(cls_.size(), 0);
    for (int l = 0; l < nl_; ++l) cls_cap[(size_t) lay_[(size_t) l].cls] += ne_;
    std::vector<int> cls_min(cls_.size(), 0);
    uint64_t used = 0;
    for (size_t c = 0; c < cls_.size(); ++c) {
        cls_min[c] = std::min(min_slots, cls_cap[c]);
        used += (uint64_t) cls_min[c] * cls_[c].pages * PAGE;
    }
    std::vector<std::pair<int, int>> fill;
    for (const auto& p : rank) {
        const size_t ci = (size_t) lay_[(size_t) p.first].cls;
        Cls& k = cls_[ci];
        if (k.n >= cls_cap[ci]) continue;
        const uint64_t cost = k.n < cls_min[ci] ? 0 : k.pages * PAGE;
        if (used + cost > budget) continue;
        used += cost;
        ++k.n;
        fill.push_back(p);
    }
    cls_cap_ = cls_cap;
    cls_min_ = cls_min;
    int base = 0;
    for (size_t c = 0; c < cls_.size(); ++c) {
        cls_[c].n = std::max(cls_[c].n, cls_min[c]);
        cls_[c].base = base;
        base += cls_[c].n;
    }
    // the slots placed in chunks of at most maxBufferLength (and 8 GB), up to 4 (the kernels' buffers 0, 7, 8, 9)
    // (8 GB each unless the arena needs bigger ones to fit in 4; STRATA_METAL_ARENA_CHUNK_GB sets it)
    // the slots placed in chunks of at most maxBufferLength (and 8 GB unless the arena needs bigger ones: the M4 refused
    // one 20.6 GB buffer; STRATA_METAL_ARENA_CHUNK_GB sets it), up to 64, each its own buffer reached through an address
    // table (table_). An elastic arena uses chunks of ~1 GB, so it sheds or grows ~1 GB at a time
    uint64_t total = 0, biggest = 0;
    for (const auto& k : cls_) {
        total += (uint64_t) k.n * k.pages * PAGE;
        biggest = std::max<uint64_t>(biggest, k.pages * PAGE);
    }
    // an elastic arena: tiers (stream.h extra0_) above its floor, each class's min_slots; every chunk above the floor is
    // a tier, so any shrink gives whole chunks back to macOS
    uint64_t floor = 0;
    for (const auto& k : cls_) floor += (uint64_t) min_slots * k.pages * PAGE;
    const bool tiered = dyn && total > floor + (2ull << 30);
    uint64_t want = tiered ? (1ull << 30) : std::max<uint64_t>(8ull << 30, total / 32 + 4 * biggest);
    if (const char* e = std::getenv("STRATA_METAL_ARENA_CHUNK_GB")) want = (uint64_t) (std::atof(e) * (1ull << 30));
    const uint64_t cm = std::max<uint64_t>((biggest + PAGE - 1) / PAGE * PAGE, std::min<uint64_t>(cx.max_buffer_length(), want) / PAGE * PAGE);
    code_.assign((size_t) base, 0);
    host_.assign((size_t) base, nullptr);
    phys_.assign((size_t) base, SlotPhys{});
    std::vector<uint64_t> csize;
    std::vector<std::pair<int, uint64_t>> at((size_t) base);
    extra0_ = -1;
    core0_ = -1;
    uint64_t cur = 0;
    auto place = [&](int s) {
        const int ci = cls_of(s);
        const uint64_t sz = cls_[(size_t) ci].pages * PAGE;
        if (csize.empty() || cur + sz > cm) {
            if (!csize.empty()) csize.back() = cur;
            csize.push_back(0);
            cur = 0;
        }
        at[(size_t) s] = {(int) csize.size() - 1, cur / PAGE};
        phys_[(size_t) s] = {(int) csize.size() - 1, cur, sz, ci};
        cur += sz;
    };
    if (balance_on_) {
        // Floor-First + Rank-Ordered Elastic Tail so shrinking from the tail scales all size classes proportionally
        // without starving any class below cls_min[c] or disturbing chunk 0 head prompt region().
        std::vector<int> phys_seq;
        phys_seq.reserve((size_t) base);
        std::vector<uint8_t> placed((size_t) base, 0);
        std::vector<int> cls_ord(cls_.size());
        for (size_t c = 0; c < cls_.size(); ++c) cls_ord[c] = (int) c;
        std::sort(cls_ord.begin(), cls_ord.end(), [&](int a, int b) {
            if (cls_cap[(size_t) a] != cls_cap[(size_t) b]) return cls_cap[(size_t) a] > cls_cap[(size_t) b];
            return cls_[(size_t) a].n > cls_[(size_t) b].n;
        });
        for (size_t idx = 0; idx < cls_ord.size(); ++idx) {
            const size_t c = (size_t) cls_ord[idx];
            const Cls& k = cls_[c];
            int fcnt = std::min(k.n, cls_min[c]);
            if (idx == 0 && k.n > fcnt) {
                const uint64_t slot_b = k.pages * PAGE;
                const int pad = (int) ((640ull << 20) / std::max<uint64_t>(PAGE, slot_b)) + 1;
                fcnt = std::min(k.n, fcnt + pad);
            }
            for (int s = k.base; s < k.base + fcnt; ++s) {
                placed[(size_t) s] = 1;
                phys_seq.push_back(s);
            }
        }
        std::vector<int> next_assign(cls_.size());
        for (size_t c = 0; c < cls_.size(); ++c) next_assign[c] = cls_[c].base;
        for (const auto& p : fill) {
            const size_t c = (size_t) lay_[(size_t) p.first].cls;
            const int s = next_assign[c]++;
            if (s < cls_[c].base + cls_[c].n && !placed[(size_t) s]) {
                placed[(size_t) s] = 1;
                phys_seq.push_back(s);
            }
        }
        for (int s = 0; s < base; ++s) {
            if (!placed[(size_t) s]) {
                placed[(size_t) s] = 1;
                phys_seq.push_back(s);
            }
        }
        for (int s : phys_seq) place(s);
    } else {
        // per class: the decode core, the prompt band (the rest of the floor), the tiers. A prompt chunk's layer needs up to
        // 512 slots at once, a decode's 64; between requests only the decode core stays
        constexpr int kDecodeSlots = 64;
        std::vector<std::vector<int>> cut(cls_.size());
        for (size_t c = 0; c < cls_.size(); ++c) {
            const Cls& k = cls_[c];
            const int core = tiered ? std::min(k.n, min_slots) : k.n;
            const int dec = tiered ? std::min(core, kDecodeSlots) : core;
            cut[c] = {k.base, k.base + dec, k.base + core, k.base + k.n};
        }
        std::vector<int> tier_order;
        if (tiered) {
            std::vector<int> cnt(cls_.size(), 0);
            for (const auto& p : fill) {
                const size_t c = (size_t) lay_[(size_t) p.first].cls;
                const int s = cls_[c].base + cnt[c]++;
                if (s >= cut[c][2] && s < cut[c][3]) tier_order.push_back(s);
            }
            for (size_t c = 0; c < cls_.size(); ++c)
                for (int s = std::max(cut[c][2], cls_[c].base + cnt[c]); s < cut[c][3]; ++s) tier_order.push_back(s);
        }
        for (int t = 0; t < 3; ++t) {
            if (t > 0 && tiered && !csize.empty()) {   // the prompt band and the tiers start a chunk of their own
                if (cur == 0) {   // an empty prompt band (no prompt chunks): its chunk takes the tiers
                    if (t == 2) { extra0_ = core0_; core0_ = -1; }
                } else {
                    csize.back() = cur;
                    (t == 1 ? core0_ : extra0_) = (int) csize.size();
                    csize.push_back(0);
                    cur = 0;
                }
            }
            if (t == 2 && tiered) {
                for (int s : tier_order) place(s);
                continue;
            }
            for (size_t c = 0; c < cls_.size(); ++c)
                for (int s = cut[c][(size_t) t]; s < cut[c][(size_t) t + 1]; ++s) place(s);
        }
    }
    if (!csize.empty()) csize.back() = cur;
    if (!csize.empty() && csize.back() == 0) csize.pop_back();   // a tier 1 with no slot
    if (extra0_ >= (int) csize.size()) extra0_ = -1;
    if (extra0_ < 0 || core0_ >= extra0_) core0_ = -1;
    if (csize.size() > 64) { err = "metal stream: the arena needs more than 64 chunks (raise STRATA_METAL_ARENA_CHUNK_GB)"; return false; }
    if (recheck) {   // the memory macOS can give, asked again just before the arena is committed
        uint64_t total_c = 0;
        for (uint64_t b : csize) total_c += b;
        const uint64_t allowed = recheck();
        if (allowed + (64ull << 20) < total_c) {
            shrink_to_ = allowed;
            err = "metal stream: less memory than planned is free now: the arena shrinks";
            return false;
        }
    }
    chunk_cap_.clear();
    chunk_live_.clear();
    chunk_base_.clear();
    uint64_t init_floor = 0;
    {
        std::vector<uint64_t> cpre_init(csize.size(), 0);
        for (size_t ci = 1; ci < csize.size(); ++ci) cpre_init[ci] = cpre_init[ci - 1] + csize[ci - 1];
        for (size_t c = 0; c < cls_.size(); ++c) {
            const Cls& k = cls_[c];
            std::vector<uint64_t> ends;
            for (int s = k.base; s < k.base + k.n; ++s) {
                ends.push_back(cpre_init[(size_t) phys_[(size_t) s].chunk] + phys_[(size_t) s].off + phys_[(size_t) s].bytes);
            }
            std::sort(ends.begin(), ends.end());
            const size_t need_c = std::min(ends.size(), (size_t) cls_min[c]);
            if (need_c > 0) init_floor = std::max(init_floor, ends[need_c - 1]);
        }
        if (balance_on_ && !csize.empty()) {
            const uint64_t pad_b = std::min<uint64_t>(csize[0], init_floor + (640ull << 20));
            init_floor = std::max(init_floor, pad_b);
        }
    }
    uint64_t total_cap = 0;
    for (uint64_t b : csize) total_cap += b;
    init_floor = std::min(total_cap, init_floor);
    const bool capped_init = balance_on_ && initial_live_cap > 0 && initial_live_cap + (64ull << 20) < total_cap;
    const uint64_t init_target = capped_init ? std::clamp(initial_live_cap, init_floor, total_cap) : total_cap;
    std::vector<uint64_t> init_wrap(csize.size(), 0);
    {
        uint64_t rem = init_target;
        for (size_t ci = 0; ci < csize.size(); ++ci) {
            const uint64_t take = (std::min(rem, csize[ci]) / PAGE) * PAGE;
            init_wrap[ci] = std::min(csize[ci], std::max<uint64_t>(PAGE, take));
            rem -= std::min(rem, take);
        }
    }
    for (size_t ci = 0; ci < csize.size(); ++ci) {   // anonymous memory wrapped no-copy: a prompt's buffers can alias a region of it
        const uint64_t b = csize[ci];
        void* m = mmap(nullptr, (size_t) b, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (m == MAP_FAILED) { err = "metal stream: cannot map the arena"; return false; }
        chunks_.push_back(cx.wrap(m, (size_t) init_wrap[ci]));
        parked_mem_.push_back({m, (size_t) b});
        chunk_cap_.push_back(b);
        chunk_live_.push_back(init_wrap[ci]);
        chunk_base_.push_back((uint8_t*) m);
        arena_bytes_ += b;
    }
    live_bufs_ = (int) chunks_.size();
    table_ = cx.alloc(64 * sizeof(uint64_t));
    for (size_t k = 0; k < chunks_.size(); ++k) {
        cx.keep_resident(chunks_[k], true);
        table_.as<uint64_t>()[k] = cx.gpu_address(chunks_[k]);
    }
    for (int s = 0; s < base; ++s) {
        code_[(size_t) s] = ((uint32_t) at[(size_t) s].first << 26) | (uint32_t) at[(size_t) s].second;
        host_[(size_t) s] = chunk_base_[(size_t) at[(size_t) s].first] + at[(size_t) s].second * PAGE;
    }
    smap_ = cx.alloc((size_t) nl_ * NE * 4);
    std::memset(smap_.ptr, 0xFF, (size_t) nl_ * NE * 4);
    slots_ = std::vector<Slot>((size_t) base);
    full_ = !capped_init && (size_t) base >= (size_t) nl_ * ne_ && fill.size() == (size_t) nl_ * ne_;
    retired_.assign((size_t) base, 0);
    parked_.assign((size_t) base, 0);
    where_.assign((size_t) nl_ * NE, -1);
    for (auto& k : cls_) {
        for (int s = k.base; s < k.base + k.n; ++s) {
            slots_[(size_t) s].prev = s == k.base ? -1 : s - 1;
            slots_[(size_t) s].next = s + 1 == k.base + k.n ? -1 : s + 1;
        }
        k.head = k.n ? k.base : -1;
        k.tail = k.n ? k.base + k.n - 1 : -1;
    }
    std::vector<std::vector<int>> free_slots_by_cls(cls_.size());
    size_t init_parked = 0;
    for (size_t c = 0; c < cls_.size(); ++c) {
        const Cls& k = cls_[c];
        for (int s = k.base; s < k.base + k.n; ++s) {
            const SlotPhys& p = phys_[(size_t) s];
            if (capped_init && (p.off + p.bytes) > chunk_live_[(size_t) p.chunk]) {
                parked_[(size_t) s] = 1;
                lru_unlink(s);
                ++init_parked;
            } else {
                free_slots_by_cls[c].push_back(s);
            }
        }
    }
    if (capped_init) {
        std::vector<size_t> cls_used(cls_.size(), 0);
        std::vector<std::pair<int, int>> fill_capped;
        fill_capped.reserve(fill.size());
        for (const auto& p : fill) {
            const size_t c = (size_t) lay_[(size_t) p.first].cls;
            if (cls_used[c] < free_slots_by_cls[c].size()) {
                ++cls_used[c];
                fill_capped.push_back(p);
            }
        }
        fill = std::move(fill_capped);
        std::fprintf(stderr, "strata metal balance: startup memory cap active -> filling %.2f / %.2f GB (%zu tail slots parked)\n",
                     init_target / 1e9, total_cap / 1e9, init_parked);
    }
    mode_.store(0, std::memory_order_relaxed);   // the initial fill: its bytes belong to neither decode nor a prompt (arena_byte_hit_rate)
    for (int i = 0; i < nio_; ++i) io_.emplace_back([this, i] { io_main(i); });
    // the fill: the ranked pairs in steps (best first; each step in file order) on the I/O threads; before each step
    // grow() asks whether macOS still has the memory for it (arena_grow); the best-ranked ends at the LRU front
    uint64_t step = 1536ull << 20;
    if (const char* e = std::getenv("STRATA_METAL_ARENA_STEP_GB")) step = std::max<uint64_t>(64ull << 20, (uint64_t) (std::atof(e) * 1e9));
    std::vector<size_t> next_free_idx(cls_.size(), 0);
    size_t done = 0;
    bool stopped = false;
    uint64_t filled = 0;
    bool wire = false;
    {
        uint64_t phys = 0;
        size_t plen = sizeof phys;
        sysctlbyname("hw.memsize", &phys, &plen, nullptr, 0);
        const char* we = std::getenv("STRATA_METAL_WIRE_ARENA");
        wire = we && *we ? std::atoi(we) != 0 : (double) phys >= kBigMac;
    }
    const char* wse = std::getenv("STRATA_METAL_WIRE_STEPS");
    const bool wire_steps = wire && !(wse && *wse && std::atoi(wse) == 0);
    uint64_t step_pinned = 0;
    int step_failed = 0;
    double step_wire_ms = 0;
    auto wire_slot_list = [&](const Cls& k, const std::vector<int>& lst, size_t a, size_t b) {
        const double tw = now_ms();
        const uint64_t sz = k.pages * PAGE;
        for (size_t idx = a; idx < b; ++idx) {
            if (mlock(host_[(size_t) lst[idx]], (size_t) sz) == 0) step_pinned += sz;
            else ++step_failed;
        }
        step_wire_ms += now_ms() - tw;
    };
    while (done < fill.size()) {
        size_t j = done;
        uint64_t sb = 0;
        while (j < fill.size() && (sb < step || j == done)) sb += cls_[(size_t) lay_[(size_t) fill[j++].first].cls].pages * PAGE;
        if (grow && !grow(sb)) { stopped = true; break; }
        std::vector<std::pair<int, int>> order(fill.begin() + (long) done, fill.begin() + (long) j);
        std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
            return lay_[(size_t) a.first].g + (uint64_t) a.second * lay_[(size_t) a.first].gs <
                   lay_[(size_t) b.first].g + (uint64_t) b.second * lay_[(size_t) b.first].gs;
        });
        const std::vector<size_t> first_free = next_free_idx;
        {
            std::lock_guard<std::mutex> g(mu_);
            for (const auto& p : order) {
                const int c = lay_[(size_t) p.first].cls;
                submit(free_slots_by_cls[(size_t) c][next_free_idx[(size_t) c]++], p.first, p.second, true);
            }
        }
        cv_.notify_all();
        cv_urgent_.notify_all();
        {
            std::unique_lock<std::mutex> g(mu_);
            done_cv_.wait(g, [&] { return outstanding_ == 0; });
        }
        if (wire_steps)   // this step's slots, just read: wired before the next step writes more
            for (size_t c = 0; c < cls_.size(); ++c) wire_slot_list(cls_[c], free_slots_by_cls[c], first_free[c], next_free_idx[c]);
        filled += sb;
        fill_progress_ = filled;
        done = j;
    }
    uint64_t retired_bytes = 0;
    size_t nretired = 0;
    {
        std::unique_lock<std::mutex> g(mu_);
        if (stopped && dyn) {
            std::vector<Gone> unfilled;
            for (size_t i = done; i < fill.size(); ++i) {
                const int c = lay_[(size_t) fill[i].first].cls;
                unfilled.push_back({free_slots_by_cls[(size_t) c][next_free_idx[(size_t) c]++], fill[i].first, fill[i].second});
            }
            for (size_t i = unfilled.size(); i-- > 0;) {
                const Cls& k = cls_[(size_t) cls_of(unfilled[i].slot)];
                if (unfilled[i].slot < k.base + std::min(min_slots_, k.n)) continue;
                lru_unlink(unfilled[i].slot);
                shed_.push_back(unfilled[i]);
                shed_bytes_ += cls_[(size_t) cls_of(unfilled[i].slot)].pages * PAGE;
            }
            retired_bytes = shed_bytes_;
        } else if (stopped) {
            full_ = false;
            for (size_t c = 0; c < cls_.size(); ++c) {
                const Cls& k = cls_[c];
                const size_t floor_c = std::min((size_t) cls_min[c], free_slots_by_cls[c].size());
                for (size_t idx = std::max(next_free_idx[c], floor_c); idx < free_slots_by_cls[c].size(); ++idx) {
                    const int s = free_slots_by_cls[c][idx];
                    lru_unlink(s);
                    retired_[(size_t) s] = 1;
                    retired_bytes += k.pages * PAGE;
                    ++nretired;
                }
            }
        }
        // the LRU order = the rank order (best at the front)
        for (size_t i = done; i-- > 0;) lru_front(where_[(size_t) (fill[i].first * NE + fill[i].second)]);
    }
    uint64_t trimmed = 0;
    if (stopped && extra0_ >= 0) {
        int low = live_bufs_;
        for (const Gone& x : shed_) low = std::min(low, buf_of(x.slot));
        arena_live_ = arena_bytes_ - retired_bytes;
        while (live_bufs_ > std::max(low, extra0_)) shed_top(extra0_);
        retired_bytes = arena_bytes_ - arena_live_;
    } else if (stopped && !dyn) {
        std::vector<uint64_t> active_end(chunks_.size(), 0);
        for (int s = 0; s < base; ++s) {
            if (retired_[(size_t) s] || parked_[(size_t) s]) continue;
            const int ci = at[(size_t) s].first;
            const uint64_t end_b = (at[(size_t) s].second + cls_[(size_t) cls_of(s)].pages) * PAGE;
            if (end_b > active_end[(size_t) ci]) active_end[(size_t) ci] = end_b;
        }
        for (size_t ci = 0; ci < chunks_.size(); ++ci) {
            const uint64_t keep_b = std::max<uint64_t>(PAGE, active_end[ci]);
            if (keep_b < chunks_[ci].bytes) {
                uint8_t* ptr = chunk_base_[ci];
                const uint64_t old_b = chunks_[ci].bytes;
                cx.keep_resident(chunks_[ci], false);
                cx.free(chunks_[ci]);
                (void) munmap(ptr + keep_b, (size_t) (old_b - keep_b));
                chunks_[ci] = cx.wrap(ptr, (size_t) keep_b);
                cx.keep_resident(chunks_[ci], true);
                table_.as<uint64_t>()[ci] = cx.gpu_address(chunks_[ci]);
                chunk_cap_[ci] = keep_b;
                chunk_live_[ci] = keep_b;
                arena_bytes_ -= (old_b - keep_b);
                trimmed += (old_b - keep_b);
            }
        }
        // Advise macOS that any non-tail retired slots inside earlier chunks can be reclaimed without wiring (#11259).
        for (int s = 0; s < base; ++s) {
            if (!retired_[(size_t) s]) continue;
            const int ci = at[(size_t) s].first;
            const uint64_t off_b = at[(size_t) s].second * PAGE;
            const uint64_t len_b = cls_[(size_t) cls_of(s)].pages * PAGE;
            if (off_b + len_b <= chunks_[(size_t) ci].bytes) {
                (void) madvise(chunks_[(size_t) ci].as<uint8_t>() + off_b, (size_t) len_b, MADV_FREE_REUSABLE);
            }
        }
    }
    fill_.assign(fill.begin(), fill.begin() + (long) done);
    if (stopped)
        std::fprintf(stderr, "strata metal stream: the arena's fill stopped after %.2f GB: macOS's free memory reached what it "
                             "keeps; %.2f GB of the arena %s (%.2f GB tail MTLBuffer pages released)\n", filled / 1e9, retired_bytes / 1e9,
                     dyn ? "start shed (read in as memory frees)" : "stay unused", trimmed / 1e9);
    {
        uint64_t live_sum = 0, max_sum = 0;
        for (int s = 0; s < base; ++s) {
            if (retired_[(size_t) s]) continue;
            max_sum += phys_[(size_t) s].bytes;
            if (!parked_[(size_t) s]) live_sum += phys_[(size_t) s].bytes;
        }
        if (dyn) {
            const uint64_t untrimmed_retired = retired_bytes > trimmed ? retired_bytes - trimmed : 0;
            arena_live_ = arena_bytes_ > untrimmed_retired ? arena_bytes_ - untrimmed_retired : 0;
        } else {
            arena_live_ = live_sum;
        }
        arena_max_bytes_ = max_sum;
        std::vector<uint64_t> cpre(chunks_.size(), 0);
        for (size_t ci = 1; ci < chunks_.size(); ++ci) cpre[ci] = cpre[ci - 1] + chunk_cap_[ci - 1];
        uint64_t fl = 0;
        for (size_t c = 0; c < cls_.size(); ++c) {
            const Cls& k = cls_[c];
            std::vector<uint64_t> ends;
            for (int s = k.base; s < k.base + k.n; ++s) {
                if (retired_[(size_t) s]) continue;
                ends.push_back(cpre[(size_t) phys_[(size_t) s].chunk] + phys_[(size_t) s].off + phys_[(size_t) s].bytes);
            }
            std::sort(ends.begin(), ends.end());
            const size_t need_c = std::min(ends.size(), (size_t) cls_min_[c]);
            if (need_c > 0) fl = std::max(fl, ends[need_c - 1]);
        }
        arena_floor_bytes_ = std::min(arena_max_bytes_, fl);
    }
    fill_s_ = (now_ms() - t0) / 1e3;
    fill_bytes_ = bytes_read_.load();
    uint64_t active_slots = 0;
    for (int s = 0; s < base; ++s) if (!retired_[(size_t) s] && !parked_[(size_t) s]) ++active_slots;
    std::fprintf(stderr, "strata metal stream: expert arena %.2f GB (max %.2f GB), %llu slots in %zu size classes, %zu experts read from the "
                         "profile's top (%zu ranked) in %.1f s (%.2f GB/s); %d I/O threads (%d urgent-only), read-ahead top %d (max %d); %zu buffers\n",
                 arena_live_ / 1e9, arena_max_bytes_ / 1e9, (unsigned long long) active_slots, cls_.size(), done, from_profile, fill_s_,
                 fill_bytes_ / 1e9 / std::max(1e-9, fill_s_), nio_, urgent_io_, prefetch_ ? pre_k_ : 0, pre_max_, chunks_.size());
    // Wire the filled arena (mlock).  Unwired, the arena is ordinary anonymous memory whenever the GPU is not running a command buffer
    // (the GPU's own wiring ends a few seconds after the last one, and a Metal residency set does not hold it either), and macOS
    // compresses it when anything else wants memory - far enough to freeze the machine.  Wired, a file write can only shrink the
    // file cache.  Not when the fill stopped early for lack of memory (the unused slots would be wired too): then the steps wired
    // during the fill are unwired again, so a stopped fill ends unwired.  Otherwise the whole chunks are wired here (the slots no
    // step filled - a class's floor of min_slots - included; mlock of the pages a step already wired is free).
    if (wire && stopped && step_pinned > 0) {
        for (size_t c = 0; c < cls_.size(); ++c) {
            const uint64_t sz = cls_[c].pages * PAGE;
            for (size_t i = 0; i < next_free_idx[c]; ++i) munlock(host_[(size_t) free_slots_by_cls[c][i]], (size_t) sz);
        }
        std::fprintf(stderr, "strata metal stream: the fill stopped early: the %.1f GB wired during it are unwired again\n",
                     step_pinned / 1e9);
    }
    if (wire && (!stopped || dyn)) {
        const double tp = now_ms();
        uint64_t pinned = 0;
        int failed = 0;
        if (shed_.empty()) {
            for (const auto& c : chunks_) {
                if (mlock(c.ptr, c.bytes) == 0) pinned += c.bytes;
                else ++failed;
            }
        } else {   // only the filled slots: wiring a shed slot would fault its pages in
            std::vector<uint8_t> shed((size_t) slots_.size(), 0);
            for (const Gone& x : shed_) shed[(size_t) x.slot] = 1;
            for (size_t sl = 0; sl < slots_.size(); ++sl) {
                if (shed[sl]) continue;
                const size_t sz = cls_[(size_t) cls_of((int) sl)].pages * PAGE;
                if (mlock(host_[sl], sz) == 0) pinned += sz;
                else ++failed;
            }
        }
        wired_ = failed == 0;
        if (wire_steps && !stopped)
            std::fprintf(stderr, "strata metal stream: the arena wired (mlock) step by step as it filled: %.1f GB in %.0f ms during the "
                                 "fill%s, %.1f GB in all after %.0f ms more%s; macOS cannot compress it (STRATA_METAL_WIRE_STEPS=0 wires "
                                 "only after the fill, STRATA_METAL_WIRE_ARENA=0 not at all)\n", step_pinned / 1e9, step_wire_ms,
                         step_failed ? " (SOME STEPS COULD NOT BE WIRED)" : "", pinned / 1e9, now_ms() - tp,
                         failed ? "; SOME CHUNKS COULD NOT BE WIRED" : "");
        else
            std::fprintf(stderr, "strata metal stream: %.1f GB of the arena wired (mlock) in %.0f ms%s; macOS cannot compress it while "
                                 "the engine idles (STRATA_METAL_WIRE_ARENA=0 turns it off)\n", pinned / 1e9, now_ms() - tp,
                         failed ? "; SOME CHUNKS COULD NOT BE WIRED" : "");
    }
    (void) err;
    return true;
}

// the experts a predicted routing names, most likely first (by the best logit over the window's tokens)
void ExpertStream::ahead(int ln, int T, const float* pred, int K) {
    K = std::min(K, kMaxAhead);
    T = std::min(T, 8);   // a decode window (the prompt path never gets here)
    std::pair<float, int> pw[8 * kMaxAhead];
    int np = 0;
    for (int t = 0; t < T; ++t) {
        const float* lg = pred + (size_t) t * NE;
        int top[kMaxAhead];
        int nt = 0;
        float max_lg = -1e30f;
        for (int e = 0; e < ne_; ++e) {
            if (lg[e] > max_lg) max_lg = lg[e];
            if (nt < K) { top[nt++] = e; continue; }
            int m = 0;
            for (int j = 1; j < K; ++j) if (lg[top[j]] < lg[top[m]]) m = j;
            if (lg[e] > lg[top[m]]) top[m] = e;
        }
        const float thresh = pre_margin_ > 0.0f ? (max_lg - pre_margin_) : -1e30f;
        for (int j = 0; j < nt; ++j) {
            if (lg[top[j]] < thresh) continue;
            int q = 0;
            while (q < np && pw[q].second != top[j]) ++q;
            if (q == np) pw[np++] = {lg[top[j]], top[j]};
            else pw[q].first = std::max(pw[q].first, lg[top[j]]);
        }
    }
    std::sort(pw, pw + np, [](const auto& a, const auto& b) { return a.first > b.first; });
    bool any = false;
    int issued = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (int j = 0; j < np; ++j) {
            const int key = ln * NE + pw[j].second;
            const int s0 = where_[(size_t) key];
            if (s0 >= 0) { lru_front(s0); continue; }
            if (pre_max_ > 0 && issued >= pre_max_) break;
            const int s = victim(lay_[(size_t) ln].cls);
            if (s < 0) break;
            submit(s, ln, pw[j].second, false);
            slots_[(size_t) s].pin = stamp_.load(std::memory_order_relaxed);
            if (pre_mru_) lru_front(s);
            else lru_back(s);
            ++pre_issued_;
            ++issued;
            any = true;
        }
    }
    if (any) cv_.notify_all();
}

void ExpertStream::default_read_ahead(int k) {
    const char* e = std::getenv("STRATA_METAL_PREFETCH");
    if (e != nullptr && *e != '\0') return;
    pre_k_ = std::max(0, std::min(k, kMaxAhead));
    prefetch_ = pre_k_ > 0;
}

void ExpertStream::at_layer(int l, int T, int topk, const int32_t* ids, const float* pred, const float* pred2) {
    begin_layer(l, T, topk, ids, pred, pred2);
    finish_layer();
}

bool ExpertStream::pending(int l, int e) const {
    if (l != pend_l_) return false;
    const int s = where_[(size_t) (l * NE + e)];
    return s >= 0 && std::find(pend_wait_.begin(), pend_wait_.end(), s) != pend_wait_.end();
}

void ExpertStream::begin_layer(int l, int T, int topk, const int32_t* ids, const float* pred, const float* pred2) {
    const double t0 = now_ms();
    const bool prompt = T > 8;   // a prompt chunk (the GEMM path): nearly every expert of the layer is used
    mode_.store(prompt ? 2 : 1, std::memory_order_relaxed);
    if (l == 0) { if (prompt) ++p_chunks_; else ++windows_; }
    stamp_.fetch_add(1, std::memory_order_relaxed);   // the slots this layer uses are pinned until the next handshake
    bool used[NE] = {};
    int want[NE];
    int nw = 0;
    for (int i = 0; i < T * topk; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= NE) continue;
        if (!prompt && e < ne_ && !heat_.empty()) ++heat_[(size_t) l * (size_t) ne_ + (size_t) e];
        if (used[e]) continue;
        used[e] = true;
        want[nw++] = e;
    }
    pend_l_ = l;
    pend_T_ = T;
    pend_prompt_ = prompt;
    pend_fake_ = fake_;
    pend_pred_ = pred;
    pend_pred2_ = pred2;
    pend_wait_.clear();
    pend_any_miss_ = false;
    pend_ahead_now_ = false;
    if (fake_) {
        for (int j = 0; j < nw; ++j)
            if (where_[(size_t) (l * NE + want[j])] < 0) smap_.as<uint32_t>()[l * NE + want[j]] = code_[0];
        host_ms_ += now_ms() - t0;
        return;
    }
    std::vector<int>& wait = pend_wait_;
    bool& any_miss = pend_any_miss_;   // the wait includes a read the demand path started itself (not only late read-aheads)
    {
        std::unique_lock<std::mutex> g(mu_);   // unique: the miss path below waits for a slot to free
        // read-aheads of this layer (or older) that were not started and are not wanted: dropped (the slot goes free)
        {
            std::vector<int> drop;
            for (const Job& j : pre_q_) {
                if (j.layer > l || slots_[(size_t) j.slot].state.load() != 1) continue;
                if (!(j.layer == l && used[j.e]) && std::find(drop.begin(), drop.end(), j.slot) == drop.end()) drop.push_back(j.slot);
            }
            for (int s : drop) cancel_slot(s);
        }
        for (int j = 0; j < nw; ++j)   // pass 1: pin what is resident (or on its way), so no miss below evicts it
            if (where_[(size_t) (l * NE + want[j])] >= 0) slots_[(size_t) where_[(size_t) (l * NE + want[j])]].pin = stamp_.load(std::memory_order_relaxed);
        for (int j = 0; j < nw; ++j) {
            const int e = want[j], key = l * NE + e;
            uint64_t& lk = prompt ? p_lookups_ : lookups_;
            ++lk;
            // The byte hit rate (stream.h: byte_hit_rate) is what the arena is sized by: an expert's bytes are
            // demanded whether it is resident or not, and counted as missed when they have to be read.
            if (!prompt) d_bytes_ += expert_bytes(l);
            int s = where_[(size_t) key];
            if (s >= 0) {
                Slot& x = slots_[(size_t) s];
                x.pin = stamp_.load(std::memory_order_relaxed);
                const int st = x.state.load();
                if (st == 0) { if (x.pre) ++(prompt ? p_pre_ : pre_hits_); else ++(prompt ? p_hits_ : hits_); }
                else {
                    ++(prompt ? p_pre_ : pre_hits_);
                    if (!prompt) ++late_;
                    promote_slot(s);   // a queued read-ahead becomes urgent
                    wait.push_back(s);
                }
                if (!(prompt && x.pre)) lru_front(s);   // a prompt's streamed experts stay at the LRU tail
                x.pre = false;
                continue;
            }
            ++(prompt ? p_misses_ : misses_);
            if (!prompt) m_bytes_ += expert_bytes(l);
            s = victim(lay_[(size_t) l].cls);
            if (s < 0) {   // every slot of the class is pinned or a read still in flight: wait for a read to finish
                           // (an older layer's read-ahead) instead of exiting
                const double t0 = now_ms();
                while (s < 0 && !stop_ && now_ms() - t0 < 10000.0) {
                    done_cv_.wait_for(g, std::chrono::milliseconds(20));
                    s = victim(lay_[(size_t) l].cls);
                }
            }
            if (s < 0) {
                std::fprintf(stderr, "strata metal stream: no free slot (layer %d: %d slots, none freed in 10 s)\n", l,
                             cls_[(size_t) lay_[(size_t) l].cls].n);
                std::exit(6);
            }
            submit(s, l, e, true);
            slots_[(size_t) s].pin = stamp_.load(std::memory_order_relaxed);
            if (!prompt) lru_front(s);
            wait.push_back(s);
            any_miss = true;
        }
    }
    // the read-ahead before the wait (set_ahead_before_wait): it queues behind the demand reads just submitted
    const bool ahead_now = ahead_early_ && !prompt;
    pend_ahead_now_ = ahead_now;
    if (ahead_now) {
        if (prefetch_ && pred && l + 1 < nl_) ahead(l + 1, T, pred, pre_k_);
        if (pre_k2_ > 0 && pred2 && l + 2 < nl_) ahead(l + 2, T, pred2, pre_k2_);
    }
    if (!wait.empty()) { cv_urgent_.notify_all(); cv_.notify_all(); }   // the reads start now; finish_layer waits for them
    (prompt ? p_host_ms_ : host_ms_) += now_ms() - t0;
}

void ExpertStream::finish_layer() {
    const double t0 = now_ms();
    const int l = pend_l_, T = pend_T_;
    const bool prompt = pend_prompt_, ahead_now = pend_ahead_now_, any_miss = pend_any_miss_;
    const float* pred = pend_pred_;
    const float* pred2 = pend_pred2_;
    std::vector<int>& wait = pend_wait_;
    pend_l_ = -1;
    if (l < 0 || pend_fake_) return;
    if (!wait.empty()) {
        const double tw = now_ms();
        std::unique_lock<std::mutex> g(mu_);
        done_cv_.wait(g, [&] {
            for (int s : wait) if (slots_[(size_t) s].state.load() != 0) return false;
            return true;
        });
        const double dw = now_ms() - tw;
        (prompt ? p_wait_ms_ : wait_ms_) += dw;
        // Where decode's wait comes from: a cut whose wait list holds a demand miss is charged to the
        // misses even if a late read-ahead is in it too - the miss was started last, so it is the longer one.
        if (!prompt) {
            if (any_miss) { miss_wait_ms_ += dw; ++miss_cuts_; }
            else { late_wait_ms_ += dw; ++late_cuts_; }
        }
    }
    if (prompt) {
        // a chunk uses nearly all of the next layer's experts: every one not in the arena is streamed in behind this
        // layer's compute, into the LRU tail (the decode-hot experts stay)
        if (l + 1 < nl_) {
            bool any = false;
            std::lock_guard<std::mutex> g(mu_);
            const int ln = l + 1;
            for (int e = 0; e < ne_; ++e) {
                if (where_[(size_t) (ln * NE + e)] >= 0) continue;
                const int s = victim(lay_[(size_t) ln].cls);
                if (s < 0) break;
                submit(s, ln, e, false);
                slots_[(size_t) s].pin = stamp_.load(std::memory_order_relaxed);
                ++p_streamed_;
                any = true;
            }
            if (any) { cv_.notify_all(); cv_urgent_.notify_all(); }
        }
        (prompt ? p_host_ms_ : host_ms_) += now_ms() - t0;
        return;
    }
    // read-ahead: layer l + 1 (each token's top pre_k_ of the predicted router logits), then layer l + 2 (top pre_k2_)
    if (!ahead_now) {
        if (prefetch_ && pred && l + 1 < nl_) ahead(l + 1, T, pred, pre_k_);
        if (pre_k2_ > 0 && pred2 && l + 2 < nl_) ahead(l + 2, T, pred2, pre_k2_);
    }
    host_ms_ += now_ms() - t0;
}

// A region of `bytes` at the end of one arena buffer, for a prompt's scratch buffers: its slots are emptied and held
// (state 3) while a prompt runs (hold_region), and are ordinary slots again for decoding.
uint8_t* ExpertStream::region(uint64_t bytes) {
    const uint64_t aligned = (bytes + PAGE - 1) / PAGE * PAGE;
    // 1. Dynamic balance mode: prefer chunk 0 head (offset 0) so tail shrinking never collides with prompt scratch.
    if (balance_on_ && !chunks_.empty() && chunks_[0].bytes >= aligned + (64ull << 20)) {
        uint8_t* lo = chunk_base_[0];
        uint8_t* hi = lo + aligned;
        std::vector<int> cand;
        std::vector<int> stolen(cls_.size(), 0);
        for (int s = 0; s < (int) slots_.size(); ++s) {
            const uint8_t* h = host_[(size_t) s];
            const uint64_t sz = cls_[(size_t) cls_of(s)].pages * PAGE;
            if (h + sz > lo && h < hi) {
                cand.push_back(s);
                ++stolen[(size_t) cls_of(s)];
            }
        }
        bool tight = false;
        for (size_t i = 0; i < cls_.size(); ++i) {
            int active = 0;
            for (int s = cls_[i].base; s < cls_[i].base + cls_[i].n; ++s) {
                if (!retired_[(size_t) s] && !parked_[(size_t) s]) ++active;
            }
            if (active > 0 && active - stolen[i] < ne_) tight = true;
        }
        if (!tight) {
            region_slots_ = std::move(cand);
            region_ = lo;
            region_bytes_ = aligned;
            std::vector<uint64_t> cpre(chunks_.size(), 0);
            for (size_t ci = 1; ci < chunks_.size(); ++ci) cpre[ci] = cpre[ci - 1] + chunk_cap_[ci - 1];
            uint64_t fl = aligned;
            for (size_t c = 0; c < cls_.size(); ++c) {
                const Cls& k = cls_[c];
                std::vector<uint64_t> ends;
                for (int s = k.base; s < k.base + k.n; ++s) {
                    if (retired_[(size_t) s]) continue;
                    ends.push_back(cpre[(size_t) phys_[(size_t) s].chunk] + phys_[(size_t) s].off + phys_[(size_t) s].bytes);
                }
                std::sort(ends.begin(), ends.end());
                const size_t min_need = std::max<size_t>((size_t) cls_min_[c], (size_t) ne_);
                const size_t need_c = std::min(ends.size(), min_need + (size_t) stolen[c]);
                if (need_c > 0) fl = std::max(fl, ends[need_c - 1]);
            }
            arena_floor_bytes_ = std::min(arena_max_bytes_, fl);
            std::fprintf(stderr, "strata metal stream: %.2f GB of the arena (%zu slots at chunk 0 head) hold a prompt's buffers while it runs (elastic floor %.2f GB)\n",
                         bytes / 1e9, region_slots_.size(), arena_floor_bytes_ / 1e9);
            return lo;
        }
    }
    for (int c = (int) chunks_.size() - 1; c >= 0; --c) {
        if (chunks_[(size_t) c].bytes < bytes + (64ull << 20)) continue;
        uint8_t* end = chunks_[(size_t) c].as<uint8_t>() + chunks_[(size_t) c].bytes;
        uint8_t* lo = end - (bytes + PAGE - 1) / PAGE * PAGE;
        region_slots_.clear();
        uint8_t* first = end;
        for (int s = 0; s < (int) slots_.size(); ++s) {
            const uint8_t* h = host_[(size_t) s];
            const uint64_t sz = cls_[(size_t) cls_of(s)].pages * PAGE;
            if (h + sz > lo && h < end) { region_slots_.push_back(s); first = std::min(first, (uint8_t*) h); }
        }
        {   // a class left with fewer slots than a prompt chunk's layer can use (NE) would stop with "no free slot": a small
            // arena (a Mac with little free memory at start) gets the prompt's buffers as their own allocation instead
            std::vector<int> stolen(cls_.size(), 0);
            for (int s : region_slots_) ++stolen[(size_t) cls_of(s)];
            bool tight = false;
            for (size_t i = 0; i < cls_.size(); ++i) tight = tight || (cls_[i].n > 0 && cls_[i].n - stolen[i] < ne_);
            tight = tight || full_ || extra0_ >= 0;   // a full arena keeps every expert through a prompt; an elastic one
                                                      // may release the chunk the region would use
            if (tight) return standalone_region(bytes);
        }
        region_ = lo;
        region_bytes_ = (uint64_t) (end - lo);
        std::fprintf(stderr, "strata metal stream: %.2f GB of the arena (%zu slots) hold a prompt's buffers while it runs\n",
                     bytes / 1e9, region_slots_.size());
        return lo;
    }
    // no chunk is big enough for the prompt's buffers (an arena that shrank at the start, a 24 GB Mac, ~1 GB chunks): the fallback
    // inside the loop above is only reached when a chunk fits, so the buffers get their own allocation here too
    return standalone_region(bytes);
}

// The prompt's buffers as their own anonymous allocation (fresh zero pages), when no region of the arena's slots
// takes them: no slots are held while a prompt runs, and the arena keeps decoding with all of its slots.
//
// prompt_gemm_init (window.cpp) makes this allocation exactly once per process ("if (pg_) return true") and every
// later prompt's buffers alias the same mmap - so region_bytes_ must stay the allocation's real size, not 0: the
// first prompt's pages are fresh-zero either way, but hold_region(true)'s memset(region_, 0, region_bytes_) is the
// only thing that clears a later prompt's share of this memory before it writes its own rows into it. region_bytes_
// = 0 ("nothing in the arena to empty") was true only for that first prompt and turned every later hold_region(true)
// into a no-op memset, so the second prompt's GEMM scratch (R, qfull, kcur, vcur, ...) started from whatever the
// previous prompt had left behind - a cross-request state leak whenever this fallback is reached (a small arena, or
// a layer-split deployment, with a streaming prompt of --short-read tokens or more).
uint8_t* ExpertStream::standalone_region(uint64_t bytes) {
    const uint64_t sz = (bytes + PAGE - 1) / PAGE * PAGE;
    void* m = mmap(nullptr, (size_t) sz, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    region_slots_.clear();
    region_ = (uint8_t*) m;
    region_bytes_ = 0;   // fresh zero pages; nothing in the arena to empty
    region_own_ = sz;
    std::fprintf(stderr, "strata metal stream: no arena chunk can lend the prompt's %.2f GB of buffers: they are their own "
                         "allocation, not a region of its slots\n", bytes / 1e9);
    return region_;
}

void ExpertStream::hold_region(bool hold) {
    bool wake = false;
    {
        std::unique_lock<std::mutex> g(mu_);
        if (hold) {
            mode_.store(2, std::memory_order_relaxed);
            const bool first_hold = !region_held_;
            region_held_ = true;
            refill_pending_.clear();
            // nothing may be reading into those slots: the queued read-aheads and fills are dropped, the running ones waited for
            drop_queued();   // read-ahead and fill
            done_cv_.wait(g, [&] { return outstanding_ == 0; });
            if (first_hold) region_saved_.clear();
            for (int s : region_slots_) {
                Slot& x = slots_[(size_t) s];
                if (x.layer >= 0) {
                    if (first_hold && !retired_[(size_t) s]) region_saved_.push_back({x.layer, x.e});
                    const int key = x.layer * NE + x.e;
                    where_[(size_t) key] = -1;
                    smap_.as<uint32_t>()[key] = 0xFFFFFFFFu;
                }
                x.layer = x.e = -1;
                x.pre = false;
                x.state = 3;
            }
            assert(!region_ || region_bytes_ != 0 || region_own_ != 0);
            if (region_ && region_bytes_) std::memset(region_, 0, (size_t) region_bytes_);
            if (region_ && region_bytes_ == 0 && region_own_) {   // the own allocation, given back after the last prompt
                madvise(region_, (size_t) region_own_, MADV_FREE_REUSE);
                std::memset(region_, 0, (size_t) region_own_);
            }
        } else {
            if (region_ && region_slots_.empty() && region_bytes_ == 0 && region_own_) madvise(region_, (size_t) region_own_, MADV_FREE_REUSABLE);
            for (int s : region_slots_) {
                slots_[(size_t) s].state = 0;
                if (!retired_[(size_t) s] && (parked_.empty() || !parked_[(size_t) s])) lru_back(s);
            }
            region_held_ = false;
            mode_.store(1, std::memory_order_relaxed);
            if (env_int("STRATA_METAL_REGION_REFILL", 1) != 0 && !region_saved_.empty()) {
                for (const auto& p : region_saved_) refill_pending_.push_back(p);
                region_saved_.clear();
                wake = true;
            }
        }
    }
    if (wake) cv_.notify_all();
}

bool ExpertStream::release() {
    if (released_ || chunks_.empty()) return false;
    drop_bg();
    const double t0 = now_ms();
    {
        std::unique_lock<std::mutex> g(mu_);
        drop_queued();   // read-ahead and fill
        done_cv_.wait(g, [&] { return outstanding_ == 0; });
        uint32_t* sm = smap_.as<uint32_t>();
        for (auto& x : slots_) {
            if (x.layer >= 0) {
                const int key = x.layer * NE + x.e;
                where_[(size_t) key] = -1;
                sm[key] = 0xFFFFFFFFu;
            }
            x.layer = x.e = -1;
            x.pre = false;
        }
    }
    uint64_t freed = 0;
    for (const auto& c : chunks_) {
        if (wired_) munlock(c.ptr, c.bytes);
        if (madvise(c.ptr, c.bytes, MADV_FREE_REUSABLE) == 0) freed += c.bytes;
    }
    wired_ = false;
    released_ = true;
    std::fprintf(stderr, "strata metal stream: idle: the arena released (%.1f GB back to macOS) in %.0f ms\n", freed / 1e9,
                 now_ms() - t0);
    return true;
}

bool ExpertStream::refill(const std::function<bool(uint64_t)>& grow) {
    if (!released_) return false;
    const double t0 = now_ms();
    const uint64_t b0 = bytes_read_.load();
    for (const auto& c : chunks_)
        if (c.ptr && c.bytes > 0) madvise(c.ptr, c.bytes, MADV_FREE_REUSE);
    uint64_t step = 1536ull << 20;
    if (const char* e = std::getenv("STRATA_METAL_ARENA_STEP_GB")) step = std::max<uint64_t>(64ull << 20, (uint64_t) (std::atof(e) * 1e9));
    std::vector<int> slot_of(fill_.size(), -1);
    size_t done = 0;
    bool stopped = false;
    while (done < fill_.size()) {
        size_t j = done;
        uint64_t sb = 0;
        while (j < fill_.size() && (sb < step || j == done)) sb += cls_[(size_t) lay_[(size_t) fill_[j++].first].cls].pages * PAGE;
        // Stop stepped refill before driving macOS / WindowServer back into IOGPU OOM (#11259).
        if (grow && !grow(sb)) { stopped = true; break; }
        std::vector<size_t> order(j - done);
        for (size_t k = 0; k < order.size(); ++k) order[k] = done + k;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto& x = fill_[a]; const auto& y = fill_[b];
            return lay_[(size_t) x.first].g + (uint64_t) x.second * lay_[(size_t) x.first].gs <
                   lay_[(size_t) y.first].g + (uint64_t) y.second * lay_[(size_t) y.first].gs;
        });
        {
            std::lock_guard<std::mutex> g(mu_);
            for (size_t i : order) {
                const int s = victim(lay_[(size_t) fill_[i].first].cls);
                if (s < 0) continue;
                submit(s, fill_[i].first, fill_[i].second, true);
                slot_of[i] = s;
            }
        }
        cv_.notify_all();
        {
            std::unique_lock<std::mutex> g(mu_);
            done_cv_.wait(g, [&] { return outstanding_ == 0; });
        }
        done = j;
    }
    {
        std::unique_lock<std::mutex> g(mu_);
        for (size_t i = done; i-- > 0;)   // the LRU order = the rank order (best at the front)
            if (slot_of[i] >= 0) lru_front(slot_of[i]);
    }
    // not wired again: the wiring keeps an idle arena out of the compressor, and with the idle release an idle arena
    // is given back instead (mlock of 20 GB costs ~1.6 s here, half of the refill)
    released_ = false;
    const double s = (now_ms() - t0) / 1e3;
    std::fprintf(stderr, "strata metal stream: resume: the arena refilled (%.1f GB from the SSD%s) in %.2f s\n",
                 (bytes_read_.load() - b0) / 1e9, stopped ? ", stopped early at macOS memory reserve" : "", s);
    return true;
}

// chunk k wrapped and resident, its address in the table (live), or out of the set encoders mark used and
// released, its table entry chunk 0's (no smap value points into it) and chunk() serving chunk 0 for it
void ExpertStream::set_chunk(int k, bool live) {
    uint64_t* tab = table_.as<uint64_t>();
    if (live) {
        chunks_[(size_t) k] = cx_->wrap(parked_mem_[(size_t) k].first, parked_mem_[(size_t) k].second);
        cx_->keep_resident(chunks_[(size_t) k], true);
        tab[k] = cx_->gpu_address(chunks_[(size_t) k]);
    } else {
        cx_->keep_resident(chunks_[(size_t) k], false);
        cx_->free(chunks_[(size_t) k]);
        chunks_[(size_t) k] = chunks_[0];
        tab[k] = tab[0];
    }
}

uint64_t ExpertStream::shed_top(int floor) {
    if (floor < 0 || live_bufs_ <= floor) return 0;
    const int top = live_bufs_ - 1;
    const double t0 = now_ms();
    uint64_t freed = 0;
    {
        std::unique_lock<std::mutex> g(mu_);
        drop_queued();   // read-ahead and fill
        done_cv_.wait(g, [&] { return outstanding_ == 0; });
        uint32_t* sm = smap_.as<uint32_t>();
        for (size_t c = 0; c < cls_.size(); ++c)
            for (int s = cls_[c].tail; s >= 0;) {   // coldest first
                const int up = slots_[(size_t) s].prev;
                if (buf_of(s) == top) {
                    Slot& x = slots_[(size_t) s];
                    shed_.push_back({s, x.layer, x.e});
                    if (x.layer >= 0) {
                        const int key = x.layer * NE + x.e;
                        where_[(size_t) key] = -1;
                        sm[key] = 0xFFFFFFFFu;
                    }
                    x.layer = x.e = -1;
                    x.pre = false;
                    lru_unlink(s);
                    freed += cls_[(size_t) cls_of(s)].pages * PAGE;
                }
                s = up;
            }
    }
    void* p = parked_mem_[(size_t) top].first;
    const size_t sz = parked_mem_[(size_t) top].second;
    set_chunk(top, false);
    if (wired_) munlock(p, sz);
    if (mmap(p, sz, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) {
        std::fprintf(stderr, "strata metal stream: cannot replace a tier's pages\n");
        std::exit(6);
    }
    live_bufs_ = top;
    shed_bytes_ += freed;
    arena_live_ -= freed;
    std::fprintf(stderr, "strata metal stream: %.0f shrink: tier %d, %.1f GB, back to macOS in %.0f ms; the arena runs at %.1f GB "
                         "(%.1f GB shed)\n", (double) time(nullptr), top, freed / 1e9, now_ms() - t0, arena_live_ / 1e9, shed_bytes_ / 1e9);
    return freed;
}

uint64_t ExpertStream::shrink(uint64_t bytes) {
    if (chunks_.empty() || bytes == 0) return 0;
    drop_bg();
    if (extra0_ >= 0 && live_bufs_ > extra0_) {   // a tiered arena gives its top tier back first, whole
        const uint64_t f = shed_top(extra0_);
        return f >= bytes ? f : f + shrink(bytes - f);
    }
    const double t0 = now_ms();
    const size_t first = shed_.size();
    uint64_t freed = 0;
    {
        std::unique_lock<std::mutex> g(mu_);
        drop_queued();   // read-ahead and fill
        done_cv_.wait(g, [&] { return outstanding_ == 0; });
        std::vector<uint8_t> region((size_t) slots_.size(), 0);
        for (int s : region_slots_) region[(size_t) s] = 1;
        uint64_t live = 0;
        std::vector<int> n((size_t) cls_.size(), 0);
        for (size_t c = 0; c < cls_.size(); ++c)
            for (int s = cls_[c].head; s >= 0; s = slots_[(size_t) s].next) { live += cls_[c].pages * PAGE; ++n[c]; }
        uint32_t* sm = smap_.as<uint32_t>();
        for (size_t c = 0; c < cls_.size() && live > 0; ++c) {
            const uint64_t sb = cls_[c].pages * PAGE;
            const uint64_t share = (uint64_t) ((double) bytes * (double) n[c] * (double) sb / (double) live);
            uint64_t taken = 0;
            for (int s = cls_[c].tail; s >= 0 && taken < share && n[c] > min_slots_ + (int) region_slots_.size();) {
                const int up = slots_[(size_t) s].prev;
                if (!region[(size_t) s]) {
                    Slot& x = slots_[(size_t) s];
                    shed_.push_back({s, x.layer, x.e});
                    if (x.layer >= 0) {
                        const int key = x.layer * NE + x.e;
                        where_[(size_t) key] = -1;
                        sm[key] = 0xFFFFFFFFu;
                    }
                    x.layer = x.e = -1;
                    x.pre = false;
                    lru_unlink(s);
                    taken += sb;
                    --n[c];
                }
                s = up;
            }
        }
    }
    for (size_t i = first; i < shed_.size(); ++i) {
        uint8_t* p = host_[(size_t) shed_[i].slot];
        const size_t sz = cls_[(size_t) cls_of(shed_[i].slot)].pages * PAGE;
        if (wired_) munlock(p, sz);
        madvise(p, sz, MADV_FREE_REUSABLE);
        freed += sz;
    }
    if (freed == 0) return 0;   // at the floor
    shed_bytes_ += freed;
    arena_live_ -= freed;
    std::fprintf(stderr, "strata metal stream: %.0f shrink: %.1f GB back to macOS in %.0f ms; the arena runs at %.1f GB (%.1f GB shed)\n",
                 (double) time(nullptr), freed / 1e9, now_ms() - t0, arena_live_ / 1e9, shed_bytes_ / 1e9);
    return freed;
}

// a full arena after its shed slots came back: the experts a miss pushed out while it was smaller go
// into the slots left empty (one empty slot per missing expert), so complete() holds again
void ExpertStream::fill_missing() {
    if (!full_) return;
    const double t0 = now_ms();
    std::vector<std::vector<int>> empty(cls_.size());
    for (size_t c = 0; c < cls_.size(); ++c)
        for (int s = cls_[c].head; s >= 0; s = slots_[(size_t) s].next)
            if (slots_[(size_t) s].layer < 0 && slots_[(size_t) s].state.load() == 0) empty[c].push_back(s);
    int n = 0, left = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (int l = 0; l < nl_; ++l)
            for (int e = 0; e < ne_; ++e)
                if (where_[(size_t) (l * NE + e)] < 0) {
                    auto& v = empty[(size_t) lay_[(size_t) l].cls];
                    if (v.empty()) { ++left; continue; }
                    submit(v.back(), l, e, true);
                    v.pop_back();
                    ++n;
                }
    }
    cv_.notify_all();
    {
        std::unique_lock<std::mutex> g(mu_);
        done_cv_.wait(g, [&] { return outstanding_ == 0; });
    }
    missing_ = left;
    if (n || left)
        std::fprintf(stderr, "strata metal stream: full arena: %d experts read back in %.0f ms%s\n", n, now_ms() - t0,
                     left ? " (some still missing: no empty slot)" : "; complete");
}

void ExpertStream::drop_queued() {
    std::vector<int> drop;
    for (auto* q : {&pre_q_, &fill_q_})
        for (const Job& j : *q)
            if (slots_[(size_t) j.slot].state.load() == 1 && std::find(drop.begin(), drop.end(), j.slot) == drop.end())
                drop.push_back(j.slot);
    for (int s : drop) cancel_slot(s);
}

// Per size class, the lowest layers held whole while the class's live slots hold every expert of
// them plus a pool for its other layers; a held layer's missing experts are read at the lowest priority, at most 256
// per call (a shrink or an idle grow waits for what is queued)
void ExpertStream::hold() {
    if (!held_on_ || chunks_.empty() || released_ || fake_) return;
    std::lock_guard<std::mutex> g(mu_);
    std::vector<int> live(cls_.size(), 0), nl(cls_.size(), 0);
    for (size_t c = 0; c < cls_.size(); ++c)
        for (int s = cls_[c].head; s >= 0; s = slots_[(size_t) s].next)
            if (slots_[(size_t) s].state.load() != 3) ++live[c];
    for (int l = 0; l < nl_; ++l) ++nl[(size_t) lay_[(size_t) l].cls];
    const int keep = min_slots_ + (int) region_slots_.size();
    std::fill(hold_.begin(), hold_.end(), 0);
    int held = 0;
    for (size_t c = 0; c < cls_.size(); ++c) {
        auto pool = [&](int m) { return m == 0 ? 0 : std::max(keep, (int) std::ceil(held_pool_ * ne_ * m)); };
        int k = nl[c];
        while (k > 0 && ne_ * k + pool(nl[c] - k) > live[c]) --k;
        for (int l = 0; l < nl_ && k > 0; ++l)
            if (lay_[(size_t) l].cls == (int) c) { hold_[(size_t) l] = 1; --k; ++held; }
    }
    int queued = 0, whole = 0;
    for (int l = 0; l < nl_; ++l) {
        skip_[(size_t) l] = 0;
        if (!hold_[(size_t) l]) continue;
        bool all = true;
        for (int e = 0; e < ne_; ++e) {
            const int s = where_[(size_t) (l * NE + e)];
            if (s >= 0) { if (slots_[(size_t) s].state.load() != 0) all = false; continue; }
            all = false;
            if (queued >= 256) continue;
            const int v = victim(lay_[(size_t) l].cls);
            if (v < 0) continue;
            submit(v, l, e, false, true);
            lru_front(v);
            ++queued;
        }
        skip_[(size_t) l] = all;
        whole += all;
    }
    if (queued) cv_.notify_all();
    if (held != held_n_ || (whole != skip_n_ && (whole == held || whole == 0))) {
        std::fprintf(stderr, "strata metal stream: %.0f layers held whole: %d of %d chosen, %d complete (no host turn there)\n",
                     (double) time(nullptr), held, nl_, whole);
        held_n_ = held;
        skip_n_ = whole;
    }
}

uint64_t ExpertStream::shed_resident() const {
    // one mincore per run of adjacent shed slots (one per slot paid ~20 us of call each: ~85 ms with a
    // few thousand shed). A parked tier's pages were replaced when it was shed (shed_top, drop_bg) and only the
    // background read touches them, and the slots it fills are not reclaimable: both are skipped
    std::vector<std::pair<uint8_t*, size_t>> runs;
    for (const Gone& x : shed_)
        if (buf_of(x.slot) < live_bufs_ && (bg_mark_.empty() || !bg_mark_[(size_t) x.slot]))
            runs.push_back({host_[(size_t) x.slot], cls_[(size_t) cls_of(x.slot)].pages * PAGE});
    std::sort(runs.begin(), runs.end());
    uint64_t n = 0;
    std::vector<char> v;
    for (size_t i = 0; i < runs.size();) {
        uint8_t* p = runs[i].first;
        size_t len = runs[i].second;
        for (++i; i < runs.size() && runs[i].first == p + len; ++i) len += runs[i].second;
        v.resize(len / PAGE);   // PAGE = 16 KiB, the system page; slots are whole pages
        if (mincore(p, len, v.data()) != 0) continue;
        for (char c : v) n += (c & MINCORE_INCORE) ? PAGE : 0;
    }
    return n;
}

uint64_t ExpertStream::shed_prompt_band() {
    if (core0_ < 0 || live_bufs_ > extra0_) return 0;
    drop_bg();
    uint64_t freed = 0;
    while (live_bufs_ > core0_) freed += shed_top(core0_);
    return freed;
}

uint64_t ExpertStream::prompt_band_back() {
    if (core0_ < 0 || live_bufs_ >= extra0_) return 0;
    uint64_t bytes = 0;
    for (const Gone& x : shed_) if (buf_of(x.slot) < extra0_) bytes += cls_[(size_t) cls_of(x.slot)].pages * PAGE;
    return grow(bytes);
}

ExpertStream::GrowPlan ExpertStream::plan_grow(uint64_t bytes) const {
    GrowPlan p;
    p.live = live_bufs_;
    // the slots shed within the live buffers first, then parked tiers, the lowest first, each whole but the last
    std::vector<Gone> keep;
    for (size_t i = shed_.size(); i-- > 0;) {
        const Gone& x = shed_[i];
        const uint64_t sz = cls_[(size_t) cls_of(x.slot)].pages * PAGE;
        if (buf_of(x.slot) >= live_bufs_ || p.got + sz > bytes) { keep.push_back(x); continue; }
        p.got += sz;
        p.back.push_back(x);
    }
    while (p.live < (int) chunks_.size()) {
        uint64_t tb = 0;
        for (const Gone& x : keep) if (buf_of(x.slot) == p.live) tb += cls_[(size_t) cls_of(x.slot)].pages * PAGE;
        // a tier larger than the room comes back in part, its hottest slots; the rest stay shed
        // inside the live buffer and return slot by slot (above) as memory frees
        const bool part = p.got + tb > bytes;
        if (part && bytes - p.got < (512ull << 20)) break;
        std::vector<Gone> rest;
        for (const Gone& x : keep) {   // hottest first
            const uint64_t sz = cls_[(size_t) cls_of(x.slot)].pages * PAGE;
            if (buf_of(x.slot) == p.live && p.got + sz <= bytes) { p.back.push_back(x); p.got += sz; }
            else rest.push_back(x);
        }
        keep.swap(rest);
        ++p.live;
        if (part) break;
    }
    p.keep.assign(keep.rbegin(), keep.rend());
    return p;
}

uint64_t ExpertStream::grow(uint64_t bytes) {
    if (bg_.joinable()) return grow_commit();   // one started during a request lands first
    if (shed_.empty() || bytes < (512ull << 20)) return 0;
    const double t0 = now_ms();
    const uint64_t b0 = bytes_read_.load();
    GrowPlan p = plan_grow(bytes);
    if (p.back.empty() && p.live == live_bufs_) return 0;
    std::vector<Gone> order = p.back;   // read in file order
    std::sort(order.begin(), order.end(), [&](const Gone& a, const Gone& b) {
        if ((a.layer < 0) != (b.layer < 0)) return a.layer >= 0;
        if (a.layer < 0) return false;
        return lay_[(size_t) a.layer].g + (uint64_t) a.e * lay_[(size_t) a.layer].gs <
               lay_[(size_t) b.layer].g + (uint64_t) b.e * lay_[(size_t) b.layer].gs;
    });
    {
        std::lock_guard<std::mutex> g(mu_);
        for (const Gone& x : order) {
            madvise(host_[(size_t) x.slot], cls_[(size_t) cls_of(x.slot)].pages * PAGE, MADV_FREE_REUSE);
            if (x.layer >= 0 && where_[(size_t) (x.layer * NE + x.e)] < 0) submit(x.slot, x.layer, x.e, true);
        }
    }
    cv_.notify_all();
    {
        std::unique_lock<std::mutex> g(mu_);
        done_cv_.wait(g, [&] { return outstanding_ == 0; });
    }
    const double tr = now_ms();
    if (wired_)
        for (const Gone& x : p.back) mlock(host_[(size_t) x.slot], cls_[(size_t) cls_of(x.slot)].pages * PAGE);
    return apply_grow(p, t0, b0, tr, now_ms(), false);
}

// the plan's tiers wrapped live, its slots back in the LRU; an expert read into a slot (the background read) and in no
// other slot is published (where_, smap). Only where nothing on the GPU is in flight: between requests, or at a token
// boundary
// b0: the byte count at t0 (bg: the bytes the background read took; the decode's own misses share the count)
uint64_t ExpertStream::apply_grow(GrowPlan& p, double t0, uint64_t b0, double t_read, double t_wired, bool bg) {
    const double tc = now_ms();
    for (int k = live_bufs_; k < p.live; ++k) set_chunk(k, true);
    live_bufs_ = p.live;
    shed_.swap(p.keep);
    {
        std::lock_guard<std::mutex> g(mu_);
        uint32_t* sm = smap_.as<uint32_t>();
        for (const Gone& x : p.back) {   // hottest first: the coldest ends at the back
            if (x.layer >= 0 && where_[(size_t) (x.layer * NE + x.e)] < 0) {
                Slot& s = slots_[(size_t) x.slot];
                s.layer = (int16_t) x.layer;
                s.e = (int16_t) x.e;
                s.pre = false;
                s.state = 0;
                where_[(size_t) (x.layer * NE + x.e)] = x.slot;
                sm[x.layer * NE + x.e] = code_[(size_t) x.slot];
            }
            lru_back(x.slot);
        }
    }
    shed_bytes_ -= p.got;
    arena_live_ += p.got;
    if (shed_.empty()) fill_missing();
    if (bg)
        std::fprintf(stderr, "strata metal stream: %.0f grow during a request: %.1f GB back into the arena (%.1f GB read beside the "
                     "decode in %.0f ms, wired in %.0f ms; committed at a token boundary in %.0f ms); the arena runs at %.1f GB "
                     "(%.1f GB shed)\n", (double) time(nullptr), p.got / 1e9, b0 / 1e9, t_read - t0,
                     t_wired - t_read, now_ms() - tc, arena_live_ / 1e9, shed_bytes_ / 1e9);
    else
        std::fprintf(stderr, "strata metal stream: %.0f grow: %.1f GB back into the arena (%.1f GB read in %.0f ms, wired in %.0f ms); "
                     "the arena runs at %.1f GB (%.1f GB shed)\n", (double) time(nullptr), p.got / 1e9, (bytes_read_.load() - b0) / 1e9,
                     t_read - t0, t_wired - t_read, arena_live_ / 1e9, shed_bytes_ / 1e9);
    const uint64_t got = p.got;
    p = GrowPlan{};
    return got;
}

bool ExpertStream::grow_start(uint64_t bytes) {
    if (bg_.joinable() || released_ || shed_.empty() || bytes < (512ull << 20)) return false;
    bg_plan_ = plan_grow(bytes);
    if (bg_plan_.back.empty()) { bg_plan_ = GrowPlan{}; return false; }   // a tier with nothing to read: the next idle grow
    bg_t0_ = now_ms();
    bg_bytes_ = 0;
    bg_mark_.assign(slots_.size(), 0);
    for (const Gone& x : bg_plan_.back) bg_mark_[(size_t) x.slot] = 1;
    std::vector<Gone> order = bg_plan_.back;
    std::sort(order.begin(), order.end(), [&](const Gone& a, const Gone& b) {
        if ((a.layer < 0) != (b.layer < 0)) return a.layer >= 0;
        if (a.layer < 0) return false;
        return lay_[(size_t) a.layer].g + (uint64_t) a.e * lay_[(size_t) a.layer].gs <
               lay_[(size_t) b.layer].g + (uint64_t) b.e * lay_[(size_t) b.layer].gs;
    });
    bg_done_ = false;
    bg_stop_ = false;
    std::fprintf(stderr, "strata metal stream: %.0f grow during a request: reading %.1f GB beside the decode (the arena runs at "
                 "%.1f GB)\n", (double) time(nullptr), bg_plan_.got / 1e9, arena_live_ / 1e9);
    // one thread: the decode's own misses share the SSD (read_part touches only the slot's memory and the byte count)
    bg_ = std::thread([this, order = std::move(order)] {
        const int parts = cfd_ >= 0 ? split_ : 3 * split_;
        for (const Gone& x : order) {
            if (bg_stop_.load()) break;
            madvise(host_[(size_t) x.slot], cls_[(size_t) cls_of(x.slot)].pages * PAGE, MADV_FREE_REUSE);
            if (x.layer >= 0) {
                for (int k = 0; k < parts; ++k) read_part(x.slot, x.layer, x.e, k);
                const Lay& y = lay_[(size_t) x.layer];
                bg_bytes_ += y.gs + y.us + y.ds;
            }
        }
        bg_tr_ = now_ms();
        if (wired_ && !bg_stop_.load())
            for (const Gone& x : order) mlock(host_[(size_t) x.slot], cls_[(size_t) cls_of(x.slot)].pages * PAGE);
        bg_tw_ = now_ms();
        bg_done_ = true;
    });
    return true;
}

uint64_t ExpertStream::grow_commit() {
    if (!bg_.joinable() || !bg_done_.load()) return 0;
    bg_.join();
    bg_mark_.clear();
    return apply_grow(bg_plan_, bg_t0_, bg_bytes_, bg_tr_, bg_tw_, true);
}

// a shrink while a background read runs: it stops, and the slots it filled are given back as shed slots are
void ExpertStream::drop_bg() {
    if (!bg_.joinable()) return;
    bg_stop_ = true;
    bg_.join();
    for (const Gone& x : bg_plan_.back) {
        uint8_t* h = host_[(size_t) x.slot];
        const size_t sz = cls_[(size_t) cls_of(x.slot)].pages * PAGE;
        if (wired_) munlock(h, sz);
        if (buf_of(x.slot) < live_bufs_) madvise(h, sz, MADV_FREE_REUSABLE);
        else if (mmap(h, sz, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) {   // as shed_top
            std::fprintf(stderr, "strata metal stream: cannot replace a tier's pages\n");
            std::exit(6);
        }
    }
    std::fprintf(stderr, "strata metal stream: %.0f grow during a request: dropped (%.1f GB not committed: the arena shrinks)\n",
                 (double) time(nullptr), bg_plan_.got / 1e9);
    bg_plan_ = GrowPlan{};
    bg_mark_.clear();
}

bool ExpertStream::resize_arena(mtl::Context& cx, uint64_t target_bytes, ResizeStats* stats) {
    if (!ready() || !balance_on_ || chunks_.empty() || arena_max_bytes_ <= arena_floor_bytes_) return false;
    const double t0 = now_ms();
    bool wake_refill = false;
    ResizeStats st_out;
    {
        std::unique_lock<std::mutex> g(mu_);
        if (region_held_) return false;

        // Quiesce all in-flight I/O (read-ahead + held-layer fills) before altering slot residency or re-wrapping buffers.
        refill_pending_.clear();
        drop_queued();
        done_cv_.wait(g, [&] { return outstanding_ == 0; });
        std::fill(hold_.begin(), hold_.end(), 0);
        std::fill(skip_.begin(), skip_.end(), 0);
        held_n_ = skip_n_ = 0;

        const uint64_t target = std::clamp(target_bytes, arena_floor_bytes_, arena_max_bytes_);
        std::vector<uint64_t> new_live(chunks_.size(), 0);
        uint64_t rem = target;
        for (size_t ci = 0; ci < chunks_.size(); ++ci) {
            const uint64_t take = (std::min(rem, chunk_cap_[ci]) / PAGE) * PAGE;
            new_live[ci] = take;
            rem -= take;
        }
        std::vector<uint64_t> cpre(chunks_.size(), 0);
        for (size_t ci = 1; ci < chunks_.size(); ++ci) cpre[ci] = cpre[ci - 1] + chunk_cap_[ci - 1];
        for (int s : region_slots_) {
            const SlotPhys& p = phys_[(size_t) s];
            new_live[(size_t) p.chunk] = std::max(new_live[(size_t) p.chunk], p.off + p.bytes);
        }
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (retired_[s]) continue;
            const SlotPhys& p = phys_[s];
            if (cpre[(size_t) p.chunk] + p.off + p.bytes <= arena_floor_bytes_) {
                new_live[(size_t) p.chunk] = std::max(new_live[(size_t) p.chunk], p.off + p.bytes);
            }
        }
        for (size_t ci = 0; ci < chunks_.size(); ++ci) {
            new_live[ci] = std::min(chunk_cap_[ci], std::max<uint64_t>(PAGE, (new_live[ci] / PAGE) * PAGE));
        }

        uint64_t old_wrapped = 0, new_wrapped = 0;
        for (size_t ci = 0; ci < chunks_.size(); ++ci) {
            old_wrapped += chunk_live_[ci];
            new_wrapped += new_live[ci];
        }
        std::vector<uint8_t> want_park(slots_.size(), 0);
        int delta_slots = 0;
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (retired_[s]) continue;
            const SlotPhys& p = phys_[s];
            const bool out = (p.off + p.bytes) > new_live[(size_t) p.chunk];
            want_park[s] = out ? 1 : 0;
            if (out && !parked_[s]) --delta_slots;
            else if (!out && parked_[s]) ++delta_slots;
        }
        if (delta_slots == 0 && old_wrapped == new_wrapped) return false;

        st_out.old_bytes = arena_live_;
        st_out.old_wrapped = old_wrapped;
        uint32_t* sm = smap_.as<uint32_t>();

        // 1. Shrink path: warm-migrate hot experts out of leaving slots into cold kept slots, then park & release pages.
        if (delta_slots < 0) {
            full_ = false;
            for (size_t c = 0; c < cls_.size(); ++c) {
                Cls& k = cls_[c];
                bool any_leaving = false;
                for (int s = k.base; s < k.base + k.n; ++s) {
                    if (!retired_[(size_t) s] && !parked_[(size_t) s] && want_park[(size_t) s]) {
                        any_leaving = true;
                        break;
                    }
                }
                if (!any_leaving) continue;

                std::vector<int> lru_seq;
                std::vector<int> lru_pos((size_t) k.n, -1);
                for (int s = k.head; s >= 0; s = slots_[(size_t) s].next) {
                    lru_pos[(size_t) (s - k.base)] = (int) lru_seq.size();
                    lru_seq.push_back(s);
                }
                std::vector<int> leaving_hot, kept_cold;
                for (int s : lru_seq) if (want_park[(size_t) s]) leaving_hot.push_back(s);
                for (auto it = lru_seq.rbegin(); it != lru_seq.rend(); ++it) if (!want_park[(size_t) *it]) kept_cold.push_back(*it);

                std::vector<int> final_rank((size_t) k.n, 1 << 29);
                for (int s : lru_seq) if (!want_park[(size_t) s]) final_rank[(size_t) (s - k.base)] = lru_pos[(size_t) (s - k.base)];

                size_t ki = 0;
                const uint64_t slot_b = k.pages * PAGE;
                for (int s_out : leaving_hot) {
                    Slot& xo = slots_[(size_t) s_out];
                    const int r_out = lru_pos[(size_t) (s_out - k.base)];
                    if (xo.layer >= 0 && ki < kept_cold.size()) {
                        const int s_in = kept_cold[ki];
                        Slot& xi = slots_[(size_t) s_in];
                        const int r_in = lru_pos[(size_t) (s_in - k.base)];
                        if (xi.layer < 0 || r_out < r_in) {
                            ++ki;
                            if (xi.layer >= 0) {
                                const int old_key = xi.layer * NE + xi.e;
                                where_[(size_t) old_key] = -1;
                                sm[old_key] = 0xFFFFFFFFu;
                            }
                            std::memcpy(host_[(size_t) s_in], host_[(size_t) s_out], (size_t) slot_b);
                            const int key = xo.layer * NE + xo.e;
                            xi.layer = xo.layer;
                            xi.e = xo.e;
                            xi.pre = false;
                            xi.state = 0;
                            where_[(size_t) key] = s_in;
                            sm[key] = code_[(size_t) s_in];
                            final_rank[(size_t) (s_in - k.base)] = r_out;
                            xo.layer = xo.e = -1;
                            xo.pre = false;
                            ++st_out.migrated;
                            continue;
                        }
                    }
                    if (xo.layer >= 0) {
                        const int key = xo.layer * NE + xo.e;
                        where_[(size_t) key] = -1;
                        sm[key] = 0xFFFFFFFFu;
                        xo.layer = xo.e = -1;
                        xo.pre = false;
                    }
                }

                std::vector<int> kept_all;
                kept_all.reserve(lru_seq.size());
                for (int s = k.base; s < k.base + k.n; ++s) {
                    if (retired_[(size_t) s]) continue;
                    if (want_park[(size_t) s]) {
                        parked_[(size_t) s] = 1;
                        slots_[(size_t) s].prev = slots_[(size_t) s].next = -1;
                    } else if (!parked_[(size_t) s]) {
                        kept_all.push_back(s);
                    }
                }
                std::sort(kept_all.begin(), kept_all.end(), [&](int a, int b) {
                    return final_rank[(size_t) (a - k.base)] < final_rank[(size_t) (b - k.base)];
                });
                k.head = kept_all.empty() ? -1 : kept_all.front();
                k.tail = kept_all.empty() ? -1 : kept_all.back();
                for (size_t i = 0; i < kept_all.size(); ++i) {
                    Slot& xs = slots_[(size_t) kept_all[i]];
                    xs.prev = i == 0 ? -1 : kept_all[i - 1];
                    xs.next = i + 1 == kept_all.size() ? -1 : kept_all[i + 1];
                }
            }
        }

        // 2. Re-wrap changed chunks, decommit tail pages via MAP_FIXED on shrink, and refresh table_ GPU addresses.
        uint64_t* tab = table_.as<uint64_t>();
        for (size_t ci = 0; ci < chunks_.size(); ++ci) {
            if (new_live[ci] == chunk_live_[ci]) continue;
            uint8_t* base_ptr = chunk_base_[ci];
            const uint64_t old_b = chunk_live_[ci];
            const uint64_t new_b = new_live[ci];
            cx.keep_resident(chunks_[ci], false);
            cx.free(chunks_[ci]);
            if (new_b < old_b) {
                if (wired_) munlock(base_ptr + new_b, (size_t) (old_b - new_b));
                void* m = mmap(base_ptr + new_b, (size_t) (old_b - new_b),
                               PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0);
                if (m != base_ptr + new_b) {
                    std::fprintf(stderr, "strata metal stream: MAP_FIXED decommit failed on chunk %zu\n", ci);
                }
            }
            chunks_[ci] = cx.wrap(base_ptr, (size_t) new_b);
            cx.keep_resident(chunks_[ci], true);
            tab[ci] = cx.gpu_address(chunks_[ci]);
            chunk_live_[ci] = new_b;
        }

        // 3. Grow path: unpark newly re-exposed slots and enqueue top-ranked missing experts for lazy idle refill.
        if (delta_slots > 0) {
            int unparked = 0;
            for (size_t s = 0; s < slots_.size(); ++s) {
                if (retired_[s]) continue;
                if (parked_[s] && !want_park[s]) {
                    parked_[s] = 0;
                    Slot& xs = slots_[s];
                    xs.layer = xs.e = -1;
                    xs.state = 0;
                    xs.pre = false;
                    lru_back((int) s);
                    ++unparked;
                }
            }
            if (unparked > 0 && env_int("STRATA_METAL_REGION_REFILL", 1) != 0 && !loaded_rank_.empty()) {
                int queued = 0;
                for (const auto& p : loaded_rank_) {
                    if (p.first < 0 || p.first >= nl_ || p.second < 0 || p.second >= ne_) continue;
                    if (where_[(size_t) (p.first * NE + p.second)] >= 0) continue;
                    refill_pending_.push_back(p);
                    if (++queued >= unparked) break;
                }
                if (queued > 0 && refill_allowed_.load(std::memory_order_relaxed)) wake_refill = true;
            }
        }

        uint64_t live_b = 0;
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (!retired_[s] && !parked_[s]) live_b += phys_[s].bytes;
        }
        arena_live_ = live_b;
        st_out.new_bytes = arena_live_;
        st_out.new_wrapped = new_wrapped;
        st_out.slots_delta = delta_slots;
        st_out.elapsed_ms = now_ms() - t0;
        if (env_int("STRATA_METAL_BALANCE_CHECK", 0) != 0) {
            const std::string inv = check_invariants();
            if (!inv.empty()) {
                std::fprintf(stderr, "strata metal balance: INVARIANT VIOLATION after resize: %s\n", inv.c_str());
                std::abort();
            }
        }
    }
    if (wake_refill) cv_.notify_one();
    if (stats) *stats = st_out;
    return true;
}

void ExpertStream::reset_stats() {
    lookups_ = hits_ = pre_hits_ = late_ = misses_ = pre_issued_ = pre_cancel_ = windows_ = 0;
    d_bytes_ = m_bytes_ = dr_bytes_ = refill_bytes_ = 0;
    refilled_ = 0;
    p_lookups_ = p_hits_ = p_pre_ = p_misses_ = p_streamed_ = p_chunks_ = 0;
    p_wait_ms_ = p_host_ms_ = 0;
    bytes_read_ = 0;
    reads_ = 0;
    wait_ms_ = host_ms_ = 0;
    miss_wait_ms_ = late_wait_ms_ = 0;
    miss_cuts_ = late_cuts_ = 0;
}

// The arena's structural invariants, as the stress test asserts them between windows (the failure it looks for is a
// slot the GPU is reading being written by a read-ahead, and every way that can happen shows up as one of these
// broken).  Quiescent only: with a read in flight `where_` already points at a slot whose smap entry is deliberately
// still the old one (publish-after-I/O), so this would report that as a mismatch.
std::string ExpertStream::check_invariants() const {
    if (!ready()) return {};
    const uint32_t* sm = smap_.as<uint32_t>();
    std::vector<int> seen((size_t) slots_.size(), -1);
    for (int l = 0; l < nl_; ++l)
        for (int e = 0; e < ne_; ++e) {
            const size_t key = (size_t) l * NE + (size_t) e;
            const int s = where_[key];
            if (s < 0) {
                if (sm[key] != 0xFFFFFFFFu)
                    return "smap(" + std::to_string(l) + "," + std::to_string(e) + ") names a slot where_ does not";
                continue;
            }
            if (s >= (int) slots_.size()) return "where_ points outside the arena";
            if (seen[(size_t) s] >= 0)
                return "slot " + std::to_string(s) + " is claimed by two experts";
            seen[(size_t) s] = (int) key;
            const Slot& x = slots_[(size_t) s];
            if (x.layer != (int16_t) l || x.e != (int16_t) e)
                return "slot " + std::to_string(s) + " holds (" + std::to_string(x.layer) + "," +
                       std::to_string(x.e) + "), not the (" + std::to_string(l) + "," + std::to_string(e) +
                       ") where_ says";
            if (x.state.load() != 0) return "a read is still in flight: check_invariants needs a quiescent arena";
            if (sm[key] != code_[(size_t) s])
                return "smap(" + std::to_string(l) + "," + std::to_string(e) + ") is not slot " +
                       std::to_string(s) + "'s code";
            if (cls_of(s) != lay_[(size_t) l].cls)
                return "slot " + std::to_string(s) + " is in the wrong size class for ordinal " + std::to_string(l);
        }
    for (int c = 0; c < (int) cls_.size(); ++c) {   // the LRU of each class: a list, no cycle, only its own slots
        const Cls& k = cls_[(size_t) c];
        int n = 0, prev = -1;
        for (int s = k.head; s >= 0; s = slots_[(size_t) s].next) {
            if (slots_[(size_t) s].prev != prev) return "the LRU of class " + std::to_string(c) + " is not doubly linked";
            if (cls_of(s) != c) return "a slot of another class is in the LRU of class " + std::to_string(c);
            if (retired_[(size_t) s] || (!parked_.empty() && parked_[(size_t) s]))
                return "a retired/parked slot " + std::to_string(s) + " is still in the LRU of class " + std::to_string(c);
            prev = s;
            if (++n > k.n) return "the LRU of class " + std::to_string(c) + " has a cycle";
        }
        if (prev != k.tail) return "the tail of class " + std::to_string(c) + " is not the last slot of its LRU";
    }
    return {};
}

bool ExpertStream::save_profile(const std::string& path, bool replace) {
    if (path.empty() || !ready() || nl_ <= 0 || ne_ <= 0 || heat_.size() != (size_t) nl_ * (size_t) ne_) return false;
    uint64_t session_tot = 0;
    for (uint64_t c : heat_) session_tot += c;
    if (session_tot == 0) return false;

    const size_t total = (size_t) nl_ * (size_t) ne_;
    std::vector<uint64_t> merged(total, 0);
    const std::string cnt_path = path + ".counts";
    if (!replace) {
        if (FILE* cf = std::fopen(cnt_path.c_str(), "rb")) {
            char m[4];
            uint32_t h[3] = {};
            if (std::fread(m, 1, 4, cf) == 4 && std::memcmp(m, "STHC", 4) == 0 &&
                std::fread(h, 4, 3, cf) == 3 && h[0] == 1 && h[1] == (uint32_t) nl_ && h[2] == (uint32_t) ne_) {
                std::vector<uint64_t> prev(total, 0);
                if (std::fread(prev.data(), sizeof(uint64_t), total, cf) == total) {
                    // Mild 0.99 decay for online merging so recent workloads gradually adapt without forgetting history.
                    for (size_t i = 0; i < total; ++i) merged[i] = (prev[i] * 99ull) / 100ull;
                }
            }
            std::fclose(cf);
        }
    }
    for (size_t i = 0; i < total; ++i) merged[i] += heat_[i];

    // Write companion counts file atomically.
    {
        const std::string tmp_cnt = cnt_path + ".tmp";
        if (FILE* cf = std::fopen(tmp_cnt.c_str(), "wb")) {
            const uint32_t h[3] = {1u, (uint32_t) nl_, (uint32_t) ne_};
            bool ok = std::fwrite("STHC", 1, 4, cf) == 4 &&
                      std::fwrite(h, 4, 3, cf) == 3 &&
                      std::fwrite(merged.data(), sizeof(uint64_t), total, cf) == total;
            std::fclose(cf);
            if (ok) std::rename(tmp_cnt.c_str(), cnt_path.c_str());
            else std::remove(tmp_cnt.c_str());
        }
    }

    // Build tie-break rank from previously loaded profile, then layer-interleaved.
    std::vector<uint32_t> tie(total, (uint32_t) total);
    uint32_t tr = 0;
    for (const auto& p : loaded_rank_) {
        if (p.first >= 0 && p.first < nl_ && p.second >= 0 && p.second < ne_) {
            const size_t idx = (size_t) p.first * (size_t) ne_ + (size_t) p.second;
            if (tie[idx] == (uint32_t) total) tie[idx] = tr++;
        }
    }
    for (int e = 0; e < ne_; ++e) {
        for (int l = 0; l < nl_; ++l) {
            const size_t idx = (size_t) l * (size_t) ne_ + (size_t) e;
            if (tie[idx] == (uint32_t) total) tie[idx] = tr++;
        }
    }

    std::vector<size_t> order(total);
    for (size_t i = 0; i < total; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (merged[a] != merged[b]) return merged[a] > merged[b];
        return tie[a] < tie[b];
    });

    std::vector<uint16_t> pairs(total * 2);
    std::vector<int32_t> table(total, -1);
    size_t nonzero = 0;
    for (size_t slot = 0; slot < total; ++slot) {
        const size_t idx = order[slot];
        if (merged[idx] > 0) ++nonzero;
        const uint16_t l = (uint16_t) (idx / (size_t) ne_);
        const uint16_t e = (uint16_t) (idx % (size_t) ne_);
        pairs[slot * 2] = l;
        pairs[slot * 2 + 1] = e;
        table[idx] = (int32_t) slot;
    }

    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[5] = {1u, (uint32_t) nl_, (uint32_t) ne_, (uint32_t) total, (uint32_t) total};
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 &&
              std::fwrite(hdr, 4, 5, f) == 5 &&
              std::fwrite(pairs.data(), sizeof(uint16_t), pairs.size(), f) == pairs.size() &&
              std::fwrite(table.data(), sizeof(int32_t), table.size(), f) == table.size();
    std::fclose(f);
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    std::fill(heat_.begin(), heat_.end(), 0);
    std::fprintf(stderr, "strata metal stream: saved calibrated expert profile to %s (%zu/%zu active pairs, %llu decode hits this session)\n",
                 path.c_str(), nonzero, total, (unsigned long long) session_tot);
    return true;
}

void ExpertStream::report(FILE* f) const {
    if (!ready()) return;
    if (p_chunks_)
        std::fprintf(f, "expert stream prompts    %llu chunks: %llu distinct lookups (%.1f per layer), in the arena %.4f, streamed "
                        "ahead %.4f, missed %.4f; %llu streamed in; host %.1f ms per chunk, of it waiting %.1f ms\n",
                     (unsigned long long) p_chunks_, (unsigned long long) p_lookups_, p_lookups_ / (double) nl_ / p_chunks_,
                     p_hits_ / std::max(1.0, (double) p_lookups_), p_pre_ / std::max(1.0, (double) p_lookups_),
                     p_misses_ / std::max(1.0, (double) p_lookups_), (unsigned long long) p_streamed_, p_host_ms_ / p_chunks_,
                     p_wait_ms_ / p_chunks_);
    const double w = std::max<uint64_t>(1, windows_);
    std::fprintf(f,
                 "expert stream            %llu windows: %llu distinct lookups (%.1f per window), hits %.4f, read-ahead hits "
                 "%.4f (%llu of them late), misses %.4f (%.1f per window); read-aheads %llu (%.1f per window, %llu dropped); %.1f MB "
                 "read per window (%llu reads); host %.2f ms per window, of it waiting %.2f ms\n",
                 (unsigned long long) windows_, (unsigned long long) lookups_, lookups_ / w,
                 hits_ / std::max(1.0, (double) lookups_), pre_hits_ / std::max(1.0, (double) lookups_),
                 (unsigned long long) late_, misses_ / std::max(1.0, (double) lookups_), misses_ / w,
                 (unsigned long long) pre_issued_, pre_issued_ / w, (unsigned long long) pre_cancel_,
                 (bytes_read_.load() - 0) / 1e6 / w, (unsigned long long) reads_.load(), host_ms_ / w, wait_ms_ / w);
    if (windows_)
        std::fprintf(f, "expert stream wait       per window: %.2f ms at %.1f cuts with a demand miss, %.2f ms at %.1f cuts "
                        "waiting only for late read-aheads; host work besides waiting %.2f ms\n",
                     miss_wait_ms_ / w, miss_cuts_ / w, late_wait_ms_ / w, late_cuts_ / w, (host_ms_ - wait_ms_) / w);
    // The two numbers the arena is judged by: the BYTE hit rate, and the read-ahead's yield - how many of the
    // experts it fetched a window then asked for.  Both are 0 until a decode window has run.
    if (windows_)
        std::fprintf(f, "expert stream arena      byte hit rate %.4f with the read-ahead, %.4f for the arena alone "
                        "(%.2f GB demanded, %.2f GB the demand path missed, %.2f GB the SSD delivered FOR DECODE "
                        "= %.1f MB a window - THAT is the number a tok/s budget divides by the bandwidth; idle region "
                        "refill restored %llu slots / %.2f GB; the SSD moved %.2f GB in all); read-ahead yield "
                        "%.4f (%llu issued, %llu hit, %llu of those still in flight, %llu dropped before any read)\n",
                     byte_hit_rate(), arena_byte_hit_rate(), d_bytes_ / 1e9, m_bytes_ / 1e9, dr_bytes_ / 1e9,
                     dr_bytes_ / 1e6 / w, (unsigned long long) refilled_, refill_bytes_ / 1e9, bytes_read_.load() / 1e9,
                     pre_issued_ ? (double) pre_hits_ / (double) pre_issued_ : 0.0, (unsigned long long) pre_issued_,
                     (unsigned long long) pre_hits_, (unsigned long long) late_, (unsigned long long) pre_cancel_);
}

}  // namespace strata::metal_engine

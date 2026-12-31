// src/core/gguf_expert_source.cpp - see the header. Plain C++, no device code.
#include "strata/core/gguf_expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/sycl_queue.hpp"
#include "b60_layout_state.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include "strata/platform/posix_io_compat.hpp"
#include <dpct/dpct.hpp>
#include <sycl/sycl.hpp>
#include <thread>
#include <atomic>
#include <algorithm>
#include <utility>
#include <stdexcept>
#if !defined(_WIN32)
#include <fcntl.h>
#endif

namespace strata::core {

namespace {
constexpr size_t kRing = 512;   // blobs alive at once: the prompt path holds a layer's worth of streamed experts
#if !defined(_WIN32)
double mem_free_gib() {   // MemFree, not MemAvailable: the page cache is what the mirror's chunks would be carved from
    unsigned long long kb = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char key[64]; unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu kB", key, &v) == 2)
            if (std::strcmp(key, "MemFree:") == 0) { kb = v; break; }
        std::fclose(f);
    }
    return (double) kb / (1024.0 * 1024.0);
}
#endif
}

GgufExpertSource::~GgufExpertSource() { close(); }

void GgufExpertSource::close() {
    keep_free_.clear();   // points into the chunks freed below
    for (uint8_t* c : mirror_chunks_) if (c) sycl::free(c, dpct::get_in_order_queue());
    mirror_chunks_.clear();
    mirror_bytes_ = 0; mirror_ptr_.clear(); layer_first_.clear();
    for (int fd : fds_) if (fd >= 0) strata::platform::posix_close(fd);
    fds_.clear(); names_.clear(); layer_fd_.clear(); ring_.clear(); ring_key_.clear(); where_.clear();
    ring_next_ = 0;
}

bool GgufExpertSource::open(const std::string& shard1, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.gguf_off.size() < (size_t) (3 * n_layers)) {
        err = "--stream-experts needs a native (IQ) pack whose native_experts.txt carries the GGUF tensor offsets";
        return false;
    }
    for (int64_t l = 0; l < n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            if (lay.gguf_off[(size_t) (3 * l + r)] == 0) {
                err = "--stream-experts: layer " + std::to_string(l) + " has no GGUF offset for its experts";
                return false;
            }
    shard_ = shard1;
    const size_t cut = shard1.find_last_of("/\\");
    dir_ = cut == std::string::npos ? std::string() : shard1.substr(0, cut + 1);
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    layer_fd_.assign((size_t) (3 * n_layers), -1);
    for (int64_t l = 0; l < n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            if (fd_of(l, r, err) < 0) { close(); return false; }
    ring_.resize(kRing);
    for (auto& b : ring_) b.resize((size_t) lay.max_blob);
    ring_key_.assign(kRing, -1);
    return true;
}

// The file of role `role` (0 gate, 1 up, 2 down) of `layer`. ExpertLayout::gguf_file is per layer AND role
// (`3 * layer + role`) since upstream 0.1.31; indexing it by layer alone read a shard-2 layer from shard 1 (Swift 1.5,
// whose layers 13-47 are in shard 2: garbage IQ1_M scales, NaN logits - 2026-10-01).
int GgufExpertSource::fd_of(int64_t layer, int role, std::string& err) {
    const size_t i = (size_t) (3 * layer + role);
    if (layer_fd_[i] >= 0) return fds_[(size_t) layer_fd_[i]];
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::string name = shard_;
    if (lay.gguf_file.size() > i && !lay.gguf_file[i].empty()) name = dir_ + lay.gguf_file[i];
    for (size_t k = 0; k < names_.size(); ++k)
        if (names_[k] == name) { layer_fd_[i] = (int) k; return fds_[k]; }
    const int fd = strata::platform::posix_open_ro(name.c_str());
    if (fd < 0) { err = "--stream-experts: cannot open " + name; return -1; }
    names_.push_back(name);
    fds_.push_back(fd);
    layer_fd_[i] = (int) fds_.size() - 1;
    return fd;
}

const uint8_t* GgufExpertSource::blob(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ || ring_.empty()) return nullptr;
    if (!mirror_ptr_.empty()) {
        const uint8_t* p = mirror_ptr_[(size_t) (layer * n_expert_ + expert)];
        if (p != nullptr) return p;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    const auto& fm = lay.fmt[(size_t) layer];
    const uint64_t blob = lay.bytes[(size_t) layer];
    // the arena loader's gather, for one expert: [gate | up | down] from the three tensors
    const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
    const uint64_t at[3] = {0, fm.up_off, fm.down_off};
    const int64_t key = ((int64_t) layer << 20) | expert;
    size_t slot;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = where_.find(key);
        if (it != where_.end()) { ++reads_; return ring_[it->second].data(); }   // still resident
        slot = ring_next_;
        ring_next_ = (ring_next_ + 1) % ring_.size();
        if (ring_key_[slot] >= 0) where_.erase(ring_key_[slot]);
        ring_key_[slot] = key;
        where_[key] = slot;
    }
    std::vector<uint8_t>& buf = ring_[slot];
    for (int r = 0; r < 3; ++r) {
        const int fd = fds_[(size_t) layer_fd_[(size_t) (3 * layer + r)]];
        const uint64_t src = lay.gguf_off[(size_t) (3 * layer + r)] + per[r] * (uint64_t) expert;
        uint64_t done = 0;
        while (done < per[r]) {
            const int64_t n = strata::platform::posix_pread(fd, buf.data() + at[r] + done, (size_t) (per[r] - done), src + done);
            if (n <= 0) { std::lock_guard<std::mutex> lk(mu_); where_.erase(key); ring_key_[slot] = -1; return nullptr; }
            done += (uint64_t) n;
        }
    }
    ++reads_;
    return buf.data();
}

int64_t GgufExpertSource::mirror(const std::vector<std::pair<int64_t, int64_t>>& pairs, uint64_t cap, int threads,
                                 std::string& err) {
    err.clear();
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<std::pair<int64_t, int64_t>> take;
    uint64_t total = 0;
    for (const auto& [l, e] : pairs) {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) continue;
        const uint64_t b = (lay.bytes[(size_t) l] + 255) / 256 * 256;
        if (b > cap - total) break;
        take.push_back({l, e});
        total += b;
    }
    if (take.empty()) return 0;
    // Bounded USM host slabs: Alchemist (Arc A-series, i915 / WDDM) limits GTT-pinned host memory and fragments
    // large multi-GiB single allocations, so we use 128 MiB slabs on Alchemist (512 MiB on Battlemage; overridable
    // via STRATA_USM_HOST_CHUNK_MIB) and an optional STRATA_USM_HOST_CAP_MIB cap.  If the driver reaches its pinned
    // host ceiling after at least one slab is allocated, we keep the pinned prefix and leave cold tail experts to the
    // unpinned pread ring instead of failing startup.
    const bool is_alch = strata::intel_gpu_gen(dpct::get_in_order_queue().get_device()) == strata::IntelGpuGen::Alchemist;
    uint64_t chunk_bytes = is_alch ? (128ull << 20) : (512ull << 20);
    if (const char* cm = std::getenv("STRATA_USM_HOST_CHUNK_MIB"); cm && std::atoll(cm) > 0)
        chunk_bytes = static_cast<uint64_t>(std::atoll(cm)) << 20;
    if (const char* cap_m = std::getenv("STRATA_USM_HOST_CAP_MIB"); cap_m && std::atoll(cap_m) > 0) {
        const uint64_t env_cap = static_cast<uint64_t>(std::atoll(cap_m)) << 20;
        if (total > env_cap) {
            uint64_t trimmed = 0;
            size_t keep_n = 0;
            for (; keep_n < take.size(); ++keep_n) {
                const uint64_t b = (lay.bytes[(size_t) take[keep_n].first] + 255) / 256 * 256;
                if (trimmed + b > env_cap) break;
                trimmed += b;
            }
            take.resize(keep_n);
            total = trimmed;
            if (take.empty()) return 0;
        }
    }
#if !defined(_WIN32)
    // STRATA_MIRROR_DROP_CACHE=before (#3681): drop the GGUF files' page cache before the pinned chunks are allocated,
    // so they come out of free memory rather than reclaim. The start-up reads before this point leave the files cached;
    // chunks the xe driver hands out while the kernel reclaims that cache were read by an Arc Pro B70 at 55-85% of the
    // bandwidth of chunks from free memory (CPU reads of the same chunks were unaffected). The mirror's own reads below
    // then come from the disk (+1.4 s for 25.7 GiB on NVMe).
    if (const char* v = std::getenv("STRATA_MIRROR_DROP_CACHE"); v != nullptr && std::strcmp(v, "before") == 0) {
        const double free0 = mem_free_gib();
        for (int fd : fds_) if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        std::fprintf(stderr, "strata generate: mirror: STRATA_MIRROR_DROP_CACHE=before: MemFree %.1f -> %.1f GiB "
                             "(the mirror needs %.1f GiB)\n", free0, mem_free_gib(), (double) total / 1073741824.0);
    }
#endif
    std::vector<uint8_t*> chunks;
    // Free every chunk unless the mirror is handed over to the object: covers an allocation failure, a failed read and
    // any exception (a container allocation, a std::thread that cannot be created) on the way out.
    struct ChunkCleanup {
        std::vector<uint8_t*>& v;
        bool armed = true;
        ~ChunkCleanup() { if (armed) for (uint8_t* c : v) if (c) sycl::free(c, dpct::get_in_order_queue()); }
    } cleanup{chunks};
    std::vector<uint8_t*> ptrs(take.size(), nullptr);
    uint64_t placed = 0;
    uint8_t* cur = nullptr;
    uint64_t cur_off = 0, cur_size = 0;
    for (size_t j = 0; j < take.size(); ++j) {
        const uint64_t b = (lay.bytes[(size_t) take[j].first] + 255) / 256 * 256;
        if (cur == nullptr || cur_off + b > cur_size) {
            // never smaller than one blob, so a single blob past chunk_bytes still fits its chunk
            const uint64_t want = std::max(b, std::min<uint64_t>(chunk_bytes, total - placed));
            uint8_t* nc = nullptr;
            std::string alloc_err;
            try {
                nc = (uint8_t*) sycl::malloc_host((size_t) want, dpct::get_in_order_queue());
            } catch (const sycl::exception& ex) {
                alloc_err = std::string("mirror: ") + ex.what();
            }
            if (nc == nullptr) {
                if (!chunks.empty() && j > 0) {
                    std::fprintf(stderr, "strata: USM host mirror reached driver pinned ceiling at %llu MiB (%zu experts); "
                                         "remaining cold experts stay on disk/ring\n",
                                 (unsigned long long) (placed >> 20), j);
                    take.resize(j);
                    ptrs.resize(j);
                    total = placed;
                    err.clear();
                    break;
                }
                err = alloc_err.empty()
                          ? ("mirror: no pinned host memory for " + std::to_string(want >> 20) + " MiB")
                          : alloc_err;
                return -1;
            }
            chunks.push_back(nc);
            cur = nc; cur_off = 0; cur_size = want;
        }
        ptrs[j] = cur + cur_off;
        cur_off += b;
        placed += b;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    std::vector<std::thread> ts;
    try {
        for (int i = 0; i < std::max(1, threads); ++i)
            ts.emplace_back([&] {
                for (size_t j; (j = next.fetch_add(1)) < take.size() && !bad.load();) {
                    const auto [l, e] = take[j];
                    if (!read_into(l, e, ptrs[j], (size_t) lay.bytes[(size_t) l])) bad.store(true);
                }
            });
    } catch (...) {
        for (auto& th : ts) if (th.joinable()) th.join();   // join before the cleanup frees, and before unwinding
        throw;
    }
    for (auto& th : ts) th.join();
    if (bad.load()) {
        err = "mirror: reading an expert from the GGUF failed";
        return -1;
    }
    for (uint8_t* c : mirror_chunks_) if (c) sycl::free(c, dpct::get_in_order_queue());
    mirror_chunks_ = std::move(chunks);
    cleanup.armed = false;                                  // the chunks now belong to the object
    mirror_bytes_ = total;
    keep_free_.clear();
    mirror_ptr_.assign((size_t) (n_layers_ * n_expert_), nullptr);
    layer_first_.assign((size_t) n_layers_, nullptr);
    for (size_t j = 0; j < take.size(); ++j) {
        const auto [l, e] = take[j];
        mirror_ptr_[(size_t) (l * n_expert_ + e)] = ptrs[j];
        if (layer_first_[(size_t) l] == nullptr) layer_first_[(size_t) l] = ptrs[j];
    }
    return (int64_t) take.size();
}

bool GgufExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (mirror_ptr_.empty() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    return mirror_ptr_[(size_t) (layer * n_expert_ + expert)] != nullptr;
}

const uint8_t* GgufExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (mirror_ptr_.empty() || layer < 0 || layer >= n_layers_) return nullptr;
    if (expert >= 0 && expert < n_expert_) {
        const uint8_t* p = mirror_ptr_[(size_t) (layer * n_expert_ + expert)];
        if (p != nullptr) return p;
    }
    return layer_first_[(size_t) layer];
}

bool GgufExpertSource::read_into(int64_t layer, int64_t expert, uint8_t* dst, size_t bytes) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ || dst == nullptr) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const auto& fm = lay.fmt[(size_t) layer];
    const uint64_t blob = lay.bytes[(size_t) layer];
    if (bytes < blob) return false;
    const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
    const uint64_t at[3] = {0, fm.up_off, fm.down_off};
    for (int r = 0; r < 3; ++r) {
        const int fd = fds_[(size_t) layer_fd_[(size_t) (3 * layer + r)]];
        const uint64_t src = lay.gguf_off[(size_t) (3 * layer + r)] + per[r] * (uint64_t) expert;
        uint64_t done = 0;
        while (done < per[r]) {
            const int64_t n = strata::platform::posix_pread(fd, dst + at[r] + done, (size_t) (per[r] - done), src + done);
            if (n <= 0) return false;
            done += (uint64_t) n;
        }
    }
    return true;
}

bool GgufExpertSource::keep_possible() const {
    return !mirror_ptr_.empty() && !strata::kernels::b60_weights_packed();
}

uint8_t* GgufExpertSource::keep_spare(int64_t layer) {
    auto it = keep_free_.find(strata::kernels::cpu::expert_layout().bytes[(size_t) layer]);
    if (it == keep_free_.end() || it->second.empty()) return nullptr;
    uint8_t* p = it->second.back();
    it->second.pop_back();
    return p;
}

void GgufExpertSource::keep_commit(int64_t layer, int32_t in, int32_t out, uint8_t* out_buf) {
    const size_t i = (size_t) (layer * n_expert_ + in), o = (size_t) (layer * n_expert_ + out);
    auto& free_list = keep_free_[strata::kernels::cpu::expert_layout().bytes[(size_t) layer]];
    if (out_buf != nullptr) {
        if (mirror_ptr_[o] == nullptr) {
            mirror_ptr_[o] = out_buf;
            if (layer_first_[(size_t) layer] == nullptr) layer_first_[(size_t) layer] = out_buf;
        } else {
            free_list.push_back(out_buf);
        }
    }
    if (in >= 0 && mirror_ptr_[i] != nullptr) {
        free_list.push_back(mirror_ptr_[i]);
        mirror_ptr_[i] = nullptr;
    }
}

bool GgufExpertSource::keep_verify(int64_t layer, int32_t expert) const {
    const uint8_t* have = mirror_ptr_[(size_t) (layer * n_expert_ + expert)];
    const size_t n = (size_t) strata::kernels::cpu::expert_layout().bytes[(size_t) layer];
    std::vector<uint8_t> want(n);
    return have != nullptr && read_into(layer, expert, want.data(), n) && std::memcmp(have, want.data(), n) == 0;
}

// Exchange existing host/device bytes without an additional expert blob.
namespace {
class MirrorCacheExchange;
void exchange_mirror_bytes(uint8_t* device, uint8_t* mirror, size_t bytes, sycl::queue& q) {
    if (!device || !mirror || !bytes || bytes % 16 ||
        (reinterpret_cast<uintptr_t>(device) & 15) || (reinterpret_cast<uintptr_t>(mirror) & 15) ||
        sycl::get_pointer_type(device, q.get_context()) != sycl::usm::alloc::device ||
        sycl::get_pointer_type(mirror, q.get_context()) != sycl::usm::alloc::host)
        throw std::invalid_argument("mirror cache exchange requires aligned device/host whole blobs");
    const size_t vectors = bytes / 16;
    auto* dp = reinterpret_cast<uint32_t*>(device);
    auto* hp = reinterpret_cast<uint32_t*>(mirror);
    q.parallel_for<MirrorCacheExchange>(
        sycl::nd_range<1>((vectors + 255) / 256 * 256, 256),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            const size_t i = item.get_global_id(0);
            if (i >= vectors) return;
            sycl::uint4 old_device, old_host;
            old_device.load(0, dp + 4 * i);
            old_host.load(0, hp + 4 * i);
            old_host.store(0, dp + 4 * i);
            old_device.store(0, hp + 4 * i);
        });
    q.wait_and_throw();
}
}  // namespace

bool GgufExpertSource::exchange_cached_expert(int64_t layer, int32_t incoming, int32_t outgoing,
                                             void* device_slot, void* stream, std::string& err) {
    if (layer < 0 || layer >= n_layers_ || incoming < 0 || outgoing < 0 ||
        incoming >= n_expert_ || outgoing >= n_expert_ || incoming == outgoing ||
        mirror_ptr_.empty() || !stream) {
        err = "mirror cache exchange invalid identity"; return false;
    }
    const size_t in = (size_t)(layer * n_expert_ + incoming);
    const size_t out = (size_t)(layer * n_expert_ + outgoing);
    std::lock_guard<std::mutex> lock(mu_);
    if (!mirror_ptr_[in] || mirror_ptr_[out]) {
        err = "mirror cache exchange requires incoming mirror and unmirrored outgoing"; return false;
    }
    try {
        auto* memory = const_cast<uint8_t*>(mirror_ptr_[in]);
        const auto& layout = strata::kernels::cpu::expert_layout();
        if (strata::kernels::b60_weights_packed()) {
            const auto& f = layout.fmt.at((size_t)layer);
            strata::kernels::b60_exchange_single_expert(static_cast<uint8_t*>(device_slot), memory,
                f.gu_type, (size_t)f.up_off, (size_t)f.down_off, (size_t)layout.blob_bytes(layer), stream);
        } else {
            exchange_mirror_bytes(static_cast<uint8_t*>(device_slot), memory,
                (size_t)layout.blob_bytes(layer), *static_cast<sycl::queue*>(stream));
        }
        mirror_ptr_[out] = memory;
        mirror_ptr_[in] = nullptr;
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}
}  // namespace strata::core

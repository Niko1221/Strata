#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::hy4_flash {

// Stable mapped tensor bytes across GGUF shards. Virtual offsets retain the
// single-file callers' offset arithmetic; they are never passed to file I/O.
// Per-shard GgufFile ownership allows Plan 3 S1 to cleanly unmap expert shard(s)
// when Direct-IO SsdExpertStore engages (stopping OS mmap/Direct-IO cache-coherency
// flushes that otherwise throttle NVMe Direct-IO from ~10 GB/s down to ~3 GB/s!),
// while keeping positioned pread_at() / physical() functional for any cold metadata/dense read.
class ModelFile {
public:
    explicit ModelFile(const std::string& path) {
        // Validate shard set, duplicate tensor names, and bounds using GgufModel once.
        std::vector<std::string> shard_paths;
        {
            const GgufModel validated = GgufModel::open(path);
            data_start_ = validated.meta().data_start();
            uint64_t base = 0;
            shard_paths.reserve(validated.size());
            shard_meta_.reserve(validated.size());
            for (std::size_t i = 0; i < validated.size(); ++i) {
                const auto& file = validated.shard(i);
                if (file.file_size() > std::numeric_limits<uint64_t>::max() - base)
                    throw std::runtime_error("hy4-flash GGUF shard offsets overflow");
                shard_paths.push_back(file.path());
                shard_meta_.push_back({file.path(), file.data_start(), file.file_size()});
                segments_.push_back({base + file.data_start(), base + file.file_size(), i});
                for (const auto& tensor : file.tensors()) {
                    if (!validated.in_bounds(tensor, i))
                        throw std::runtime_error("hy4-flash GGUF unsupported or truncated tensor: " + tensor.name);
                    auto view = tensor;
                    view.offset += base + file.data_start() - data_start_;
                    const std::string name = view.name;
                    tensors_.emplace(name, std::move(view));
                }
                base += file.file_size();
            }
        }
        shards_.reserve(shard_paths.size());
        raw_fds_.resize(shard_paths.size());
        for (const std::string& sp : shard_paths) {
            shards_.push_back(std::make_unique<GgufFile>(sp));
        }
    }

    ~ModelFile() {
        for (auto& rf : raw_fds_) close_raw(rf);
    }
    ModelFile(const ModelFile&) = delete;
    ModelFile& operator=(const ModelFile&) = delete;

    const TensorInfo* info(const std::string& name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    uint64_t data_start() const { return data_start_; }
    std::size_t shard_count() const noexcept { return shard_meta_.size(); }

    bool is_shard_mapped(std::size_t idx) const noexcept {
        return idx < shards_.size() && shards_[idx] != nullptr;
    }
    bool any_shard_unmapped() const noexcept {
        for (const auto& s : shards_)
            if (s == nullptr) return true;
        return false;
    }

    /// Plan 3 S1: release the OS mmap + file-mapping handle for every shard matching `paths`.
    /// Call after dense weights are resident (or rely on pread_at fallback) so NVMe Direct-IO
    /// runs without kernel page-cache coherency flushes. Returns the count of shards unmapped.
    std::size_t unmap_shards_for_paths(const std::vector<std::string>& paths) {
        std::size_t count = 0;
        for (std::size_t i = 0; i < shard_meta_.size(); ++i) {
            if (!shards_[i]) continue;
            for (const std::string& p : paths) {
                if (shard_meta_[i].path == p) {
                    shards_[i].reset();
                    ++count;
                    break;
                }
            }
        }
        return count;
    }

    const void* at(uint64_t offset, std::size_t bytes) const {
        const auto* segment = locate(offset, bytes);
        if (!segment || !shards_[segment->shard]) return nullptr;
        TensorInfo slice;
        slice.offset = offset - segment->begin;
        return shards_[segment->shard]->tensor_data(slice);
    }
    bool read_at(uint64_t offset, void* dst, std::size_t bytes) const {
        const void* src = at(offset, bytes);
        if (src) {
            std::memcpy(dst, src, bytes);
            return true;
        }
        return pread_at(offset, dst, bytes);
    }
    bool pread_at(uint64_t offset, void* dst, std::size_t bytes) const {
        const auto* segment = locate(offset, bytes);
        if (!segment) return false;
        const std::size_t si = segment->shard;
        const uint64_t foff = shard_meta_[si].data_start + (offset - segment->begin);
        if (shards_[si]) return shards_[si]->pread_at(foff, dst, bytes);
        return pread_unmapped(si, foff, dst, bytes);
    }
    // Translate a virtual offset when a shared reader needs a physical file.
    bool physical(uint64_t offset, std::size_t bytes, std::string& path, uint64_t& file_offset) const {
        const auto* segment = locate(offset, bytes);
        if (!segment) return false;
        const auto& meta = shard_meta_[segment->shard];
        path = meta.path;
        file_offset = meta.data_start + offset - segment->begin;
        return true;
    }

private:
    struct Segment { uint64_t begin, end; std::size_t shard; };
    struct ShardMeta { std::string path; uint64_t data_start = 0; uint64_t file_size = 0; };
    struct RawHandle {
#ifdef _WIN32
        HANDLE h = INVALID_HANDLE_VALUE;
#else
        int fd = -1;
#endif
    };

    static void close_raw(RawHandle& rf) noexcept {
#ifdef _WIN32
        if (rf.h != INVALID_HANDLE_VALUE) { CloseHandle(rf.h); rf.h = INVALID_HANDLE_VALUE; }
#else
        if (rf.fd >= 0) { ::close(rf.fd); rf.fd = -1; }
#endif
    }

    bool pread_unmapped(std::size_t si, uint64_t foff, void* dst, std::size_t bytes) const {
        if (bytes == 0) return true;
        if (!dst || si >= shard_meta_.size()) return false;
#ifdef _WIN32
        HANDLE h = INVALID_HANDLE_VALUE;
        {
            std::lock_guard<std::mutex> lk(raw_mu_);
            if (raw_fds_[si].h == INVALID_HANDLE_VALUE) {
                raw_fds_[si].h = CreateFileA(shard_meta_[si].path.c_str(), GENERIC_READ,
                                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            }
            h = raw_fds_[si].h;
        }
        if (h == INVALID_HANDLE_VALUE) return false;
        uint8_t* out = static_cast<uint8_t*>(dst);
        std::size_t done = 0;
        while (done < bytes) {
            const DWORD want = static_cast<DWORD>(std::min<std::size_t>(bytes - done, 1u << 30));
            OVERLAPPED ov{};
            const uint64_t pos = foff + done;
            ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            DWORD got = 0;
            if (!ReadFile(h, out + done, want, &got, &ov) || got == 0) return false;
            done += static_cast<std::size_t>(got);
        }
        return true;
#else
        int fd = -1;
        {
            std::lock_guard<std::mutex> lk(raw_mu_);
            if (raw_fds_[si].fd < 0) raw_fds_[si].fd = ::open(shard_meta_[si].path.c_str(), O_RDONLY);
            fd = raw_fds_[si].fd;
        }
        if (fd < 0) return false;
        uint8_t* out = static_cast<uint8_t*>(dst);
        std::size_t done = 0;
        while (done < bytes) {
            const ssize_t got = ::pread(fd, out + done, bytes - done, static_cast<off_t>(foff + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            done += static_cast<std::size_t>(got);
        }
        return true;
#endif
    }

    const Segment* locate(uint64_t offset, std::size_t bytes) const {
        for (const auto& segment : segments_)
            if (offset >= segment.begin && offset <= segment.end && bytes <= segment.end - offset)
                return &segment;
        return nullptr;
    }

    uint64_t data_start_ = 0;
    std::vector<ShardMeta> shard_meta_;
    std::vector<std::unique_ptr<GgufFile>> shards_;
    mutable std::mutex raw_mu_;
    mutable std::vector<RawHandle> raw_fds_;
    std::vector<Segment> segments_;
    std::map<std::string, TensorInfo> tensors_;
};

} // namespace strata::hy4_flash

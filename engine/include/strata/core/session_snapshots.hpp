#pragma once

#include "strata/core/snapshot_store.hpp"
#include "strata/core/session_archive.hpp"
#include <bit>
#include <cstring>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {

using SessionLayout = std::vector<uint64_t>;
struct SessionImage {
    std::vector<int32_t> ids;
    SessionLayout layout{};
    std::shared_ptr<const uint8_t[]> payload;
    uint64_t payload_len = 0;
    size_t metadata = 0;
    std::function<bool(SessionArchive&, const std::vector<int32_t>&)> encode{};
    uint64_t variant = 0;
    std::string type{};
    size_t prefix() const { return metadata ? metadata + 32 : 0; }
};

// Hand a finished part of a file mapping back to the system. Without it, a multi-GiB snapshot
// counts as used physical RAM until the whole file is unmapped.
inline void settle_mapping(const uint8_t* data, size_t bytes, bool written) {
    if (!bytes) return;
#ifdef _WIN32
    auto* p = const_cast<uint8_t*>(data);
    if (written) FlushViewOfFile(p, bytes);
    VirtualUnlock(p, bytes); // pages that are not locked leave the working set
#else
    const uintptr_t page = uintptr_t(::sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(data) & ~(page - 1);
    const size_t length = reinterpret_cast<uintptr_t>(data) + bytes - begin;
    if (written) ::msync(reinterpret_cast<void*>(begin), length, MS_SYNC);
    ::madvise(reinterpret_cast<void*>(begin), length, MADV_DONTNEED);
#endif
}

struct SessionImageProvider {
    static constexpr uint64_t format_id = 22; // 21 used a byte-wise checksum
    using Image = SessionImage;
    struct ReadLimits {
        uint8_t* dst;
        size_t bytes, tokens;
        SessionLayout layout;
        bool mapped = false;
        size_t metadata = 0;
        uint64_t variant = 0;
    };
    using Capture = std::function<bool(uint8_t*, SessionLayout&)>;
    struct WriteOptions {
        Capture capture;
        SessionLayout* captured_layout = nullptr;
    };
    // Reserve physical space before a GPU copy can fault in writable pages.
    static std::shared_ptr<uint8_t[]> map_file(const std::string& path, size_t bytes, bool write) {
        if (!bytes || bytes > INT64_MAX) return {};
#ifdef _WIN32
        HANDLE file = CreateFileW(std::filesystem::u8path(path).c_str(),
            write ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
            write ? CREATE_NEW : OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (file == INVALID_HANDLE_VALUE) return {};
        BY_HANDLE_FILE_INFORMATION info{};
        LARGE_INTEGER length{};
        length.QuadPart = static_cast<LONGLONG>(bytes);
        bool ready = GetFileInformationByHandle(file, &info) &&
                     !(info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY));
        if (ready && write)
            ready = SetFilePointerEx(file, length, nullptr, FILE_BEGIN) && SetEndOfFile(file);
        else if (ready)
            ready = GetFileSizeEx(file, &length) && length.QuadPart == static_cast<LONGLONG>(bytes);
        HANDLE section = ready ? CreateFileMappingW(file, nullptr, write ? PAGE_READWRITE : PAGE_READONLY,
                                                   0, 0, nullptr) : nullptr;
        CloseHandle(file);
        if (!section) return {};
        void* ptr = MapViewOfFile(section, write ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, bytes);
        CloseHandle(section);
        if (!ptr) return {};
        return {static_cast<uint8_t*>(ptr), [](uint8_t* p) { UnmapViewOfFile(p); }};
#else
        int fd = ::open(path.c_str(), O_CLOEXEC | O_NOFOLLOW |
                        (write ? O_CREAT | O_EXCL | O_RDWR : O_RDONLY), 0600);
        if (fd < 0) return {};
        struct stat st{};
        bool ready;
        if (!write) {
            ready = ::fstat(fd, &st) == 0 && st.st_size == static_cast<off_t>(bytes);
        } else {
#ifdef __APPLE__
            fstore_t space{};
            space.fst_flags = F_ALLOCATEALL;
            space.fst_posmode = F_PEOFPOSMODE;
            space.fst_length = static_cast<off_t>(bytes);
            ready = ::fcntl(fd, F_PREALLOCATE, &space) == 0 && ::ftruncate(fd, space.fst_length) == 0;
#else
            ready = ::posix_fallocate(fd, 0, bytes) == 0;
#endif
        }
        void* ptr = ready ? ::mmap(nullptr, bytes, PROT_READ | (write ? PROT_WRITE : 0),
                                   MAP_SHARED, fd, 0) : MAP_FAILED;
        ::close(fd);
        if (ptr == MAP_FAILED) return {};
        return {static_cast<uint8_t*>(ptr), [bytes](uint8_t* p) { ::munmap(p, bytes); }};
#endif
    }
    static SnapshotIndex index(const SessionImage& c) {
        SnapshotIndex s;
        s.live.ids = c.ids;
        s.loop_key = c.variant;
        return s;
    }
    static bool matches(const SessionImage& c, const SnapshotIndex& s) { return index(c) == s; }
    static size_t resident_bytes(const SessionImage& c) { return c.payload_len; }
    static uint64_t encoded_bytes(const SessionImage& c, const WriteOptions&) { return encoded_bytes(c); }
    static uint64_t encoded_bytes(const SessionImage& c) {
        return c.prefix() + (6 + c.layout.size()) * sizeof(uint64_t) + uint64_t(c.ids.size()) * 4 + c.payload_len;
    }
    static uint64_t checksum(const uint8_t* p, size_t n, bool mapped = false) {
        constexpr size_t part = size_t(64) << 20;
        // Four independent lanes of 64-bit words: a multi-GiB payload is checked on every save and restore.
        constexpr uint64_t prime = 0x9E3779B185EBCA87ull;
        uint64_t lane[4] = {prime, ~prime, prime ^ n, n};
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            uint64_t word[4];
            std::memcpy(word, p + i, 32);
            for (int k = 0; k < 4; ++k) lane[k] = std::rotl((lane[k] ^ word[k]) * prime, 29);
            if (mapped && (i + 32) % part == 0) settle_mapping(p + i + 32 - part, part, false);
        }
        if (mapped) settle_mapping(p + n / part * part, n % part, false);
        uint64_t sum = 14695981039346656037ull;
        for (uint64_t v : lane) sum = std::rotl((sum ^ v) * prime, 31);
        for (; i < n; ++i) sum = (sum ^ p[i]) * 1099511628211ull;
        return sum ^ (sum >> 32);
    }
    static void put_pod(std::ofstream& out, uint64_t v) {
        out.write(reinterpret_cast<const char*>(&v), 8);
    }
    static constexpr uint64_t archive_magic = 0x5543450000000001ull;
    static constexpr uint64_t named_archive_magic = 0x5543450000000002ull;
    static void bind(SessionArchive& ar, SessionFileIdentity id, const SessionImage& image) {
        ar.mix(&id.model, 8);
        ar.mix(&id.config, 8);
        ar.mix(&image.variant, 8);
        ar.mix(&image.payload_len, 8);
        ar.mix(&image.metadata, sizeof(size_t));
        ar.mix(image.ids.data(), image.ids.size() * sizeof(int32_t));
    }
    static bool write(const std::string& path, const SessionImage& c, SessionFileIdentity id, size_t& n,
                      std::string& error, WriteOptions options, SessionStatus* = nullptr) {
        auto payload = c.payload.get();
        const auto* layout = &c.layout;
        std::shared_ptr<uint8_t[]> mapping;
        if (options.capture) {
            const auto total = encoded_bytes(c);
            if (total < c.payload_len || total > SIZE_MAX || !options.captured_layout) return false;
            mapping = map_file(path, total, true);
            if (!mapping) { error = "cannot reserve SSD mapping"; return false; }
            auto* dst = mapping.get() + (total - c.payload_len);
            layout = options.captured_layout;
            if (!options.capture(dst, *options.captured_layout) || layout->size() != c.layout.size()) {
                error = "direct snapshot capture failed";
                return false;
            }
            payload = dst;
        }
        if (!payload && c.payload_len) return false;
        std::ofstream out(path, std::ios::binary | (options.capture ? std::ios::in : std::ios::trunc));
        if (!out) { error = "cannot open session snapshot file"; return false; }
        if (c.metadata) {
            put_pod(out, c.type.empty() ? archive_magic : named_archive_magic);
            put_pod(out, c.metadata);
            put_pod(out, c.payload_len);
            put_pod(out, 0);
            SessionArchive archive(nullptr, &out, c.metadata);
            bind(archive, id, c);
            if (!c.type.empty()) {
                uint64_t length = c.type.size();
                if (!archive.number(length)) return false;
                auto name = c.type;
                if (!archive.transfer(name.data(), length)) return false;
            }
            if (!c.encode || !c.encode(archive, c.ids)) { error = "cannot encode session descriptor"; return false; }
            out.seekp(24);
            put_pod(out, archive.checksum());
            out.seekp(c.prefix());
        }
        put_pod(out, 0x47504d4c4c4d4f53ull);
        put_pod(out, id.model);
        put_pod(out, id.config);
        for (auto word : *layout) put_pod(out, word);
        put_pod(out, uint64_t(c.ids.size()));
        put_pod(out, c.payload_len);
        put_pod(out, checksum(payload, c.payload_len, bool(options.capture)));
        if (!c.ids.empty()) out.write(reinterpret_cast<const char*>(c.ids.data()), c.ids.size() * 4);
        if (!options.capture && c.payload_len) out.write(reinterpret_cast<const char*>(c.payload.get()), c.payload_len);
        out.close();
#ifdef _WIN32
        if (mapping && !FlushViewOfFile(mapping.get(), encoded_bytes(c))) {
#else
        if (mapping && ::msync(mapping.get(), encoded_bytes(c), MS_SYNC) != 0) {
#endif
            error = "direct snapshot flush failed";
            return false;
        }
        if (!out) { error = "session snapshot write failed"; return false; }
        n = encoded_bytes(c);
        return true;
    }
    static bool read(const std::string& path, SessionFileIdentity id, SessionImage& c, size_t& n,
                     std::string& error, ReadLimits limits, SessionStatus* status = nullptr) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { error = "cannot open session snapshot file"; if (status) status->error = SessionError::io; return false; }
        c.metadata = limits.metadata;
        c.variant = limits.variant;
        if (c.metadata) in.seekg(c.prefix());
        uint64_t magic, model, config, count, payload_len, sum;
        auto get = [&](uint64_t& v) { return bool(in.read(reinterpret_cast<char*>(&v), 8)); };
        c.layout.resize(limits.layout.size());
        if (!get(magic) || !get(model) || !get(config) ||
            !in.read(reinterpret_cast<char*>(c.layout.data()), c.layout.size() * sizeof(uint64_t)) ||
            !get(count) || !get(payload_len) || !get(sum)) {
            error = "truncated session snapshot header"; if (status) status->error = SessionError::invalid; return false;
        }
        if (magic != 0x47504d4c4c4d4f53ull || model != id.model || config != id.config) {
            error = "session snapshot identity mismatch"; if (status) status->error = SessionError::invalid; return false;
        }
        if ((!limits.dst && !limits.mapped) || count != limits.tokens || payload_len != limits.bytes ||
            c.layout != limits.layout) {
            error = "session snapshot layout mismatch";
            if (status) status->error = SessionError::invalid;
            return false;
        }
        c.ids.assign(count, 0);
        if (count && !in.read(reinterpret_cast<char*>(c.ids.data()), count * 4)) {
            error = "truncated session snapshot ids"; if (status) status->error = SessionError::invalid; return false;
        }
        c.payload_len = payload_len;
        const uint8_t* data = limits.dst;
        if (limits.mapped) {
            auto total = encoded_bytes(c);
            if (total < payload_len || total > SIZE_MAX) return false;
            auto mapping = map_file(path, total, false);
            if (!mapping) { error = "cannot map session snapshot"; return false; }
            data = mapping.get() + (total - payload_len);
            c.payload = std::shared_ptr<const uint8_t[]>(mapping, data);
        } else
        if (!data || !in.read(reinterpret_cast<char*>(limits.dst), limits.bytes) || in.peek() != EOF)
            data = nullptr;
        if (!data || checksum(data, limits.bytes, limits.mapped) != sum) {
            error = "invalid session snapshot payload";
            if (status) status->error = SessionError::invalid;
            return false;
        }
        n = encoded_bytes(c);
        return true;
    }
};

using SessionImageStore = SnapshotStore<SessionImageProvider>;

// One outstanding publication. The worker shares the charged RAM payload.
// Only the serving thread installs a completed serial or consumes it.
class SessionSnapshots {
    struct Job {
        SessionImage image;
        std::shared_ptr<uint64_t> serial;
    };
    std::shared_ptr<SessionImageStore> store_ = std::make_shared<SessionImageStore>();
    struct MappedRead {
        std::shared_ptr<SessionImageStore> store;
        SessionImageStore::ReadLease lease{{0, 0, 0}};
        std::shared_ptr<const uint8_t[]> bytes;
        bool retired = false;
        ~MappedRead() {
            bytes.reset();
            if (retired) lease.discard();
        }
    };
    using Clock = std::chrono::steady_clock;
    SpillCost cost_;
    size_t matched_ = 0;
    SessionFileIdentity identity_;
    BackgroundWriter<Job> writer_;
public:
    explicit SessionSnapshots(SessionFileIdentity id)
        : identity_(std::move(id)), writer_([this](const Job& job) {
            uint64_t serial = 0;
            std::string error;
            if (store_->put(job.image, identity_, error, &serial)) return serial;
            std::fprintf(stderr, "[cache] SSD publication failed: %s\n", error.c_str());
            return uint64_t(0);
        }, spill_detail::lower_thread_priority) {}

    bool open(const std::filesystem::path& path, size_t cap, std::string& error, bool persist = false) {
        return store_->open(path, cap, error, nullptr, persist ? &identity_ : nullptr);
    }
    bool start(const std::filesystem::path& root, int64_t mib, uint64_t floor, bool persist, std::string& error) {
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        const auto space = std::filesystem::space(root, ec);
        if (ec) { error = ec.message(); return false; }
        return spill_start(*store_, root, space.available, mib, floor, persist ? &identity_ : nullptr, error) != 0;
    }
    void announce(size_t adopted) const {
        std::string kept;
        if (persistent()) kept = ", kept across restarts: " + std::to_string(adopted) +
            " conversations adopted from the last run, " + std::to_string(store_->bytes() >> 20) + " MiB";
        std::fprintf(stderr, "strata serve: conversation cache: SSD tier in %s, up to %llu MiB%s\n",
                     store_->dir().string().c_str(), (unsigned long long)(store_->budget().cap >> 20), kept.c_str());
    }
    void matched(size_t n) { matched_ = n; }
    void saw_prompt(size_t n, double ms) { cost_.saw_prompt(n, ms); }
    void read_log(size_t count, size_t size, Clock::time_point start) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        cost_.saw_read(size, ms);
        std::fprintf(stderr, "strata serve: conversation cache: read %zu tokens back from the SSD tier in %.1f ms "
                     "(this prompt starts with %zu of them); on SSD %zu, %llu MiB\n",
                     count, ms, matched_, store_->size(), (unsigned long long)(store_->bytes() >> 20));
    }
    bool persistent() const { return store_->persistent(); }
    void clear() { store_->clear(); }

    // SnapshotStore validated the sidecars and owns the directory lock.
    // Only read the bounded descriptor here. KV is checked on actual use.
    template<class Visit>
    void adopt(const std::string& type, Visit visit) {
        std::vector<uint64_t> serials;
        for (size_t i = 0; i < store_->size(); ++i) serials.push_back(store_->entry(i).serial);
        for (auto serial : serials) {
            auto found = store_->find(serial);
            if (!found) continue;
            auto& entry = *found;
            if (!entry.compatible || entry.live.ids.empty()) continue;
            std::ifstream in(entry.file, std::ios::binary);
            uint64_t header[4];
            if (!in.read(reinterpret_cast<char*>(header), sizeof(header)) ||
                header[0] != (type.empty() ? SessionImageProvider::archive_magic : SessionImageProvider::named_archive_magic) ||
                !header[1] || header[1] > entry.bytes || entry.bytes - header[1] < sizeof(header) ||
                !header[2] || header[2] > entry.bytes - header[1] - sizeof(header) ||
                header[1] > SIZE_MAX - sizeof(header) || header[2] > SIZE_MAX) continue;
            SessionImage image;
            image.ids = std::move(entry.live.ids);
            image.variant = entry.loop_key;
            image.metadata = header[1];
            image.payload_len = header[2];
            SessionArchive archive(&in, nullptr, image.metadata);
            SessionImageProvider::bind(archive, identity_, image);
            if (!type.empty()) {
                uint64_t length = 0;
                if (!archive.number(length) || length != type.size()) continue;
                image.type.resize(length);
                if (!archive.transfer(image.type.data(), length) || image.type != type) continue;
            }
            visit(image, archive, header[3], entry.serial, entry.bytes);
        }
    }
    ~SessionSnapshots() {
        drain();
        if (store_.use_count() == 1) store_->close();
    }
    void drain() {
        writer_.wait_idle();
        for (auto& done : writer_.take_done()) *done.item.serial = done.serial;
    }

    template<class Backing>
    Backing publish(SessionImage image, SessionImageProvider::Capture capture = {}, uint64_t adopted = 0,
                    const char* reason = nullptr) {
        auto serial = std::make_shared<uint64_t>(adopted);
        if (capture || reason) {
            if (reason && !cost_.worth(image.ids.size(), image.payload_len + image.metadata)) return {};
            const auto start = Clock::now();
            std::string error;
            auto layout = image.layout;
            if (!store_->put(image, identity_, error, serial.get(), {capture, &layout})) {
                std::fprintf(stderr, "strata serve: conversation cache: could not spill %zu tokens to the SSD tier (%s): %s\n",
                             image.ids.size(), reason ? reason : "direct", error.c_str());
                return {};
            }
            image.layout = std::move(layout);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            cost_.saw_write(SessionImageProvider::encoded_bytes(image), ms);
            std::fprintf(stderr, "strata serve: conversation cache: spilled %zu tokens to the SSD tier (%s) in %.1f ms; "
                         "on SSD %zu, %llu MiB\n", image.ids.size(), reason ? reason : "direct", ms,
                         store_->size(), (unsigned long long)(store_->bytes() >> 20));
        }
        auto active = std::make_shared<std::weak_ptr<MappedRead>>();
        Backing backing{
            [this, serial] { return *serial && store_->find(*serial).has_value(); },
            [this, serial, count=image.ids.size(), layout=image.layout, meta=image.metadata, variant=image.variant](uint8_t* dst, size_t size) {
                SessionImage out;
                std::string error;
                const auto start = Clock::now();
                if (!store_->take_serial(*serial, identity_, {dst, size, count, layout, false, meta, variant}, out, error))
                    return false;
                read_log(count, size + meta, start);
                return true;
            },
            [this, serial, active] {
                if (auto read = active->lock()) read->retired = true;
                else if (*serial) store_->drop_serial(*serial);
            }
        };
        backing.map = [this, serial, active, count=image.ids.size(), layout=image.layout, meta=image.metadata, variant=image.variant](size_t size)
                -> std::shared_ptr<const uint8_t[]> {
            auto read = active->lock();
            if (!read) {
                read = std::make_shared<MappedRead>();
                read->store = store_;
                SessionImage out;
                std::string error;
                const auto start = Clock::now();
                if (!store_->take_serial(*serial, identity_, {nullptr, size, count, layout, true, meta, variant},
                                         out, error, &read->lease)) return {};
                read_log(count, size + meta, start);
                read->bytes = std::move(out.payload);
                *active = read;
            }
            return {read, read->bytes.get()};
        };
        backing.persistent = persistent();
        if (!capture && !adopted && !reason) writer_.push({std::move(image), std::move(serial)});
        return backing;
    }
};

} // namespace strata::core

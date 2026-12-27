#pragma once

#include "strata/core/snapshot_store.hpp"
#include <fstream>

namespace strata::core {

using SessionLayout = std::vector<uint64_t>;
struct SessionImage {
    std::vector<int32_t> ids;
    SessionLayout layout{};
    std::shared_ptr<const uint8_t[]> payload;
    uint64_t payload_len = 0;
};

struct SessionImageProvider {
    static constexpr uint64_t format_id = 21;
    using Image = SessionImage;
    struct ReadLimits {
        uint8_t* dst;
        size_t bytes, tokens;
        SessionLayout layout;
    };
    struct WriteOptions {};
    static SnapshotIndex index(const SessionImage& c) {
        SnapshotIndex s;
        s.live.ids = c.ids;
        return s;
    }
    static bool matches(const SessionImage& c, const SnapshotIndex& s) { return index(c) == s; }
    static size_t resident_bytes(const SessionImage& c) { return c.payload_len; }
    static uint64_t encoded_bytes(const SessionImage& c) {
        return (6 + c.layout.size()) * sizeof(uint64_t) + uint64_t(c.ids.size()) * 4 + c.payload_len;
    }
    static uint64_t checksum(const uint8_t* p, size_t n) {
        uint64_t sum = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) sum = (sum ^ p[i]) * 1099511628211ull;
        return sum;
    }
    static void put_pod(std::ofstream& out, uint64_t v) {
        out.write(reinterpret_cast<const char*>(&v), 8);
    }
    static bool write(const std::string& path, const SessionImage& c, SessionFileIdentity id, size_t& n,
                      std::string& error, WriteOptions, SessionStatus* = nullptr) {
        std::ofstream out(path, std::ios::binary);
        if (!out) { error = "cannot open session snapshot file"; return false; }
        put_pod(out, 0x47504d4c4c4d4f53ull);
        put_pod(out, id.model);
        put_pod(out, id.config);
        for (auto word : c.layout) put_pod(out, word);
        put_pod(out, uint64_t(c.ids.size()));
        put_pod(out, c.payload_len);
        put_pod(out, checksum(c.payload.get(), c.payload_len));
        if (!c.ids.empty()) out.write(reinterpret_cast<const char*>(c.ids.data()), c.ids.size() * 4);
        if (c.payload_len) out.write(reinterpret_cast<const char*>(c.payload.get()), c.payload_len);
        out.close();
        if (!out) { error = "session snapshot write failed"; return false; }
        n = encoded_bytes(c);
        return true;
    }
    static bool read(const std::string& path, SessionFileIdentity id, SessionImage& c, size_t& n,
                     std::string& error, ReadLimits limits, SessionStatus* status = nullptr) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { error = "cannot open session snapshot file"; if (status) status->error = SessionError::io; return false; }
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
        if (!limits.dst || count != limits.tokens || payload_len != limits.bytes ||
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
        if (!in.read(reinterpret_cast<char*>(limits.dst), limits.bytes) || in.peek() != EOF ||
            checksum(limits.dst, limits.bytes) != sum) {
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
    SessionImageStore store_;
    SessionFileIdentity identity_;
    BackgroundWriter<Job> writer_;
public:
    explicit SessionSnapshots(SessionFileIdentity id)
        : identity_(std::move(id)), writer_([this](const Job& job) {
            uint64_t serial = 0;
            std::string error;
            return store_.put(job.image, identity_, error, &serial) ? serial : 0;
        }, spill_detail::lower_thread_priority) {}

    bool open(const std::filesystem::path& path, size_t cap, std::string& error) {
        return store_.open(path, cap, error);
    }
    ~SessionSnapshots() {
        drain();
        store_.close();
    }
    void drain() {
        writer_.wait_idle();
        for (auto& done : writer_.take_done()) *done.item.serial = done.serial;
    }

    template<class Backing>
    Backing publish(SessionImage image) {
        auto serial = std::make_shared<uint64_t>(0);
        Backing backing{
            [this, serial] { return *serial && store_.contains_serial(*serial); },
            [this, serial, count=image.ids.size(), layout=image.layout](uint8_t* dst, size_t size) {
                SessionImage out;
                std::string error;
                return store_.take_serial(*serial, identity_, {dst, size, count, layout}, out, error);
            },
            [this, serial] { if (*serial) store_.drop_serial(*serial); }
        };
        writer_.push({std::move(image), std::move(serial)});
        return backing;
    }
};

} // namespace strata::core

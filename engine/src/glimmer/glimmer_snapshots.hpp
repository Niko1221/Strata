#pragma once

#include "strata/core/snapshot_store.hpp"
#include <fstream>

namespace strata::glimmer {

struct GlimmerRings { int64_t swa, draft, valid_from; };
struct GlimmerImage {
    std::vector<int32_t> ids;
    GlimmerRings rings{};
    std::shared_ptr<const uint8_t[]> payload;
    uint64_t payload_len = 0;
};

struct GlimmerProvider {
    static constexpr uint64_t format_id = 21;
    using Image = GlimmerImage;
    struct ReadLimits {
        uint8_t* dst;
        size_t bytes, tokens;
        GlimmerRings rings;
    };
    struct WriteOptions {};
    static core::SnapshotIndex index(const GlimmerImage& c) {
        core::SnapshotIndex s;
        s.live.ids = c.ids;
        return s;
    }
    static bool matches(const GlimmerImage& c, const core::SnapshotIndex& s) { return index(c) == s; }
    static size_t resident_bytes(const GlimmerImage& c) { return c.payload_len; }
    static uint64_t encoded_bytes(const GlimmerImage& c) {
        return 9 * sizeof(uint64_t) + uint64_t(c.ids.size()) * 4 + c.payload_len;
    }
    static uint64_t checksum(const uint8_t* p, size_t n) {
        uint64_t sum = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) sum = (sum ^ p[i]) * 1099511628211ull;
        return sum;
    }
    static void put_pod(std::ofstream& out, uint64_t v) {
        out.write(reinterpret_cast<const char*>(&v), 8);
    }
    static bool write(const std::string& path, const GlimmerImage& c, core::SessionFileIdentity id, size_t& n,
                      std::string& error, WriteOptions, core::SessionStatus* = nullptr) {
        std::ofstream out(path, std::ios::binary);
        if (!out) { error = "cannot open Glimmer snapshot file"; return false; }
        put_pod(out, 0x47504d4c4c4d4f53ull);
        put_pod(out, id.model);
        put_pod(out, id.config);
        put_pod(out, uint64_t(c.rings.swa));
        put_pod(out, uint64_t(c.rings.draft));
        put_pod(out, uint64_t(c.rings.valid_from));
        put_pod(out, uint64_t(c.ids.size()));
        put_pod(out, c.payload_len);
        put_pod(out, checksum(c.payload.get(), c.payload_len));
        if (!c.ids.empty()) out.write(reinterpret_cast<const char*>(c.ids.data()), c.ids.size() * 4);
        if (c.payload_len) out.write(reinterpret_cast<const char*>(c.payload.get()), c.payload_len);
        out.close();
        if (!out) { error = "Glimmer snapshot write failed"; return false; }
        n = encoded_bytes(c);
        return true;
    }
    static bool read(const std::string& path, core::SessionFileIdentity id, GlimmerImage& c, size_t& n,
                     std::string& error, ReadLimits limits, core::SessionStatus* status = nullptr) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { error = "cannot open Glimmer snapshot file"; if (status) status->error = core::SessionError::io; return false; }
        uint64_t magic, model, config, swa, draft, valid_from, count, payload_len, sum;
        auto get = [&](uint64_t& v) { return bool(in.read(reinterpret_cast<char*>(&v), 8)); };
        if (!get(magic) || !get(model) || !get(config) || !get(swa) || !get(draft) || !get(valid_from) ||
            !get(count) || !get(payload_len) || !get(sum)) {
            error = "truncated Glimmer snapshot header"; if (status) status->error = core::SessionError::invalid; return false;
        }
        if (magic != 0x47504d4c4c4d4f53ull || model != id.model || config != id.config) {
            error = "Glimmer snapshot identity mismatch"; if (status) status->error = core::SessionError::invalid; return false;
        }
        if (!limits.dst || count != limits.tokens || payload_len != limits.bytes ||
            swa != uint64_t(limits.rings.swa) || draft != uint64_t(limits.rings.draft) ||
            valid_from != uint64_t(limits.rings.valid_from)) {
            error = "Glimmer snapshot layout mismatch";
            if (status) status->error = core::SessionError::invalid;
            return false;
        }
        c.ids.assign(count, 0);
        if (count && !in.read(reinterpret_cast<char*>(c.ids.data()), count * 4)) {
            error = "truncated Glimmer snapshot ids"; if (status) status->error = core::SessionError::invalid; return false;
        }
        c.rings = {int64_t(swa), int64_t(draft), int64_t(valid_from)};
        c.payload_len = payload_len;
        if (!in.read(reinterpret_cast<char*>(limits.dst), limits.bytes) || in.peek() != EOF ||
            checksum(limits.dst, limits.bytes) != sum) {
            error = "invalid Glimmer snapshot payload";
            if (status) status->error = core::SessionError::invalid;
            return false;
        }
        n = encoded_bytes(c);
        return true;
    }
};

using GlimmerStore = core::SnapshotStore<GlimmerProvider>;

// One outstanding publication. The worker shares the charged RAM payload.
// Only the serving thread installs a completed serial or consumes it.
class GlimmerSnapshots {
    struct Job {
        GlimmerImage image;
        std::shared_ptr<uint64_t> serial;
    };
    GlimmerStore store_;
    core::SessionFileIdentity identity_;
    core::BackgroundWriter<Job> writer_;
public:
    explicit GlimmerSnapshots(core::SessionFileIdentity id)
        : identity_(std::move(id)), writer_([this](const Job& job) {
            uint64_t serial = 0;
            std::string error;
            return store_.put(job.image, identity_, error, &serial) ? serial : 0;
        }, core::spill_detail::lower_thread_priority) {}

    bool open(const std::filesystem::path& path, size_t cap, std::string& error) {
        return store_.open(path, cap, error);
    }
    ~GlimmerSnapshots() {
        drain();
        store_.close();
    }
    void drain() {
        writer_.wait_idle();
        for (auto& done : writer_.take_done()) *done.item.serial = done.serial;
    }

    template<class Backing>
    Backing publish(GlimmerImage image) {
        auto serial = std::make_shared<uint64_t>(0);
        Backing backing{
            [this, serial] { return *serial && store_.contains_serial(*serial); },
            [this, serial, count=image.ids.size(), rings=image.rings](uint8_t* dst, size_t size) {
                GlimmerImage out;
                std::string error;
                return store_.take_serial(*serial, identity_, {dst, size, count, rings}, out, error);
            },
            [this, serial] { if (*serial) store_.drop_serial(*serial); }
        };
        writer_.push({std::move(image), std::move(serial)});
        return backing;
    }
};

} // namespace strata::glimmer

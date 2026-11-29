#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace q36trace {

inline constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
inline constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline uint64_t fnv1a64_bytes(const void* values, size_t count, uint64_t hash = kFnvOffset) {
    const auto* bytes = static_cast<const unsigned char*>(values);
    for (size_t i = 0; i < count; ++i) {
        hash ^= bytes[i];
        hash *= kFnvPrime;
    }
    return hash;
}

inline uint64_t fnv1a64_floats(const float* values, size_t count, uint64_t hash = kFnvOffset) {
    return fnv1a64_bytes(values, count * sizeof(float), hash);
}

inline std::string json_escape(const char* value) {
    std::string out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value); *p != 0; ++p) {
        switch (*p) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (*p < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(*p));
                    out += buf;
                } else {
                    out += static_cast<char>(*p);
                }
        }
    }
    return out;
}

inline std::string json_escape(const std::string& value) {
    return json_escape(value.c_str());
}

inline std::string json_hash(uint64_t hash) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(hash));
    return std::string("\"") + buf + "\"";
}

struct TraceRecord {
    int schema_version = 1;
    uint64_t sequence = 0;
    size_t layer = 0;
    std::string stage;
    std::string status = "ok";
    std::string reason;
    int64_t p0 = 0;
    int T = 0;
    int route = -1;
    std::optional<uint64_t> hash;
    std::string layout;
    std::optional<int64_t> entries;
    std::optional<int> blocks;
    std::optional<int> features;
    std::optional<int> row;
    std::string sample_scope;
    std::optional<uint64_t> metadata_hash;
    bool include_floats = false;
    std::vector<float> floats;
};

inline std::string serialize_trace_record(const TraceRecord& record) {
    std::string out = "{";
    out.reserve(256 + record.floats.size() * 16);
    auto field = [&](const char* name) {
        if (out.size() > 1) out += ',';
        out += '"';
        out += name;
        out += "\":";
    };
    auto string_field = [&](const char* name, const std::string& value) {
        field(name);
        out += '"';
        out += json_escape(value);
        out += '"';
    };

    field("schema"); out += std::to_string(record.schema_version);
    field("sequence"); out += std::to_string(record.sequence);
    field("layer"); out += std::to_string(record.layer);
    string_field("stage", record.stage);
    string_field("status", record.status);
    string_field("reason", record.reason);
    field("p0"); out += std::to_string(record.p0);
    field("T"); out += std::to_string(record.T);
    field("route"); out += std::to_string(record.route);
    field("hash"); out += record.hash ? json_hash(*record.hash) : "null";
    if (!record.layout.empty()) string_field("layout", record.layout);
    if (record.entries) { field("entries"); out += std::to_string(*record.entries); }
    if (record.blocks) { field("blocks"); out += std::to_string(*record.blocks); }
    if (record.features) { field("features"); out += std::to_string(*record.features); }
    if (record.row) { field("row"); out += std::to_string(*record.row); }
    if (!record.sample_scope.empty()) string_field("sample_scope", record.sample_scope);
    if (record.metadata_hash) { field("metadata_hash"); out += json_hash(*record.metadata_hash); }
    if (record.include_floats) {
        field("floats");
        out += '[';
        for (size_t i = 0; i < record.floats.size(); ++i) {
            if (i != 0) out += ',';
            char buf[64];
            const double value = static_cast<double>(record.floats[i]);
            if (std::isnan(value)) out += "\"nan\"";
            else if (std::isinf(value)) out += value < 0 ? "\"-inf\"" : "\"inf\"";
            else {
                std::snprintf(buf, sizeof(buf), "%.9g", value);
                out += buf;
            }
        }
        out += ']';
    }
    out += '}';
    return out;
}

}  // namespace q36trace

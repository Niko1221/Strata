#include "q36_divergence_trace.cuh"

#include <cstdint>
#include <limits>
#include <string>

#define CHECK(condition) do { if (!(condition)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

int main() {
    CHECK(q36trace::fnv1a64_bytes("", 0) == 0x14650fb0739d0383ULL);
    CHECK(q36trace::fnv1a64_bytes("hello", 5) == 0x005a0d15131ec7a1ULL);
    const unsigned char binary[] = {0, 1, 2, 255};
    CHECK(q36trace::fnv1a64_bytes(binary, sizeof(binary)) == 0x28b11aa081bf2473ULL);
    const float values[] = {1.0f, -2.0f};
    CHECK(q36trace::fnv1a64_floats(values, 2) == q36trace::fnv1a64_bytes(values, sizeof(values)));

    CHECK(q36trace::json_escape("a\"b\\c\n\x01") == "a\\\"b\\\\c\\n\\u0001");

    q36trace::TraceRecord record;
    record.sequence = 7;
    record.layer = 3;
    record.stage = "input";
    record.p0 = 12;
    record.T = 8;
    record.route = 0;
    record.hash = 1;
    CHECK(q36trace::serialize_trace_record(record) ==
          "{\"schema\":1,\"sequence\":7,\"layer\":3,\"stage\":\"input\",\"status\":\"ok\",\"reason\":\"\","
          "\"p0\":12,\"T\":8,\"route\":0,\"hash\":\"0000000000000001\"}");

    q36trace::TraceRecord unavailable;
    unavailable.sequence = 8;
    unavailable.layer = 3;
    unavailable.stage = "himage";
    unavailable.status = "unavailable";
    unavailable.reason = "route_not_fused_or_i8";
    unavailable.p0 = 12;
    unavailable.T = 8;
    unavailable.route = 2;
    CHECK(q36trace::serialize_trace_record(unavailable) ==
          "{\"schema\":1,\"sequence\":8,\"layer\":3,\"stage\":\"himage\",\"status\":\"unavailable\","
          "\"reason\":\"route_not_fused_or_i8\",\"p0\":12,\"T\":8,\"route\":2,\"hash\":null}");

    unavailable.status = "ok";
    unavailable.reason.clear();
    unavailable.hash = 2;
    unavailable.include_floats = true;
    unavailable.floats = {1.25f, -2.0f};
    CHECK(q36trace::serialize_trace_record(unavailable).find("\"floats\":[1.25,-2]") != std::string::npos);
    unavailable.floats = {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()};
    const auto non_finite = q36trace::serialize_trace_record(unavailable);
    CHECK(non_finite.find("\"floats\":[\"nan\",\"inf\",\"-inf\"]") != std::string::npos);
    return 0;
}

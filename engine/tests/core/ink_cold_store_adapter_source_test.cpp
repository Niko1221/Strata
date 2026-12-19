// SPDX-License-Identifier: MIT
// Adapter-backed ColdStore regression: three GGUF projections fill one canonical expert body.

#include "ink_cold_store.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

int main() {
#ifdef _WIN32
    _putenv_s("STRATA_INK_COLD_16K", "0");
    _putenv_s("STRATA_INK_ELASTIC_1M", "0");
#else
    unsetenv("STRATA_INK_COLD_16K");
    unsetenv("STRATA_INK_ELASTIC_1M");
#endif
    constexpr uint32_t body_bytes = 96;
    constexpr size_t align = 4096;
    const size_t slot_stride =
        ((static_cast<size_t>(body_bytes) + 2u * align + align - 1u) / align) * align;
    const size_t ring_budget = slot_stride * 16u;

    std::array<std::vector<uint8_t>, 3> source;
    for (size_t p = 0; p < source.size(); ++p) {
        source[p].resize(40);
        for (size_t i = 0; i < source[p].size(); ++i)
            source[p][i] = static_cast<uint8_t>(0x20u + p * 0x30u + i);
    }

    ink2::InkColdExpertDesc desc{};
    desc.body_bytes = body_bytes;
    desc.dn_off = 64;
    desc.gu_code = 20;
    desc.dn_code = 20;
    desc.n_spans = 3;
    desc.prefix_bytes = 32;
    for (size_t i = 0; i < desc.prefix.size(); ++i)
        desc.prefix[i] = static_cast<uint8_t>(0xa0u + i);
    desc.spans[0] = {0, 3, 32, 16};  // gate
    desc.spans[1] = {1, 5, 48, 16};  // up
    desc.spans[2] = {2, 7, 64, 16};  // down

    auto reader = [&source](int file_idx, uint64_t off, uint8_t* dst, size_t len) -> bool {
        if (file_idx < 0 || file_idx >= static_cast<int>(source.size())) return false;
        const auto& bytes = source[static_cast<size_t>(file_idx)];
        if (off > bytes.size() || len > bytes.size() - static_cast<size_t>(off)) return false;
        std::memcpy(dst, bytes.data() + static_cast<size_t>(off), len);
        return true;
    };

    ink2::InkColdStore store;
    std::string err;
    if (!store.open_source({desc}, body_bytes, ring_budget, 2, err, reader)) {
        std::cerr << "InkColdStore::open_source failed: " << err << "\n";
        return 1;
    }

    int slot = -1;
    const uint8_t* body = store.demand_begin(0, 0, 1, slot);
    if (!body || slot < 0 || !store.wait_gate_up(slot)) {
        std::cerr << "adapter-backed gate/up read failed\n";
        store.close();
        return 1;
    }

    bool ok = std::memcmp(body, desc.prefix.data(), desc.prefix_bytes) == 0 &&
              std::memcmp(body + 32, source[0].data() + 3, 16) == 0 &&
              std::memcmp(body + 48, source[1].data() + 5, 16) == 0;
    if (!store.wait_down(slot)) {
        std::cerr << "adapter-backed down read failed\n";
        ok = false;
    } else {
        ok = ok && std::memcmp(body + 64, source[2].data() + 7, 16) == 0;
    }
    for (size_t i = 80; i < body_bytes; ++i) ok = ok && body[i] == 0;

    const uint64_t bytes_read = store.bytes_read();
    store.unpin_slot(slot);
    store.close();

    if (!ok || bytes_read != 48) {
        std::cerr << "adapter body mismatch or wrong byte count: " << bytes_read << "\n";
        return 1;
    }
    std::cout << "PASS: three adapter projections + 32-byte prefix -> canonical body; "
              << "gate/up and down readiness; " << bytes_read << " source bytes\n";
    return 0;
}

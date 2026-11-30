// SPDX-License-Identifier: MIT
// Byte-for-byte parity between GGUF's existing expert materializer and adapter-backed cold reads.

#include "ink_gguf_loader.h"
#include "ink_cold_store.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
bool run_case(bool fused) {
    std::vector<uint8_t> gu(fused ? 32u : 16u);
    std::vector<uint8_t> up(fused ? 0u : 16u);
    std::vector<uint8_t> down(16u);
    for (size_t i = 0; i < gu.size(); ++i) gu[i] = static_cast<uint8_t>(0x10u + i);
    for (size_t i = 0; i < up.size(); ++i) up[i] = static_cast<uint8_t>(0x40u + i);
    for (size_t i = 0; i < down.size(); ++i) down[i] = static_cast<uint8_t>(0x70u + i);

    ink2::GgufAdapter adapter;
    ink2::GgufAdapter::LayerExpertMeta lm{};
    lm.is_nvfp4_to_sf4 = false;
    lm.is_fused_gu = fused;
    lm.gu_type = 16;  // IQ2_S (the test checks byte layout, not dequantization).
    lm.dn_type = 10;  // Q2_0.
    lm.gu_base = gu.data();
    lm.up_base = fused ? nullptr : up.data();
    lm.dn_base = down.data();
    lm.gu_stride = gu.size();
    lm.up_stride = up.size();
    lm.dn_stride = down.size();
    lm.gate_scale = {1.25f};
    lm.up_scale = {0.75f};
    lm.dn_scale = {1.5f};
    lm.dn_offset = 64;
    lm.body_bytes = 96;
    adapter.layers.push_back(std::move(lm));

    strata::artifact::StrataExpertEntry ent{};
    ent.expert_id = 0;
    ent.gu_code_id = static_cast<uint8_t>(strata::quant::sk::SkCode::GGUF_RAW);
    ent.dn_code_id = static_cast<uint8_t>(strata::quant::sk::SkCode::GGUF_RAW);
    ent.body_bytes = 96;
    ent.dn_offset = 64;
    adapter.expert_dir.push_back(ent);

    std::string err;
    std::vector<uint8_t> reference;
    if (!adapter.read_expert_body(0, 1, reference, err)) {
        std::cerr << "reference reader failed: " << err << "\n";
        return false;
    }

    ink2::GgufExpertStreamDesc stream{};
    if (!adapter.cold_expert_stream_desc(0, stream, err)) {
        std::cerr << "stream descriptor failed: " << err << "\n";
        return false;
    }

    ink2::InkColdExpertDesc desc{};
    desc.body_bytes = stream.body_bytes;
    desc.dn_off = stream.dn_offset;
    desc.gu_code = ent.gu_code_id;
    desc.dn_code = ent.dn_code_id;
    desc.spans = stream.spans;
    desc.n_spans = 3;
    desc.prefix = stream.prefix;
    desc.prefix_bytes = stream.prefix_bytes;

    constexpr size_t align = 4096;
    const size_t slot_stride =
        ((static_cast<size_t>(desc.body_bytes) + 2u * align + align - 1u) / align) * align;
    ink2::InkColdStore cold;
    if (!cold.open_source({desc}, desc.body_bytes, slot_stride * 16u, 2, err,
                          [&adapter](int file_idx, uint64_t off, uint8_t* dst, size_t len) {
                              return adapter.read_cold_chunk(file_idx, off, dst, len);
                          })) {
        std::cerr << "adapter ColdStore open failed: " << err << "\n";
        return false;
    }

    int slot = -1;
    const uint8_t* loaded = cold.demand_wait(0, 0, 1, slot);
    const bool matches = loaded && slot >= 0 &&
        std::memcmp(loaded, reference.data(), reference.size()) == 0;
    if (slot >= 0) cold.unpin_slot(slot);
    cold.close();
    if (!matches) {
        std::cerr << (fused ? "fused" : "separate")
                  << " GGUF cold body differs from read_expert_body()\n";
        return false;
    }
    return true;
}
}

int main() {
#ifdef _WIN32
    _putenv_s("STRATA_INK_COLD_16K", "0");
    _putenv_s("STRATA_INK_ELASTIC_1M", "0");
#else
    unsetenv("STRATA_INK_COLD_16K");
    unsetenv("STRATA_INK_ELASTIC_1M");
#endif
#ifdef _WIN32
    _putenv_s("STRATA_INK_KEEP_MAPPED_PAGES", "1");
#else
    setenv("STRATA_INK_KEEP_MAPPED_PAGES", "1", 1);
#endif
    if (!run_case(false) || !run_case(true)) return 1;
    std::cout << "PASS: fused and separate GGUF gate/up layouts are byte-identical through adapter ColdStore\n";
    return 0;
}

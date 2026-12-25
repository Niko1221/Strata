// engine/src/inkling2/ink_fv51_source.h - Native FV51 (Neutrino-2) model source for strata-inkling
//
// Reads a Fermion Research packed FV51 server release (FERMV510 / fermion_v51_wire_v1)
// plus the local sidecars that sit beside it (rotation matrices f16, expanded hyb_l16_tb
// codebooks f32, decoded vocab bf16) and presents the model through the same duck-typed
// adapter interface GgufAdapter and SafetensorsAdapter use: a canonical Section-1 trunk
// plus a StrataExpertEntry directory. Expert bodies are produced on demand
// (trellis decode -> inverse rotation -> S_K encode) and cached one physical layer at a
// time, so peak host memory stays near one layer of experts.
//
// Everything here is experimental and gated behind STRATA_INK_EXPERIMENTAL_FV51.
//
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/artifact/strata_reader.hpp"

namespace ink2 {

struct InkManifest;

struct Fv51Adapter {
    // Filled by open_into(): one entry per physical layer x expert, in layer order.
    std::vector<strata::artifact::StrataExpertEntry> expert_dir;

    static bool is_fv51_path(const std::string& path);

    template <typename ManifestT, typename TInfoT>
    bool open_into(const std::string& path, ManifestT& m, std::vector<int>& dir_index_of,
                   std::vector<uint16_t>& vram_load_order, std::string& err,
                   bool keep_tokenizer = false, const std::string& explicit_dspark = "") {
        return open_impl(path, m, dir_index_of, vram_load_order, err, keep_tokenizer);
    }

    bool open_impl(const std::string& path, InkManifest& m, std::vector<int>& dir_index_of,
                   std::vector<uint16_t>& vram_load_order, std::string& err, bool keep_tokenizer);

    bool read_section1(std::vector<uint8_t>& out, std::string& err) const;
    bool read_expert_body(size_t dir_index, int n_experts, std::vector<uint8_t>& out, std::string& err) const;

    Fv51Adapter();
    ~Fv51Adapter();
    Fv51Adapter(const Fv51Adapter&) = delete;
    Fv51Adapter& operator=(const Fv51Adapter&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

} // namespace ink2
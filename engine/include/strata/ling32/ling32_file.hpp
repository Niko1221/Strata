// include/strata/ling32/ling32_file.hpp - a Ling-3.2-Air `.strata v1.1` file opened for the engine: the container reader
// (strata::artifact::StrataFileReader, which reads both header layouts), the parsed manifest, and by-name access to the Section 1
// trunk tensors, the Section 2 tiering tensors and the Section 3 / 4 expert slabs.  CPU only.
#pragma once

#include "strata/artifact/model_family.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_manifest.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::ling32 {

constexpr uint64_t kPage16K = 16384;

struct GgufSource;

// Which family a .strata file is: the manifest's top-level "arch" (Hy4, Inkling), else "strata_family" (Ling-3.2-Air: bailing_moe_v3).
inline ModelFamily strata_file_family(const artifact::StrataFileReader& r) {
    std::string a;
    if (r.manifest_top_string("arch", a)) {
        ModelFamily f = model_family_from_arch(a);
        if (f != ModelFamily::Unknown) return f;
    }
    if (r.manifest_top_string("strata_family", a)) return model_family_from_arch(a);
    return ModelFamily::Unknown;
}

class Ling32File {
public:
    Ling32File();
    ~Ling32File();
    Ling32File(const Ling32File&) = delete;
    Ling32File& operator=(const Ling32File&) = delete;

    // Opens and validates: a 16 KiB-layout .strata v1.1 file (bailing_moe_v3) OR a bailingmoe3 / bailingmoe3_loop GGUF file.
    // `err` says what is wrong otherwise.
    bool open(const std::string& path, std::string& err, bool keep_text = true);
    void close();
    const std::string& path() const noexcept { return path_; }
    bool is_gguf() const noexcept { return gguf_ != nullptr; }

    const Manifest& man() const noexcept { return man_; }
    const Cfg& cfg() const noexcept { return man_.cfg; }
    const artifact::StrataFileReader& reader() const noexcept { return rd_; }
    uint64_t section_offset(int id) const;
    uint64_t section_bytes(int id) const;

    // Raw bytes of a tensor of Section 1 (section = 1) or Section 2 (section = 2).
    bool read_tensor(const TensorInfo& t, int section, std::vector<uint8_t>& out, std::string& err) const;
    bool read_tensor(const TensorInfo& t, int section, void* dst, std::string& err) const;
    // Section 1 / 2 tensor decoded to float32 (S_K, BF16, F16, F32 / U16 / I32 are not floats and are refused).
    bool read_float(const TensorInfo& t, int section, std::vector<float>& out, std::string& err) const;

    // The Section 3 directory (for .strata from the container; for .gguf synthesized in (rank=eid, layer) order).
    const std::vector<artifact::StrataExpertEntry>& expert_directory() const noexcept;
    // The Section 3 entry of routed expert `eid` of layer `il` (il >= first_k_dense).
    const artifact::StrataExpertEntry& expert(int il, int eid) const {
        return expert_directory()[static_cast<size_t>(il - man_.cfg.first_k_dense) * man_.n_experts_per_layer + eid];
    }
    uint64_t expert_file_offset(int il, int eid) const { return section_offset(4) + expert(il, eid).body_offset; }
    // Read one expert slab into `dst` (at least expert(il, eid).body_bytes bytes): file read for .strata, FWHT-128 + S_K transcode for .gguf.
    bool read_expert_slab(int il, int eid, void* dst, std::string& err) const;
    // Multi-threaded transcode of all routed expert slabs into a contiguous Section 4 buffer (`dst_bytes >= section_bytes(4)`).
    bool transcode_all_experts(void* dst, size_t dst_bytes, std::string& err) const;
    // Checks the directory against the manifest: count, expert ids, 16 KiB alignment, slab sizes, dn_offset inside the slab, the
    // (rank, layer) physical order of Section 4 with no gap.  Returns false with `err` on the first violation.
    bool validate_directory(std::string& err) const;
    // Section 2 rank map [n_moe, n_exp]: rank r of layer il -> expert id, and the inverse.
    bool load_rank_map(std::vector<uint16_t>& rank_to_eid, std::vector<uint16_t>& eid_to_rank, std::string& err) const;

private:
    artifact::StrataFileReader rd_;
    std::unique_ptr<GgufSource> gguf_;
    Manifest man_;
    std::string path_;
};

}  // namespace strata::ling32

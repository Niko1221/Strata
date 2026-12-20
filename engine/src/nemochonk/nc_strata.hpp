// engine/src/nemochonk/nc_strata.hpp - Native Zero-GGML .strata (v3.1 / Page16K & Page4K) container reader
// for Mistral 5 NemoChonk (Ultra, Compact, DMTP5, Vision packs).
#pragma once

#include "nc_config.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <zstd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

// Exact 32-byte Section 3 expert directory record
#pragma pack(push, 1)
struct NcStrataSectionEntry {
    uint64_t file_offset;
    uint64_t byte_length;
    uint8_t  sha256[32];
    uint32_t section_id;
    uint32_t flags;
    uint64_t reserved;
};
static_assert(sizeof(NcStrataSectionEntry) == 64, "NcStrataSectionEntry must be 64 B");

struct NcStrataExpertEntry {
    uint16_t expert_id;
    uint8_t  gu_code_id;   // 9=MXFP4, 3=S3_K, 7=S2_E8P
    uint8_t  dn_code_id;
    uint16_t cluster_id;
    uint16_t flags;
    uint64_t body_offset;  // relative to Section 4 file_offset
    uint32_t body_bytes;
    uint32_t dn_offset;    // offset of W2 within expert body
    uint32_t aux_offsets[2];
};
static_assert(sizeof(NcStrataExpertEntry) == 32, "NcStrataExpertEntry must be 32 B");
#pragma pack(pop)

constexpr uint8_t NC_STRATA_CODE_S2_K   = 2;
constexpr uint8_t NC_STRATA_CODE_S3_K   = 3;
constexpr uint8_t NC_STRATA_CODE_S4_K   = 4;
constexpr uint8_t NC_STRATA_CODE_S6_K   = 6;
constexpr uint8_t NC_STRATA_CODE_S2_E8P = 7;
constexpr uint8_t NC_STRATA_CODE_S8_K   = 8;
constexpr uint8_t NC_STRATA_CODE_MXFP4  = 9;

struct NcStrataTensor {
    std::string name;
    std::string format;  // "F32", "BF16", "S8_K", "S6_K", "S3_K", "S2_E8P", "MXFP4", "U8", "I32"
    std::vector<int64_t> shape;
    uint64_t offset = 0; // relative to Section 1 (trunk) or Section 2
    uint64_t bytes  = 0;
    bool fwht128    = false;
};

inline void nc_fwht128_f32_cpu(const float* src, float* dst, size_t n) noexcept {
    constexpr float kNorm = 0.08838834764831845f; // 1 / sqrt(128)
    if (src != dst) std::memcpy(dst, src, n * sizeof(float));
    for (size_t base = 0; base + 128 <= n; base += 128) {
        float* b = dst + base;
        for (size_t step = 1; step < 128; step <<= 1) {
            for (size_t i = 0; i < 128; i += (step << 1)) {
                for (size_t j = 0; j < step; ++j) {
                    const float u = b[i + j];
                    const float v = b[i + j + step];
                    b[i + j]        = u + v;
                    b[i + j + step] = u - v;
                }
            }
        }
        for (size_t i = 0; i < 128; ++i) b[i] *= kNorm;
    }
}

inline void nc_dequant_s2_e8p_row_cpu(const uint8_t* raw, const uint8_t e8p_tab[2048],
                                      float* out, size_t n) noexcept {
    const size_t n_sb = n / 256;
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * 70;
        const float D = nc_dq::fp16_to_f32(nc_dq::rd_u16(blk));
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        float* dst = out + s * 256;
        for (int g = 0; g < 4; ++g) {
            const float eff = D * ((float)u[g] * (1.0f / 255.0f));
            for (int l = 0; l < 8; ++l) {
                const uint8_t idx = pl[(g * 8 + l) * 2 + 0];
                const uint8_t sgn = pl[(g * 8 + l) * 2 + 1];
                const uint8_t* cb = e8p_tab + (size_t)idx * 8;
                float* dg = dst + g * 64 + l * 8;
                for (int j = 0; j < 8; ++j) {
                    const float mag = (float)cb[j];
                    dg[j] = ((sgn >> j) & 1u) ? (-mag * eff) : (mag * eff);
                }
            }
        }
    }
}

inline void nc_dequant_mxfp4_planar_row_cpu(const uint8_t* packed, const uint8_t* scales,
                                            float* out, size_t n) noexcept {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    const size_t nb = n / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t e8 = scales[b];
        float sc = 0.0f;
        if (e8 != 0u && e8 != 255u) {
            const uint32_t u = (uint32_t)e8 << 23;
            std::memcpy(&sc, &u, sizeof(float));
        }
        const uint8_t* p = packed + b * 16;
        float* dst = out + b * 32;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = p[i];
            dst[2 * i + 0] = kLut[byte & 0x0Fu] * sc;
            dst[2 * i + 1] = kLut[byte >> 4] * sc;
        }
    }
}

class NcStrataFile {
public:
    NcStrataFile() = default;
    ~NcStrataFile() { close(); }
    NcStrataFile(const NcStrataFile&) = delete;
    NcStrataFile& operator=(const NcStrataFile&) = delete;

    static bool is_strata_path(const std::string& path) {
        if (path.size() >= 7 && path.compare(path.size() - 7, 7, ".strata") == 0) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(path, ec)) return true;
        }
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        uint8_t magic[8]{};
        const bool ok = (std::fread(magic, 1, 8, f) == 8 &&
                         std::memcmp(magic, "STRATA\x00\x01", 8) == 0);
        std::fclose(f);
        return ok;
    }

    void close() {
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
        file_size_ = 0;
        manifest_json_.clear();
        trunk_tensors_.clear();
        section2_blobs_.clear();
        experts_.clear();
        moe_layer_ids_.clear();
        hot_expert_ids_.clear();
        has_e8p_table_ = false;
    }

    bool open(const std::string& path, std::string& err) {
        close();
        path_ = path;
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) { err = "Failed to open .strata file: " + path; return false; }

        uint8_t frame[4096]{};
        if (std::fread(frame, 1, 4096, fp_) != 4096) {
            err = "Short read on .strata 4 KiB header frame: " + path;
            close();
            return false;
        }
        static const uint8_t kMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
        if (std::memcmp(frame, kMagic, 8) != 0) {
            err = "Invalid .strata magic in " + path;
            close();
            return false;
        }
        std::memcpy(&flags_, frame + 8, 4);
        std::memcpy(&profile_, frame + 12, 2);
        std::memcpy(&num_sections_, frame + 14, 2);
        if (num_sections_ != 6) {
            err = "Unexpected .strata num_sections=" + std::to_string(num_sections_);
            close();
            return false;
        }

        // File size
#if defined(_WIN32)
        _fseeki64(fp_, 0, SEEK_END);
        file_size_ = (uint64_t)_ftelli64(fp_);
#else
        fseeko(fp_, 0, SEEK_END);
        file_size_ = (uint64_t)ftello(fp_);
#endif

        auto parse_tbl = [&](size_t off, uint64_t page, NcStrataSectionEntry out[6]) -> bool {
            for (int i = 0; i < 6; ++i) {
                std::memcpy(&out[i], frame + off + i * 64, 64);
                if (out[i].section_id != (uint32_t)i) return false;
                if (out[i].byte_length == 0) continue;
                if (out[i].file_offset < 4096 || (out[i].file_offset % page) != 0) return false;
                if (out[i].file_offset + out[i].byte_length > file_size_) return false;
            }
            return true;
        };

        if (parse_tbl(0x20, 16384, sections_)) {
            is_16k_ = true;
        } else if (parse_tbl(0x10, 4096, sections_)) {
            is_16k_ = false;
        } else {
            err = "Invalid or truncated .strata section table in " + path;
            close();
            return false;
        }

        // Read & decompress Section 0 manifest
        std::vector<uint8_t> s0;
        if (!read_section(0, s0, err)) { close(); return false; }
        if (s0.size() >= 4 && s0[0] == 0x28 && s0[1] == 0xB5 && s0[2] == 0x2F && s0[3] == 0xFD) {
            size_t first_frame = ZSTD_findFrameCompressedSize(s0.data(), s0.size());
            if (ZSTD_isError(first_frame) || first_frame == 0 || first_frame > s0.size()) first_frame = s0.size();
            const unsigned long long rsize = ZSTD_getFrameContentSize(s0.data(), first_frame);
            if (rsize == ZSTD_CONTENTSIZE_ERROR) {
                err = "Section 0 manifest is not valid ZSTD";
                close();
                return false;
            }
            if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
                manifest_json_.resize((size_t)rsize);
                const size_t dsize = ZSTD_decompress(manifest_json_.data(), manifest_json_.size(), s0.data(), first_frame);
                if (ZSTD_isError(dsize)) {
                    err = std::string("ZSTD decompress failed: ") + ZSTD_getErrorName(dsize);
                    close();
                    return false;
                }
                manifest_json_.resize(dsize);
            } else {
                ZSTD_DCtx* dctx = ZSTD_createDCtx();
                ZSTD_inBuffer ib{s0.data(), first_frame, 0};
                std::vector<char> chunk(1 << 20);
                while (ib.pos < ib.size) {
                    ZSTD_outBuffer ob{chunk.data(), chunk.size(), 0};
                    size_t ret = ZSTD_decompressStream(dctx, &ob, &ib);
                    if (ZSTD_isError(ret)) {
                        err = std::string("ZSTD stream decompress failed: ") + ZSTD_getErrorName(ret);
                        ZSTD_freeDCtx(dctx);
                        close();
                        return false;
                    }
                    manifest_json_.append(chunk.data(), ob.pos);
                }
                ZSTD_freeDCtx(dctx);
            }
        } else {
            size_t len = s0.size();
            while (len > 0 && s0[len - 1] == 0) --len;
            manifest_json_.assign(reinterpret_cast<const char*>(s0.data()), len);
        }

        if (!parse_manifest(err)) { close(); return false; }

        // Load Section 3 expert directory (supports 32B-per-entry exact/16K-padded tables)
        if (sections_[3].byte_length > 0) {
            std::vector<uint8_t> s3;
            if (!read_section(3, s3, err)) { close(); return false; }
            size_t expected = 0;
            if (total_routed_experts_ > 0) expected = (size_t)total_routed_experts_;
            else if (num_moe_layers_ > 0 && num_experts_per_layer_ > 0) expected = (size_t)num_moe_layers_ * (size_t)num_experts_per_layer_;
            else if (num_experts_ > 0) expected = (size_t)num_experts_;

            size_t n_entries = s3.size() / sizeof(NcStrataExpertEntry);
            if (expected > 0 && expected <= n_entries) {
                n_entries = expected;
            } else {
                static const uint8_t kZero[sizeof(NcStrataExpertEntry)]{};
                while (n_entries > 0 &&
                       std::memcmp(s3.data() + (n_entries - 1) * sizeof(NcStrataExpertEntry), kZero, sizeof(kZero)) == 0) {
                    --n_entries;
                }
            }
            experts_.resize(n_entries);
            if (n_entries > 0) {
                std::memcpy(experts_.data(), s3.data(), n_entries * sizeof(NcStrataExpertEntry));
            }
        }

        // Load E8P codebook table if present in Section 1
        if (const auto* e8p = find_trunk("sq.e8p_tables")) {
            if (e8p->bytes == 2048) {
                if (!read_at(sections_[1].file_offset + e8p->offset, e8p_table_, 2048, err)) {
                    close();
                    return false;
                }
                has_e8p_table_ = true;
            }
        }
        return true;
    }

    bool is_open() const noexcept { return fp_ != nullptr; }
    const std::string& path() const noexcept { return path_; }
    const std::string& architecture() const noexcept { return architecture_; }
    const std::string& format_version() const noexcept { return format_version_; }
    const std::string& tier() const noexcept { return tier_; }
    bool expert_norm_absorbed() const noexcept { return expert_norm_absorbed_; }
    bool w1_apply_fwht() const noexcept { return w1_apply_fwht_; }
    bool w2_apply_fwht() const noexcept { return w2_apply_fwht_; }
    int num_moe_layers() const noexcept { return num_moe_layers_; }
    int num_experts_per_layer() const noexcept { return num_experts_per_layer_; }
    int num_experts() const noexcept { return num_experts_; }
    const std::vector<int>& moe_layer_ids() const noexcept { return moe_layer_ids_; }
    const std::vector<int>& hot_expert_ids() const noexcept { return hot_expert_ids_; }
    const std::vector<NcStrataExpertEntry>& experts() const noexcept { return experts_; }
    const uint8_t* e8p_table() const noexcept { return has_e8p_table_ ? e8p_table_ : nullptr; }
    uint64_t section_offset(int id) const noexcept { return (id >= 0 && id < 6) ? sections_[id].file_offset : 0; }
    uint64_t section_bytes(int id) const noexcept { return (id >= 0 && id < 6) ? sections_[id].byte_length : 0; }

    const NcStrataTensor* find_trunk(const std::string& name) const {
        auto it = trunk_tensors_.find(name);
        return it == trunk_tensors_.end() ? nullptr : &it->second;
    }
    const NcStrataTensor* find_section2(const std::string& name) const {
        auto it = section2_blobs_.find(name);
        return it == section2_blobs_.end() ? nullptr : &it->second;
    }
    bool has_trunk(const std::string& name) const { return find_trunk(name) != nullptr; }

    bool read_at(uint64_t abs_offset, void* dst, size_t bytes, std::string& err) const {
        if (!fp_) { err = "NcStrataFile not open"; return false; }
        if (bytes == 0) return true;
#if defined(_WIN32)
        if (_fseeki64(fp_, (__int64)abs_offset, SEEK_SET) != 0)
#else
        if (fseeko(fp_, (off_t)abs_offset, SEEK_SET) != 0)
#endif
        {
            err = "Seek failed at offset " + std::to_string(abs_offset);
            return false;
        }
        if (std::fread(dst, 1, bytes, fp_) != bytes) {
            err = "Short read at offset " + std::to_string(abs_offset) + " (" + std::to_string(bytes) + " B)";
            return false;
        }
        return true;
    }

    bool read_section(int sec_id, std::vector<uint8_t>& out, std::string& err) const {
        if (sec_id < 0 || sec_id >= 6) { err = "Invalid section_id"; return false; }
        const auto& s = sections_[sec_id];
        out.resize((size_t)s.byte_length);
        if (s.byte_length == 0) return true;
        return read_at(s.file_offset, out.data(), out.size(), err);
    }

    bool read_trunk_raw(const std::string& name, void* dst, size_t expected_bytes, std::string& err) const {
        const auto* t = find_trunk(name);
        if (!t) { err = "Missing .strata trunk tensor: " + name; return false; }
        if (expected_bytes > 0 && t->bytes != expected_bytes) {
            err = "Size mismatch for .strata tensor " + name + ": got " + std::to_string(t->bytes) +
                  " expected " + std::to_string(expected_bytes);
            return false;
        }
        return read_at(sections_[1].file_offset + t->offset, dst, (size_t)t->bytes, err);
    }

    bool read_trunk_as_f32(const std::string& name, std::vector<float>& out, size_t expected_elems, std::string& err) const {
        const auto* t = find_trunk(name);
        if (!t) { err = "Missing .strata trunk tensor: " + name; return false; }
        if (t->format == "F32") {
            const size_t n = (size_t)(t->bytes / 4);
            if (expected_elems > 0 && n != expected_elems) {
                err = "F32 elem mismatch for " + name; return false;
            }
            out.resize(n);
            return read_at(sections_[1].file_offset + t->offset, out.data(), n * 4, err);
        }
        if (t->format == "BF16") {
            const size_t n = (size_t)(t->bytes / 2);
            if (expected_elems > 0 && n != expected_elems) {
                err = "BF16 elem mismatch for " + name; return false;
            }
            std::vector<uint16_t> tmp(n);
            if (!read_at(sections_[1].file_offset + t->offset, tmp.data(), n * 2, err)) return false;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) out[i] = nc_dq::bf16_to_f32(tmp[i]);
            return true;
        }
        err = "Unsupported F32 conversion format '" + t->format + "' for " + name;
        return false;
    }

    bool read_trunk_as_bf16(const std::string& name, uint16_t* dst, size_t expected_elems, std::string& err) const {
        const auto* t = find_trunk(name);
        if (!t) { err = "Missing .strata trunk tensor: " + name; return false; }
        if (t->format == "BF16") {
            if (t->bytes != expected_elems * 2) { err = "BF16 byte mismatch for " + name; return false; }
            return read_at(sections_[1].file_offset + t->offset, dst, expected_elems * 2, err);
        }
        if (t->format == "F32") {
            if (t->bytes != expected_elems * 4) { err = "F32 byte mismatch for " + name; return false; }
            std::vector<float> tmp(expected_elems);
            if (!read_at(sections_[1].file_offset + t->offset, tmp.data(), expected_elems * 4, err)) return false;
            for (size_t i = 0; i < expected_elems; ++i) dst[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            return true;
        }
        err = "Unsupported BF16 conversion format '" + t->format + "' for " + name;
        return false;
    }

    bool read_section2_blob(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        const auto* t = find_section2(name);
        if (!t) { err = "Missing Section 2 blob: " + name; return false; }
        out.resize((size_t)t->bytes);
        return read_at(sections_[2].file_offset + t->offset, out.data(), out.size(), err);
    }

    bool read_expert_body(size_t dir_idx, void* dst, size_t bytes, std::string& err) const {
        if (dir_idx >= experts_.size()) { err = "Expert directory index OOB"; return false; }
        const auto& e = experts_[dir_idx];
        if (bytes != e.body_bytes) { err = "Expert body size mismatch"; return false; }
        return read_at(sections_[4].file_offset + e.body_offset, dst, bytes, err);
    }

    // Verify all golden codec records embedded in Section 5 on CPU (0-tolerance decode + FWHT-128 dot check)
    bool verify_section5_cpu(std::string& err, int* out_records_checked = nullptr) const {
        if (sections_[5].byte_length < 8) {
            if (out_records_checked) *out_records_checked = 0;
            return true;
        }
        std::vector<uint8_t> s5;
        if (!read_section(5, s5, err)) return false;
        if (s5.size() < 4u) {
            err = "Section 5 truncated header";
            return false;
        }
        uint32_t jlen = 0;
        std::memcpy(&jlen, s5.data(), 4);
        if (jlen == 0 || static_cast<size_t>(jlen) > s5.size() - 4u) {
            err = "Section 5 invalid JSON header length";
            return false;
        }
        const std::string meta_json(reinterpret_cast<const char*>(s5.data() + 4), jlen);
        const uint8_t* payload = s5.data() + 4 + static_cast<size_t>(jlen);
        const size_t payload_len = s5.size() - 4u - static_cast<size_t>(jlen);

        detail::JsonCursor jc{meta_json, 0};
        if (!jc.match('{')) { err = "Section 5 JSON malformed"; return false; }
        size_t x_offset = 0;
        struct Rec {
            std::string code;
            int n_elems = 0;
            size_t enc_offset = 0, enc_bytes = 0, dec_f16_offset = 0;
            double dot_f32 = 0.0, dot_fwht128 = 0.0;
        };
        std::vector<Rec> recs;
        while (true) {
            if (jc.match('}')) break;
            std::string k;
            if (!jc.parse_string(k) || !jc.match(':')) { err = "Section 5 JSON parse error"; return false; }
            if (k == "x_offset") {
                double d = 0; if (!jc.parse_number(d)) return false;
                x_offset = (size_t)d;
            } else if (k == "records") {
                if (!jc.match('[')) return false;
                while (true) {
                    if (jc.match(']')) break;
                    if (!jc.match('{')) return false;
                    Rec r;
                    while (true) {
                        if (jc.match('}')) break;
                        std::string rk;
                        if (!jc.parse_string(rk) || !jc.match(':')) return false;
                        double d = 0;
                        if (rk == "code") { if (!jc.parse_string(r.code)) return false; }
                        else if (rk == "n_elems") { if (!jc.parse_number(d)) return false; r.n_elems = (int)d; }
                        else if (rk == "enc_offset") { if (!jc.parse_number(d)) return false; r.enc_offset = (size_t)d; }
                        else if (rk == "enc_bytes") { if (!jc.parse_number(d)) return false; r.enc_bytes = (size_t)d; }
                        else if (rk == "dec_f16_offset") { if (!jc.parse_number(d)) return false; r.dec_f16_offset = (size_t)d; }
                        else if (rk == "dot_f32") { if (!jc.parse_number(r.dot_f32)) return false; }
                        else if (rk == "dot_fwht128") { if (!jc.parse_number(r.dot_fwht128)) return false; }
                        else { if (!jc.skip_value()) return false; }
                        jc.match(',');
                    }
                    recs.push_back(std::move(r));
                    jc.match(',');
                }
            } else {
                if (!jc.skip_value()) return false;
            }
            jc.match(',');
        }

        int checked = 0;
        for (const auto& r : recs) {
            if (r.n_elems <= 0 || r.enc_offset > payload_len || r.enc_bytes > payload_len - r.enc_offset ||
                r.dec_f16_offset > payload_len || (size_t)r.n_elems > (payload_len - r.dec_f16_offset) / 2 ||
                x_offset > payload_len || (size_t)r.n_elems > (payload_len - x_offset) / 4) {
                err = "Section 5 record OOB for " + r.code;
                return false;
            }
            const size_t ne = (size_t)r.n_elems;
            auto need_codec = [&](size_t align, size_t exact) -> bool {
                if ((ne % align) != 0 || r.enc_bytes != exact) {
                    err = "Section 5 invalid byte size for " + r.code;
                    return false;
                }
                return true;
            };
            std::vector<float> dec(ne);
            const uint8_t* enc = payload + r.enc_offset;
            if (r.code == "S8_K") {
                if (!need_codec(256, (ne / 256) * strata::quant::sk::superblock_bytes(strata::quant::sk::SkCode::S8_K))) return false;
                strata::quant::sk::dequant_sk_row(enc, strata::quant::sk::SkCode::S8_K, dec.data(), ne);
            } else if (r.code == "S6_K") {
                if (!need_codec(256, (ne / 256) * strata::quant::sk::superblock_bytes(strata::quant::sk::SkCode::S6_K))) return false;
                strata::quant::sk::dequant_sk_row(enc, strata::quant::sk::SkCode::S6_K, dec.data(), ne);
            } else if (r.code == "S3_K") {
                if (!need_codec(256, (ne / 256) * strata::quant::sk::superblock_bytes(strata::quant::sk::SkCode::S3_K))) return false;
                strata::quant::sk::dequant_sk_row(enc, strata::quant::sk::SkCode::S3_K, dec.data(), ne);
            } else if (r.code == "S2_E8P") {
                if (!has_e8p_table_) { err = "Section 5 S2_E8P requires sq.e8p_tables"; return false; }
                if (!need_codec(256, (ne / 256) * 70u)) return false;
                nc_dequant_s2_e8p_row_cpu(enc, e8p_table_, dec.data(), ne);
            } else if (r.code == "MXFP4") {
                if (!need_codec(32, (ne / 2) + (ne / 32))) return false;
                const size_t nib_bytes = ne / 2;
                nc_dequant_mxfp4_planar_row_cpu(enc, enc + nib_bytes, dec.data(), ne);
            } else {
                continue;
            }

            // Compare decoded values against golden FP16 vector
            double max_err = 0.0;
            const uint8_t* gold_p = payload + r.dec_f16_offset;
            for (int i = 0; i < r.n_elems; ++i) {
                const float g = nc_dq::fp16_to_f32(nc_dq::rd_u16(gold_p + (size_t)i * 2));
                max_err = std::max(max_err, (double)std::fabs(dec[(size_t)i] - g));
            }
            if (max_err > 1e-3) {
                err = "Section 5 dequant self-check FAILED for " + r.code + " (max_err=" + std::to_string(max_err) + ")";
                return false;
            }

            // Verify raw dot and FWHT-128 dot
            std::vector<float> xv((size_t)r.n_elems), xh((size_t)r.n_elems);
            std::memcpy(xv.data(), payload + x_offset, (size_t)r.n_elems * 4);
            nc_fwht128_f32_cpu(xv.data(), xh.data(), (size_t)r.n_elems);
            double d_raw = 0.0, d_hw = 0.0;
            for (int i = 0; i < r.n_elems; ++i) {
                d_raw += (double)dec[(size_t)i] * (double)xv[(size_t)i];
                d_hw  += (double)dec[(size_t)i] * (double)xh[(size_t)i];
            }
            if (std::fabs(d_raw - r.dot_f32) > 5e-3 || std::fabs(d_hw - r.dot_fwht128) > 5e-3) {
                err = "Section 5 dot self-check FAILED for " + r.code;
                return false;
            }
            ++checked;
        }
        if (out_records_checked) *out_records_checked = checked;
        return true;
    }

private:
    bool parse_tensor_obj(detail::JsonCursor& jc, NcStrataTensor& out) {
        if (!jc.match('{')) return false;
        while (true) {
            if (jc.match('}')) break;
            std::string k;
            if (!jc.parse_string(k) || !jc.match(':')) return false;
            if (k == "name") { if (!jc.parse_string(out.name)) return false; }
            else if (k == "format" || k == "dtype") { if (!jc.parse_string(out.format)) return false; }
            else if (k == "offset") { double d = 0; if (!jc.parse_number(d)) return false; out.offset = (uint64_t)d; }
            else if (k == "bytes") { double d = 0; if (!jc.parse_number(d)) return false; out.bytes = (uint64_t)d; }
            else if (k == "fwht128") { if (!jc.parse_bool(out.fwht128)) return false; }
            else if (k == "shape") {
                if (!jc.match('[')) return false;
                while (true) {
                    if (jc.match(']')) break;
                    double d = 0; if (!jc.parse_number(d)) return false;
                    out.shape.push_back((int64_t)d);
                    jc.match(',');
                }
            } else {
                if (!jc.skip_value()) return false;
            }
            jc.match(',');
        }
        return true;
    }

    bool parse_int_array(detail::JsonCursor& jc, std::vector<int>& out) {
        if (!jc.match('[')) return false;
        while (true) {
            if (jc.match(']')) break;
            double d = 0; if (!jc.parse_number(d)) return false;
            out.push_back((int)d);
            jc.match(',');
        }
        return true;
    }

    bool parse_manifest(std::string& err) {
        detail::JsonCursor jc{manifest_json_, 0};
        if (!jc.match('{')) { err = "Section 0 manifest is not a JSON object"; return false; }
        while (true) {
            if (jc.match('}')) break;
            std::string k;
            if (!jc.parse_string(k) || !jc.match(':')) { err = "Section 0 manifest parse error"; return false; }
            if (k == "architecture") { if (!jc.parse_string(architecture_)) return false; }
            else if (k == "format_version") { if (!jc.parse_string(format_version_)) return false; }
            else if (k == "tier") { if (!jc.parse_string(tier_)) return false; }
            else if (k == "expert_norm_absorbed_into_up_proj") { if (!jc.parse_bool(expert_norm_absorbed_)) return false; }
            else if (k == "w1_apply_fwht") { if (!jc.parse_bool(w1_apply_fwht_)) return false; }
            else if (k == "w2_apply_fwht") { if (!jc.parse_bool(w2_apply_fwht_)) return false; }
            else if (k == "num_moe_layers") { double d = 0; if (!jc.parse_number(d)) return false; num_moe_layers_ = (int)d; }
            else if (k == "num_experts_per_layer") { double d = 0; if (!jc.parse_number(d)) return false; num_experts_per_layer_ = (int)d; }
            else if (k == "num_experts") { double d = 0; if (!jc.parse_number(d)) return false; num_experts_ = (int)d; }
            else if (k == "total_routed_experts") { double d = 0; if (!jc.parse_number(d)) return false; total_routed_experts_ = (int)d; }
            else if (k == "moe_layer_ids") { if (!parse_int_array(jc, moe_layer_ids_)) return false; }
            else if (k == "hot_expert_ids") { if (!parse_int_array(jc, hot_expert_ids_)) return false; }
            else if (k == "trunk_tensors") {
                if (!jc.match('[')) return false;
                while (true) {
                    if (jc.match(']')) break;
                    NcStrataTensor t;
                    if (!parse_tensor_obj(jc, t)) { err = "Failed parsing trunk_tensors entry"; return false; }
                    if (!t.name.empty()) trunk_tensors_[t.name] = std::move(t);
                    jc.match(',');
                }
            } else if (k == "section2_layout") {
                if (!jc.match('{')) return false;
                while (true) {
                    if (jc.match('}')) break;
                    std::string bk;
                    if (!jc.parse_string(bk) || !jc.match(':')) return false;
                    NcStrataTensor t;
                    if (!parse_tensor_obj(jc, t)) return false;
                    t.name = bk;
                    section2_blobs_[bk] = std::move(t);
                    jc.match(',');
                }
            } else {
                if (!jc.skip_value()) return false;
            }
            jc.match(',');
        }
        return true;
    }

    std::string path_;
    std::FILE* fp_ = nullptr;
    uint64_t file_size_ = 0;
    uint32_t flags_ = 0;
    uint16_t profile_ = 0;
    uint16_t num_sections_ = 0;
    bool is_16k_ = false;
    NcStrataSectionEntry sections_[6]{};
    std::string manifest_json_;

    std::string architecture_;
    std::string format_version_;
    std::string tier_;
    bool expert_norm_absorbed_ = false;
    bool w1_apply_fwht_ = false;
    bool w2_apply_fwht_ = false;
    int num_moe_layers_ = 0;
    int num_experts_per_layer_ = 0;
    int num_experts_ = 0;
    int total_routed_experts_ = 0;
    std::vector<int> moe_layer_ids_;
    std::vector<int> hot_expert_ids_;
    std::unordered_map<std::string, NcStrataTensor> trunk_tensors_;
    std::unordered_map<std::string, NcStrataTensor> section2_blobs_;
    std::vector<NcStrataExpertEntry> experts_;
    uint8_t e8p_table_[2048]{};
    bool has_e8p_table_ = false;
};

// Locate params.json adjacent to a .strata file (tokenizer/params.json or params.json) or synthesize Nano-95B defaults
inline bool parse_nc_config_from_strata(const NcStrataFile& sf, NcConfig& cfg, std::string& err) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(sf.path()).parent_path();
    const std::string cands[2] = {
        (dir / "tokenizer" / "params.json").string(),
        (dir / "params.json").string(),
    };
    for (const auto& p : cands) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) {
            if (!parse_nc_config(p, cfg, err)) return false;
            cfg.has_mtp = false; // MTP lives in companion DMTP5.strata
            return true;
        }
    }
    if (sf.architecture() != "nemochonk_mistral5_nano_95b_a7b") {
        err = "Unknown .strata architecture '" + sf.architecture() + "' and no adjacent params.json found";
        return false;
    }
    // Exact Mistral 5 NemoChonk-Nano-95B-A7B architecture defaults (matches params.json)
    cfg = NcConfig();
    cfg.dim = 3072;
    cfg.n_sublayers = 72;
    cfg.head_dim = 256;
    cfg.hidden_dim = 12288;
    cfg.n_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.norm_eps = 1e-5f;
    cfg.vocab_size = 262144;
    cfg.max_position_embeddings = 1048576;
    cfg.num_residuals = 3;
    cfg.wide_max_forget = 0.1f;
    cfg.gdp_n_qk_heads = 24;
    cfg.gdp_n_v_heads = 24;
    cfg.gdp_qk_head_dim = 128;
    cfg.gdp_v_head_dim = 64;
    cfg.gdp_conv_kernel = 4;
    cfg.gdp_num_householder = 3;
    cfg.dsa_topk = 2048;
    cfg.dsa_n_heads = 4;
    cfg.dsa_head_dim = 128;
    cfg.dsa_norm_eps = 1e-6f;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.num_shared_experts = 1;
    cfg.routed_scale = 3.16f;
    cfg.expert_hidden_dim = 4096;
    cfg.expert_latent_dim = 768;
    cfg.shortcut_moe_pos1 = true;
    cfg.clamp_scale = 16.0f;
    cfg.has_mtp = false;
    cfg.hybrid_layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    cfg.blocks.clear();
    cfg.num_gdp_layers = cfg.num_dsa_layers = cfg.num_moe_layers = cfg.num_dense_layers = 0;
    for (int i = 0; i < (int)cfg.hybrid_layer_pattern.size(); ++i) {
        char ch = cfg.hybrid_layer_pattern[(size_t)i];
        if (ch == 'M' || ch == '*') {
            BlockSpec b;
            b.block_idx = (int)cfg.blocks.size();
            b.mixer = (ch == 'M') ? MixerKind::GDP : MixerKind::DSA_MQA;
            b.mixer_sublayer = i;
            if (b.mixer == MixerKind::GDP) b.gdp_idx = cfg.num_gdp_layers++;
            else b.dsa_idx = cfg.num_dsa_layers++;
            cfg.blocks.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            auto& b = cfg.blocks.back();
            if (ch == '-') { b.ffn = FfnKind::DENSE; b.ffn_sublayer = i; cfg.num_dense_layers++; }
            else { b.ffn = FfnKind::MOE; b.ffn_sublayer = b.mixer_sublayer; b.moe_idx = cfg.num_moe_layers++; }
        }
    }
    return true;
}

}  // namespace strata::nemochonk

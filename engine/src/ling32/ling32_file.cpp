// src/ling32/ling32_file.cpp - see include/strata/ling32/ling32_file.hpp
#include "strata/ling32/ling32_file.hpp"

#include "ling32_gguf.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::ling32 {

namespace {
float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? std::nanf("") : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    return s ? -v : v;
}
}  // namespace

Ling32File::Ling32File() = default;
Ling32File::~Ling32File() = default;

void Ling32File::close() {
    rd_.close();
    gguf_.reset();
    man_ = Manifest{};
    path_.clear();
}

uint64_t Ling32File::section_offset(int id) const {
    if (gguf_) return 0;
    return rd_.header().sections[id].file_offset;
}

uint64_t Ling32File::section_bytes(int id) const {
    if (gguf_) return id == 4 ? gguf_->sec4_bytes : 0;
    return rd_.header().sections[id].byte_length;
}

const std::vector<artifact::StrataExpertEntry>& Ling32File::expert_directory() const noexcept {
    return gguf_ ? gguf_->expert_dir : rd_.expert_directory();
}

bool Ling32File::open(const std::string& path, std::string& err, bool keep_text) {
    close();
    {
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        uint32_t magic = 0;
        const bool is_gguf_magic = fp && std::fread(&magic, 1, 4, fp) == 4 && magic == 0x46554747u;
        if (fp) std::fclose(fp);
        if (is_gguf_magic) {
            auto g = std::make_unique<GgufSource>();
            if (!g->open(path, man_, err, keep_text)) return false;
            gguf_ = std::move(g);
            path_ = path;
            return true;
        }
    }
    if (!rd_.open(path, err)) return false;
    path_ = path;
    if (rd_.header().layout != artifact::StrataLayout::Page16K) {
        err = "not a .strata v1.1 file (the 16 KiB layout, section table at 0x20): " + path;
        rd_.close();
        return false;
    }
    if (strata_file_family(rd_) != ModelFamily::Ling32Air) {
        err = "this .strata file is not a Ling-3.2-Air (bailing_moe_v3) file";
        rd_.close();
        return false;
    }
    if (!parse_manifest(rd_.manifest_json(), man_, err, keep_text)) {
        rd_.close();
        return false;
    }
    return true;
}

bool Ling32File::read_tensor(const TensorInfo& t, int section, std::vector<uint8_t>& out, std::string& err) const {
    out.resize(static_cast<size_t>(t.bytes));
    return read_tensor(t, section, out.data(), err);
}

bool Ling32File::read_tensor(const TensorInfo& t, int section, void* dst, std::string& err) const {
    if (section != 1 && section != 2) { err = "tensor section must be 1 or 2"; return false; }
    if (gguf_) {
        if (section != 1) { err = "GGUF model has no Section 2 tensor " + t.name; return false; }
        return gguf_->read_trunk_tensor(t, dst, err);
    }
    const auto& s = rd_.header().sections[section];
    if (t.off + t.bytes > s.byte_length) { err = "tensor " + t.name + " runs past its section"; return false; }
    return rd_.read_at(s.file_offset + t.off, dst, static_cast<size_t>(t.bytes), err);
}

bool Ling32File::read_expert_slab(int il, int eid, void* dst, std::string& err) const {
    if (gguf_) return gguf_->read_expert_slab(man_.cfg, il, eid, dst, err);
    const auto& e = expert(il, eid);
    return rd_.read_at(section_offset(4) + e.body_offset, dst, e.body_bytes, err);
}

bool Ling32File::transcode_all_experts(void* dst, size_t dst_bytes, std::string& err) const {
    if (!gguf_) { err = "transcode_all_experts is only for GGUF sources"; return false; }
    return gguf_->transcode_all_experts(man_.cfg, dst, dst_bytes, err);
}

bool Ling32File::read_float(const TensorInfo& t, int section, std::vector<float>& out, std::string& err) const {
    std::vector<uint8_t> raw;
    if (!read_tensor(t, section, raw, err)) return false;
    const size_t n = static_cast<size_t>(t.numel());
    out.resize(n);
    switch (t.fmt) {
    case Fmt::F32:
        if (raw.size() != n * 4) { err = t.name + ": byte count"; return false; }
        std::memcpy(out.data(), raw.data(), n * 4);
        return true;
    case Fmt::BF16:
        if (raw.size() != n * 2) { err = t.name + ": byte count"; return false; }
        for (size_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, raw.data() + 2 * i, 2); out[i] = bf16_to_f32(b); }
        return true;
    case Fmt::F16:
        if (raw.size() != n * 2) { err = t.name + ": byte count"; return false; }
        for (size_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, raw.data() + 2 * i, 2); out[i] = f16_to_f32(b); }
        return true;
    case Fmt::S4_K: case Fmt::S5_K: case Fmt::S6_K: case Fmt::S8_K: {
        const int code = fmt_sk_code(t.fmt);
        if (n % 256 != 0 || raw.size() != n / 256 * sk_superblock_bytes(code)) { err = t.name + ": S_K byte count"; return false; }
        quant::sk::dequant_sk_row(raw.data(), static_cast<quant::sk::SkCode>(code), out.data(), n);
        return true;
    }
    default:
        err = t.name + ": not a float tensor";
        return false;
    }
}

bool Ling32File::validate_directory(std::string& err) const {
    const Cfg& c = man_.cfg;
    const auto& dir = expert_directory();
    const size_t want = static_cast<size_t>(man_.n_moe) * man_.n_experts_per_layer;
    if (dir.size() != want) { err = "Section 3 holds " + std::to_string(dir.size()) + " entries, the manifest says " + std::to_string(want); return false; }
    const uint64_t sec4 = section_bytes(4);
    struct Item { uint32_t rank, layer; const artifact::StrataExpertEntry* e; };
    std::vector<Item> items;
    items.reserve(dir.size());
    const uint64_t sb_gu_n = static_cast<uint64_t>(2 * c.I_moe) * c.D / 256, sb_dn_n = static_cast<uint64_t>(c.D) * c.I_moe / 256;
    for (int m = 0; m < man_.n_moe; ++m) {
        for (int eid = 0; eid < man_.n_experts_per_layer; ++eid) {
            const auto& e = dir[static_cast<size_t>(m) * man_.n_experts_per_layer + eid];
            const std::string tag = "expert (layer " + std::to_string(m + c.first_k_dense) + ", id " + std::to_string(eid) + "): ";
            if (e.expert_id != eid) { err = tag + "directory says id " + std::to_string(e.expert_id); return false; }
            if (e.body_offset % kPage16K != 0 || e.body_bytes % kPage16K != 0) { err = tag + "slab is not 16 KiB aligned"; return false; }
            if (e.body_offset + e.body_bytes > sec4) { err = tag + "slab runs past Section 4"; return false; }
            const int gc = e.gu_code_id, dc = e.dn_code_id;
            if (!sk_superblock_bytes(gc) || !sk_superblock_bytes(dc)) { err = tag + "unknown codec id"; return false; }
            const uint64_t dn_off = static_cast<uint64_t>(2 * c.I_moe) + sb_gu_n * sk_superblock_bytes(gc);
            const uint64_t raw = dn_off + sb_dn_n * sk_superblock_bytes(dc);
            if (e.dn_offset != dn_off) { err = tag + "dn_offset " + std::to_string(e.dn_offset) + " != " + std::to_string(dn_off); return false; }
            if (raw > e.body_bytes || e.body_bytes - raw >= kPage16K) { err = tag + "body_bytes is not the slab rounded up to a page"; return false; }
            items.push_back({e.aux_offsets[0], static_cast<uint32_t>(m), &e});
        }
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.rank != b.rank ? a.rank < b.rank : a.layer < b.layer; });
    uint64_t at = 0;
    for (const auto& it : items) {
        if (it.e->body_offset != at) {
            err = "Section 4 is not (rank, layer) ordered without a gap: rank " + std::to_string(it.rank) + " layer " + std::to_string(it.layer + c.first_k_dense) +
                  " at " + std::to_string(it.e->body_offset) + ", expected " + std::to_string(at);
            return false;
        }
        at += it.e->body_bytes;
    }
    if (at != sec4) { err = "Section 4 length " + std::to_string(sec4) + " != sum of slabs " + std::to_string(at); return false; }
    return true;
}

bool Ling32File::load_rank_map(std::vector<uint16_t>& r2e, std::vector<uint16_t>& e2r, std::string& err) const {
    if (gguf_) {
        const size_t n = static_cast<size_t>(man_.n_moe) * man_.n_experts_per_layer;
        r2e.resize(n);
        e2r.resize(n);
        for (int m = 0; m < man_.n_moe; ++m)
            for (int e = 0; e < man_.n_experts_per_layer; ++e) {
                r2e[static_cast<size_t>(m) * man_.n_experts_per_layer + e] = static_cast<uint16_t>(e);
                e2r[static_cast<size_t>(m) * man_.n_experts_per_layer + e] = static_cast<uint16_t>(e);
            }
        return true;
    }
    const TensorInfo* a = man_.find2("sq.rank_map.rank_to_eid");
    const TensorInfo* b = man_.find2("sq.rank_map.eid_to_rank");
    if (!a || !b) { err = "Section 2 has no sq.rank_map tensors"; return false; }
    const size_t n = static_cast<size_t>(man_.n_moe) * man_.n_experts_per_layer;
    if (a->numel() != static_cast<int64_t>(n) || b->numel() != static_cast<int64_t>(n) || a->bytes != n * 2 || b->bytes != n * 2) {
        err = "sq.rank_map tensors have the wrong size";
        return false;
    }
    r2e.resize(n);
    e2r.resize(n);
    return read_tensor(*a, 2, r2e.data(), err) && read_tensor(*b, 2, e2r.data(), err);
}

}  // namespace strata::ling32

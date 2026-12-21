// src/q4lite/q4_file.cpp - see include/strata/q4lite/q4_file.hpp
#include "strata/q4lite/q4_file.hpp"

#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strata::q4lite {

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
// A tensor's offset and byte count are the manifest's numbers: they are checked against the section before anything is read or sized
// for them.  off + bytes can wrap, so the test is against what is left after off.
bool in_section(const artifact::StrataHeader& h, const TensorInfo& t, int section, std::string& err) {
    if (section != 1 && section != 2) { err = "tensor section must be 1 or 2"; return false; }
    const uint64_t len = h.sections[section].byte_length;
    if (t.off > len || t.bytes > len - t.off) {
        err = "tensor " + t.name + " runs past its section (offset " + std::to_string(t.off) + ", " + std::to_string(t.bytes) + " bytes; Section " +
              std::to_string(section) + " holds " + std::to_string(len) + ")";
        return false;
    }
    return true;
}
}  // namespace

bool Q4File::open(const std::string& path, std::string& err, bool keep_text) {
    close();
    if (!rd_.open(path, err)) return false;
    path_ = path;
    if (rd_.header().layout != artifact::StrataLayout::Page16K) {
        err = "not a .strata v1.1 file (the 16 KiB layout, section table at 0x20): " + path;
        rd_.close();
        return false;
    }
    if (!parse_manifest(rd_.manifest_json(), man_, err, keep_text)) {
        rd_.close();
        return false;
    }
    return true;
}

bool Q4File::read_tensor(const TensorInfo& t, int section, std::vector<uint8_t>& out, std::string& err) const {
    if (!in_section(rd_.header(), t, section, err)) return false;   // before the buffer is sized: the size is the file's
    out.resize(static_cast<size_t>(t.bytes));
    return read_tensor(t, section, out.data(), err);
}

bool Q4File::read_tensor(const TensorInfo& t, int section, void* dst, std::string& err) const {
    if (!in_section(rd_.header(), t, section, err)) return false;
    return rd_.read_at(rd_.header().sections[section].file_offset + t.off, dst, static_cast<size_t>(t.bytes), err);
}

bool Q4File::read_float(const TensorInfo& t, int section, std::vector<float>& out, std::string& err) const {
    std::vector<uint8_t> raw;
    if (!read_tensor(t, section, raw, err)) return false;
    // numel() is the manifest's shape: the bytes must hold it before `out` is sized for it (divisions, so n * 4 cannot wrap)
    const size_t n = static_cast<size_t>(t.numel());
    switch (t.fmt) {
    case Fmt::F32:
        if (raw.size() % 4 != 0 || raw.size() / 4 != n) { err = t.name + ": byte count"; return false; }
        out.resize(n);
        std::memcpy(out.data(), raw.data(), n * 4);
        return true;
    case Fmt::BF16:
        if (raw.size() % 2 != 0 || raw.size() / 2 != n) { err = t.name + ": byte count"; return false; }
        out.resize(n);
        for (size_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, raw.data() + 2 * i, 2); out[i] = bf16_to_f32(b); }
        return true;
    case Fmt::F16:
        if (raw.size() % 2 != 0 || raw.size() / 2 != n) { err = t.name + ": byte count"; return false; }
        out.resize(n);
        for (size_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, raw.data() + 2 * i, 2); out[i] = f16_to_f32(b); }
        return true;
    case Fmt::S4_K: case Fmt::S5_K: case Fmt::S6_K: case Fmt::S8_K: {
        const int code = ling32::fmt_sk_code(t.fmt);
        const size_t sb = static_cast<size_t>(sk_bytes(code));
        if (n % 256 != 0 || raw.size() % sb != 0 || raw.size() / sb != n / 256) { err = t.name + ": S_K byte count"; return false; }
        out.resize(n);
        quant::sk::dequant_sk_row(raw.data(), static_cast<quant::sk::SkCode>(code), out.data(), n);
        return true;
    }
    default:
        err = t.name + ": not a float tensor (" + t.fmt_str + ")";
        return false;
    }
}

bool Q4File::validate_directory(std::string& err) const {
    const Q4Cfg& c = man_.cfg;
    const auto& dir = rd_.expert_directory();
    const size_t want = static_cast<size_t>(man_.n_moe) * man_.n_experts_per_layer;
    if (dir.size() != want) { err = "Section 3 holds " + std::to_string(dir.size()) + " entries, the manifest says " + std::to_string(want); return false; }
    const uint64_t sec4 = section_bytes(4);
    const uint64_t sb_gu_n = static_cast<uint64_t>(2 * c.I_moe) * c.D / 256, sb_dn_n = static_cast<uint64_t>(c.D) * c.I_moe / 256;
    struct Item { uint64_t off, bytes; };
    std::vector<Item> items;
    items.reserve(dir.size());
    for (int m = 0; m < man_.n_moe; ++m)
        for (int eid = 0; eid < man_.n_experts_per_layer; ++eid) {
            const auto& e = dir[static_cast<size_t>(m) * man_.n_experts_per_layer + eid];
            const std::string tag = "expert (layer " + std::to_string(m) + ", id " + std::to_string(eid) + "): ";
            if (e.expert_id != eid) { err = tag + "directory says id " + std::to_string(e.expert_id); return false; }
            if (e.body_offset % kPage16K != 0 || e.body_bytes % kPage16K != 0) { err = tag + "slab is not 16 KiB aligned"; return false; }
            if (e.body_offset + e.body_bytes > sec4) { err = tag + "slab runs past Section 4"; return false; }
            const int gc = e.gu_code_id, dc = e.dn_code_id;
            if (!sk_bytes(gc) || !sk_bytes(dc)) { err = tag + "unknown codec id"; return false; }
            const uint64_t dn_off = static_cast<uint64_t>(2 * c.I_moe) + sb_gu_n * sk_bytes(gc);
            const uint64_t raw = dn_off + sb_dn_n * sk_bytes(dc);
            if (e.dn_offset != dn_off) { err = tag + "dn_offset " + std::to_string(e.dn_offset) + " != " + std::to_string(dn_off); return false; }
            if (raw > e.body_bytes || e.body_bytes - raw >= kPage16K) { err = tag + "body_bytes is not the slab rounded up to a page"; return false; }
            items.push_back({e.body_offset, e.body_bytes});
        }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.off < b.off; });
    uint64_t at = 0;
    for (const auto& it : items) {
        if (it.off != at) { err = "Section 4 has a gap or overlap at " + std::to_string(at); return false; }
        at += it.bytes;
    }
    if (at != sec4) { err = "Section 4 length " + std::to_string(sec4) + " != sum of slabs " + std::to_string(at); return false; }
    return true;
}

}  // namespace strata::q4lite

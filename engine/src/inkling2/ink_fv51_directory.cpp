// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_fv51_directory.h"

#define STB_IMAGE_STATIC
#define STBI_ONLY_ZLIB
#define STBI_SUPPORT_ZLIB
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <string_view>

namespace ink2::fv51 {
namespace {

constexpr size_t manifest_offset = 44;
constexpr size_t manifest_limit = 16 * 1024 * 1024;
constexpr size_t tile_columns = 576;

uint64_t integer(const JVal& value) {
    if (value.t != JVal::NUM || !value.is_int || value.inum < 0) {
        throw std::runtime_error("FV51: expected an unsigned integer");
    }
    return static_cast<uint64_t>(value.inum);
}

bool shape_is(const JVal& value, size_t first, size_t second) {
    return value.t == JVal::ARR && value.a.size() == 2 &&
           integer(value[0]) == first && integer(value[1]) == second;
}

} // namespace

Directory Directory::read(std::span<const uint8_t> header, uint64_t file_size) {
    if (header.size() < manifest_offset ||
        std::string_view(reinterpret_cast<const char*>(header.data()), 8) != "FERMV510") {
        throw std::runtime_error("FV51: expected a server weight file");
    }
    size_t packed_bytes = 0;
    for (unsigned i = 0; i < 4; ++i) packed_bytes |= size_t(header[8 + i]) << (8 * i);
    if (packed_bytes == 0 || packed_bytes > manifest_limit ||
        packed_bytes > header.size() - manifest_offset) {
        throw std::runtime_error("FV51: truncated or oversized directory");
    }
    std::string json(manifest_limit, '\0');
    const int decoded = stbi_zlib_decode_buffer(json.data(), int(json.size()),
        reinterpret_cast<const char*>(header.data() + manifest_offset), int(packed_bytes));
    if (decoded <= 0) throw std::runtime_error("FV51: could not inflate directory");
    json.resize(static_cast<size_t>(decoded));
    const auto manifest = json_parse(json);
    if (manifest.at("format").str() != "fermion_v51_wire_v1" ||
        integer(manifest.at("total_bytes")) != file_size) {
        throw std::runtime_error("FV51: unsupported format or incomplete weight file");
    }
    uint64_t offset = integer(manifest.at("header_bytes"));
    if (offset < manifest_offset + packed_bytes || offset > manifest_limit || offset > file_size) {
        throw std::runtime_error("FV51: tensor data begins outside the expected range");
    }
    const auto& records = manifest.at("entries");
    if (records.t != JVal::ARR || records.a.empty()) {
        throw std::runtime_error("FV51: missing tensor directory");
    }
    Directory result;
    result.file_size_ = file_size;
    for (const auto& record : records.a) {
        const auto& fields = record[0];
        const uint64_t size = integer(record[1]);
        const auto& kind = fields[2].str();
        if (size > file_size - offset || (kind == "const" && size != 0)) {
            throw std::runtime_error("FV51: invalid tensor byte range");
        }
        Entry entry{kind, {}, {offset, size}, {}};
        if (kind == "array" || kind == "const") {
            entry.dtype = fields[3].str();
            entry.metadata = fields[4];
        } else if (fields.a.size() > 3 && fields[3].t == JVal::OBJ) {
            // side_v51 / vocab entries carry their descriptor object in fields[3]
            entry.metadata = fields[3];
        }
        auto key = std::make_pair(fields[0].str(), fields[1].str());
        if (!result.entries_.emplace(std::move(key), std::move(entry)).second) {
            throw std::runtime_error("FV51: duplicate tensor name");
        }
        offset += size;
    }
    if (offset != file_size) throw std::runtime_error("FV51: tensor directory is incomplete");
    return result;
}

const Directory::Entry& Directory::get(const std::string& section, const std::string& name) const {
    auto it = entries_.find({section, name});
    if (it == entries_.end()) throw std::runtime_error("FV51: missing " + section + "/" + name);
    return it->second;
}

Expert Directory::expert(std::span<const uint8_t> mapped_file, unsigned layer,
                         bool gate_up, unsigned expert_id) const {
    if (mapped_file.size() != file_size_ || layer >= 24) {
        throw std::runtime_error("FV51: invalid mapping or physical layer");
    }
    const std::string section = (layer < 10 ? "L0" : "L") + std::to_string(layer);
    const std::string side = gate_up ? "gu::" : "dn::";
    const auto& shape = get(section, side + "shape");
    if (shape.kind != "const" || shape.metadata.t != JVal::ARR || shape.metadata.a.size() != 3 ||
        integer(shape.metadata[0]) != 128 || expert_id >= 128) {
        throw std::runtime_error("FV51: unexpected routed expert count");
    }
    const uint32_t rows = 2304;
    const uint32_t columns = gate_up ? 2304 : 1152;
    if (integer(shape.metadata[1]) != rows || integer(shape.metadata[2]) != columns ||
        get(section, side + "kind").metadata.str() != "v51_hyb_l16_tb") {
        throw std::runtime_error("FV51: unexpected expert projection layout");
    }
    const auto& rates = get(section, side + "rates");
    if (rates.kind != "array" || rates.dtype != "|i1" || rates.range.size != 128) {
        throw std::runtime_error("FV51: invalid rate table");
    }
    const auto rate_table = mapped_file.subspan(rates.range.offset, 128);
    const uint8_t rate = rate_table[expert_id];
    if (rate < 4 || rate > 8) throw std::runtime_error("FV51: unsupported expert rate");
    uint64_t ordinal = 0;
    for (unsigned i = 0; i < expert_id; ++i) ordinal += rate_table[i] == rate;
    const uint64_t tiles = uint64_t(rows) * (columns / tile_columns);
    const uint64_t bytes = tiles * (18 * rate);
    const auto& group = get(section, side + "p_r" + std::to_string(rate));
    const auto& scales = get(section, side + "alpha");
    if (group.kind != "array" || group.dtype != "|u1" || group.range.size % (18 * rate) != 0 ||
        !shape_is(group.metadata, group.range.size / (18 * rate), 18 * rate) ||
        (ordinal + 1) * bytes > group.range.size ||
        scales.kind != "array" || scales.dtype != "<f2" || scales.range.size != 128 * rows * 2 ||
        !shape_is(scales.metadata, 128, rows)) {
        throw std::runtime_error("FV51: expert payload or scale table is out of bounds");
    }
    return {{group.range.offset + ordinal * bytes, bytes},
            {scales.range.offset + expert_id * rows * 2, rows * 2}, rows, columns, rate};
}

} // namespace ink2::fv51

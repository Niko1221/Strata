// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <utility>

#include "ink_json.h"

namespace ink2::fv51 {

struct FileRange {
    uint64_t offset;
    uint64_t size;
};

struct Expert {
    FileRange packed;
    FileRange scales_f16;
    uint32_t rows;
    uint32_t columns;
    uint8_t rate;
};

class Directory {
public:
    static Directory read(std::span<const uint8_t> header, uint64_t file_size);
    Expert expert(std::span<const uint8_t> mapped_file, unsigned layer,
                  bool gate_up, unsigned expert_id) const;
    size_t entry_count() const noexcept { return entries_.size(); }

private:
    struct Entry {
        std::string kind;
        std::string dtype;
        FileRange range;
        JVal metadata;
    };

    const Entry& get(const std::string& section, const std::string& name) const;
    uint64_t file_size_ = 0;
    std::map<std::pair<std::string, std::string>, Entry> entries_;
};

} // namespace ink2::fv51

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
    struct Entry {
        std::string kind;
        std::string dtype;
        FileRange range;
        JVal metadata;
    };

    static Directory read(std::span<const uint8_t> header, uint64_t file_size);
    Expert expert(std::span<const uint8_t> mapped_file, unsigned layer,
                  bool gate_up, unsigned expert_id) const;
    size_t entry_count() const noexcept { return entries_.size(); }
    uint64_t file_size() const noexcept { return file_size_; }

    // Direct access for the native FV51 model source (ink_fv51_source.cpp): any
    // manifest entry by section/name, without the expert-shape checks above.
    const Entry& entry(const std::string& section, const std::string& name) const {
        return get(section, name);
    }
    bool has_entry(const std::string& section, const std::string& name) const {
        return entries_.find({section, name}) != entries_.end();
    }

private:
    const Entry& get(const std::string& section, const std::string& name) const;
    uint64_t file_size_ = 0;
    std::map<std::pair<std::string, std::string>, Entry> entries_;
};

} // namespace ink2::fv51

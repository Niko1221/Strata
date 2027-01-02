// =============================================================================
// engine/src/nemochonk/metal/nemochonk_metal_main.cpp
//
// Apple Silicon macOS Metal runner (`strata-nemochonk-metal`) for `.strata v1.2`:
//   - Maps 16 KiB-aligned sections zero-copy (`newBufferWithBytesNoCopy`,
//     `MTLResourceStorageModeShared`, 0 H2D copy on Apple Silicon UMA)
//   - Dispatches C1..C8 continuous batches in a single `MTLCommandBuffer`
//   - Arm64 NEON assist for CPU-resident experts via `JoinWord`
// =============================================================================

#include "nemochonk_metal_engine.hpp"
#include "strata/artifact/strata_layout.hpp"
#include "strata/artifact/strata_reader.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.0.0"
#endif

namespace {

struct MappedStrataFile {
    int fd = -1;
    uint8_t* map_ptr = nullptr;
    size_t map_len = 0;

    ~MappedStrataFile() { close(); }

    bool open_mmap(const std::string& path, std::string& err) {
#if defined(_WIN32)
        (void)path;
        err = "mmap requires POSIX macOS/Linux";
        return false;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + path;
            return false;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            err = "fstat failed on " + path;
            close();
            return false;
        }
        map_len = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed on " + path;
            close();
            return false;
        }
        map_ptr = static_cast<uint8_t*>(p);
        return true;
#endif
    }

    void close() {
#if !defined(_WIN32)
        if (map_ptr) {
            ::munmap(map_ptr, map_len);
            map_ptr = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        map_len = 0;
    }
};

void print_usage(const char* argv0) {
    std::printf(
        "Usage:\n"
        "  %s --version\n"
        "  %s --info FILE.strata\n"
        "  %s --model FILE.strata [--kernels DIR] [--batch-slots N] [--gen N]\n",
        argv0, argv0, argv0);
}

int run_info(const std::string& path) {
    strata::artifact::StrataFileReader reader;
    std::string err;
    if (!reader.open(path, err)) {
        std::fprintf(stderr, "strata-nemochonk-metal: %s\n", err.c_str());
        return 1;
    }
    const auto& hdr = reader.header();
    std::printf("strata-nemochonk-metal %s  file=%s\n", NEMOCHONK_VERSION, path.c_str());
    std::printf("  layout=%s  page_size=%u  sections=%u  experts=%zu\n",
                hdr.layout == strata::artifact::StrataLayout::Page16K ? "16KiB" : "4KiB",
                hdr.page_size, hdr.num_sections, reader.expert_directory().size());
    for (int i = 0; i < 6; ++i) {
        const auto& s = hdr.sections[i];
        const bool aligned_16k = (s.file_offset % strata::nemochonk::kPageAlignBytes == 0) &&
                                 (s.byte_length % strata::nemochonk::kPageAlignBytes == 0);
        std::printf("  sec[%d]: off=%llu len=%llu 16k_nocopy=%s\n",
                    i,
                    static_cast<unsigned long long>(s.file_offset),
                    static_cast<unsigned long long>(s.byte_length),
                    aligned_16k ? "yes" : "no");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string info_path;
    std::string kernel_dir;
    uint32_t batch_slots = 1;
    uint32_t gen_steps = 1;

    if (argc > 0 && argv[0]) {
        std::error_code ec;
        auto exe_dir = std::filesystem::weakly_canonical(argv[0], ec).parent_path();
        if (!exe_dir.empty()) kernel_dir = exe_dir.string();
    }
    if (kernel_dir.empty()) kernel_dir = "engine/src/nemochonk/metal";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--version") {
            std::printf("%s\n", NEMOCHONK_VERSION);
            return 0;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--info" && i + 1 < argc) {
            info_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--kernels" && i + 1 < argc) {
            kernel_dir = argv[++i];
        } else if (arg == "--batch-slots" && i + 1 < argc) {
            batch_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (arg == "--gen" && i + 1 < argc) {
            gen_steps = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "strata-nemochonk-metal: unknown argument '%s'\n", arg.c_str());
            return 2;
        }
    }

    if (!info_path.empty()) return run_info(info_path);
    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (batch_slots == 0 || batch_slots > strata::nemochonk::kMaxRunningSlots) {
        std::fprintf(stderr, "strata-nemochonk-metal: --batch-slots must be in 1..%u\n",
                     strata::nemochonk::kMaxRunningSlots);
        return 2;
    }

    strata::artifact::StrataFileReader reader;
    std::string err;
    if (!reader.open(model_path, err)) {
        std::fprintf(stderr, "strata-nemochonk-metal: %s\n", err.c_str());
        return 1;
    }

    MappedStrataFile mapped;
    if (!mapped.open_mmap(model_path, err)) {
        std::fprintf(stderr, "strata-nemochonk-metal: %s\n", err.c_str());
        return 1;
    }

    strata::nemochonk::metal::MetalEngine engine;
    if (!engine.init(kernel_dir, err)) {
        std::fprintf(stderr, "strata-nemochonk-metal: %s\n", err.c_str());
        return 1;
    }

    const auto& hdr = reader.header();
    for (uint32_t sid = 0; sid < 6; ++sid) {
        const auto& s = hdr.sections[sid];
        if (s.byte_length == 0) continue;
        if (s.file_offset + s.byte_length > mapped.map_len) {
            std::fprintf(stderr, "strata-nemochonk-metal: section %u past EOF\n", sid);
            return 1;
        }
        if (!engine.bind_section_nocopy(sid, mapped.map_ptr + s.file_offset, s.byte_length, err)) {
            std::fprintf(stderr, "strata-nemochonk-metal: %s\n", err.c_str());
            return 1;
        }
    }

    std::vector<strata::nemochonk::metal::BatchSlotDesc> slots(batch_slots);
    for (uint32_t s = 0; s < batch_slots; ++s) {
        slots[s].slot_id = s;
        slots[s].seq_pos = 0;
        slots[s].token_count = 1;
        slots[s].active = true;
    }

    strata::nemochonk::JoinWord join_word;
    join_word.arm(1u);
    join_word.complete_one(1ull);

    for (uint32_t step = 0; step < gen_steps; ++step) {
        if (!engine.execute_batched_c1_c8(slots.data(), batch_slots, 44u, &join_word, err)) {
            std::fprintf(stderr, "strata-nemochonk-metal: %s\n", err.c_str());
            return 1;
        }
        for (auto& sl : slots) sl.seq_pos += 1;
    }

    std::printf("strata-nemochonk-metal: device=%s zero_copy_sections=%zu slots=C%u steps=%u PASS\n",
                engine.device_name().c_str(), engine.bound_section_count(), batch_slots, gen_steps);
    return 0;
}

// #6744: the Hy4-Flash work arena's score buffer (no GPU, no model). The numbers are the reporter's / Boston's allocation trace.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "hy4_plan_math.h"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using namespace hy4;
    // free VRAM comes from the card that is asked for: the engine on one card, a game on the other
    const auto pci = std::filesystem::temp_directory_path() / "hy4_plan_math_test_pci";
    auto card = [&](const char* bus, const char* total, const char* used) {
        std::filesystem::create_directories(pci / bus);
        std::ofstream(pci / bus / "mem_info_vram_total") << total << "\n";
        if (used) std::ofstream(pci / bus / "mem_info_vram_used") << used << "\n";
    };
    std::filesystem::remove_all(pci);
    card("0000:03:00.0", "25753026560", "1073741824");
    card("0000:0a:00.0", "17163091968", "15032385536");
    card("0000:0b:00.0", "17163091968", nullptr);
    uint64_t fr = 7;
    CHECK(amdgpu_vram_free(pci.string(), "0000:03:00.0", fr) && fr == 24679284736ull);
    CHECK(amdgpu_vram_free(pci.string(), "0000:0a:00.0", fr) && fr == 2130706432ull);
    fr = 7;
    CHECK(!amdgpu_vram_free(pci.string(), "0000:0b:00.0", fr) && !amdgpu_vram_free(pci.string(), "0000:0c:00.0", fr) && !amdgpu_vram_free(pci.string(), "", fr) && fr == 7);
    std::filesystem::remove_all(pci);
    // the trace on an RTX A6000 at --max-context 1048576, chunk 8192: dalloc of 8,590,196,736 bytes right after the experts
    CHECK(score_buffer_bytes(8192, 1048576) == 8590196736ull);
    CHECK(score_buffer_bytes(8192, 524288) == 4295229440ull);                  // 512K: 4,295,229,440 (also in the trace)
    CHECK(score_buffer_bytes(4096, 1048576) == 4295098368ull);                 // the R9700's chunk of 4096 at 1M
    // at 128K it is small, so the old plan was right there: the activation scratch is the larger term
    const uint64_t act = 2ull * 8192 * 16384 * 4, moe = 8192ull * 16 * 1536 * 6;
    CHECK(score_buffer_bytes(8192, 131072) < moe);
    CHECK(work_arena_bytes(act, 8192, 131072, moe) == moe);
    // from 256K up the score buffer is the arena and the plan has to reserve it: 1M at chunk 8192 adds 7.4 GB over the old estimate
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) == 8590196736ull);
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) > moe + 7000000000ull);
    CHECK(work_arena_bytes(act, 8192, 262144, moe) == 2147745792ull);
    if (failed) return 1;
    std::printf("hy4_plan_math_test: ok\n");
    return 0;
}

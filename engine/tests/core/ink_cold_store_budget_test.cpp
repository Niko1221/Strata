// SPDX-License-Identifier: MIT
// Regression: a successful InkColdStore open must never allocate beyond its ring budget.

#include "ink_cold_store.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main() {
    namespace fs = std::filesystem;

#ifdef _WIN32
    _putenv_s("STRATA_INK_COLD_16K", "0");
    _putenv_s("STRATA_INK_ELASTIC_1M", "0");
#else
    unsetenv("STRATA_INK_COLD_16K");
    unsetenv("STRATA_INK_ELASTIC_1M");
#endif

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path path = fs::temp_directory_path() /
        ("strata-ink-cold-budget-" + std::to_string(stamp) + ".strata");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::cerr << "cannot create ColdStore budget fixture\n";
            return 1;
        }
        std::vector<uint8_t> bytes(65536, 0x5a);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out) {
            std::cerr << "cannot write ColdStore budget fixture\n";
            fs::remove(path);
            return 1;
        }
    }

    constexpr uint32_t body_bytes = 8192;
    constexpr uint32_t dn_off = 4096;
    constexpr size_t align = 4096;
    const size_t slot_stride =
        ((static_cast<size_t>(body_bytes) + 2u * align + align - 1u) / align) * align;
    const size_t exact_budget = slot_stride * 16u;

    ink2::InkColdExpertDesc desc{};
    desc.file_off = 0;
    desc.body_bytes = body_bytes;
    desc.dn_off = dn_off;

    std::string err;
    ink2::InkColdStore undersized;
    if (undersized.open(path.string(), {desc}, body_bytes, exact_budget - slot_stride, 2, err)) {
        std::cerr << "ColdStore accepted a budget that can hold only 15 slots\n";
        undersized.close();
        fs::remove(path);
        return 1;
    }
    if (err.find("minimum 16 slots") == std::string::npos) {
        std::cerr << "unexpected undersized-budget error: " << err << "\n";
        fs::remove(path);
        return 1;
    }

    ink2::InkColdStore exact;
    err.clear();
    if (!exact.open(path.string(), {desc}, body_bytes, exact_budget, 2, err)) {
        std::cerr << "ColdStore rejected exact-fit budget: " << err << "\n";
        fs::remove(path);
        return 1;
    }
    const size_t allocated = exact.pool_bytes();
    const int slots = exact.num_slots();
    exact.close();

    std::error_code ec;
    fs::remove(path, ec);
    if (slots != 16 || allocated != exact_budget || allocated > exact_budget) {
        std::cerr << "budget invariant failed: slots=" << slots
                  << " allocated=" << allocated << " budget=" << exact_budget << "\n";
        return 1;
    }

    std::cout << "PASS: undersized 15-slot budget rejected; exact 16-slot budget accepted; "
              << "pool_bytes=" << allocated << " <= budget_bytes=" << exact_budget << "\n";
    return 0;
}

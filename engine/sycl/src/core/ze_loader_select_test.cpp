// sycl/src/core/ze_loader_select_test.cpp - Host-only unit tests for Windows Level Zero loader selection
// (#9001 / #9053, Q4-23) and runtime file version reporting (Q4-13). No GPU required.
#include "strata/ze_loader_select.hpp"
#include "strata/runtime_files.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-86s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

int main() {
    using namespace strata::ze;

    // 1. Two loaded ze_loader.dll copies with NO registry value -> Ambiguous (disable direct L0 calls).
    {
        const std::vector<std::string> mods = {
            R"(C:\Windows\System32\ze_loader.dll)",
            R"(C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\ze_loader.dll)",
        };
        const auto s = select_windows_loader(mods, "", false);
        check(s.action == LoaderAction::Ambiguous, "two loaded loaders + no registry -> Ambiguous (no direct L0 calls)");
        check(s.distinct_loaded.size() == 2, "two loaded loaders reports both distinct paths");
    }

    // 2. Two loaded ze_loader.dll copies WITH matching registry folder -> UseLoaded matching oneAPI loader.
    {
        const std::vector<std::string> mods = {
            R"(C:\Windows\System32\ze_loader.dll)",
            R"(C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\ze_loader.dll)",
        };
        const auto s = select_windows_loader(mods, R"(c:/program files (x86)/intel/oneapi/compiler/latest/bin/)", true);
        check(s.action == LoaderAction::UseLoaded, "two loaded loaders + matching registry folder -> UseLoaded");
        check(s.loaded_index == 1, "selects the registry-matching loader, not System32");
    }

    // 3. Two loaded ze_loader.dll copies WITH registry value naming ze_loader.dll directly (quoted).
    {
        const std::vector<std::string> mods = {
            R"(C:\Windows\System32\ze_loader.dll)",
            R"(C:\Intel\L0\ze_loader.dll)",
        };
        const auto s = select_windows_loader(mods, R"("C:\Intel\L0\ze_loader.dll")", true);
        check(s.action == LoaderAction::UseLoaded && s.loaded_index == 1,
              "two loaded loaders + quoted direct dll registry path -> selects exact module");
    }

    // 4. Two loaded ze_loader.dll copies WITH registry pointing to an unrelated third path -> Ambiguous.
    {
        const std::vector<std::string> mods = {
            R"(C:\Windows\System32\ze_loader.dll)",
            R"(C:\DriverA\ze_loader.dll)",
        };
        const auto s = select_windows_loader(mods, R"(C:\OtherDir)", true);
        check(s.action == LoaderAction::Ambiguous, "two loaded loaders + unrelated registry path -> Ambiguous");
    }

    // 5. Single loaded ze_loader.dll + no registry -> UseLoaded index 0.
    {
        const std::vector<std::string> mods = {R"(C:\Windows\System32\ze_loader.dll)"};
        const auto s = select_windows_loader(mods, "", false);
        check(s.action == LoaderAction::UseLoaded && s.loaded_index == 0,
              "single loaded loader + no registry -> UseLoaded");
    }

    // 6. Duplicate identical path (different case/slashes) is deduplicated -> not ambiguous.
    {
        const std::vector<std::string> mods = {
            R"(C:\Windows\System32\ze_loader.dll)",
            R"(c:/windows/system32/ZE_LOADER.DLL)",
        };
        const auto s = select_windows_loader(mods, "", false);
        check(s.action == LoaderAction::UseLoaded && s.loaded_index == 0 && s.distinct_loaded.size() == 1,
              "duplicate same path with different case/slashes -> single UseLoaded");
    }

    // 7. Zero loaded loaders + existing registry file -> LoadPath (registry first).
    {
        const auto s = select_windows_loader({}, R"(C:\Program Files\Intel\oneAPI\L0)", true);
        check(s.action == LoaderAction::LoadPath && s.resolved_path == R"(C:\Program Files\Intel\oneAPI\L0\ze_loader.dll)",
              "zero loaded loaders + existing registry file -> LoadPath");
    }

    // 8. Zero loaded loaders + missing registry file -> LoadDefault.
    {
        const auto s = select_windows_loader({}, R"(C:\Nonexistent\L0)", false);
        check(s.action == LoaderAction::LoadDefault && s.resolved_path == "ze_loader.dll",
              "zero loaded loaders + missing registry file -> LoadDefault");
    }

    // 9. Non-ze_loader modules in the list are ignored.
    {
        const std::vector<std::string> mods = {
            R"(C:\Windows\System32\kernel32.dll)",
            R"(C:\Intel\ze_loader.dll)",
            R"(C:\Windows\System32\ze_intel_gpu64.dll)",
        };
        const auto s = select_windows_loader(mods, "", false);
        check(s.action == LoaderAction::UseLoaded && s.loaded_index == 1,
              "non-ze_loader.dll entries are ignored during selection");
    }

#if defined(_WIN32)
    // 10. Runtime file version helper returns non-empty version for kernel32.dll on Windows.
    {
        const auto k32 = strata::loaded_runtime_files({"kernel32"});
        const std::string ver = k32.empty() ? std::string() : strata::runtime_file_version(k32[0]);
        check(!ver.empty(), "runtime_file_version resolves PE FileVersion for kernel32.dll");
        std::printf("    kernel32 version: %s\n", ver.c_str());
    }
#endif

    std::printf(g_fail ? "ze_loader_select_test: %d FAILED\n" : "ze_loader_select_test: all ok\n", g_fail);
    return g_fail ? 1 : 0;
}

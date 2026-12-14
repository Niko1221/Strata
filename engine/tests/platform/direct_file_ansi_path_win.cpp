// #8132: DirectFile::open on Windows with a path in the system's ANSI code page (what main() gets from the command line) and with a UTF-8 path.
// Windows only (registered under WIN32 in cmake/backends/cpu.cmake).  The folder name uses the first letter of a short list that the ANSI code page of this PC can hold,
// so the test runs on any code page; when none fits (a pure UTF-8 or unusual code page) the ANSI part is skipped and says so.
#include "strata/platform/direct_file.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using strata::platform::DirectFile;

static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

static std::string narrow(const std::wstring& w, UINT cp, bool* lossless) {
    // Windows best-fit substitutions can silently drop an accent on CP932.
    // Only probe an ANSI name if it actually round-trips to the created folder.
    if (cp == CP_ACP) cp = GetACP();
    BOOL used_default = FALSE;
    const int n = WideCharToMultiByte(cp, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, cp == CP_UTF8 ? nullptr : &used_default);
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(cp, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, cp == CP_UTF8 ? nullptr : &used_default);
    if (lossless != nullptr) {
        std::wstring decoded(w.size(), L'\0');
        const int count = MultiByteToWideChar(cp, 0, s.data(), n, decoded.data(), (int) decoded.size());
        *lossless = !used_default && count == (int) w.size() && decoded == w;
    }
    return s;
}

int main() {
    wchar_t tmp[MAX_PATH];
    const DWORD tn = GetTempPathW(MAX_PATH, tmp);
    check(tn > 0 && tn < MAX_PATH, "temp path");
    // folder-name letters: e-acute, a-umlaut, Cyrillic zhe, a Chinese character, a Greek letter: whichever the ANSI code page holds
    const wchar_t letters[] = {0x00E9, 0x00E4, 0x0436, 0x6211, 0x03B1};
    std::wstring dir;
    std::string ansi_dir;
    bool have_ansi = false;
    for (wchar_t c : letters) {
        std::wstring cand = std::wstring(tmp) + L"strata-8132-" + std::to_wstring(GetCurrentProcessId()) + L"-x" + c + L"y";
        bool lossless = false;
        const std::string a = narrow(cand, CP_ACP, &lossless);
        if (lossless && a.find('?') == std::string::npos) {
            dir = cand;
            ansi_dir = a;
            have_ansi = true;
            break;
        }
    }
    if (!have_ansi) dir = std::wstring(tmp) + L"strata-8132-" + std::to_wstring(GetCurrentProcessId()) + L"-x" + std::wstring(1, letters[3]) + L"y";   // UTF-8 part only
    check(CreateDirectoryW(dir.c_str(), nullptr) != 0, "create the folder");
    const std::wstring file = dir + L"\\ple.bin";
    HANDLE h = CreateFileW(file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    check(h != INVALID_HANDLE_VALUE, "create the file");
    std::string bytes(8192, 'x');
    DWORD wrote = 0;
    check(WriteFile(h, bytes.data(), (DWORD) bytes.size(), &wrote, nullptr) && wrote == bytes.size(), "write the file");
    CloseHandle(h);
    int rc = 0;
    try {
        std::string err;
        DirectFile f;
        // a UTF-8 path (a UTF-8 caller): as before
        const std::string u8 = narrow(file, CP_UTF8, nullptr);
        check(f.open(u8, err), ("utf-8 path: " + err).c_str());
        check(f.size() == 8192, "utf-8 path: size");
        f.close();
        std::cout << "direct_file_ansi_path: UTF-8 path opened\n";
        if (have_ansi) {
            // the same path as main() hands it over: the ANSI code page's bytes
            const std::string ansi = ansi_dir + "\\ple.bin";
            check(ansi != u8 || GetACP() == CP_UTF8, "the ANSI and UTF-8 bytes of the test path should differ");
            check(f.open(ansi, err), ("ANSI path: " + err).c_str());
            check(f.size() == 8192, "ANSI path: size");
            f.close();
            std::cout << "direct_file_ansi_path: ANSI (code page " << GetACP() << ") path opened\n";
        } else {
            std::cout << "direct_file_ansi_path: skipped the ANSI part (no test letter fits code page " << GetACP() << ")\n";
        }
        // a path that is not there: false, error 3 (path not found) or 2 (file not found), and the message names the path
        check(!f.open(u8 + ".missing", err), "a missing file opened");
        check(err.find("cannot open") != std::string::npos && (err.find("error 2") != std::string::npos || err.find("error 3") != std::string::npos), "the error of a missing file");
        check(!f.open("", err), "an empty path opened");
        std::cout << "direct_file_ansi_path: passed\n";
    } catch (const std::exception& e) {
        std::cerr << "direct_file_ansi_path: FAILED: " << e.what() << '\n';
        rc = 1;
    }
    DeleteFileW(file.c_str());
    RemoveDirectoryW(dir.c_str());
    return rc;
}

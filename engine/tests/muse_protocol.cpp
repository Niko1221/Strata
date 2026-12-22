#undef NDEBUG
// Checks the full 16-field DONE record consumed by serve.server.StrataEngine._parse_done
// and validates image_placeholder_error across all 8 boundary pairs.

#include "../src/glimmer/glimmer_protocol.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

static std::string capture_done16(long long produced, std::size_t prompt_n, double pp_ms, double dec_ms,
                                  const char* finish, int drafts_acc, int drafts_off, int cached_n,
                                  int fresh_n) {
    std::fflush(stdout);
    int pfd[2] = {-1, -1};
#ifdef _WIN32
    assert(_pipe(pfd, 4096, _O_BINARY) == 0);
    const int saved_stdout = _dup(_fileno(stdout));
    assert(saved_stdout >= 0);
    assert(_dup2(pfd[1], _fileno(stdout)) == 0);
    _close(pfd[1]);
#else
    assert(::pipe(pfd) == 0);
    const int saved_stdout = ::dup(::fileno(stdout));
    assert(saved_stdout >= 0);
    assert(::dup2(pfd[1], ::fileno(stdout)) == ::fileno(stdout));
    ::close(pfd[1]);
#endif

    strata::glimmer::emit_done16(produced, prompt_n, pp_ms, dec_ms, finish,
                                 drafts_acc, drafts_off, cached_n, fresh_n);
    std::fflush(stdout);

#ifdef _WIN32
    assert(_dup2(saved_stdout, _fileno(stdout)) == 0);
    _close(saved_stdout);
#else
    assert(::dup2(saved_stdout, ::fileno(stdout)) == ::fileno(stdout));
    ::close(saved_stdout);
#endif

    std::string out;
    char buf[256];
    for (;;) {
#ifdef _WIN32
        const int n = _read(pfd[0], buf, sizeof(buf));
#else
        const ssize_t n = ::read(pfd[0], buf, sizeof(buf));
#endif
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
#ifdef _WIN32
    _close(pfd[0]);
#else
    ::close(pfd[0]);
#endif
    return out;
}

static int count_fields(const std::string& line) {
    int fields = 0;
    bool in_tok = false;
    for (char c : line) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            in_tok = false;
        } else if (!in_tok) {
            in_tok = true;
            ++fields;
        }
    }
    return fields;
}

int main() {
    const std::string got_len = capture_done16(16, 32, 125.0, 500.0, "length", 7, 11, 19, 13);
    const std::string exp_len = "DONE 16 32 125.0 500.0 length 7 11 19 0 0 0 0 0.0 13 0\n";
    assert(got_len == exp_len);
    assert(count_fields(got_len) == 16);

    const std::string got_stop = capture_done16(1, 8, 12.5, 4.0, "stop", 0, 0, 0, 8);
    const std::string exp_stop = "DONE 1 8 12.5 4.0 stop 0 0 0 0 0 0 0 0.0 8 0\n";
    assert(got_stop == exp_stop);
    assert(count_fields(got_stop) == 16);

    // Accepted image placeholder pairs.
    assert(strata::glimmer::image_placeholder_error(0, 0) == nullptr);
    assert(strata::glimmer::image_placeholder_error(0, 1) == nullptr);
    assert(strata::glimmer::image_placeholder_error(1, 1) == nullptr);
    assert(strata::glimmer::image_placeholder_error(2, 2) == nullptr);

    // Rejected image placeholder pairs.
    assert(strata::glimmer::image_placeholder_error(0, 2) != nullptr);
    assert(strata::glimmer::image_placeholder_error(1, 2) != nullptr);
    assert(strata::glimmer::image_placeholder_error(2, 1) != nullptr);
    assert(strata::glimmer::image_placeholder_error(1, 0) != nullptr);

    std::puts("muse_protocol_test passed");
    return 0;
}

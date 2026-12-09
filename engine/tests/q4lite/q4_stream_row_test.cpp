// The last token of a multi-row prefill chunk is the last row, not the first. No GPU.
#include "q4_stream_row.hpp"

#include <cstdio>
#include <vector>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    // three tokens, width 4. Row 0 and row 2 differ, which is the case a one-row copy from the start of the buffer gets wrong.
    const float h[] = {
        1.f, 2.f, 3.f, 4.f,
        5.f, 6.f, 7.f, 8.f,
        9.f, 10.f, 11.f, 12.f,
    };
    const int nrows = 3, width = 4;
    CHECK(last_prompt_row(nrows) == 2);
    CHECK(last_prompt_row(1) == 0);
    CHECK(stream_row_offset(0, width) == 0);
    CHECK(stream_row_offset(last_prompt_row(nrows), width) == 8);

    std::string err;
    std::vector<float> first, last;
    CHECK(copy_host_stream_row(h, nrows, 0, width, first, err));
    CHECK(copy_host_stream_row(h, nrows, last_prompt_row(nrows), width, last, err));
    CHECK(first.size() == 4 && last.size() == 4);
    CHECK(first[0] == 1.f && first[3] == 4.f);
    CHECK(last[0] == 9.f && last[3] == 12.f);
    CHECK(first != last);
    // what last_streams(out, 1) returns: the first row, even when the caller asked for "one" vector from a multi-row forward
    CHECK(first[0] != last[0]);

    std::vector<float> bad;
    CHECK(!copy_host_stream_row(h, nrows, 3, width, bad, err));
    CHECK(!copy_host_stream_row(h, nrows, -1, width, bad, err));
    CHECK(!copy_host_stream_row(nullptr, nrows, 0, width, bad, err));

    if (g_bad) {
        std::printf("%d checks failed\n", g_bad);
        return 1;
    }
    std::printf("q4_stream_row_test ok\n");
    return 0;
}

// tests/q4lite/q4_vision_prompt_test.cpp - the prompt side of Qwen4 pictures (strata-q4-lite --vision): placeholder expansion and the M-RoPE layout of the model processor, with no GPU and no weights.
//
//   q4_vision_prompt_test            (exit 0 = all checks pass)
//
// Reference layout (what strata's GENI path does for the same model, generate.cpp: put(i + j, p, p + y, p + x); p += max(nx, ny)): a picture of lh x lw merged tokens at running position p has
// t = p, h = p + row, w = p + col; the text after it continues at p + max(lh, lw).  Text: the three axes equal the running position.
#include "strata/ling32/ling32_vision.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::ling32;

static int g_fail = 0;
#define CHECK(cond, ...)                                                                  \
    do {                                                                                  \
        if (!(cond)) { std::printf("  FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } \
    } while (0)

static VisionCfg qwen_cfg() {
    VisionCfg c;
    c.qwen = true;
    c.image_token = 248056;
    c.start_token = 248053;
    c.end_token = 248054;
    c.mid_dim = 4608;
    c.out_dim = 2048;
    return c;
}

int main() {
    const VisionCfg c = qwen_cfg();
    const int P = c.image_token, S = c.start_token, E = c.end_token;
    CHECK(c.mid() == 4608, "the Qwen projector's hidden width is fc1's output");
    CHECK(VisionCfg().mid() == VisionCfg().out_dim, "Ling's projector keeps the output width as its hidden width");

    // ---- expansion: one pad per picture becomes the picture's run, no newline after <|vision_end|>
    {
        const std::vector<int> ids = {1, 2, S, P, E, 3};
        std::vector<int> out;
        std::string err;
        CHECK(vision_expand_pads(c, ids, {6}, -1, out, err), "expand: %s", err.c_str());
        const std::vector<int> want = {1, 2, S, P, P, P, P, P, P, E, 3};
        CHECK(out == want, "expanded ids");
        // two pictures
        const std::vector<int> ids2 = {S, P, E, 7, S, P, E};
        CHECK(vision_expand_pads(c, ids2, {2, 3}, -1, out, err), "expand two: %s", err.c_str());
        const std::vector<int> want2 = {S, P, P, E, 7, S, P, P, P, E};
        CHECK(out == want2, "expanded ids of two pictures");
        // a placeholder that is not wrapped is refused
        CHECK(!vision_expand_pads(c, {1, P, 2}, {4}, -1, out, err), "an unwrapped placeholder is refused");
        // a wrong number of pictures is refused
        CHECK(!vision_expand_pads(c, ids, {1, 1}, -1, out, err), "two pictures for one placeholder are refused");
    }

    // ---- positions: text, a 2 x 3 picture (patch grid 4 x 6, merge 2), text
    {
        const std::vector<int> ids = {1, 2, S, P, P, P, P, P, P, E, 3};   // 11 tokens: text at 0, 1, S at 2, picture 3..8, E at 9, text at 10
        MmPositions pos;
        std::string err;
        CHECK(vision_mrope_positions_qwen(c, ids, {{4, 6}}, pos, err), "positions: %s", err.c_str());
        CHECK(pos.active, "active");
        // running position: 0, 1, 2 (<|vision_start|>), then the picture at p = 3, then p = 3 + max(2, 3) = 6 for <|vision_end|>, 7 for the last text
        const int t[11] = {0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7};
        const int h[11] = {0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7};
        const int w[11] = {0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7};
        for (int i = 0; i < 11; ++i) {
            CHECK(pos.p[0][static_cast<size_t>(i)] == t[i], "t[%d] = %d, want %d", i, pos.p[0][static_cast<size_t>(i)], t[i]);
            CHECK(pos.p[1][static_cast<size_t>(i)] == h[i], "h[%d] = %d, want %d", i, pos.p[1][static_cast<size_t>(i)], h[i]);
            CHECK(pos.p[2][static_cast<size_t>(i)] == w[i], "w[%d] = %d, want %d", i, pos.p[2][static_cast<size_t>(i)], w[i]);
        }
        CHECK(pos.delta == 8 - 11, "delta %d: the next token sits at position 8, cell 11", pos.delta);
    }

    // ---- positions: a tall picture (3 rows x 1 column) advances by the larger side, the wrong run length is refused
    {
        const std::vector<int> ids = {S, P, P, P, E};
        MmPositions pos;
        std::string err;
        CHECK(vision_mrope_positions_qwen(c, ids, {{6, 2}}, pos, err), "tall: %s", err.c_str());
        CHECK(pos.p[1][3] == 1 + 2 && pos.p[2][3] == 1, "tall: row 2, col 0 of a picture at p = 1");
        CHECK(pos.p[0][4] == 1 + 3, "tall: the end token continues at p + max(3, 1)");
        CHECK(!vision_mrope_positions_qwen(c, {S, P, P, E}, {{6, 2}}, pos, err), "a run that is not the picture's token count is refused");
        CHECK(!vision_mrope_positions_qwen(c, {S, P, E, S, P, E}, {{2, 2}}, pos, err), "more runs than pictures are refused");
    }

    // ---- text only: identity
    {
        MmPositions pos;
        std::string err;
        CHECK(vision_mrope_positions_qwen(c, {5, 6, 7}, {}, pos, err), "text: %s", err.c_str());
        CHECK(!pos.active && pos.delta == 0 && pos.p[0][2] == 2 && pos.p[1][2] == 2 && pos.p[2][2] == 2, "text positions are the index on all three axes");
    }

    std::printf(g_fail ? "q4_vision_prompt_test: %d FAILED\n" : "q4_vision_prompt_test: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}

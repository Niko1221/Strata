// moe_topk_plan: stock routing is {8, 8}; the research variants select more experts
// but may divide by the first N. Defaults must leave the stock path unchanged.
#include "ergo/ergo_config.hpp"

#include <cstdio>
#include <utility>

using strata::ergo::ErgoConfig;
using strata::ergo::moe_topk_plan;

int main() {
  int failures = 0;
  const auto check = [&](std::pair<int, int> got, std::pair<int, int> want, const char* what) {
    if (got != want) {
      std::fprintf(stderr, "FAIL: %s got (%d,%d) want (%d,%d)\n", what, got.first, got.second, want.first,
                   want.second);
      ++failures;
    }
  };
  ErgoConfig cfg;
  check(moe_topk_plan(cfg), {cfg.num_experts_per_tok, cfg.num_experts_per_tok}, "stock");
  cfg.moe_topk_select = 16;
  check(moe_topk_plan(cfg), {16, 16}, "plain 16");
  cfg.moe_topk_denom = 8;
  check(moe_topk_plan(cfg), {16, 8}, "corrected 16/8");
  cfg.moe_topk_select = cfg.num_experts + 1;
  check(moe_topk_plan(cfg), {cfg.num_experts, 8}, "selection clamps to the expert count");
  cfg.moe_topk_select = 4;
  check(moe_topk_plan(cfg), {4, 4}, "a denominator above the selection falls back");
  cfg.moe_topk_select = 0;
  cfg.moe_topk_denom = 0;
  check(moe_topk_plan(cfg), {cfg.num_experts_per_tok, cfg.num_experts_per_tok}, "explicit zeros stay stock");
  std::printf(failures == 0 ? "ergo_topk_plan_test: ALL PASS\n" : "ergo_topk_plan_test: FAIL\n");
  return failures == 0 ? 0 : 1;
}

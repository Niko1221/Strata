// Native certified-KV planner checks, including the hypotheses of
// photon-reset-certificates extensions/kv-reload KVReload.lean:
// Near/triangle/accumulate/preserve/recheckedWinner/certifiedMinimum.
#include "strata/plan/certified_kv.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using strata::plan::Block;
using strata::plan::choose;
using strata::plan::Decision;
using strata::plan::Plan;
using strata::plan::residency;
using strata::plan::residency_mask;
using strata::plan::resolve;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

void expect_plan(const std::optional<Plan>& plan, const std::vector<std::string>& keys, int cost, int bound,
                 const char* what) {
  if (!plan || plan->keys != keys || plan->cost != cost || plan->bound != bound) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

// preserve/recheckedWinner: the observed gap on the recomputed table decides.
void test_rechecked_winner() {
  const std::vector<Block> blocks{Block("A", 1, 0, 4224), Block("B", 30, 0, 4224), Block("C", 80, 0, 4224)};
  // README example: total 111, required 52, one page C leaves bound 31.
  expect_plan(choose(blocks, 120), {"C"}, 4224, 31, "README example");

  // Stale-margin counterexample: the preview gap 120 cannot be reused once
  // the repaired table's gap is 40, because 2 * 31 is not < 40.
  bool restored = false, exact_called = false;
  const auto restore = [&](const std::vector<std::string>& keys) {
    restored = true;
    return std::vector<int>{100, 60, 0};
  };
  const auto exact = [&]() {
    exact_called = true;
    return 0;
  };
  const Decision decision = resolve(&blocks, std::vector<int>{120, 0, 0}, restore, exact);
  check(restored && exact_called, "stale preview gap must not be reused");
  check(decision.source == "exact" && decision.token == 0, "fallback owns the token");

  // Rechecked winner: a repaired gap strictly greater than 2B is accepted.
  restored = exact_called = false;
  const auto wide_restore = [&](const std::vector<std::string>&) {
    restored = true;
    return std::vector<int>{200, 0, 0};
  };
  const Decision accepted = resolve(&blocks, std::vector<int>{120, 0, 0}, wide_restore, exact);
  check(restored && !exact_called && accepted.source == "rechecked" && accepted.token == 0,
        "gap above 2B is certified");

  // Empty plan: the base error already satisfies 2B < margin.
  bool read_any = false;
  const auto restore_none = [&](const std::vector<std::string>& keys) {
    read_any = !keys.empty();
    return std::vector<int>{90, 0, 0};
  };
  const Decision preview = resolve(&blocks, std::vector<int>{90, 0, 0}, restore_none, exact, std::nullopt);
  check(!read_any && preview.source == "exact" && preview.token == 0, "no base bound means no plan");
}

void test_minimum() {
  const std::vector<Block> blocks{Block("A", 40, 10, 5), Block("B", 30, 0, 7), Block("C", 20, 5, 7)};
  // Brute force: the minimum cost among plans with 2 * (90 - gain) < 60.
  std::optional<int> best_cost;
  for (int mask = 0; mask < 8; ++mask) {
    int gain = 0, cost = 0;
    for (int i = 0; i < 3; ++i)
      if (mask & (1 << i)) {
        gain += blocks[i].gain();
        cost += blocks[i].cost;
      }
    if (2 * (90 - gain) < 60 && (!best_cost || cost < *best_cost)) best_cost = cost;
  }
  const auto plan = choose(blocks, 60);
  check(plan.has_value() == best_cost.has_value(), "feasibility matches brute force");
  if (plan && best_cost) check(plan->cost == *best_cost, "cost is minimal among certified plans");
  check(!choose(blocks, 60, 0, 1).has_value() || choose(blocks, 60, 0, 1)->cost == best_cost,
        "a capped frontier never returns a partial plan");
}

void test_validation() {
  bool threw = false;
  try {
    choose({Block("A", 1, 0, 1), Block("A", 2, 0, 1)}, 3);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "duplicate block IDs are refused");
  threw = false;
  try {
    Block("A", 1, 2, 1);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "a reload may not raise a bound");
  threw = false;
  try {
    resolve(nullptr, std::vector<int>{1}, [](const std::vector<std::string>&) { return std::vector<int>{}; },
            []() { return 0; });
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "a one-entry preview has no top two");
}

// The KV streamer's decision helper: no bounds means read every page, and a
// plan is kept only when the rechecked gap is strictly greater than 2B.
void test_residency() {
  const std::vector<int> before{1, 30, 80}, after{0, 0, 0};

  check(!residency_mask(nullptr, after.data(), 3, 0, 120, [](const std::vector<std::string>&) { return 100; })
             .has_value(),
        "no bounds: every page is read");

  // choose() reads only C (bound 31); a rechecked gap above 62 certifies it.
  const auto wide = residency_mask(before.data(), after.data(), 3, 0, 120,
                                   [](const std::vector<std::string>& keys) {
                                     if (keys != std::vector<std::string>{"2"}) throw std::runtime_error("keys");
                                     return 100;
                                   });
  check(wide == std::vector<uint8_t>{1, 1, 0}, "a certified plan reads only its pages");

  // The same plan with a rechecked gap at or below 2B is not certified.
  check(!residency_mask(before.data(), after.data(), 3, 0, 120,
                        [](const std::vector<std::string>&) { return 62; })
             .has_value(),
        "the recheck is strict: gap == 2B is rejected");
  check(!residency_mask(before.data(), after.data(), 3, 0, 120,
                        [](const std::vector<std::string>&) { return 40; })
             .has_value(),
        "a stale preview gap cannot certify the plan");

  // An empty plan (base alone bound enough) keeps read-all: every unread page
  // is masked here, so skipping all of them is never attempted.
  check(!residency_mask(before.data(), after.data(), 3, 0, 400,
                        [](const std::vector<std::string>&) { return 1000; })
             .has_value(),
        "an empty plan keeps the read-all behavior");

  // Infeasible (no gain) and base-inflated bounds also read everything.
  const std::vector<int> flat{100, 100, 100};
  check(!residency_mask(flat.data(), flat.data(), 3, 0, 120, [](const std::vector<std::string>&) { return 1000; })
             .has_value(),
        "no plan reads every page");
  check(!residency_mask(before.data(), after.data(), 3, 60, 120,
                        [](const std::vector<std::string>&) { return 1000; })
             .has_value(),
        "the common base enters the bound");

  // Several pages: all three are needed, and the rechecked gap must beat 2*15.
  const std::vector<int> b2{40, 30, 20}, a2{10, 0, 5};
  check(residency_mask(b2.data(), a2.data(), 3, 0, 60, [](const std::vector<std::string>&) { return 31; }) ==
            std::vector<uint8_t>{0, 0, 0},
        "every planned page is read");
  check(!residency_mask(b2.data(), a2.data(), 3, 0, 60, [](const std::vector<std::string>&) { return 30; })
             .has_value(),
        "the recheck compares against the plan's residual bound");

  // The direct helper keeps the attempted plan for logging even on refusal.
  const std::vector<Block> blocks{Block("A", 1, 0, 1), Block("B", 30, 0, 1), Block("C", 80, 0, 1)};
  const auto refused = residency(&blocks, 120, 0, [](const std::vector<std::string>&) { return 40; });
  check(!refused.certified && refused.attempted.has_value() && refused.attempted->keys == std::vector<std::string>{"C"},
        "a refused plan is kept for logging but not used");

  bool threw = false;
  try {
    const std::vector<int> bad_before{0}, bad_after{1};
    (void) residency_mask(bad_before.data(), bad_after.data(), 1, 0, 120, [](const std::vector<std::string>&) { return 0; });
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "malformed bounds are refused, never skipped");
}

// Line protocol for the Python cross-check:
//   margin base n key:before:after:cost ... -> "keys=<k,..> cost=<c> bound=<b>" or "none"
void run_lines() {
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    int margin = 0, base = 0, count = 0;
    in >> margin >> base >> count;
    std::vector<Block> blocks;
    std::string token;
    for (int i = 0; i < count && in >> token; ++i) {
      std::string key;
      int before = 0, after = 0, cost = 0;
      std::istringstream item(token);
      std::getline(item, key, ':');
      item >> before;
      item.ignore(1);
      item >> after;
      item.ignore(1);
      item >> cost;
      blocks.emplace_back(key, before, after, cost);
    }
    const auto plan = choose(blocks, margin, base);
    if (!plan) {
      std::printf("none\n");
    } else {
      std::string keys;
      for (const auto& key : plan->keys) keys += (keys.empty() ? "" : ",") + key;
      std::printf("keys=%s cost=%d bound=%d\n", keys.c_str(), plan->cost, plan->bound);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--lines") {
    run_lines();
    return failures == 0 ? 0 : 1;
  }
  test_rechecked_winner();
  test_minimum();
  test_validation();
  test_residency();
  if (failures == 0) std::printf("certified_kv_test: ALL PASS\n");
  return failures == 0 ? 0 : 1;
}

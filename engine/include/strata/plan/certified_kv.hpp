// One greedy KV-page decision with externally supplied joint logit error bounds.
// Native port of research/certified-kv/planner.py: integer fixed-point arithmetic
// only, no floating point. A preview's actual margin need not survive a reload.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::plan {

struct Block {
  std::string key;
  int before{};
  int after{};
  int cost{};

  Block() = default;
  Block(std::string block_key, int before_bound, int after_bound, int read_cost)
      : key(std::move(block_key)), before(before_bound), after(after_bound), cost(read_cost) {
    if (key.empty()) throw std::invalid_argument("expected a block ID");
    natural(before);
    natural(after);
    natural(cost);
    if (after > before) throw std::invalid_argument("reload must not increase the assigned bound");
  }

  int gain() const { return before - after; }

  static void natural(int value) {
    if (value < 0) throw std::invalid_argument("expected a nonnegative integer");
  }
};

struct Plan {
  std::vector<std::string> keys;
  int cost{};
  int bound{};
  bool operator==(const Plan&) const = default;
};

struct Decision {
  int token{};
  std::string source;
  std::optional<Plan> attempted;
};

namespace detail {
struct Entry {
  int cost{};
  int count{};
  int bound{};
  std::vector<std::string> keys;

  std::pair<int, int> rank() const { return {cost, count}; }
  bool operator<(const Entry& other) const {
    return std::tie(cost, count, bound, keys) < std::tie(other.cost, other.count, other.bound, other.keys);
  }
};
}  // namespace detail

// Minimize additive cost subject to 2 * joint_bound < margin.
// Break ties by count then residual. No plan if infeasible or the frontier
// exceeds its limit; no partial solution is used in either case.
inline std::optional<Plan> choose(const std::vector<Block>& blocks, int margin, int base = 0,
                                 std::size_t state_limit = 4096) {
  Block::natural(base);
  Block::natural(margin);
  if (state_limit == 0) throw std::invalid_argument("state limit must be positive");

  std::vector<std::string> seen;
  seen.reserve(blocks.size());
  for (const Block& block : blocks) seen.push_back(block.key);
  std::sort(seen.begin(), seen.end());
  if (std::adjacent_find(seen.begin(), seen.end()) != seen.end())
    throw std::invalid_argument("expected distinct blocks");

  long long total = base;
  for (const Block& block : blocks) total += block.before;
  if (total > std::numeric_limits<int>::max()) throw std::overflow_error("bound does not fit an int");
  const int total_i = static_cast<int>(total);
  const int required = total_i - (margin - 1) / 2;
  if (required <= 0) return Plan{{}, 0, total_i};

  std::vector<const Block*> useful;
  long long gain_sum = 0;
  for (const Block& block : blocks)
    if (block.gain() > 0) {
      useful.push_back(&block);
      gain_sum += block.gain();
    }
  if (gain_sum < required) return std::nullopt;

  const bool equal_cost =
      std::all_of(useful.begin(), useful.end(), [&](const Block* b) { return b->cost == useful.front()->cost; });
  if (equal_cost) {
    std::vector<const Block*> sorted = useful;
    std::sort(sorted.begin(), sorted.end(), [](const Block* a, const Block* b) {
      if (a->gain() != b->gain()) return a->gain() > b->gain();
      return a->key < b->key;
    });
    std::vector<std::string> picked;
    int bound = total_i;
    for (const Block* block : sorted) {
      picked.push_back(block->key);
      bound -= block->gain();
      if (2LL * bound < margin) return Plan{picked, static_cast<int>(picked.size()) * block->cost, bound};
    }
  }

  // Capped gain -> (cost, count, remaining bound, IDs). Each item enters at
  // most once. Keep the true residual even above the target gain.
  std::map<int, detail::Entry, std::greater<>> frontier;
  frontier.emplace(0, detail::Entry{0, 0, total_i, {}});
  for (const Block* block : useful) {
    std::map<int, detail::Entry, std::greater<>> options = frontier;
    for (const auto& [gain, entry] : frontier) {
      if (gain == required) continue;
      const int target = std::min(required, gain + block->gain());
      detail::Entry candidate{entry.cost + block->cost, entry.count + 1, entry.bound - block->gain(), entry.keys};
      candidate.keys.push_back(block->key);
      auto found = options.find(target);
      if (found == options.end() || candidate < found->second) options[target] = std::move(candidate);
    }
    // A higher gain with no larger (cost, count) dominates a lower one.
    frontier.clear();
    std::optional<std::pair<int, int>> best;
    // std::greater orders the map largest first, so begin() is the descending walk.
    for (auto it = options.begin(); it != options.end(); ++it) {
      const auto rank = it->second.rank();
      if (!best || rank < *best) {
        frontier.emplace(it->first, it->second);
        best = rank;
        if (frontier.size() > state_limit) return std::nullopt;
      }
    }
  }
  auto found = frontier.find(required);
  if (found == frontier.end()) return std::nullopt;
  return Plan{found->second.keys, found->second.cost, found->second.bound};
}

namespace detail {
inline std::pair<int, int> top_two(const std::vector<int>& scores) {
  if (scores.size() < 2) throw std::invalid_argument("need at least two signed fixed-point logits");
  int first = 0;
  for (std::size_t i = 1; i < scores.size(); ++i)
    if (scores[i] > scores[first]) first = static_cast<int>(i);
  int second = -1;
  for (std::size_t i = 0; i < scores.size(); ++i) {
    if (static_cast<int>(i) == first) continue;
    if (second < 0 || scores[i] > scores[second]) second = static_cast<int>(i);
  }
  return {first, scores[first] - scores[second]};
}
}  // namespace detail

// Check the actual candidate before emitting a token. restore(keys) recomputes
// all scores on the same prefix with those blocks restored; exact() replays from
// the reference and owns tie handling. Backend exceptions propagate without
// emitting any token.
inline Decision resolve(const std::vector<Block>* blocks, const std::vector<int>& preview,
                        const std::function<std::vector<int>(const std::vector<std::string>&)>& restore,
                        const std::function<int()>& exact, std::optional<int> base = 0,
                        std::size_t state_limit = 4096) {
  const std::size_t size = preview.size();
  auto [winner, gap] = detail::top_two(preview);
  std::optional<Plan> plan;
  if (blocks != nullptr && base.has_value()) plan = choose(*blocks, gap, *base, state_limit);
  if (plan.has_value()) {
    if (plan->keys.empty()) return Decision{winner, "preview", plan};
    const std::vector<int> repaired = restore(plan->keys);
    if (repaired.size() != size) throw std::invalid_argument("vocabulary changed");
    auto [rechecked_winner, rechecked_gap] = detail::top_two(repaired);
    winner = rechecked_winner;
    gap = rechecked_gap;
    if (gap > 2 * plan->bound) return Decision{winner, "rechecked", plan};
  }
  const int token = exact();
  if (token < 0 || static_cast<std::size_t>(token) >= size)
    throw std::invalid_argument("invalid reference token");
  return Decision{token, "exact", plan};
}

// One KV page-read decision. `keys` is the certified minimal set of pages to
// read; `certified == false` means every page is read. `attempted` is the plan
// choose() returned, kept for logging.
struct Residency {
  std::vector<std::string> keys;
  std::optional<Plan> attempted;
  bool certified = false;
};

// The residency form of resolve()'s acceptance rule, with no token emitted:
// plan a minimal read set, recheck the margin on the restored table, and keep
// the plan only when the rechecked gap is strictly greater than twice its
// bound. No per-page bounds (blocks == nullptr) means no plan, so every page is
// read. An empty plan also reads every page: unlike resolve(), where the
// preview already holds every page, here each unread page is masked out, and
// reading all of them is always sound.
inline Residency residency(const std::vector<Block>* blocks, int margin, int base,
                           const std::function<int(const std::vector<std::string>&)>& recheck,
                           std::size_t state_limit = 4096) {
  Residency decision;
  if (blocks == nullptr || margin < 0 || base < 0) return decision;
  decision.attempted = choose(*blocks, margin, base, state_limit);
  if (!decision.attempted || decision.attempted->keys.empty()) return decision;
  const int observed = recheck(decision.attempted->keys);
  if (observed > 2 * decision.attempted->bound) {
    decision.keys = decision.attempted->keys;
    decision.certified = true;
  }
  return decision;
}

// The KV streamer's page mask: mask[b] == 1 means "do not read block b".
// std::nullopt means every page is read (no bounds, no plan, or a plan the
// recheck did not certify). before/after are per-block joint bounds in the
// scores' fixed-point unit, one read cost per page; the caller is responsible
// for their validity. Malformed bounds throw from Block.
inline std::optional<std::vector<uint8_t>> residency_mask(
    const int* before, const int* after, std::size_t blocks, int base, int margin,
    const std::function<int(const std::vector<std::string>&)>& recheck, std::size_t state_limit = 4096) {
  if (before == nullptr || after == nullptr || blocks == 0) return std::nullopt;
  std::vector<Block> entries;
  entries.reserve(blocks);
  for (std::size_t i = 0; i < blocks; ++i) entries.emplace_back(std::to_string(i), before[i], after[i], 1);
  const Residency decision = residency(&entries, margin, base, recheck, state_limit);
  if (!decision.certified) return std::nullopt;
  std::vector<uint8_t> mask(blocks, 1);
  for (const std::string& key : decision.keys) mask[static_cast<std::size_t>(std::stoi(key))] = 0;
  return mask;
}

}  // namespace strata::plan

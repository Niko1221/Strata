# The shared knapsack placement module and its first-load profile cache

- Date: 2026-12-19
- Agent: SubQ (SubQ Savant 1.4 Free, OpenCode)
- Worktree: `.worktrees/hakua-0127-release` (branch `main-merge`)
- Status: implemented, built and tested; not committed; not wired into a family yet.

## Summary

A new shared module, `strata::plan::knapsack_profile`, gives every MoE family one expert-placement
knapsack and one first-load profile cache:

- `plan(entries, tiers, options)` is a pure, deterministic planner: experts (id, bytes, layer,
  hotness) against tiers (per-GPU VRAM, RAM, NVMe with paths; capacity, bandwidth, per-tier minimum)
  with a reserve, returning an expert -> tier/device table that maximises the expected saved latency.
- `load_or_plan(model_dir, model_identity, tiers, entries, options)` reads
  `<model_dir>/knapsack_profile.bin` when it matches the identity, budgets and entries (read-only),
  and otherwise plans and saves it atomically (temporary file then rename).
  `STRATA_KNAPSACK_REFRESH=1` forces a recompute.

Unit tests: `engine/tests/core/knapsack_profile_test.cpp` (34 checks).

## Background and requirement

The DSV41 entry (`engine/dsv41/src/ds4_main.cpp:2741`) has a DSV41-only first-load "knapsack"
cache: it points `o.profile` at `hakua_knapsack_profile.bin` and marks it read-only on later loads;
the file is really the `STRP` expert ranking read by `read_expert_profile`, and
`engine/src/mgpu/placement.cpp:535` has a Dantzig fractional-knapsack order for mixed-quant models.
The requirement is one shared facility every MoE family can call, with a provable planner and a
versioned, checksummed cache.

## Preconditions and decisions

- The canonical pre-implementation prompt `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` is
  MISSING on this PC, and the intake copy `C:\Users\downl\Downloads\CLAUDE-FABLE-5.md` is missing
  too. This is recorded as a blocker; work continued under the stricter applicable rules
  (PC-wide `AGENTS.md`, `SOP-Implementation-Start-Gate.md`, `SOP-CPP.md`, project `AGENTS.md`).
- Value model: the owner's formula `value = hotness x bytes / bandwidth` is the expected service
  time; the saved latency against the slowest tier is `hotness x bytes x (1/b_min - 1/b_t)`. The
  placement-independent term `hotness x bytes / b_min` is dropped, so the planner maximises the
  owner's formula up to a constant, with the fastest tier worth the most and the slowest 0. Read
  literally, `hotness x bytes / bandwidth` would reward slow tiers, which contradicts "saved latency".
- Exactness: depth-first branch and bound over the recurrence below, pruned by the Dantzig
  fractional bound; the greedy is the first incumbent. Above `exact_max_entries` (default 256,
  clamped to 1024) or when the node budget runs out, the best found is returned with
  `optimal = (value >= upper_bound - eps)`.
- The per-tier minimum is a floor fixed before the search (coldest experts first), so the search is
  exact under the floors and `minimums_met` reports whether every floor was reached.
- The cache trusts a file only when the magic, version, header size, identity/budgets/entries
  hashes, counts, exact size, CRC-32, every entry and the per-tier sums agree; anything else is a
  note and a replan, never a failure. A hit opens the file read-only.

## Changed files

- `engine/include/strata/plan/knapsack_profile.hpp` (new)
- `engine/src/plan/knapsack_profile.cpp` (new)
- `engine/tests/core/knapsack_profile_test.cpp` (new)
- `engine/CMakeLists.txt` (additive only: the `strata_knapsack_profile` static library and the
  `knapsack_profile_test` executable/test, after the `strata_plan` section)

## Implementation details

- Recurrence (documented at the top of the .cpp, and in `ExactSearch::dfs`):
  `F(k, c) = max over t (p_k <= c_t) of v_k * m_t + F(k+1, c - p_k * u_t)`, `F(n, c) = 0`.
- Bound `U(k, c)`: the fractional optimum, computed in O(n + T) without allocation by filling the
  tiers in multiplier order with experts in hotness order (exchange argument in the file comment).
- Deterministic total orders: experts (hotness desc, id asc, input asc), tiers (m desc, index asc),
  cold fill (v asc, id asc, input asc); fixed floating-point summation order.
- Cache format (version 1, little-endian, fixed width, 68-byte header):
  magic `STRK`, version, header size, identity/budgets/entries FNV-1a hashes, entry and tier counts,
  payload size, payload CRC-32 (IEEE), flags (optimal, minimums met), reserved; payload: value,
  upper bound, per-tier bytes, then per expert id, layer, tier, device, bytes.
  Writes go to `<file>.tmp.<pid>` and are flushed (`_commit`/`fsync`) before the rename.

## Commands run

- Configure (own build dir, CUDA 13.5 pinned, `86;120`, Release, Ninja):
  `cmake -S .worktrees/hakua-0127-release/engine -B H:\Strata\knapsack-build -G Ninja
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe"
  -DCMAKE_CUDA_ARCHITECTURES=86;120 -DSTRATA_BUILD_TESTS=ON`
  (inside `vcvars64.bat`; 715 s configure).
- Build only the new target: `cmake --build H:\Strata\knapsack-build --target knapsack_profile_test --parallel 5`
- Run: `knapsack_profile_test.exe`, and `ctest -R knapsack_profile_test`.

## Test and verification results

- Build: clean, no warnings (C4996 handled by the repo's per-target `_CRT_SECURE_NO_WARNINGS`).
- `knapsack_profile_test`: 34/34 checks pass, exit 0. ctest: 1/1 passed.
  - 60 random small instances match the exhaustive DP optimum exactly; certificate reported; no
    tier over capacity; every expert placed once.
  - Determinism: the same input writes byte-identical profile files in two directories, and a
    refresh rewrites the same bytes.
  - Cache: first load saves; the second reads (no rewrite: bytes and mtime unchanged); a read-only
    file is read, not written; the cached plan equals a fresh plan; another identity, other
    budgets and a missing file replan; refresh replans.
  - Corruption: a flipped payload byte, a truncation, a wrong magic and a wrong entry count are
    each recomputed, and the rewritten file is valid again.
  - Overflow: 10 x 40 B against 100 B VRAM + 50 B RAM puts 7 experts (280 B) in the overflow tier
    with no device; the reserve is taken off every tier; the per-tier minimum is met, and an
    unreachable one is reported.
  - 50k experts, 4 tiers + overflow: 52.7 ms (first run) / 356.1 ms (under other agents' load),
    capacity and byte-coverage invariants hold, well under the 10 s limit.

## Residual risk

- Not wired into any family yet: the DSV41 entry still uses `hakua_knapsack_profile.bin` through the
  `STRP` expert-profile reader, and the NemoChonk runner does not call the module. That is the next
  round.
- The exact search is bounded (1024 entries, node budget); above it the greedy is returned and
  `optimal` is only true when the fractional bound certifies it.
- The pruning eps (1e-9 relative) can miss an improvement smaller than that; with exactly
  representable values (the tests) nothing is missed.
- `min_bytes` floors are fixed before the search, so `optimal` is optimal under those floors, not
  over every assignment that happens to meet them.
- Only the CUDA-enabled Ninja build of the new target was run. The code is pure C++17 with no CUDA
  or platform-specific engine header; the CPU-only, macOS/Metal and Linux builds and the full
  `python tools/check` were not run in this round.
- The 50k timing is machine-dependent (measured on this PC).

## Next recommended actions

1. Wire the DSV41 entry to `load_or_plan` (replacing the `hakua_knapsack_profile.bin` /
   `profile_readonly` path) and the NemoChonk runner to the same API; keep the old file readable for
   one release or migrate it.
2. Run the full `python tools/check` before the merge, and a real-model load to compare the plan
   with the current profile-driven placement.

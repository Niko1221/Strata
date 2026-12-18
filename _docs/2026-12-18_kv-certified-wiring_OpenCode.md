# Certified-KV planner wiring into the KV streamer (opt-in)

Date: 2026-12-18
Agent: OpenCode (SubQ Savant)
Worktree: `C:\Users\downl\Documents\ChatGPT\Strata\.worktrees\hakua-0127-release` (branch `main-merge`)

## Summary

`STRATA_KV_CERTIFIED=1` now lets a caller with externally justified per-page
error bounds plan which KV pages a streamed QSA layer reads. The planner
(`strata::plan::choose`) picks the minimal page set and a plan is used only
when the rechecked gap is strictly greater than twice its residual bound
(`resolve`'s acceptance rule). With no bounds - every caller today - the plan
is empty and every page is read exactly as before. Default behavior is
byte-identical.

## Background / requirement

- `engine/include/strata/plan/certified_kv.hpp` already mirrors
  `research/certified-kv/planner.py` (600/600 identical plans).
- The design note `_docs/2026-12-17_hakua-0127-release-install_OpenCode.md`
  ("KV 常駐計画器の配線設計") asks for an opt-in wiring at the KV page-read
  decision with caller-supplied bounds and no default change.
- The research README states the production path still fetches every selected
  page, and that valid bounds through selection and every downstream layer are
  a precondition for extending this to Qwen4.

## Preconditions and decisions

- The single page-read decision is the miss claim in `probe_block_fast`
  (`engine/src/kernels/cuda/kv_stream.cu:351`) reached from
  `resolve_body_fast`, launched by `kv_stream_resolve`
  (`engine/src/kernels/cuda/kv_stream.cu:699`); the runtime entry is
  `qsa_kv_resolve` (`engine/src/core/layer.cpp:1609`), called from the decode
  step at `engine/src/core/layer.cpp:1929`.
- Per-page scores exist at the selection (`b.cell_scores`,
  `engine/src/core/layer.cpp:1902`) but are device memory, and no per-page
  error bound exists anywhere in the engine. The bounds are therefore an
  optional caller input (`KvCertifiedPages`); none is supplied today.
- An empty plan keeps read-all. In `resolve` an empty plan accepts the
  preview, but here every unread page is masked out of attention, so skipping
  everything is not attempted. Reading every page is always sound.
- A skipped page stays non-resident (`page_table[b] == -1`) and the fast QSA
  decode attention masks it (`engine/src/kernels/cuda/qsa_decode_attn.cu:234`).
  The gather fallback does not mask, so the caller vouches for the reader
  (documented on `KvCertifiedPages`).
- Required pre-implementation context `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md`
  is **absent** (`Test-Path` = False), as the design note already records.
  Work continued under the stricter applicable rules
  (`C:\Users\downl\AGENTS.md`, `SOP-Implementation-Start-Gate.md`,
  project `AGENTS.md`). The `milspec-codex-standard` skill files at
  `C:\Users\downl\.codex\skills\...` and `C:\Users\downl\.agents\skills\...`
  were also absent.
- Selected SOPs: common standard, Implementation Start Gate, Security (not
  triggered: no secrets/auth/network change), language SOP for C++/CUDA.

## Changed files

- `engine/include/strata/plan/certified_kv.hpp` - `Residency`,
  `residency()`, `residency_mask()`.
- `engine/include/strata/kernels/kv_stream.hpp` - `KvCertifiedPages`,
  optional `certified` argument on `kv_stream_resolve`.
- `engine/src/kernels/cuda/kv_stream.cu` - `STRATA_KV_CERTIFIED` gate, mask
  upload, `skip` argument in the resolve kernels, skip check in the miss claim.
- `engine/include/strata/core/layer.hpp`,
  `engine/src/core/layer.cpp` - pass-through on `qsa_kv_resolve`.
- `engine/sycl/src/core/layer.cpp`,
  `engine/sycl/src/kernels/cuda/kv_stream.dp.cpp` - signature parity; the SYCL
  port keeps read-all.
- `engine/metal/src/engine/stubs.cpp` - stub signature parity.
- `engine/src/plan/certified_kv_test.cpp` - `test_residency()`.

## Implementation details

- `residency(blocks, margin, base, recheck, state_limit)`:
  no bounds -> no plan; otherwise `choose()`; an empty plan or a failed choose
  -> no shortcut; a non-empty plan is kept only if
  `recheck(plan.keys) > 2 * plan.bound`.
- `residency_mask(before, after, blocks, base, margin, recheck)`: builds one
  `Block(std::to_string(i), before[i], after[i], 1)` per page, returns a mask
  (`1` = skip) for the certified plan's complement, or `std::nullopt` for
  read-all. Malformed bounds throw from `Block`.
- `kv_stream_resolve`: when the env var is set, bounds and a device scratch
  mask are supplied, the mask is planned on the host and uploaded with
  `cudaMemcpyAsync` before the resolve launch. A malformed input is caught and
  read-all is used. A one-time stderr line reports an active plan.
- `probe_block_fast` and the non-fast `resolve_body`: `skip[b]` only suppresses
  the miss claim of a non-resident block; resident blocks keep their epoch and
  reference bit. Skipped blocks are never placed, so they stay `-1` and are
  masked by the attention. The grouped verifier path passes `nullptr`.

## Commands run

```sh
# configure (fresh dir on H:, CUDA 13.5 pinned, arch 86;120)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%"
cmake -S engine -B H:\Strata\kv-wire-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_NATIVE_EXPERTS=OFF \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe" \
  -DCMAKE_CUDA_ARCHITECTURES="86;120"
# build and run the planner test
cmake --build H:\Strata\kv-wire-build --target certified_kv_test
H:\Strata\kv-wire-build\certified_kv_test.exe
# compile-only checks of the two changed TUs
ninja -C H:\Strata\kv-wire-build CMakeFiles/strata_kernels.dir/src/kernels/cuda/kv_stream.cu.obj
ninja -C H:\Strata\kv-wire-build CMakeFiles/strata_engine.dir/src/core/layer.cpp.obj
```

## Verification

Passed:

- `nvcc --version`: `Cuda compilation tools, release 13.5, V13.5.37`.
- `certified_kv_test.exe`: `certified_kv_test: ALL PASS` (exit 0), including
  the new residency cases: no bounds reads all, a certified plan reads only its
  pages, `gap == 2B` is rejected (strict), a stale preview gap is rejected, an
  empty plan keeps read-all, infeasible/base-inflated bounds read all, multi-page
  plans, and malformed bounds throw.
- `kv_stream.cu` and `layer.cpp` compile with the pinned CUDA 13.5.37 toolchain
  (warnings only; all pre-existing categories).

Not run:

- A full engine link/build beyond those two objects and the planner test.
- Any GPU run with weights: no bound producer exists, so no shortcut can be
  exercised yet. Whether the bound is valid through routing, selection and the
  downstream layers is unproven.
- The SYCL and Metal builds (no toolchain here); their changes are signature
  parity only.

## Residual risk

- The page-skip path is compiled but cannot be exercised without a caller that
  produces valid bounds; its runtime behavior is unverified on hardware.
- Skipping relies on the attention reader masking non-resident pages; the
  gather fallback does not, and that is a documented caller contract.
- `docs/data/release.json` and `engine/src/program/generate.cpp` were modified
  in the worktree at session start and were not touched; they no longer show
  as modified in `git status`.

## Next actions

1. Build a bound producer for one decision (per-page before/after bounds plus a
   base) and a recheck on the restored table, then measure on Qwen4 weights.
2. Run the full CUDA engine build and the KV parity tests with
   `STRATA_KV_CERTIFIED=1` once bounds exist.
3. Port the same gate to the grouped verifier path if bounds become available
   per verify row.

# NemoChonk (nemochonk) family integration - 2026-12-18 - SubQ

## Overview

Adds the AtomicChat NemoChonk-Nano-95B-A7B family (GGUF architecture `nemochonk`) to the Strata
engine's metadata layer (family recognition, architecture guard, geometry, tensor layout) and to the
Terminal/CLI and GUI catalogs as an **unavailable** family: it is recognised and listed, with a plain
reason, and is refused rather than mis-run. No runner computes the model yet, and nothing is offered
for download.

## Background and requirements

- Requested by the parent session: support the `nemochonk` GGUF family end to end at the metadata
  level, opt-in, with other architectures' behaviour unchanged.
- The real IQ1_S GGUF header (64 MB range request from
  `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF`, no weights downloaded) was parsed with
  `engine/third_party/strata-gguf-py`'s conventions. It is a hybrid Mamba/GDN + full-attention stack
  (8 attention blocks of 40), hyper-connections (3 streams), a sparse-attention indexer, and a latent
  MoE (512 experts, top-10, shared 1, latent 768).
- Scope addition from the parent: include the CLI family list, the GUI model catalog, a
  `docs/MODELS.md` entry, and extend existing catalog tests.

## Assumptions and decisions

- The GGUF is not runnable in this engine: `model_family_runs(NemoChonk)` stays false and the engine
  refuses it with `model_family_not_supported`. The layout table is nevertheless complete and exact,
  so a real file is fully validated.
- Per-layer masks (attention / MoE / dense FFN) are stored as `uint64_t` fields on
  `core::ModelGeometry` (scalar fields only, so the struct stays a literal type for the constexpr
  compiled shapes). `is_qsa_layer` consults them only when `layer_masks_explicit` is set.
- NemoChonk's SSM value width is not `state x heads` (1536 vs 3072), so that one consistency check is
  skipped for this family only.
- AtomicChat's converter pads every tensor to four dimensions; trailing 1s are accepted for
  `NemoChonk` only, and every other family keeps the exact comparison.
- The family is always listed and always marked unavailable (`available: false`), never offered.
- **Blocker recorded:** the PC-wide pre-implementation file
  `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` was not readable (not found), and the MILSPEC
  skill mirrors do not exist in this environment. Work continued under this repository's `AGENTS.md`
  and the task instructions, which are the stricter applicable rules here.

## Files changed

Engine:

- `engine/include/strata/artifact/model_family.hpp` - `ModelFamily::NemoChonk`, arch `nemochonk`,
  title, refusal sentence.
- `engine/include/strata/artifact/gguf_reader.hpp` - `read_per_layer_int` and
  `check_architecture_nemochonk` (required scalar keys, per-layer arrays of length block_count,
  effort-independent consistency checks), dispatched from `check_architecture`.
- `engine/include/strata/core/geometry.hpp` - per-layer mask fields, dense/latent FF widths, shared
  expert count, mask-aware `is_qsa_layer`.
- `engine/include/strata/core/family_layout.hpp` - NemoChonk geometry, its complete per-layer tensor
  table, global tensors, layout completeness, trailing-1 shape comparison (family-scoped).
- `engine/tests/core/model_family_test.cpp` - synthetic NemoChonk fixtures: real IQ1_S metadata,
  arch/guard/engine-guard/geometry assertions and a tiny all-four-layer-kinds layout model.

Terminal / CLI:

- `terminal/strata_control/nemochonk_family.py` (new) - family constants, the unavailable reason and
  advice, the source list and release switch.
- `terminal/data/nemochonk-sources.json` (new) - source list, `released: false`.
- `terminal/setup.py` - `NEMOCHONK_FAMILIES`, merged into the `--family` choices, the menu, the title,
  and the dispatch, which now prints the reason and stops instead of falling into another family's
  installer.
- `terminal/tools/strata_mcp.py` - the family row (always listed, `available: false` with the reason).
- `terminal/tools/test_strata_mcp.py` - asserts the catalog row.
- `terminal/serve/nemochonk_dialect.py` (new) - the chat template's effort words (`low/high/max`),
  bos/eos and effort normalization.
- `terminal/serve/frontend.py` - detects the template, applies the dialect, registers the effort map,
  and starts the parser in text (no reasoning markers).
- `terminal/serve/test_nemochonk_dialect.py` (new) - renders the real template.
- `terminal/tests/data/nemochonk/chat_template.jinja` (new) - the template as published.

GUI:

- `app/host/src/lib/native-catalog.ts` - `NEMOCHONK_FAMILY` and its own display group (unavailable,
  no sizes).
- `app/host/tests/languages-and-catalog.test.mjs` - the new group case.

Docs:

- `docs/MODELS.md` - TOC entry and section.

## Implementation details

- `check_architecture_nemochonk` requires `block_count`, `embedding_length`, `attention.head_count`,
  `key_length`, `value_length`, `expert_count`, `expert_used_count`, `expert_shared_count`,
  `moe_latent_size`, the four `ssm.*` keys, `hyper_connection.count`, the three indexer keys and a
  positive RMS epsilon. `head_count_kv`, `feed_forward_length` and `expert_feed_forward_length` may be
  scalars or arrays of exactly `block_count` entries; the guard checks the KV agreement across
  attention layers, that a layer is not both dense-FFN and MoE, and the expert ranges.
- `layer_tensors` has one NemoChonk branch: attention layers (q/k/v/output + indexer), GDN layers
  (q/k/v/gate/output + `ssm_*`), a dense FFN (`ffn_up`/`ffn_down`) or a latent MoE
  (`ffn_gate_inp`, `ffn_latent_down/up`, `ffn_routed_norm`, `ffn_up/down_exps`, `ffn_up/down_shexp`,
  `exp_probs_b`), and hyper-connection tensors per group with `hc_moe_read` on MoE layers only.
- `generate.cpp` needed no change: the first-model-flag dispatch has no NemoChonk runner, so the
  existing `model_family_not_supported` check in the normal path refuses it with the new sentence.

## Commands run

```text
py apply_edits.py ...                      (checked exact-match edits; file tools are temp-dir-only)
cmake -S <src>\engine -B H:\Strata\scratch\nemochonk-build -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DSTRATA_BUILD_TESTS=ON -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build H:\Strata\scratch\nemochonk-build --target model_family_test
H:\Strata\scratch\nemochonk-build\model_family_test.exe
H:\Strata\scratch\nemochonk-build\model_family_test.exe --real <IQ1_S-size file with the real header>
py -m pytest terminal/serve/test_nemochonk_dialect.py -q
py -m pytest terminal/serve/test_frontend.py terminal/serve/test_qwen4_dialect.py terminal/serve/test_ling32_dialect.py -q
node --test tests/languages-and-catalog.test.mjs          (in app/host, NODE_COMPILE_CACHE set)
py -m pytest terminal/tools/test_strata_mcp.py -q -k nemochonk
py terminal/setup.py --family nemochonk --no-start --yes
py tools/check --only ruff
py tools/check --only docs
```

## Test and verification results

- `model_family_test`: **ALL PASSED** (every existing case plus 11 NemoChonk cases).
- `model_family_test --real` on a file of the published IQ1_S's exact size whose first 64 MB are the
  real header: `architecture guard: ok`, `layout: ok (1048 tensors checked)` - every tensor name and
  shape of the real file matches the table, with extras refused.
- `test_nemochonk_dialect.py`: 6 passed.
- `test_frontend.py`, `test_qwen4_dialect.py`, `test_ling32_dialect.py`: 64 passed.
- `languages-and-catalog.test.mjs`: 9 passed (1 new).
- `test_strata_mcp.py -k nemochonk`: 1 passed (run in a clean copy; the shared worktree has a
  concurrent merge in progress with conflict markers in that file).
- `py terminal/setup.py --family nemochonk --no-start --yes`: prints
  `NemoChonk-Nano-95B-A7B: NemoChonk has no Strata engine yet ...` and stops (exit 1), no install.
- `tools/check --only ruff` in a clean copy of the tree: **passed**.
- `tools/check --only docs`: fails on pre-existing generated indexes (`bench results index` in the
  clean copy; `release manifest` and `settings register` in the mid-merge worktree), not on
  `docs/MODELS.md`.

## Residual risks

- No real weights were downloaded or run: there is no NemoChonk runner, so generation quality,
  memory use and speed are entirely unverified. The optional IQ1_S download was skipped for that
  reason (H: was accessible, 112 GB free).
- The guard is written against the IQ1_S header. Other quants (including MXFP4_MOE) are assumed to
  share the same keys and tensor set; a differing converter output would be refused with a precise
  message, not mis-run.
- The compute semantics of the model (the SSM conv input, the hyper-connection forms, the indexer)
  are documented only by the tensor shapes; they are not implemented.
- A concurrent merge (branch `merge/upstream-0234`) was running in the shared worktree during this
  task. It left `terminal/tools/strata_mcp.py` conflicted and moved several of these edits into a
  checkpoint commit (`fbe75d951`). The verification above used a clean copy of that checkpoint.

## Next recommended actions

- Resolve the in-progress upstream merge before continuing in the shared worktree.
- Write the NemoChonk runner (GDN + full attention + hyper-connections + latent MoE + indexer) before
  flipping `data/nemochonk-sources.json` to `released: true`.
- When a runner exists, re-run the real-file layout check on each published quant and add golden
  generation tests.


## Second distribution: aimlapi (2026-12-18, later the same day)

`https://huggingface.co/api/models/aimlapi/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` says
`architecture: nemochonk`, the same 1,048,576-token context and the same chat template; it offers
IQ2_XXS, Q3_K_M and Q4_K_M (2 shards). Its IQ2_XXS header (a 64 MB range request, no weights) was
parsed and compared with the AtomicChat IQ1_S header:

- 58 metadata entries in both; the keys are identical and every value matches except
  `general.file_type` (the quantization);
- 1048 tensors with identical names in both;
- 314 tensors have different dims, and every one differs only by trailing 1s: AtomicChat pads to four
  dimensions, aimlapi writes two. The family-scoped comparison accepts both.

The repo is now the second `sources` entry of `terminal/data/nemochonk-sources.json` (the file keeps
`released: false`, so both are ignored until an engine runs the model); the quant lists of both
distributions are recorded in its note. The catalog row's display text is one `about` string with no
per-source structure, so it was left unchanged.

Re-run: engine `model_family_test` ALL PASSED (rebuilt on C:, H: untouched), the NemoChonk dialect
tests 6 passed, the app catalog test 9 passed, and a sources() check (unreleased -> [], released ->
both bases).

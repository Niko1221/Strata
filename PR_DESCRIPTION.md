# [Engine] Add Mindfall MongrelKV (`MKKV` v1/v2 sparse global-only KV + `MHSP` v1/v2 Qwen4 hybrid state + fail-closed `CHSP` validation)

## Problem and result

Strata lacked support for pre-computed Mindfall **MongrelKV** context artifacts (`MKKV` v1/v2 sparse global-only KV caches for SWA+Global attention models such as Muse-Glimmer 1.5, and `MHSP` v1/v2 hybrid recurrent + QSA + PLE state snapshots for Qwen4/Flash-Next).

This change adds an opt-in, fail-closed Mindfall MongrelKV integration across Strata's C++ core library (`strata_mongrelkv`), CUDA `strata` serve engine (`engine/src/program/generate.cpp`), RAM/SSD/session-file/Glimmer prefix caches (`ConversationCache`, `ConversationSpill`, `session_file_write`, `SharedKvPageCore`), and HTTP server (`terminal/serve/mongrelkv.py`, `terminal/serve/server.py`) while consuming the canonical `mongrelkv` C single-header (`<mongrelkv.h>`) and Python (`mongrelkv`) libraries directly with zero duplicated wire codec code.

- **Disabled by default (zero overhead):** Standard requests never invoke MongrelKV parsing or advertise `supports_mongrel_kv_v2` unless the operator explicitly opts in via `--enable-mongrel-kv-dir` (or `--mongrel-kv-allow-inline`). Standard callers attempting to forge a `mongrelkv:` prefix on `cache_salt` or `prompt_cache_key` are deterministically escaped to `standard:mongrelkv:...`.
- **Fail-closed security (`spec/SECURITY.md`):** Component-wise POSIX `openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` + `fstat(S_ISREG)` confinement (rejecting traversal, leaf/intra-dir/intermediate symlinks, POSIX FIFOs, and whitespace/control-char GEN injection), closed manifest schema (42 top-level keys + nested `base_fingerprint`/`ordered_revisions`/`chunk_spans`, rejecting all unknown keys and unsigned top-level aliases), strict JSON parsing rejecting duplicate keys (including `\u`-escaped equivalents), RFC 2104 HMAC-SHA256 with Mandatory Page-Digest Binding (`content_hash` + `checksum` + `.raw` verified against `SHA256(raw)` and `SHA256(raw || 0x01 || page)`), `system_prompt_sha256` bound to the actual HTTP request's effective system prompt across `/v1/chat/completions`, `/v1/messages`, `/v1/responses` (and fail-closed on `/v1/completions`), trusted model-dir `mindfall_base_fingerprint.json` startup loading (never read from untrusted page directories), `captured_token_origin` enforcement on both hybrid (`0`/absent only) and local-SWA `MKKV`, complete thinking/reasoning/budget rejection across all Strata fields, unified `manifest_required` across all 7 provenance/HMAC flags, all 3 hybrid envelope fingerprints across disk/handle/inline paths, `PUT /v1/mongrelkv/pages` + handle gating on `--mongrel-kv-allow-inline` and `max_inline_bytes`, and exact `spec/SECURITY.md` §5 `mongrelkv:salt_v1:` prefix-cache isolation salt.
- **Architecture-aware hydration:**
  - **Qwen4 / Flash-Next (`strata`):** Native `MHSP` v1/v2 (`FP32`, `Int8Group32`, `Bf16`) <-> Strata `SavedConversation` hydration matching Strata's exact `[page][kv_head][page_size][head_dim]` QSA KV layout (`--kv fp16` and non-rotated `--kv int8` with 64-element groups), `pooled_rows = n_pos / idx_block + 1` (including moving spare row) with fail-closed `idx_kpool`/`pool_stride`/`MK_MHSP_PRESENCE_INDEXER` checks, GDN state/conv transpose & head-pairing (`STRATA_GDN_PAIR_GROUPED` vs tiled), exact PLE conv geometry `ple_hist = (ple_conv_k - 1) * ple_ngram` & `hc_dim = hc * hidden` (matching Strata `NG_HIST` and `NG_HC_DIM`), constant-time `prefix_token_sha256` verification, and fail-closed rejection on unsupported runtime KV formats (`q4_0`, `fp8`, `k8v4`, rotated KV, BF16 storage, ring KV).
  - **Muse-Glimmer 1.5 (`strata-glimmer` / `SparseGlobalKvCache`):** Two-phase atomic `MKKV` v1/v2 sparse global-only KV hydration + FP64 RoPE rebasing (`gemma4_proportional`, `neox`, `norm`, `none`; `rot_dim == 0` pure NoPE without coercion; bit-exact unrotated tails; symmetric global/SWA layer-kind validation; overflow-checked bounds; fail-closed on post-RoPE K-norm, YaRN `ext_factor != 0`, or non-zero `delta_pos`/`pos_offset` with local SWA layers) + empty-SWA semantics (full prior-tenant SWA scrubbing across `[0, pos_offset)` and `[pos_offset, end_pos)` on isolation context switch, and skipped-span masking with zero softmax denominator dilution) + `SharedKvPageCore` Radix prefix isolation.
  - **Cascade 3 / Mamba-2 (`CHSP` v1/v2) & NemoChonk:** Wire format and envelope fingerprints are validated first (reporting `invalid_request`/`security_violation` on malformed inputs), then rejected fail-closed with `unsupported_architecture` (HTTP 400).
- **End-to-end cache isolation:** MongrelKV-hydrated conversations set `mongrel_kv_isolated = true` and a cryptographic `cache_isolation_tag`, refusing RAM parking (`ConversationCache`), SSD spilling (`ConversationSpill`), `.session` disk saves (`session_file_write` / `SAVE` / `POST /slots/0?action=save`), and Muse-Glimmer Radix prefix sharing (`SharedKvPageCore`), and purging live isolated state before any subsequent standard request.

## Related discussion

n/a — local integration branch `feat/mongrelkv-v2-sparse-kv` prepared for review before any upstream PR submission; no remote pushes or upstream issues have been opened.

## Scope and cleanroom

- **Touched area:** Strata engine core (`strata_mongrelkv`, `conversation_cache`, `conversation_spill`, `conversation_file`, `glimmer_kv_pool`, `generate.cpp`) and Strata HTTP server (`terminal/serve/mongrelkv.py`, `terminal/serve/server.py`, `terminal/serve/test_mongrelkv.py`). Zero edits to unrelated engines (`strata-hy4`, `strata-inkling`, `strata-dsv41`, `strata-nemochonk` kernels, or desktop UI).
- **Zero duplicated wire codec:** C++ consumes canonical `<mongrelkv.h>` via `find_path(STRATA_MONGRELKV_INCLUDE_DIR ...)` (no hardcoded local paths); Python consumes the canonical `mongrelkv` package directly.
- **Cleanroom checks:**
  - `python3 tools/check_no_ggml.py --sources` -> `0 problem(s)`
  - `python3 tools/check_no_ggml.py engine/build/cpu-check/mongrelkv_test` -> `bytes CLEAN; nm CLEAN`
  - `python3 tools/check_no_mmq.py engine/build/cpu-check/mongrelkv_test` -> `bytes CLEAN; nm CLEAN; cuobjdump (no device code) CLEAN`
  - `python3 tools/check_no_ggml.py engine/build/cuda-mongrelkv/strata` -> `bytes CLEAN; nm CLEAN`
  - `python3 tools/check_no_mmq.py engine/build/cuda-mongrelkv/strata` -> `bytes CLEAN; nm CLEAN; cuobjdump (4099 device functions) CLEAN`
  - Zero ggml, llama.cpp, MMQ, or MITNC-1.0 code added or linked. Every line of the diff was reviewed and all listed checks were executed locally.

## Approach

- **Opt-in CMake module (`engine/cmake/backends/mongrelkv.cmake`):** Builds `strata_mongrelkv` (C++20, `-Wall -Wextra -Werror`, zero GPU / zero ggml dependency) whenever `<mongrelkv.h>` is discovered and `STRATA_BUILD_TESTS=ON` or `STRATA_BUILD_MONGRELKV=ON`. When built alongside `strata`, links `strata_mongrelkv` and defines `STRATA_HAVE_MONGRELKV=1`; builds without `<mongrelkv.h>` continue compiling cleanly and still fail closed if a `GEN` request passes `mongrel_kv_*` keys.
- **Reusing existing snapshot validation/restore:** `generate.cpp` hydrates verified `MHSP` pages into Strata's own `SavedConversation` layout (`[page][kv_head][page_size][head_dim]` KV + `n_pos / idx_block + 1` pooled indexer rows + 18-element `geometry_key(g)`) and routes through `conversation_snapshot_validate()` + `conversation_snapshot_restore()` while bypassing RAM/SSD/slot lookup, parking, exchange, and `SAVE`.
- **No env-var soup or speculative abstractions:** Policy is strictly configured via explicit CLI flags (`--enable-mongrel-kv-dir`, `--mongrel-kv-*`) and forwarded from `terminal/serve/server.py` to `strata` via `MongrelKVPolicy.to_engine_args()`.

## Validation

Baseline commit: `464a7bde8c67caf98a65a971fa8bc9856720941c` (`feat/mongrelkv-v2-sparse-kv`, uncommitted local tree).
Host: Linux x86_64 (`7.4.0-rc5-2-cachyos-rc`), GCC `16.2.1`, Clang `23.1.7`, CUDA `13.5` (`V13.5.79`), NVIDIA GeForce RTX 5080 Laptop GPU (`16303 MiB`).

**Passed:**
- `cmake --build engine/build/cpu-check --target mongrelkv_test conversation_cache_test conversation_spill_test conversation_file_test && ctest --test-dir engine/build/cpu-check -R "^(mongrelkv_test|conversation_cache_test|conversation_spill_test|conversation_file_test)$" --output-on-failure` (GCC 16.2.1 Release, `-Wall -Wextra -Werror`): **4/4 PASS** (all 6 `mongrelkv_test` groups covering 11/11 positive conformance vectors with bit-exact FP32 dequant SHA-256, all `vectors.json` structural negative vectors + `mkkv_corrupt_crc32.mkkv`, 3/3 FP64 RoPE vectors + unrotated tails + `rot_dim==0` NoPE + K-norm/YaRN guards, golden HMAC + bound provenance bundle + closed manifest schema + duplicate JSON key rejection + Mandatory Page-Digest Binding + trusted model-dir `mindfall_base_fingerprint.json` + `captured_token_origin` + exact §5 `salt_v1:` golden cache salt + POSIX leaf/intra/dir symlink & `mkfifo` confinement, sparse empty-SWA `[0, pos_offset)` prior-tenant scrubbing + symmetric `is_global` + Muse-Glimmer `SharedKvPageCore` Radix isolation, and native `MHSP` v1/v2 <-> `SavedConversation` exact `(ple_conv_k-1)*ple_ngram` PLE transpose + strict QSA indexer checks + FP16/INT8-g64 paged round-trip + RAM/SSD/session-file isolation).
- `cmake --build engine/build/cpu-asan --target mongrelkv_test conversation_cache_test conversation_spill_test && ctest --test-dir engine/build/cpu-asan -R "^(mongrelkv_test|conversation_cache_test|conversation_spill_test)$" --output-on-failure` (Clang 23.1.7, `-fsanitize=address,undefined -Wall -Wextra -Werror`): **3/3 PASS** (0 ASan/UBSan/LSan errors).
- `PYTHONPATH=terminal python3 -m unittest serve.test_mongrelkv -v`: **4/4 OK** (disabled-by-default zero-overhead & `cache_salt`/`prompt_cache_key` escaping, all 7 `manifest_required` flags + 3 hybrid envelope fingerprints across disk/handle/inline, `system_prompt_sha256` request binding across `/v1/chat/completions`, `/v1/messages`, `/v1/responses` + fail-closed `/v1/completions`, closed manifest schema + duplicate JSON key rejection + Mandatory Page-Digest Binding + untrusted page-dir `mindfall_base_fingerprint.json` refusal + trusted model-dir startup loading, GEN whitespace/control-char injection prevention, `captured_token_origin`, all thinking/reasoning/budget bypass rejections, exact §5 `salt_v1:` golden cache salt, `PUT/GET/DELETE /v1/mongrelkv/pages` gating + `max_inline_bytes`, POSIX symlinks & FIFO, multimodal rejection, architecture gating across Qwen4/Muse-Glimmer/NemoChonk/CHSP, `slot_action` save refusal, and `to_engine_args()`).
- `cmake -S engine -B engine/build/cuda-mongrelkv -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_MONGRELKV=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_EXPERIMENTAL_SM60=OFF -DCMAKE_CUDA_ARCHITECTURES=120-real && cmake --build engine/build/cuda-mongrelkv --target strata`: **PASS** (full CUDA 13.5 `sm_120` `strata` executable compiled and linked with `STRATA_HAVE_MONGRELKV=1`).
- `python3 tools/check_no_ggml.py --sources`: **0 problem(s)**.
- `python3 tools/check_no_ggml.py engine/build/cpu-check/mongrelkv_test` and `python3 tools/check_no_mmq.py engine/build/cpu-check/mongrelkv_test`: **CLEAN**.
- `python3 tools/check_no_ggml.py engine/build/cuda-mongrelkv/strata` and `python3 tools/check_no_mmq.py engine/build/cuda-mongrelkv/strata`: **CLEAN** (verified on linked CUDA binary).
- `git diff --check`: **clean** (zero trailing whitespace, zero hardcoded local paths).

**Failed:**
- none observed

**Not run:**
- **macOS Metal (`cmake-metal`), AMD HIP (`hip-compile`), and Intel SYCL builds:** Linux NVIDIA host only; Metal/HIP/SYCL toolchains and hardware were not available here.
- **Live end-to-end GPU inference against multi-GB Qwen4 / Muse-Glimmer `.strata`/`.gguf` model weights:** Model weight packs are not present on this host; GPU-side `strata` build and CLI flag parsing were compile/link/smoke-verified, while full `MHSP` <-> `SavedConversation` hydration, paged KV layout, RoPE math, empty-SWA attention, security confinement, and HTTP routes were verified end-to-end against all canonical MongrelKV conformance vectors on Linux CPU (GCC Release + Clang ASan/UBSan + Python HTTP server).
- **Existing `terminal/serve/test_*.py` tests requiring optional third-party `regex` module:** System Python on this host does not have `regex` installed for `tools/strata_tokenizer.py`; `terminal/serve/test_mongrelkv.py` exercises the real `Service` HTTP stack using a stdlib-only tokenizer wrapper.

## Quality and parity

n/a — no existing model math, quantization, or GPU attention/MoE kernels were modified. All new MongrelKV RoPE rebasing and dequantization math delegates directly to the canonical `<mongrelkv.h>` implementation and is verified bit-exact (0 ULP / exact SHA-256) against every positive and RoPE vector in the MongrelKV conformance suite.

## Limits

- Live CUDA `strata` (`generate.cpp`) MongrelKV `MHSP` hydration currently requires single-device text `GEN` mode with `--kv fp16` or non-rotated `--kv int8` (multi-GPU layer-split, `--batch` parallel slots, multimodal `GENI`, and `--kv q4_0`/`fp8`/`k8v4`/rotated KV fail closed with explicit `ERR mongrel_kv:unsupported_architecture:` errors).
- `strata-glimmer` (`MKKV` sparse global-only KV) provides the tested `SparseGlobalKvCache` + `SharedKvPageCore` Radix prefix isolation core in `strata_mongrelkv` and HTTP server gating; live CUDA `strata-glimmer` binary wire-up for end-to-end GPU SWA skip-masking remains follow-up work once live Muse-Glimmer weights are tested.
- `CHSP` v1/v2 (Cascade 3 / Mamba-2 / Nemotron-H) is structurally and cryptographically validated, then rejected fail-closed with `UnsupportedArchitecture` because Strata does not implement Mamba-2 SSM layers.
